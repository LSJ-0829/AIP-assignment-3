"""Sim-to-Real 섭동 및 닫힌 루프 고장 주입 스트레스 테스트 (sim2real-gauntlet T1/T2/T3 방식).

    python scripts/stress_test.py

결과: outputs/stress_test_report.json
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import chessbot  # noqa: E402,F401
from chessbot.env import ChessConfig  # noqa: E402
from chessbot.perception import align_to_board  # noqa: E402
from chessbot.policy import ChessPolicy, PolicyParams  # noqa: E402
from chessbot.rollout import make_env  # noqa: E402


def _perturb_model(env, rng: np.random.Generator, mass_frac: float, fric_frac: float) -> None:
    """기물 질량·마찰을 무작위로 섭동합니다."""
    m = env.model
    for b, geoms in zip(env._pbody, env._pgeoms, strict=True):
        m.body_mass[b] *= float(rng.uniform(1.0 - mass_frac, 1.0 + mass_frac))
        for g in geoms:
            m.geom_friction[g, 0] *= float(rng.uniform(1.0 - fric_frac, 1.0 + fric_frac))


def _jitter_pieces(env, rng: np.random.Generator, extra_m: float) -> None:
    """초기 기물 위치에 추가 지터(m)를 줍니다."""
    if extra_m <= 0:
        return
    for i in range(len(env.pieces)):
        p = env.piece_pose(i)
        if p[0] > -0.2:
            env._put(i, float(p[0] + rng.uniform(-extra_m, extra_m)),
                     float(p[1] + rng.uniform(-extra_m, extra_m)), z=float(p[2]))
    mujoco.mj_forward(env.model, env.data)
    env._refresh_reset_reference_state()


def _perturb_obs(obs: dict, rng: np.random.Generator, gain: float, sigma: float) -> dict:
    if gain == 1.0 and sigma <= 0.0:
        return obs
    out = dict(obs)
    for k in ("tripod", "wrist_camera"):
        if k in out:
            arr = out[k].astype(np.float32) * gain
            if sigma > 0:
                arr = arr + rng.normal(0.0, sigma, arr.shape).astype(np.float32)
            out[k] = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    return out


def run_perturbed(name: str, cfg: ChessConfig, seed: int, *, extra_jitter: float = 0.0, gain: float = 1.0,
                  sigma: float = 0.0, mass_frac: float = 0.0, fric_frac: float = 0.0,
                  cam_pos_jitter: float = 0.0, params: PolicyParams | None = None,
                  fault_mode: str | None = None) -> dict:
    rng = np.random.default_rng(1000 + seed)
    env = make_env(cfg)
    obs, info = env.reset(seed=seed)
    bg = env.capture_background()
    cam, _, _ = align_to_board(bg, cfg.layout)
    if cam_pos_jitter > 0:
        env.model.cam_pos[env._tripod_id] += rng.uniform(-cam_pos_jitter, cam_pos_jitter, size=3)
        mujoco.mj_forward(env.model, env.data)
        env._last_frames = {}
    if mass_frac > 0 or fric_frac > 0:
        _perturb_model(env, rng, mass_frac, fric_frac)
    if extra_jitter > 0:
        _jitter_pieces(env, rng, extra_jitter)
        env._last_frames = {}
        obs = env._get_obs()

    pol = ChessPolicy(cfg, params or PolicyParams(), control_dt=env.control_dt, background=bg, cam=cam)
    t0 = time.time()
    steps = 0
    idle_after_done = 0
    fault_injected = False
    fault_target_idx = None
    fault_src_xy = None
    held_seen_steps = 0

    while True:
        if cfg.task == "clear" and not pol.game_over and steps * env.control_dt >= cfg.game_over_at:
            pol.notify_game_over()

        # T3 고장 주입: 기물을 집어 올릴 때 강제로 미끄러뜨리거나 이동 중 떨어뜨림
        if fault_mode and not fault_injected:
            if fault_target_idx is None:
                for i in range(len(env.pieces)):
                    p = env.piece_pose(i)
                    if p[0] > -0.2 and p[2] > cfg.layout.surface_z(p[0], p[1]) + 0.008:
                        fault_target_idx = i
                        # 원래 칸/인계 위치 기억
                        fault_src_xy = tuple(env._start_xy.get(i, cfg.layout.handoff_xy))
                        if cfg.task == "sort":
                            fault_src_xy = cfg.layout.handoff_xy
                        break
            else:
                held_seen_steps += 1
                trigger_step = 4 if fault_mode == "slip_lift" else 45
                if held_seen_steps >= trigger_step:
                    env._put(fault_target_idx, fault_src_xy[0], fault_src_xy[1])
                    mujoco.mj_forward(env.model, env.data)
                    fault_injected = True

        action = pol.act(_perturb_obs(obs, rng, gain, sigma))
        obs, _, _, _, info = env.step(action)
        steps += 1
        sim_t = steps * env.control_dt
        if cfg.task == "sort":
            if info.get("player_done") and pol.idle:
                idle_after_done += 1
                if idle_after_done > 30:
                    break
            else:
                idle_after_done = 0
        elif pol.done:
            for _ in range(15):
                obs, _, _, _, info = env.step(pol.act(_perturb_obs(obs, rng, gain, sigma)))
                steps += 1
            break
        if sim_t > 600.0:
            break

    res = {
        "name": name, "task": cfg.task, "seed": seed, "success": bool(info["success"]),
        "n_ok": int(info["n_ok"]), "n_target": int(info["n_target"]),
        "n_fallen": int(info["n_fallen"]), "n_dropped": int(info["n_dropped"]),
        "sim_time": round(steps * env.control_dt, 1), "wall_time": round(time.time() - t0, 1),
        "fault_injected": fault_injected,
        "non_ok_log": [e for e in pol.log if e.get("result") != "ok"],
    }
    env.close()
    print(f"[{name:20s}] success={str(res['success']):5s} ok={res['n_ok']:2d}/{res['n_target']:2d} "
          f"fallen={res['n_fallen']} non_ok={res['non_ok_log']}", flush=True)
    return res


def main() -> None:
    results = []
    # T1: 중간 수준 섭동 (지터 +4mm, 밝기 +8%/노이즈 2, 질량/마찰 ±15%)
    results.append(run_perturbed(
        "T1_sort", ChessConfig(task="sort", cameras=True, n_captures=4), seed=0,
        extra_jitter=0.001, gain=1.08, sigma=2.0, mass_frac=0.15, fric_frac=0.15))
    results.append(run_perturbed(
        "T1_clear", ChessConfig(task="clear", cameras=True), seed=0,
        extra_jitter=0.001, gain=0.92, sigma=2.0, mass_frac=0.15, fric_frac=0.15))
    results.append(run_perturbed(
        "T1_setup_6", ChessConfig(task="setup", cameras=True, setup_kinds=("K", "Q", "R", "N", "B", "P")), seed=0,
        extra_jitter=0.0015, gain=1.08, sigma=2.0, mass_frac=0.15, fric_frac=0.15))

    # T2: 가혹한 섭동 (지터 +5mm, 밝기 ±15%/노이즈 4, 질량/마찰 ±25%, 카메라 오차 ±2mm)
    results.append(run_perturbed(
        "T2_sort", ChessConfig(task="sort", cameras=True, n_captures=4), seed=1,
        extra_jitter=0.002, gain=0.85, sigma=4.0, mass_frac=0.25, fric_frac=0.25, cam_pos_jitter=0.002))
    results.append(run_perturbed(
        "T2_clear", ChessConfig(task="clear", cameras=True), seed=1,
        extra_jitter=0.002, gain=1.15, sigma=4.0, mass_frac=0.25, fric_frac=0.25, cam_pos_jitter=0.002))
    results.append(run_perturbed(
        "T2_setup_6", ChessConfig(task="setup", cameras=True, setup_kinds=("K", "Q", "R", "N", "B", "P")), seed=1,
        extra_jitter=0.002, gain=0.85, sigma=4.0, mass_frac=0.25, fric_frac=0.25, cam_pos_jitter=0.002))

    # T3: 닫힌 루프 고장 주입 (집기 직후 미끄러짐 + 이동 중 낙하 → 손목 카메라·상공 카메라 복구 확인)
    results.append(run_perturbed(
        "T3_slip_visual", ChessConfig(task="sort", cameras=True, n_captures=2, handoff_delay=4.0), seed=2,
        params=PolicyParams(grasp_check=False, visual_grasp_check=True), fault_mode="slip_lift"))
    results.append(run_perturbed(
        "T3_drop_transit", ChessConfig(task="clear", cameras=True, board_pieces=(4, 4), prefill_max=0), seed=3,
        params=PolicyParams(grasp_check=True, visual_grasp_check=True), fault_mode="drop_transit"))

    out = ROOT / "outputs" / "stress_test_report.json"
    out.write_text(json.dumps({"passed": sum(r["success"] for r in results), "total": len(results),
                               "results": results}, indent=2, ensure_ascii=False))
    print(f"STRESS SUMMARY: {sum(r['success'] for r in results)}/{len(results)} passed -> {out}")


if __name__ == "__main__":
    main()
