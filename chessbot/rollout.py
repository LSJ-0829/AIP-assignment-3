"""에피소드 하나를 돌리는 함수(평가·영상 스크립트가 같이 씀)."""

from __future__ import annotations

import time

import gymnasium as gym
import numpy as np

from chessbot.env import ENV_ID, ChessConfig
from chessbot.policy import ChessPolicy, PolicyParams


def make_env(config: ChessConfig, render: bool = False):
    return gym.make(ENV_ID, config=config, render_mode="rgb_array" if render else None).unwrapped


def run_episode(config: ChessConfig, seed: int, params: PolicyParams | None = None, max_time: float = 900.0,
                frame_cb=None, frame_every: int = 5, env=None) -> dict:
    """정책을 끝까지 돌리고 결과를 돌려줍니다.

    끝나는 조건: 정책이 끝남(clear/setup) 또는 sort에서 플레이어가 다 인계했고 정책이 빈 인계 위치를 보며 대기 중,
    또는 시뮬레이션 시간 max_time(s) 초과.
    """
    own = env is None
    env = env or make_env(config, render=frame_cb is not None)
    obs, info = env.reset(seed=seed)
    background = env.capture_background() if config.cameras else None  # 보정 때 찍는 빈 작업대 사진
    cam = None
    if config.cameras:
        # 실물과 같은 절차: 빈 작업대 사진을 체스판에 정렬해 카메라 자세를 구함(배치에 적힌 카메라 값은 쓰지 않음)
        from chessbot.perception import align_to_board
        cam, _, _ = align_to_board(background, config.layout)
    pol = ChessPolicy(config, params, control_dt=env.control_dt, background=background, cam=cam)
    t0 = time.time()
    steps = 0
    idle_after_done = 0
    while True:
        if config.task == "clear" and not pol.game_over and steps * env.control_dt >= config.game_over_at:
            pol.notify_game_over()  # 운영자의 '게임 끝' 입력
        action = pol.act(obs)
        obs, _, _, _, info = env.step(action)
        steps += 1
        if frame_cb is not None and steps % frame_every == 0:
            frame_cb(env, pol, info)
        sim_t = steps * env.control_dt
        if config.task == "sort":
            if info.get("player_done") and pol.idle:
                idle_after_done += 1
                if idle_after_done > 30:
                    break
            else:
                idle_after_done = 0
        elif pol.done:
            # 정책이 끝난 뒤 기물이 멈출 때까지 잠깐
            for _ in range(15):
                obs, _, _, _, info = env.step(pol.act(obs))
                steps += 1
            break
        if sim_t > max_time:
            break
    result = {
        "seed": seed, "task": config.task, "success": bool(info["success"]), "n_ok": info["n_ok"],
        "n_target": info["n_target"], "n_fallen": info["n_fallen"], "n_dropped": info["n_dropped"],
        "sim_time": round(steps * env.control_dt, 1), "wall_time": round(time.time() - t0, 1),
        "timeout": steps * env.control_dt > max_time,
        "log": pol.log,
        "info": {k: v for k, v in info.items() if k not in ("privileged_state",)},
    }
    if own:
        env.close()
    return result


def summarize(results: list[dict]) -> dict:
    n = len(results)
    return {"episodes": n, "success": sum(r["success"] for r in results),
            "success_rate": round(sum(r["success"] for r in results) / max(1, n), 3),
            "piece_rate": round(sum(r["n_ok"] for r in results) / max(1, sum(r["n_target"] for r in results)), 3),
            "mean_sim_time": round(float(np.mean([r["sim_time"] for r in results])), 1) if n else 0}
