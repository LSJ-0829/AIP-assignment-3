"""실물 SO-101로 태스크 실행(시뮬레이션과 같은 정책 ChessPolicy, 카메라 모드).

준비(scripts/real_setup.py): camera → background(빈 작업대 사진) → gripper(방향 확인) → pose(손끝 위치 확인).

    conda activate lerobot
    python scripts/run_real.py --task sort            # 플레이어가 인계 위치에 잡힌 말을 놓으면 정리. Ctrl+C로 끝
    python scripts/run_real.py --task clear           # Enter = 운영자의 '게임 끝' 입력 → 판 위 기물 회수
    python scripts/run_real.py --task setup           # 보관 줄 → 시작 배치
    python scripts/run_real.py --task setup --dry-run # 로봇을 움직이지 않고 계획·인식만(행동은 기록)

- 속도: outputs/real/real_config.json의 speed_scale(기본 0.5)로 정책 속도를 줄입니다(--speed로 바꿈).
- 끝나면(또는 Ctrl+C) 대기 자세로 천천히 돌아가 토크를 유지합니다. 끄려면 real_setup.py release.
- 기록: outputs/real/runs/<시각>_<task>/ (행동·관측 관절값, 인식 사진, 로그)
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from chessbot.env import LOOK_DEG, ChessConfig  # noqa: E402
from chessbot.perception import CameraModel, KindClassifier  # noqa: E402
from chessbot.policy import ChessPolicy, PolicyParams  # noqa: E402
from chessbot.real_io import REAL_DIR, REAL_PITCHES, RealConfig, RealRobot, RemoteCamera  # noqa: E402
from real_setup import BG_PNG, CAM_JSON, TRIPOD_CLF, WRIST_CLF, look_q, overlay_layout, save_rgb, load_rgb  # noqa: E402

DT = 0.02  # 정책 제어 주기(시뮬레이션과 같음)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("sort", "clear", "setup"), required=True)
    ap.add_argument("--speed", type=float, default=None, help="정책 속도 배율(기본 real_config.speed_scale)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-time", type=float, default=900.0)
    ap.add_argument("--no-wrist", action="store_true", help="손목 카메라로 다시 보기 끔")
    a = ap.parse_args()

    cfg = RealConfig.load()
    cfg.apply_perception()
    scale = a.speed or cfg.speed_scale
    base = PolicyParams()
    params = replace(base, speed=base.speed * scale, slow_speed=base.slow_speed * scale,
                     rot_speed=base.rot_speed * scale, joint_speed=base.joint_speed * scale,
                     look_wait=int(1.0 / DT),  # 실물: 팔이 멈추고 새 카메라 프레임이 올 때까지 1초
                     close_steps=int(base.close_steps / scale), open_steps=int(base.open_steps / scale),
                     settle_steps=int(base.settle_steps / scale) + 10,
                     wrist_max=0 if a.no_wrist else base.wrist_max, grasp_check=False,
                     real_limits=True, pitches_deg=REAL_PITCHES)
    cam = CameraModel.load(CAM_JSON)
    bg = load_rgb(BG_PNG)
    chess_cfg = ChessConfig(task=a.task, cameras=True)
    pol = ChessPolicy(chess_cfg, params, control_dt=DT, background=bg, cam=cam)
    if TRIPOD_CLF.exists():
        pol.classifier = KindClassifier.load(TRIPOD_CLF)
    if WRIST_CLF.exists():
        pol.wrist_classifier = KindClassifier.load(WRIST_CLF)
    pol.realign = True
    from chessbot.wrist_servo import WristServo
    pol.servo = None if a.no_wrist else WristServo.load()
    print("손목 위치 조정:", "켬" if pol.servo else "끔(보정 파일 없음 또는 --no-wrist)")
    print("분류기:", "실물" if TRIPOD_CLF.exists() else "시뮬레이션(실물 자료로 다시 학습 권장)")

    tri = RemoteCamera(cfg.tripod_url)
    try:
        wr = RemoteCamera(cfg.wrist_url)
    except OSError:
        wr = None
        print("손목 카메라 서버 없음: 다시 보기 안 함")
    robot = RealRobot(cfg, dry_run=a.dry_run)
    run_dir = REAL_DIR / "runs" / f"{time.strftime('%Y%m%d_%H%M%S')}_{a.task}"
    run_dir.mkdir(parents=True, exist_ok=True)

    if not a.dry_run:
        print("대기 자세로 천천히 이동")
        robot.move_slowly(look_q(), deg_per_s=10.0)
    else:
        robot._last = look_q()

    if a.task == "clear":
        def wait_key():
            input("게임이 끝나면 Enter (운영자의 '게임 끝' 입력)...\n")
            pol.notify_game_over()
            print("게임 끝 입력 받음: 회수 시작")
        threading.Thread(target=wait_key, daemon=True).start()

    def _on_sigterm(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_sigterm)

    log_q, n_scan = [], 0
    t0 = time.monotonic()
    next_t = t0
    completed = False
    try:
        while not pol.done and time.monotonic() - t0 < a.max_time:
            obs = {"state": robot.read_q(), "tripod": tri.latest(), }
            if wr is not None:
                obs["wrist_camera"] = wr.latest()
            act = pol.act(obs)
            robot.send_q(act)
            log_q.append([time.monotonic() - t0, *np.round(obs["state"], 4), *np.round(act, 4)])
            if len(pol.last_scan) and id(pol.last_scan) != n_scan:
                n_scan = id(pol.last_scan)
                save_rgb(run_dir / f"scan_{len(log_q):06d}.png", overlay_layout(obs["tripod"], cam, pol.last_scan))
            if pol.log and pol.log[-1].get("_printed") is None:
                pol.log[-1]["_printed"] = True
                print(f"[{time.monotonic() - t0:6.1f}s]", {k: v for k, v in pol.log[-1].items() if k != "_printed"})
            now = time.monotonic()
            if next_t < now - DT:
                next_t = now
            next_t += DT
            rem = next_t - time.monotonic()
            if rem > 0:
                time.sleep(rem)
        completed = True
    except KeyboardInterrupt:
        print("\n중단(Ctrl+C)")
    finally:
        print("대기 자세로 돌아감")
        if not a.dry_run:
            if not completed:
                try:
                    if pol.pose is not None and pol.pose.pos[2] < params.carry_z - 0.01:
                        up = pol.lift_pose(pol.pose, params.carry_z)
                        qs, _ = pol.line_qs(pol.pose, up, params.slow_speed)
                        nxt = time.monotonic()
                        for q_step in qs:
                            pol.q = np.asarray(q_step, dtype=np.float64)
                            robot.send_q(pol._action())
                            now = time.monotonic()
                            if nxt < now - DT:
                                nxt = now
                            nxt += DT
                            rem = nxt - time.monotonic()
                            if rem > 0:
                                time.sleep(rem)
                except BaseException as exc:
                    print(f"수직 상승 중 오류(대기 자세 복귀 계속): {exc}")
            robot.move_slowly(look_q(), deg_per_s=10.0)
        (run_dir / "log.json").write_text(json.dumps(
            {"task": a.task, "speed": scale, "time_s": round(time.monotonic() - t0, 1), "done": pol.done,
             "log": pol.log, "setup_plan": getattr(pol, "setup_plan", None)}, ensure_ascii=False, indent=1,
            default=str))
        np.save(run_dir / "q_log.npy", np.array(log_q))
        print("기록:", run_dir)
        robot.close()


if __name__ == "__main__":
    main()
