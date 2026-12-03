"""칸 위 여러 높이에서 손목 사진만 찍어 보기(집지 않음). 집게 아래 기물이 손목 카메라 어디에 보이는지 확인용.

    python scripts/hover_peek.py d4                       # 기록 자세 위 8·5·3.5·2 cm
    python scripts/hover_peek.py d4 --heights 0.06 0.04
결과: outputs/real/hover_peek_<칸>.png (높이별 사진을 이어 붙임)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from chessbot.real_io import REAL_DIR, RealConfig, RealRobot, RemoteCamera, real_look_deg  # noqa: E402
from chessbot.taught import TaughtPlanner, load_taught  # noqa: E402
from taught_pick import Runner  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("square")
    ap.add_argument("--heights", nargs="*", type=float, default=[0.08, 0.05, 0.035, 0.02])
    ap.add_argument("--open", type=float, default=20.0)
    a = ap.parse_args()
    cfg = RealConfig.load()
    wrist = RemoteCamera(cfg.wrist_url)
    robot = RealRobot(cfg)
    run = Runner(robot, TaughtPlanner(load_taught(), robot.adapter, cfg.joint_offsets_deg),
                 SimpleNamespace(lift=0.08, open=a.open, release=None, close=0.0, speed=0.025, joint_speed=20.0,
                                 check_dz=0.01, grasp_dz=0.0))
    shots = []
    try:
        robot.move_slowly(np.array([*np.radians(real_look_deg()), run.g]), deg_per_s=12)
        run.q = robot.read_q()[:5]
        run.go_hover(a.square)
        run.grip(a.open, 0.4)
        cur = run.lift_of(a.square)
        for h in sorted(a.heights, reverse=True):
            run.vertical(a.square, cur, h)
            cur = h
            time.sleep(0.8)
            img = cv2.cvtColor(wrist.grab(), cv2.COLOR_RGB2BGR)
            cv2.putText(img, f"{a.square} +{h * 100:.1f} cm", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            shots.append(img)
            print(f"  +{h * 100:.1f} cm 찍음", flush=True)
        run.vertical(a.square, cur, run.lift_of(a.square))
    except KeyboardInterrupt:
        print("\n중단")
        run.escape()
    finally:
        if shots:
            while len(shots) % 2:
                shots.append(np.zeros_like(shots[0]))
            rows = [np.hstack(shots[i:i + 2]) for i in range(0, len(shots), 2)]
            out = REAL_DIR / f"hover_peek_{a.square}.png"
            cv2.imwrite(str(out), np.vstack(rows))
            print("저장:", out)
        try:
            run.go_look()
        finally:
            wrist.close()
            robot.close()


if __name__ == "__main__":
    main()
