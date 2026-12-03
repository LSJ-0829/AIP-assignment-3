"""잡은 상태에서 손목 카메라로 말 종류 보기 시험: 자리에서 집어 들고 → 손목 사진 → (선택) Claude에 종류 → 제자리에 놓음.

    python scripts/held_kind_test.py sw0             # sw0 말을 집어 들어 손목 사진만 찍고 제자리에
    python scripts/held_kind_test.py sw0 sb3 --vlm   # 여러 자리, Claude에 종류까지
사진: outputs/real/held_kind/<자리>.png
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

OUT = REAL_DIR / "held_kind"
HELD_LABEL = ("photo from a camera mounted on the robot gripper, looking down along the two dark gripper fingers; "
              "the piece being identified is the one HELD between the fingers (near the bottom-center), "
              "not the pieces standing on the table further away")


def grab_held(wrist, n: int = 3) -> np.ndarray:
    fr = []
    for _ in range(n):
        fr.append(wrist.grab())
        time.sleep(0.1)
    return np.median(np.stack(fr), axis=0).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spots", nargs="+")
    ap.add_argument("--vlm", action="store_true")
    a = ap.parse_args()
    cfg = RealConfig.load()
    wrist = RemoteCamera(cfg.wrist_url)
    robot = RealRobot(cfg)
    run = Runner(robot, TaughtPlanner(load_taught(), robot.adapter, cfg.joint_offsets_deg),
                 SimpleNamespace(lift=0.08, open=20.0, release=None, close=0.0, speed=0.025, joint_speed=20.0,
                                 check_dz=0.01, grasp_dz=0.0))
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        robot.move_slowly(np.array([*np.radians(real_look_deg()), run.g]), deg_per_s=12)
        run.q = robot.read_q()[:5]
        for sp in a.spots:
            g = run.pick(sp)  # 집어 들기 높이까지 들어 올린 상태
            time.sleep(0.5)
            rgb = grab_held(wrist)
            cv2.imwrite(str(OUT / f"{sp}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            line = f"  {sp}: 그리퍼 {g:.1f}, 사진 {OUT / (sp + '.png')}"
            if a.vlm:
                from chessbot import vlm_kind as VK
                t0 = time.time()
                k = VK.classify([rgb], [HELD_LABEL], allow_none=True)
                line += f" | VLM: {k.kind} {k.color} ({k.confidence}, {time.time() - t0:.1f}초) {k.reason[:100]}"
            print(line, flush=True)
            run.place(sp)
    except KeyboardInterrupt:
        print("\n중단")
        run.escape()
    finally:
        try:
            run.go_look()
        finally:
            wrist.close()
            robot.close()


if __name__ == "__main__":
    main()
