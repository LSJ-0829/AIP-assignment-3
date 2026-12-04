"""대기·사진 자세(LOOK) 맞추기: 손목 카메라로 판이 보이고, 삼각대 사진에서 팔이 판을 가리지 않는 자세.

    conda activate chess
    python scripts/look_jog.py
입력:
    2 -10    관절 2(어깨 들기)를 -10도(한 번에 최대 15도, 천천히)   관절: 1 어깨 회전 2 어깨 들기 3 팔꿈치 4 손목 굽힘 5 손목 회전
    =  0 -60 20 60 0   다섯 관절을 그 값(도)으로 바로(한 관절당 최대 30도 차이)
    p        지금 값과 카메라 확인 다시
    s        지금 자세를 config/look_pose.json에 저장(chess_tidy 시작·사진 자세가 이 값을 씀)
    r        원래(시작할 때) 자세로
    q        끝(마지막으로 저장한 자세로 돌아감)
확인: 손목 = 판 꼭짓점(7x7)을 찾는지, 삼각대 = 판 꼭짓점(7x7)을 찾는지(팔이 판을 가리면 못 찾음).
사진: outputs/real/look_jog_wrist.png, look_jog_tripod.png (브라우저 스트림으로 같이 보면 편함)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chessbot import board_vision as V  # noqa: E402
from chessbot.real_io import LOOK_POSE_FILE, REAL_DIR, RealConfig, RealRobot, RemoteCamera, real_look_deg  # noqa: E402

NAMES = ("어깨 회전", "어깨 들기", "팔꿈치", "손목 굽힘", "손목 회전")
MAX_STEP = 15.0
MAX_SET = 30.0


def wrist_board(rgb: np.ndarray) -> str:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    for flags in (cv2.CALIB_CB_EXHAUSTIVE, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_NORMALIZE_IMAGE):
        ok, c = cv2.findChessboardCornersSB(g, (7, 7), flags=flags)
        if ok:
            c = c.reshape(-1, 2)
            w = c[:, 0].max() - c[:, 0].min()
            h = c[:, 1].max() - c[:, 1].min()
            return f"판 보임(안쪽 꼭짓점 폭 {w:.0f} x {h:.0f} px / {g.shape[1]}x{g.shape[0]})"
    return "판 꼭짓점 못 찾음(판 일부만 보이거나 안 보임)"


def report(robot: RealRobot, tri: RemoteCamera, wr: RemoteCamera) -> np.ndarray:
    time.sleep(0.8)
    q = robot.read_q()
    deg = np.degrees(q[:5])
    print("  관절(도): " + "  ".join(f"{i + 1} {n} {d:7.1f}" for i, (n, d) in enumerate(zip(NAMES, deg))))
    w = wr.grab()
    t = tri.grab()
    cv2.imwrite(str(REAL_DIR / "look_jog_wrist.png"), cv2.cvtColor(w, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(REAL_DIR / "look_jog_tripod.png"), cv2.cvtColor(t, cv2.COLOR_RGB2BGR))
    print("  손목:", wrist_board(w))
    print("  삼각대:", "판 찾음(팔이 가리지 않음)" if V.find_board(t) is not None else "판 못 찾음 → 팔이 판을 가림")
    return q


def main() -> None:
    cfg = RealConfig.load()
    tri, wr = RemoteCamera(cfg.tripod_url), RemoteCamera(cfg.wrist_url)
    robot = RealRobot(cfg)
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    q = robot.read_q()
    g = float(q[5])
    start = np.radians(np.array(real_look_deg()))
    saved = start.copy()
    try:
        print(__doc__.split("입력:")[1].split("확인:")[0])
        robot.move_slowly(np.array([*start, g]), deg_per_s=12)
        q = report(robot, tri, wr)
        while True:
            try:
                line = input("look > ").strip().split()
            except EOFError:
                break
            if not line:
                continue
            cmd = line[0].lower()
            goal = None
            cur = robot.read_q()[:5]
            if cmd == "q":
                break
            if cmd == "p":
                q = report(robot, tri, wr)
                continue
            if cmd == "s":
                deg = [round(float(d), 2) for d in np.degrees(robot.read_q()[:5])]
                LOOK_POSE_FILE.write_text(json.dumps({"look_deg": deg, "note": "scripts/look_jog.py"}, indent=1),
                                          encoding="utf-8")
                saved = np.radians(np.array(deg))
                print(f"  저장: {LOOK_POSE_FILE} {deg}")
                continue
            if cmd == "r":
                goal = start
            elif cmd == "=" and len(line) == 6:
                goal = np.radians(np.array([float(x) for x in line[1:]]))
                if np.max(np.abs(np.degrees(goal - cur))) > MAX_SET:
                    print(f"  한 번에 관절당 {MAX_SET:.0f}도까지만 바꿉니다")
                    continue
            elif cmd in "12345" and len(line) == 2:
                j, d = int(cmd) - 1, float(line[1])
                if abs(d) > MAX_STEP:
                    print(f"  한 번에 {MAX_STEP:.0f}도까지만")
                    continue
                goal = cur.copy()
                goal[j] += np.radians(d)
            else:
                print("  예: 2 -10 / = 0 -60 20 60 0 / p / s / r / q")
                continue
            robot.move_slowly(np.array([*goal, g]), deg_per_s=10)
            q = report(robot, tri, wr)
    except KeyboardInterrupt:
        print()
    finally:
        try:
            print("  저장한(또는 원래) 자세로 돌아감")
            robot.move_slowly(np.array([*saved, g]), deg_per_s=10)
        finally:
            tri.close()
            wr.close()
            robot.close()


if __name__ == "__main__":
    main()
