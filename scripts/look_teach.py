"""대기·사진 자세(LOOK)를 손으로 잡아 저장: 손목 카메라에 판이 보이고 삼각대 사진에서 팔이 판을 가리지 않게.

    conda activate chess
    python scripts/look_teach.py
키(Enter 없이):
    f        팔 힘 빼기(먼저 팔을 손으로 잡을 것: 묻고 Enter로 확인). 집게는 힘 유지
    o / c    집게 10씩 벌리기 / 닫기(0~100). 손목 카메라 아래쪽을 집게가 가리지 않게 벌림
    스페이스  지금 자세에서 힘 주고 그 자세와 집게 벌림을 config/look_pose.json에 저장(chess_tidy 시작·사진 자세)
    q        끝(힘 준 채로 끝냄: 팔이 떨어지지 않음)
힘을 뺀 동안 1초마다: 관절 각, 손목에 판 꼭짓점(7x7)이 보이는지, 삼각대가 판을 찾는지(팔이 가리면 못 찾음).
저장할 때 사진: outputs/real/look_wrist.png, look_tripod.png
"""

from __future__ import annotations

import json
import select
import sys
import termios
import time
import tty
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chessbot import board_vision as V  # noqa: E402
from chessbot.real_io import LOOK_POSE_FILE, REAL_DIR, RealConfig, RealRobot, RemoteCamera  # noqa: E402

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def wrist_board(rgb: np.ndarray) -> str:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ok, c = cv2.findChessboardCornersSB(g, (7, 7), flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return "판X"
    c = c.reshape(-1, 2)
    return f"판O({c[:, 0].max() - c[:, 0].min():.0f}x{c[:, 1].max() - c[:, 1].min():.0f}px)"


def status(robot: RealRobot, tri: RemoteCamera, wr: RemoteCamera) -> tuple[np.ndarray, str]:
    q = robot.read_q()
    deg = np.degrees(q[:5])
    tri_ok = V.find_board(tri.latest()) is not None
    line = ("관절 " + " ".join(f"{d:6.1f}" for d in deg) + f" | 손목 {wrist_board(wr.latest())}"
            + " | 삼각대 " + ("판O" if tri_ok else "판X(가림)"))
    return q, line


def hold(robot: RealRobot) -> None:
    """지금 위치를 목표로 써 넣은 뒤 힘 줌(예전 목표로 튀지 않게)."""
    bus = robot.robot.bus
    pos = bus.sync_read("Present_Position", ARM, normalize=False)
    bus.sync_write("Goal_Position", pos, normalize=False)
    bus.enable_torque(ARM)
    robot._last_cmd_q = None


def main() -> None:
    cfg = RealConfig.load()
    tri, wr = RemoteCamera(cfg.tripod_url), RemoteCamera(cfg.wrist_url)
    robot = RealRobot(cfg)
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    print(__doc__.split("키(Enter 없이):")[1].split("저장할 때")[0])
    print("관절 순서: 어깨 회전, 어깨 들기, 팔꿈치, 손목 굽힘, 손목 회전(도)")
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    free = False
    grip = float(robot.robot.bus.sync_read("Present_Position", ["gripper"])["gripper"])
    try:
        while True:
            tty.setcbreak(fd)
            t_next = 0.0
            key = None
            while key is None:
                if free and time.monotonic() >= t_next:
                    _, line = status(robot, tri, wr)
                    print("\r" + line + " " * 4, end="", flush=True)
                    t_next = time.monotonic() + 1.0
                r, _, _ = select.select([sys.stdin], [], [], 0.1)
                if r:
                    key = sys.stdin.read(1)
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
            if key == "q":
                if free:
                    hold(robot)
                print("\n끝(힘 준 채로)")
                break
            if key in ("o", "c"):
                grip = float(np.clip(grip + (10.0 if key == "o" else -10.0), 0.0, 100.0))
                robot.robot.bus.sync_write("Goal_Position", {"gripper": grip})
                print(f"\n집게 {grip:.0f}")
                continue
            if key == "f" and not free:
                input("\n팔을 손으로 잡았으면 Enter → 힘 뺌 ")
                robot.robot.bus.disable_torque(ARM)
                free = True
                print("힘 뺌: 손으로 움직이고 스페이스로 저장")
            elif key == " ":
                if free:
                    hold(robot)
                    free = False
                time.sleep(0.5)
                q, line = status(robot, tri, wr)
                deg = [round(float(d), 2) for d in np.degrees(q[:5])]
                LOOK_POSE_FILE.write_text(json.dumps({"look_deg": deg, "grip_pct": round(grip, 1),
                                                      "note": "scripts/look_teach.py"}, indent=1), encoding="utf-8")
                cv2.imwrite(str(REAL_DIR / "look_wrist.png"), cv2.cvtColor(wr.grab(), cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(REAL_DIR / "look_tripod.png"), cv2.cvtColor(tri.grab(), cv2.COLOR_RGB2BGR))
                print(f"\n힘 줌, 저장: {deg} 집게 {grip:.0f}\n  {line}\n  다시 맞추려면 f, 끝내려면 q")
    except KeyboardInterrupt:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        if free:
            hold(robot)
        print("\n중단(힘 준 채로)")
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        tri.close()
        wr.close()
        robot.robot.bus.disconnect(disable_torque=False)  # 끝나도 팔이 떨어지지 않게


if __name__ == "__main__":
    main()
