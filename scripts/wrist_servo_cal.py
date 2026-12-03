"""손목 카메라 위치 조정 보정(chessbot.wrist_servo).

    python scripts/wrist_servo_cal.py hover          # d5 위(폰 머리 + 4.5 cm)에 손을 멈추고 집게를 넓게 벌림
    (사람이 폰을 손 바로 아래, 두 집게 가운데에 정확히 놓음)
    python scripts/wrist_servo_cal.py measure        # pitch 80·70·60·50도마다 폰 머리 픽셀(목표)과 J(손 1 cm 이동) 측정
결과: outputs/real/wrist_servo.json, 확인 그림 outputs/real/servo_cal_*.png
"""

from __future__ import annotations

import argparse
import math
import signal
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from chessbot.env import ChessConfig  # noqa: E402
from chessbot.gripper import half_gap_to_angle  # noqa: E402
from chessbot.kinematics import bearing_of, tcp_rotation  # noqa: E402
from chessbot.policy import ChessPolicy, PolicyParams, TcpPose  # noqa: E402
from chessbot.real_io import REAL_DIR, REAL_PITCHES, RealConfig, RealRobot, RemoteCamera  # noqa: E402
from chessbot.scene import LAYOUT, PIECE_SPECS  # noqa: E402
from chessbot.wrist_servo import (OPEN_HALF, STANDOFF, WristServo, detect_heads, nearest_head,  # noqa: E402
                                  track_patch)
from real_setup import look_q  # noqa: E402

SQUARE = "d5"
PITCHES = (90, 80, 70, 60, 50)


def pose_at(pol: ChessPolicy, pitch_deg: float, square: str = SQUARE, kind: str = "P") -> TcpPose:
    x, y = LAYOUT.square_xy(square)
    pos = np.array([x, y, LAYOUT.board_h + PIECE_SPECS[kind].height + STANDOFF])
    pitch = math.radians(pitch_deg)
    for roll in pol._rolls_for((x, y), -math.pi / 2, pitch):
        if pol._ok(pos, pitch, roll):
            return TcpPose(pos, pitch, roll)
    raise SystemExit(f"pitch {pitch_deg}: 닿지 않음")


def go(r: RealRobot, pol: ChessPolicy, pose: TcpPose, speed=10.0):
    q = pol.reachable(pose.pos, pose.pitch, pose.roll)
    r.move_slowly(np.array([*q, half_gap_to_angle(OPEN_HALF)]), deg_per_s=speed)
    time.sleep(1.2)


def draw(img, pts, path):
    import cv2
    out = cv2.cvtColor(img, cv2.COLOR_RGB2BGR).copy()
    for u, v, rr in detect_heads(img):
        cv2.circle(out, (int(u), int(v)), int(rr), (0, 0, 255), 1)
    for (u, v), col in pts:
        cv2.drawMarker(out, (int(u), int(v)), col, cv2.MARKER_CROSS, 18, 2)
    cv2.imwrite(str(path), out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("hover", "measure"))
    ap.add_argument("guess", nargs="*", type=float)
    ap.add_argument("--square", default=SQUARE)
    ap.add_argument("--kind", choices=list(PIECE_SPECS), default="P")
    a = ap.parse_args()

    def _on_sigterm(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_sigterm)

    cfg = RealConfig.load()
    pol = ChessPolicy(ChessConfig(task="setup"), PolicyParams(real_limits=True, pitches_deg=REAL_PITCHES), control_dt=0.02)
    r = RealRobot(cfg)
    wr = RemoteCamera(cfg.wrist_url)
    ok = False
    try:
        if a.cmd == "hover":
            go(r, pol, pose_at(pol, PITCHES[0], a.square, a.kind))
            draw(wr.grab(), [], REAL_DIR / "servo_cal_hover.png")
            print(f"{a.square}({a.kind}) 위에 멈춤. 기물을 손 바로 아래 두 집게 가운데에 놓고 measure 실행")
            ok = True
            return
        # measure: 손 아래 기물 머리를 pitch마다 찾음(처음은 hover 사진을 보고 고른 픽셀 근처, 이후는 앞 pitch의 픽셀 근처)
        guess = np.array([a.guess[0], a.guess[1]]) if len(a.guess) >= 2 else None
        cal = {}
        for pd in PITCHES:
            base = pose_at(pol, pd, a.square, a.kind)
            go(r, pol, base)
            img0 = wr.grab()
            g0 = guess if guess is not None else np.array([img0.shape[1] / 2, img0.shape[0] * 0.6])
            p0 = nearest_head(img0, g0, max_px=200 if guess is None else 80)
            if p0 is None:
                print(f"pitch {pd}: 기물 머리를 못 찾음, 건너뜀")
                continue
            R = tcp_rotation(bearing_of(base.pos), base.pitch, base.roll)
            cols = []
            for k in (0, 1):
                go(r, pol, TcpPose(base.pos + R[:, k] * 0.01, base.pitch, base.roll), speed=5)
                img = wr.grab()
                p = track_patch(img0, p0, img)
                draw(img, [(p0, (0, 255, 0))] + ([(p, (255, 0, 0))] if p is not None else []),
                     REAL_DIR / f"servo_cal_p{pd}_jog{k}.png")
                cols.append(None if p is None else (p - p0) / 0.01)
                go(r, pol, base, speed=5)
            draw(img0, [(p0, (0, 255, 0))], REAL_DIR / f"servo_cal_p{pd}.png")
            if any(c is None for c in cols):
                print(f"pitch {pd}: 움직인 뒤 머리를 놓침, 건너뜀")
                continue
            J = np.array(cols).T
            cal[str(pd)] = {"p_star": p0.tolist(), "J": J.tolist()}
            print(f"pitch {pd}: 목표 픽셀 {np.round(p0, 1)}, J(px/m) {np.round(J, 0).tolist()}")
            guess = p0
        WristServo(cal).save()
        print("저장:", len(cal), "개 pitch")
        ok = True
    finally:
        if (not ok) or a.cmd == "measure":
            try:
                r.move_slowly(look_q(), deg_per_s=10)
            except BaseException as exc:
                print(f"대기 자세 복귀 오류: {exc}")
        wr.close()
        r.close()


if __name__ == "__main__":
    main()
