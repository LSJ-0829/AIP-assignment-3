"""실물 손끝 대기 시험: 판의 칸 꼭짓점(예: c5/c6/d5/d6가 만나는 점)으로 집게 끝을 천천히 내려 닿는 높이를 잽니다.
닿음 = 관절이 명령을 따라가지 못하기 시작함(오차 2도). 모델이 맞으면 '모델 손끝 높이'가 0 mm 근처에서 닿습니다.

    python scripts/touch_test.py c5 d6        # 두 칸을 대각으로 잇는 꼭짓점(네 칸이 만나는 점)
"""
from __future__ import annotations

import math
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chessbot.env import ChessConfig  # noqa: E402
from chessbot.gripper import TCP_FROM_TIP, half_gap_to_angle  # noqa: E402
from chessbot.policy import ChessPolicy  # noqa: E402
from chessbot.real_io import REAL_DIR, RealConfig, RealRobot  # noqa: E402
from chessbot.scene import LAYOUT  # noqa: E402
from real_setup import look_q  # noqa: E402


def corner(a: str, b: str) -> tuple[float, float]:
    (xa, ya), (xb, yb) = LAYOUT.square_xy(a), LAYOUT.square_xy(b)
    return (xa + xb) / 2, (ya + yb) / 2


def main() -> None:
    a, b = sys.argv[1], sys.argv[2]
    x, y = corner(a, b)
    pol = ChessPolicy(ChessConfig(task="setup"), control_dt=0.02)
    roll = next(rr for rr in pol._rolls_for((x, y), -math.pi / 2, math.pi / 2)
                if pol._ok(np.array([x, y, LAYOUT.board_h + 0.05]), math.pi / 2, rr))
    r = RealRobot(RealConfig.load())
    g = half_gap_to_angle(0.0)

    def ik(gap, seed):
        q, _, _ = pol.kin.solve(np.array([x, y, LAYOUT.board_h + TCP_FROM_TIP + gap]), math.pi / 2, roll, seed,
                                iters=80)
        return q

    gap = 0.05
    q = ik(gap, pol.reachable(np.array([x, y, LAYOUT.board_h + 0.05]), math.pi / 2, roll))
    cur = r.read_q()
    up = cur.copy()
    up[1] -= math.radians(10)  # 지금 자리에서 먼저 위로(어깨를 뒤로) 빼고 옮김
    r.move_slowly(up, deg_per_s=10)
    r.move_slowly(np.array([*q, g]), deg_per_s=12)
    gap = 0.02
    q = ik(gap, q)
    r.move_slowly(np.array([*q, g]), deg_per_s=4)
    time.sleep(0.8)
    base = np.degrees(r.read_q()[:5] - q)
    contact = None
    while gap > -float(next((x[6:] for x in sys.argv if x.startswith("--min=")), "0.03")):
        gap -= 0.002
        q = ik(gap, q)
        r.move_slowly(np.array([*q, g]), deg_per_s=2)
        time.sleep(0.5)
        e = np.degrees(r.read_q()[:5] - q) - base
        print(f"모델 손끝 높이 {gap * 1000:+.0f} mm  오차 변화 {np.round(e[1:4], 1)}  관절 {np.round(np.degrees(q), 1)}", flush=True)
        if np.max(np.abs(e[1:4])) > 2.0:
            contact = gap
            break
    img = urllib.request.urlopen(RealConfig.load().tripod_url + "/frame.png").read()
    (REAL_DIR / f"touch_{a}{b}.png").write_bytes(img)
    print(f"목표 꼭짓점 ({x:.3f}, {y:.3f}), 닿은 모델 손끝 높이 {None if contact is None else round(contact * 1000)} mm"
          f" (오차 2도 넘기 전 몇 mm는 이미 닿아 있었음)")
    if "--stay" in sys.argv:
        return  # 닿은 채로 둠(위치 확인용)
    q = ik((contact or 0) + 0.03, q)
    r.move_slowly(np.array([*q, g]), deg_per_s=4)
    if True:
        r.move_slowly(look_q(), deg_per_s=15)


if __name__ == "__main__":
    main()
