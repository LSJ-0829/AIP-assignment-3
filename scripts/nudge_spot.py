"""가르친 자세 하나를 mm 단위로 옮겨 저장(자세 방향은 그대로, 위치만 IK로). 로봇은 움직이지 않음.

    python scripts/nudge_spot.py f3 --right 1 --up 1      # 오른쪽(h파일 쪽) 1 mm, 위로 1 mm
    python scripts/nudge_spot.py f3 --forward -2          # 앞(8랭크 쪽, 로봇에서 멀어짐) / 음수 = 로봇 쪽
    python scripts/nudge_spot.py f3 --z -1.5              # 높이만(--up과 같음): 음수 = 아래로
방향은 판 기준: right = a→h 파일 방향, forward = 1→8 랭크 방향(가르친 칸 손끝 위치에서 계산), up = 위.
저장 전 config/taught_squares_before_nudge_<시각>.json 백업. 확인: python scripts/taught_pick.py check f3
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chessbot.gripper import half_gap_to_angle  # noqa: E402
from chessbot.real_adapter import RealAdapter  # noqa: E402
from chessbot.real_io import RealConfig  # noqa: E402
from chessbot.taught import BODY, TAUGHT_FILE, TaughtPlanner, is_square, load_taught, save_taught  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spot")
    ap.add_argument("--right", type=float, default=0.0, help="mm, a→h 파일 방향")
    ap.add_argument("--forward", type=float, default=0.0, help="mm, 1→8 랭크 방향")
    ap.add_argument("--up", "--z", dest="up", type=float, default=0.0, help="mm, 위(+) / 아래(-), z축")
    a = ap.parse_args()

    cfg = RealConfig.load()
    ad = RealAdapter(cfg.calibration, gripper_closed=half_gap_to_angle(0.0), gripper_open=cfg.gripper_open_angle)
    data = load_taught()
    pl = TaughtPlanner(data, ad, cfg.joint_offsets_deg)
    sq = {k: pl.tip(k)[0] for k in data["squares"] if is_square(k)}
    # 판 방향(로봇 좌표): 파일·랭크 번호 → 손끝 xy 1차식
    A = np.array([["abcdefgh".index(k[0]), int(k[1]) - 1, 1.0] for k in sq])
    B = np.array([v[:2] for v in sq.values()])
    X, *_ = np.linalg.lstsq(A, B, rcond=None)
    u_file = X[0] / np.linalg.norm(X[0])
    u_rank = X[1] / np.linalg.norm(X[1])
    d = np.zeros(3)
    d[:2] = (a.right * u_file + a.forward * u_rank) / 1000
    d[2] = a.up / 1000

    q0 = pl.grasp_q(a.spot)
    p0, r0 = pl.kin.fk(q0)
    q, ep, er = pl.solve_keep_orientation(p0 + d, r0, q0)
    p1, r1 = pl.kin.fk(q)
    print(f"{a.spot}: 판 방향 a→h {np.round(u_file, 3)}, 1→8 {np.round(u_rank, 3)} (로봇 좌표 x 앞, y 왼쪽)")
    print(f"  손끝 {np.round(p0 * 1000, 1)} → {np.round(p1 * 1000, 1)} mm (이동 {np.round((p1 - p0) * 1000, 2)}, "
          f"위치 오차 {ep * 1000:.2f} mm, 방향 오차 {math.degrees(er):.2f}도)")
    off = np.radians(np.asarray(cfg.joint_offsets_deg, float))
    e = data["squares"][a.spot]
    raw = dict(e["raw"])
    for i, n in enumerate(BODY):
        sign = -1.0 if ad.cal[n].drive_mode else 1.0
        raw[f"{n}.pos"] = round(sign * math.degrees(q[i] + off[i]), 3)
    print("  lerobot 값: " + ", ".join(f"{n} {e['raw'][f'{n}.pos']:.2f}→{raw[f'{n}.pos']:.2f}" for n in BODY))
    if ep > 0.0005:
        raise SystemExit("IK가 정확히 안 맞음: 저장 안 함")
    bak = TAUGHT_FILE.with_name(f"taught_squares_before_nudge_{datetime.now():%Y%m%d_%H%M%S}.json")
    shutil.copy(TAUGHT_FILE, bak)
    e.update(raw=raw, q_model_deg=[round(float(v), 2) for v in np.degrees(q)], tip_mm=[round(float(v), 1) for v in p1 * 1000],
             nudged=f"{datetime.now():%Y-%m-%dT%H:%M:%S} right {a.right} forward {a.forward} up {a.up} mm")
    save_taught(data)
    print(f"  저장(백업 {bak.name})")


if __name__ == "__main__":
    main()
