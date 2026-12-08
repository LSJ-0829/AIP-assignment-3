"""기울여 잡게 가르친 판 칸 자세를 수직(손끝 아래)으로 다시 계산(2026-12-04).

기울여 잡으면 말 키·굵기에 따라 집게가 닿는 곳이 옆으로 달라져(f3: 폰은 잡히고 퀸은 h쪽으로 빗나감) 칸별 mm 보정으로는
끝나지 않음. 가르친 손끝 위치(실물 판에 맞춘 보정이 담김)는 그대로 두고, 손 방향만 수직(접근축 = 아래)으로 IK를 다시 풂.
집게 닫힘축은 가르친 자세의 닫힘축을 수평으로 눕힌 방향. 팔이 수직까지 못 가면 가능한 한 수직에 가깝게.

    python scripts/verticalize.py                 # 바꿀 칸과 결과(기울기·위치 오차)만 보기
    python scripts/verticalize.py --apply         # config/taught_squares.json에 저장(백업)
    python scripts/verticalize.py --below 86      # 기울기 86도 미만 칸만(기본)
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
from chessbot.taught import BODY, ORDER, TAUGHT_FILE, TaughtPlanner, load_taught, save_taught  # noqa: E402


def pitch_of(rot: np.ndarray) -> float:
    return math.degrees(math.asin(float(np.clip(-rot[2, 2], -1, 1))))


def vertical_rot(rot: np.ndarray) -> np.ndarray:
    """접근축(z열) = 아래, 닫힘축(x열) = 가르친 닫힘축을 수평으로 눕힌 것."""
    x = rot[:, 0].copy()
    x[2] = 0.0
    x /= np.linalg.norm(x)
    z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--below", type=float, default=86.0)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    cfg = RealConfig.load()
    ad = RealAdapter(cfg.calibration, gripper_closed=half_gap_to_angle(0.0), gripper_open=cfg.gripper_open_angle)
    data = load_taught()
    pl = TaughtPlanner(data, ad, cfg.joint_offsets_deg)
    off = np.radians(np.asarray(cfg.joint_offsets_deg, float))
    changed = {}
    for sq in a.only or ORDER:
        if not pl.has(sq):
            continue
        q0 = pl.grasp_q(sq)
        p0, r0 = pl.kin.fk(q0)
        p_before = pitch_of(r0)
        if p_before >= a.below and not a.only:
            continue
        rt = vertical_rot(r0)
        # 조금씩 돌려 가며 이어 풂(관절이 튀지 않게): 원래 방향 → 수직
        q = q0.copy()
        for t in np.linspace(0, 1, 11)[1:]:
            # 회전 보간(접근축만 아래로 돌림)
            z0, z1 = r0[:, 2], rt[:, 2]
            ax = np.cross(z0, z1)
            s = np.linalg.norm(ax)
            if s < 1e-9:
                rt_t = rt
            else:
                ang = math.atan2(s, float(z0 @ z1)) * t
                k = ax / s
                K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                Rk = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
                rt_t = Rk @ r0
            q, ep, er = pl.solve_keep_orientation(p0, rt_t, q, iters=80)
        p1, r1 = pl.kin.fk(q)
        _, worst = pl.vertical_path(sq, 0.0, 0.08, step=0.004) if False else (None, 0.0)
        after = pitch_of(r1)
        pos_err = float(np.linalg.norm(p1 - p0)) * 1000
        print(f"{sq}: 기울기 {p_before:5.1f}° → {after:5.1f}°, 손끝 위치 차이 {pos_err:.2f} mm, "
              f"관절 변화 {np.round(np.degrees(q - q0), 1).tolist()}")
        if pos_err < 1.0 and after > p_before + 1.0:
            changed[sq] = q
    print(f"\n바꿀 칸 {len(changed)}개: {' '.join(changed)}")
    if a.apply and changed:
        bak = TAUGHT_FILE.with_name(f"taught_squares_before_vertical_{datetime.now():%Y%m%d_%H%M%S}.json")
        shutil.copy(TAUGHT_FILE, bak)
        for sq, q in changed.items():
            e = data["squares"][sq]
            raw = dict(e["raw"])
            for i, n in enumerate(BODY):
                sign = -1.0 if ad.cal[n].drive_mode else 1.0
                raw[f"{n}.pos"] = round(sign * math.degrees(q[i] + off[i]), 3)
            p1, r1 = pl.kin.fk(q)
            e.update(raw=raw, q_model_deg=[round(float(v), 2) for v in np.degrees(q)],
                     tip_mm=[round(float(v), 1) for v in p1 * 1000],
                     verticalized=f"{datetime.now():%Y-%m-%dT%H:%M:%S} {e.get('verticalized', '')}".strip())
        save_taught(data)
        print(f"저장(백업 {bak.name})")


if __name__ == "__main__":
    main()
