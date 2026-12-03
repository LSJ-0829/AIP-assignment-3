"""판 칸 집기 자세 자동 맞춤(2026-12-04): 로봇이 폰을 칸에 직접 놓고 → 대기 자세 손목 사진(방법 A)으로 폰 받침이 칸
가운데에서 벗어난 만큼 재고 → 그 칸 자세를 반대로 옮김(손 방향 유지). 사람이 칸마다 눈으로 볼 필요 없음.

    python scripts/auto_square_cal.py e3 g3 h3 --src d4     # d4 폰으로 차례로(끝나면 d4로 돌려놓음)
    python scripts/auto_square_cal.py e3 --rounds 2          # 칸마다 2번(놓고 재고 고치고)
    python scripts/auto_square_cal.py e3 --dry               # 재기만 하고 자세는 안 고침
한 칸에서 1.5 mm 넘게 벗어나야 고침. 12 mm 넘으면 잘못 잰 것으로 보고 안 고침.
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from chessbot.real_io import RealConfig, RealRobot, real_look_deg  # noqa: E402
from chessbot.taught import BODY, TAUGHT_FILE, TaughtPlanner, load_taught, save_taught  # noqa: E402
from taught_pick import Runner, make_look_locator  # noqa: E402

MIN_FIX_MM = 1.5
MAX_FIX_MM = 12.0


def shift_pose(pl, data, ad, cfg, sq: str, dxy_m: np.ndarray, note: str) -> None:
    """sq 기록 자세의 손끝을 수평으로 dxy_m만큼(로봇 xy) 옮겨 저장(방향 유지, nudge_spot과 같은 계산)."""
    q0 = pl.grasp_q(sq)
    p0, r0 = pl.kin.fk(q0)
    q, ep, _ = pl.solve_keep_orientation(p0 + np.array([dxy_m[0], dxy_m[1], 0.0]), r0, q0)
    if ep > 0.0005:
        print(f"  {sq}: IK가 안 맞아 저장 안 함")
        return
    off = np.radians(np.asarray(cfg.joint_offsets_deg, float))
    e = data["squares"][sq]
    raw = dict(e["raw"])
    for i, n in enumerate(BODY):
        sign = -1.0 if ad.cal[n].drive_mode else 1.0
        raw[f"{n}.pos"] = round(sign * math.degrees(q[i] + off[i]), 3)
    p1, _ = pl.kin.fk(q)
    e.update(raw=raw, q_model_deg=[round(float(v), 2) for v in np.degrees(q)], tip_mm=[round(float(v), 1) for v in p1 * 1000],
             autocal=f"{datetime.now():%Y-%m-%dT%H:%M:%S} {note}")
    save_taught(data)
    pl.q[sq] = q  # 이 실행 안에서도 바로 씀
    pl._cache.clear()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("squares", nargs="+")
    ap.add_argument("--src", default="d4")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    cfg = RealConfig.load()
    data = load_taught()
    loc, wrist = make_look_locator(cfg, data)
    robot = RealRobot(cfg)
    pl = TaughtPlanner(data, robot.adapter, cfg.joint_offsets_deg)
    run = Runner(robot, pl, SimpleNamespace(lift=0.08, open=20.0, open_offboard=35.0, release=None, close=0.0,
                                            speed=0.025, joint_speed=20.0, check_dz=0.01, grasp_dz=0.0))
    if not a.dry:
        shutil.copy(TAUGHT_FILE, TAUGHT_FILE.with_name(f"taught_squares_before_autocal_{datetime.now():%Y%m%d_%H%M%S}.json"))

    def look_offset(sq: str):
        run.go_look()
        time.sleep(0.8)
        rgb = np.median(np.stack([wrist.grab() for _ in range(3)]), axis=0).astype(np.uint8)
        return loc.find_pieces(rgb).get(sq)

    report = {}
    try:
        robot.move_slowly(np.array([*np.radians(real_look_deg()), run.g]), deg_per_s=12)
        run.q = robot.read_q()[:5]
        r = look_offset(a.src)
        if r is not None and r["ok"]:
            run.preset[a.src] = tuple(r["dxy"])
        if run.pick(a.src) < 1.05:
            raise SystemExit(f"{a.src}에서 폰을 못 집음")
        for sq in a.squares:
            for rnd in range(a.rounds):
                run.place(sq)  # 기록 자세로 놓음 → 놓인 자리 = 그 자세가 실제로 내려가는 곳
                r = look_offset(sq)
                if r is None:
                    print(f"  {sq}: 놓은 폰을 대기 사진에서 못 찾음")
                    report[sq] = None
                else:
                    d_mm = r["dxy"] * 1000
                    n = float(np.linalg.norm(d_mm))
                    print(f"  {sq} ({rnd + 1}번째): 놓인 폰이 칸 가운데에서 로봇 xy ({d_mm[0]:+.1f}, {d_mm[1]:+.1f}) mm = {n:.1f} mm",
                          flush=True)
                    report[sq] = d_mm.tolist()
                    fixed = False
                    if not a.dry and MIN_FIX_MM < n < MAX_FIX_MM:
                        # 폰이 가운데보다 d만큼 벗어나 놓임 → 자세를 -d만큼 옮겨야 가운데에 놓임
                        shift_pose(pl, data, robot.adapter, cfg, sq, -r["dxy"], f"놓인 폰 {np.round(d_mm, 1).tolist()} mm 보정")
                        print(f"    → {sq} 자세를 ({-d_mm[0]:+.1f}, {-d_mm[1]:+.1f}) mm 옮김")
                        fixed = True
                # 다시 집기: 폰은 고치기 전 자세가 놓은 곳. 자세를 고쳤으면 새 자세 기준으로 폰은 +d에 있음
                if r is not None and fixed:
                    run.preset[sq] = tuple(r["dxy"])
                if run.pick(sq) < 1.05:
                    # 한 번 더: 대기 자세에서 폰이 지금 어디 있는지 다시 보고 그 자리로(집다가 조금 밀렸을 수 있음)
                    r2 = look_offset(sq)
                    if r2 is None:
                        raise SystemExit(f"{sq}에서 다시 집기 실패, 폰이 안 보임(쓰러졌거나 밀림)")
                    print(f"  {sq}: 다시 집기 실패 → 폰 위치 다시 봄 ({np.round(r2['dxy'] * 1000, 1).tolist()} mm), 한 번 더")
                    if r2["ok"]:
                        run.preset[sq] = tuple(r2["dxy"])
                    if run.pick(sq) < 1.05:
                        raise SystemExit(f"{sq}에서 다시 집기 두 번 실패: 폰은 {sq}에 있음")
        run.place(a.src)
        run.go_look()
        print("끝. 결과(mm):", {k: (None if v is None else [round(x, 1) for x in v]) for k, v in report.items()})
    except KeyboardInterrupt:
        print("\n중단")
        run.escape()
    finally:
        wrist.close()
        robot.close()


if __name__ == "__main__":
    main()
