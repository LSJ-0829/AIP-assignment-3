"""계산한 보관 칸(chessbot.strip_slots)으로 로봇을 보내 보기(2단계 확인). 칸 1 cm 위까지 내려갔다가 올라옴(집지 않음).

    python scripts/strip_goto.py sw0              # 대기 자세에서 삼각대로 띠를 보고 sw0 칸 위로
    python scripts/strip_goto.py sw0 sw7 sb3      # 여러 칸 차례로
    python scripts/strip_goto.py sw0 --dz 0.0     # 집는 높이까지(말 없는 칸에서만)
    python scripts/strip_goto.py sw0 --forward 5  # sw0 계산 위치를 앞(8랭크·삼각대 쪽)으로 5 mm 더 보정해 저장하고 가 봄
    python scripts/strip_goto.py sw0 --right -2   # 오른쪽(h파일 쪽) / 음수 = a파일 쪽. 보정은 config/strip_slot_adjust.json에 누적
    python scripts/strip_goto.py sw3 --align place   # 3단계: 손목으로 파란 칸 가운데에 맞춘 뒤 내려가 봄(빈 칸)
    python scripts/strip_goto.py sw3 --align pick    #        말 가운데에 맞춘 뒤 내려가 봄(말 있는 칸, 쥐지 않음)
맞춤 사진: outputs/real/hover_servo_last/strip_<place|pick>_<칸>_<n>.png (초록 + = 목표, 파란 점 = 칸, 빨간 원 = 말)
가르친 자세 중 계산 위치에 가장 가까운 판 밖 자리(보관·인계)를 출발점으로, 손 방향은 그대로 두고 위치만 옮김.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from chessbot import board_vision as V  # noqa: E402
from chessbot import real_tasks as T  # noqa: E402
from chessbot import strip_slots as S  # noqa: E402
from chessbot.real_io import RealConfig, RealRobot, RemoteCamera, real_look_deg  # noqa: E402
from chessbot.taught import STORAGE, TaughtPlanner, is_square, load_taught  # noqa: E402
from taught_pick import Runner  # noqa: E402


def slot_target(name: str, res: dict, data: dict) -> tuple[str, tuple[float, float], np.ndarray]:
    """계산한 칸 → (출발점 자세 이름, 그 자세에서 옮길 xy(m), 목표 xy)."""
    col, idx = ("w" if name.startswith("sw") else "b"), int(name[2:])
    target = np.asarray(res[col][idx]["robot"], float)
    offs = {k: np.array(v["tip_mm"][:2]) / 1000 for k, v in data["squares"].items()
            if not is_square(k) and "tip_mm" in v}
    base = min(offs, key=lambda k: np.linalg.norm(offs[k] - target))
    d = target - offs[base]
    return base, (float(d[0]), float(d[1])), target


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slots", nargs="+")
    ap.add_argument("--dz", type=float, default=0.01, help="기록 높이(집는 높이) 위로 이만큼까지 내려감(m)")
    ap.add_argument("--forward", type=float, default=0.0, help="mm, 앞(8랭크·삼각대 쪽) 보정을 더함")
    ap.add_argument("--right", type=float, default=0.0, help="mm, 오른쪽(h파일 쪽) 보정을 더함")
    ap.add_argument("--align", choices=("place", "pick"), default=None, help="손목으로 칸(place)·말(pick) 가운데에 맞춤")
    ap.add_argument("--view", action="store_true", help="칸 위에서 손목 사진만 찍고 칸·말 분석 그림 저장(맞추거나 내려가지 않음)")
    a = ap.parse_args()
    if a.forward or a.right:
        adj = S.load_adjust()
        for name in a.slots:
            r0, f0 = adj.get(name, [0.0, 0.0])
            adj[name] = [round(r0 + a.right, 1), round(f0 + a.forward, 1)]
            print(f"{name} 보정(오른쪽, 앞) mm: {adj[name]}")
        S.save_adjust(adj)
    cfg = RealConfig.load()
    data = load_taught()
    tri = RemoteCamera(cfg.tripod_url)
    wrist = RemoteCamera(cfg.wrist_url) if (a.align or a.view) else None
    robot = RealRobot(cfg)
    servo = None
    if a.align or a.view:
        from chessbot.hover_servo import HoverServo
        servo = HoverServo.load()
    run = Runner(robot, TaughtPlanner(data, robot.adapter, cfg.joint_offsets_deg),
                 SimpleNamespace(lift=0.08, open=20.0, release=None, close=0.0, speed=0.025, joint_speed=20.0,
                                 check_dz=0.01, grasp_dz=0.0))
    t = T.RealTasks(run, tri, data, "strip_goto")
    try:
        robot.move_slowly(np.array([*np.radians(real_look_deg()), run.g]), deg_per_s=12)
        run.q = robot.read_q()[:5]
        v = t.snap("strips")  # 대기 자세에서 삼각대 사진
        taught_px = {s: v.pose.project(t.spot_base(s) + T.SPOT_BIAS)[0] for s in STORAGE["w"] + STORAGE["b"]
                     if s in data["squares"]}
        res = S.compute_slots(v.rgb, v.bv, t.M, taught_px, spot_bias=T.SPOT_BIAS)
        if "w" not in res:
            raise SystemExit("파란 띠 두 개를 찾지 못함(사진: " + str(t.out_dir) + ")")
        for name in a.slots:
            base, dxy, target = slot_target(name, res, data)
            run.dxy = dxy
            path, worst = run.pl.vertical_path(base, 0.0, run.lift_of(base), step=0.002, dxy=dxy)
            print(f"[{name}] 목표 로봇 xy ({target[0] * 1000:.1f}, {target[1] * 1000:.1f}) mm ← {base} 자세에서 "
                  f"({dxy[0] * 1000:+.1f}, {dxy[1] * 1000:+.1f}) mm 옮김, 수직 경로 IK 오차 {worst * 1000:.1f} mm", flush=True)
            if worst > 0.005:
                print("  IK가 잘 안 맞음(팔이 닿기 어려운 곳일 수 있음) → 건너뜀")
                continue
            run.go_hover(base)
            run.grip(run.a.open, 0.4)
            if a.view:
                from chessbot import strip_servo as SS
                c, how = SS.cal_for(servo, run, base)
                if c is None:
                    print(f"  {name}: 목표 위치 보정 없음({how})")
                    continue
                _, ana = SS.look(run, base, wrist, c, f"view_{name}")
                print(f"  {name}: 칸 덩어리 {len(ana['cells'])}개, 말 덩어리 {len(ana['pieces'])}개 "
                      f"→ {SS.DEBUG_DIR / ('strip_view_' + name + '.png')}")
                continue
            if a.align:
                from chessbot import strip_servo as SS
                if a.align == "place":
                    occ, how = SS.occupied(run, base, run.dxy, wrist, servo, tag=name)
                    print(f"  {name}: {'차 있음' if occ else ('비어 있음' if occ is not None else '판단 못 함')} ({how})")
                SS.align(run, base, wrist, servo, a.align, tag=name)
            run.vertical(base, run.lift_of(base), a.dz)
            time.sleep(1.5)
            run.vertical(base, a.dz, run.lift_of(base))
        run.dxy = (0.0, 0.0)
        run.go_look()
    except KeyboardInterrupt:
        print("\n중단")
        run.escape()
    finally:
        tri.close()
        if wrist is not None:
            wrist.close()
        robot.close()


if __name__ == "__main__":
    main()
