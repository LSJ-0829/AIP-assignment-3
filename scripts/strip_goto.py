"""계산한 보관 칸(chessbot.strip_slots)으로 로봇을 보내 보기(2단계 확인). 칸 1 cm 위까지 내려갔다가 올라옴(집지 않음).

    python scripts/strip_goto.py sw0              # 대기 자세에서 삼각대로 띠를 보고 sw0 칸 위로
    python scripts/strip_goto.py sw0 sw7 sb3      # 여러 칸 차례로
    python scripts/strip_goto.py sw0 --dz 0.0     # 집는 높이까지(말 없는 칸에서만)
    python scripts/strip_goto.py sw0 --forward 5  # sw0 계산 위치를 앞(8랭크·삼각대 쪽)으로 5 mm 더 보정해 저장하고 가 봄
    python scripts/strip_goto.py sw0 --right -2   # 오른쪽(h파일 쪽) / 음수 = a파일 쪽. 보정은 config/strip_slot_adjust.json에 누적
    python scripts/strip_goto.py sw14 --up 2 --dz 0   # 그 칸 집기·놓기 높이 +2 mm(누적), 집는 높이까지 내려가 봄
    python scripts/strip_goto.py sb3 sb8 --star --src d4  # 목표 위치 재기: d4 폰을 로봇이 계산한 칸에 놓고 들어 올려 봄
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


def set_slot(run, name: str, res: dict, data: dict) -> tuple[str, tuple[float, float], np.ndarray]:
    """run의 수평 오프셋·높이 보정을 그 계산 칸에 맞춰 두고 (출발점, dxy, 목표 xy) 반환. 높이는 보관 칸 공통(S.storage_z)."""
    base, dxy, target = slot_target(name, res, data)
    run.dxy = dxy
    run.zoff = S.storage_z(run.pl, target, name) - float(run.pl.tip(base)[0][2])
    return base, dxy, target


def slot_target(name: str, res: dict, data: dict) -> tuple[str, tuple[float, float], np.ndarray]:
    """계산한 칸 → (출발점 자세 이름, 그 자세에서 옮길 xy(m), 목표 xy)."""
    col, idx = ("w" if name.startswith("sw") else "b"), int(name[2:])
    target = np.asarray(res[col][idx]["robot"], float)
    offs = {k: np.array(v["tip_mm"][:2]) / 1000 for k, v in data["squares"].items()
            if not is_square(k) and "tip_mm" in v}
    base = min(offs, key=lambda k: np.linalg.norm(offs[k] - target))
    d = target - offs[base]
    return base, (float(d[0]), float(d[1])), target


def star_slots(run, wrist, servo, res, data, slots, src, tasks=None) -> dict:
    """src 폰을 집어 계산한 칸마다 놓고(=그 칸 자세의 가운데) 들어 올려 손목으로 폰 위치(p_star)를 재 출발점 자세 이름으로 저장."""
    from chessbot import strip_servo as SS
    J = servo.cal.get("J_default") or (servo.cal.get("bins", {}).get("90") or {}).get("J")
    run.dxy = (0.0, 0.0)
    if run.pick(src) < 1.05:
        raise SystemExit(f"{src}에서 폰을 못 집음")
    cur = src
    placed_err: dict[str, list] = {}
    for name in slots:
        base, dxy, _ = set_slot(run, name, res, data)
        # 놓기 직전·직후 같은 자세(들기 높이)에서 찍어 비교: 달라진 곳 = 방금 놓은 폰(2026-12-04: 색만으로는 책상 반사광·
        # 칠 얼룩도 잡혀 sb2에서 잘못 잼). 들고 있던 폰은 집게 사이(사진 아래쪽)라 아래 25 %는 뺌
        run.go_hover(base)
        time.sleep(0.5)
        before = np.median(np.stack([wrist.grab() for _ in range(3)]), axis=0).astype(np.uint8)
        run.place(base)  # 계산한 칸에 놓고 들기 높이로(같은 자세)
        run.grip(run.a.open, 0.4)
        time.sleep(0.5)
        rgb = np.median(np.stack([wrist.grab() for _ in range(3)]), axis=0).astype(np.uint8)
        import cv2
        from chessbot import hover_servo as HS
        m = HS.changed_mask(rgb, before)
        h, w = m.shape
        m[int(0.75 * h):] = 0
        # 반짝이는 책상 반사광은 카메라가 조금만 움직여도 자리가 바뀌어 '차이'로 잡힘(2026-12-04) → 말 색(흰·주황)이고
        # 띠 근처(띠 영역을 칸 하나 넓이만큼 넓힌 곳)인 곳만
        ana = SS.analyze(rgb, in_strip=False)
        near = cv2.dilate(SS.analyze(rgb)["hull"], np.ones((61, 61), np.uint8)) > 0
        m = (m > 0) & (ana.get("piece_mask", np.zeros_like(m)) > 0) & near
        m = m.astype(np.uint8)
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
        ks = [k for k in range(1, n) if 300 <= st[k, cv2.CC_STAT_AREA] <= 20000]
        vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        vis[m > 0] = (0.5 * vis[m > 0] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
        if not ks:
            print(f"  {name}: 놓은 폰을 못 찾음(바뀐 곳 없음) → 저장 안 함")
        else:
            k = max(ks, key=lambda k_: st[k_, cv2.CC_STAT_AREA])
            c, ar = cen[k].astype(float), int(st[k, cv2.CC_STAT_AREA])
            cv2.drawMarker(vis, tuple(int(v) for v in c), (0, 255, 0), cv2.MARKER_CROSS, 22, 2)
            servo.cal.setdefault("squares", {})[base] = {"p_star": c.tolist(), "J": J, "area": ar, "via": f"strip {name}"}
            servo.save()
            print(f"  {name}(출발점 {base}): p_star {np.round(c, 1)} 넓이 {ar}")
        cv2.imwrite(str(SS.DEBUG_DIR / f"strip_star_{name}.png"), vis)
        # 삼각대로 놓인 자리 재기: 대기 자세로 물러나 찍고, 폰 받침이 칸 가운데에서 몇 mm 벗어났는지(띠 격자 기준)
        if tasks is not None:
            vt = tasks.snap(f"star_{name}")
            col, idx = ("w" if name.startswith("sw") else "b"), int(name[2:])
            strips = S.find_strips(vt.rgb, vt.bv)
            si = res["w_strip"] if col == "w" else 1 - res["w_strip"]
            got = S.piece_in_cell(vt.rgb, strips[si], idx) if len(strips) == 2 else None
            if got is None:
                print(f"  {name}: 삼각대로 놓인 폰을 못 찾음")
            else:
                b, c = got
                d = (b - c) * np.array([26.0, 26.0])  # 칸 약 26 mm
                # 격자 열 u: 0 = 판 쪽 → +u = 바깥쪽, 행 v: + = 로봇 쪽
                print(f"  {name}: 삼각대로 본 놓인 자리 = 칸 가운데에서 바깥쪽 {d[0]:+.1f} mm, 로봇 쪽 {d[1]:+.1f} mm")
                placed_err[name] = d.tolist()
        # 다시 집기 전에 손목으로 말 가운데에 맞춤(2026-12-04: 놓인 말이 칸 가운데서 조금만 벗어나도 집게가 머리를 쳐 밀어냄).
        # 방금 잰 p_star를 씀 → 실제 태스크에서 보관 칸 말을 집는 동작과 같음
        run.dxy = dxy
        run.go_hover(base)
        run.grip(run.a.open, 0.4)
        aligned = SS.align(run, base, wrist, servo, "pick", tag=name)
        run.preset[base] = aligned  # 맞춘 자리에서 집기(zoff는 그대로)
        g = run.pick(base)
        cur = name
        if g < 1.05:
            raise SystemExit(f"{name}에서 다시 집기 실패(그리퍼 {g:.1f}): 폰은 {name}에 있음")
    run.dxy, run.zoff = (0.0, 0.0), 0.0
    run.place(src)
    print(f"폰을 {src}에 돌려놓음. 저장: {servo.cal and 'outputs/real/hover_servo.json'}")
    return placed_err


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slots", nargs="+")
    ap.add_argument("--dz", type=float, default=0.01, help="기록 높이(집는 높이) 위로 이만큼까지 내려감(m)")
    ap.add_argument("--forward", type=float, default=0.0, help="mm, 앞(8랭크·삼각대 쪽) 보정을 더함")
    ap.add_argument("--right", type=float, default=0.0, help="mm, 오른쪽(h파일 쪽) 보정을 더함")
    ap.add_argument("--up", type=float, default=0.0, help="mm, 그 칸 집기·놓기 높이를 위(+)/아래(-)로 보정(누적)")
    ap.add_argument("--strip", choices=("w", "b"), default=None,
                    help="--forward/--right를 칸 하나가 아니라 그 띠 16칸 전체에 더함(w = 흰 sw, b = 주황 sb)")
    ap.add_argument("--align", choices=("place", "pick"), default=None, help="손목으로 칸(place)·말(pick) 가운데에 맞춤")
    ap.add_argument("--view", action="store_true", help="칸 위에서 손목 사진만 찍고 칸·말 분석 그림 저장(맞추거나 내려가지 않음)")
    ap.add_argument("--star", action="store_true",
                    help="--src 폰을 계산한 칸에 놓고 들어 올려 '가운데 말이 보이는 곳'(p_star)을 그 출발점 자세 값으로 저장")
    ap.add_argument("--src", default="d4")
    a = ap.parse_args()
    if a.up:
        adj = S.load_adjust()
        zmm = adj.setdefault("_z_mm", {})
        for name in a.slots:
            zmm[name] = round(zmm.get(name, 0.0) + a.up, 1)
            print(f"{name} 높이 보정: {zmm[name]:+.1f} mm")
        S.save_adjust(adj)
    if (a.forward or a.right) and a.strip:
        adj = S.load_adjust()
        st = adj.setdefault("_strip", {})
        r0, f0 = st.get(a.strip, [0.0, 0.0])
        st[a.strip] = [round(r0 + a.right, 1), round(f0 + a.forward, 1)]
        print(f"{'흰 sw' if a.strip == 'w' else '주황 sb'} 띠 전체 보정(오른쪽, 앞) mm: {st[a.strip]}")
        S.save_adjust(adj)
    elif a.forward or a.right:
        adj = S.load_adjust()
        for name in a.slots:
            r0, f0 = adj.get(name, [0.0, 0.0])
            adj[name] = [round(r0 + a.right, 1), round(f0 + a.forward, 1)]
            print(f"{name} 보정(오른쪽, 앞) mm: {adj[name]}")
        S.save_adjust(adj)
    cfg = RealConfig.load()
    data = load_taught()
    tri = RemoteCamera(cfg.tripod_url)
    wrist = RemoteCamera(cfg.wrist_url)
    robot = RealRobot(cfg)
    servo = None
    if a.align or a.view or a.star:
        from chessbot.hover_servo import HoverServo
        servo = HoverServo.load()
    run = Runner(robot, TaughtPlanner(data, robot.adapter, cfg.joint_offsets_deg),
                 SimpleNamespace(lift=0.08, open=20.0, open_offboard=35.0, release=None, close=0.0, speed=0.025,
                                 joint_speed=20.0, check_dz=0.01, grasp_dz=0.0))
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
        if a.star:
            star_slots(run, wrist, servo, res, data, a.slots, a.src, tasks=t)
            run.dxy = (0.0, 0.0)
            run.go_look()
            return
        print(f"보관 칸 집기·놓기 높이(고정): {S.storage_z(run.pl) * 1000:.1f} mm")
        for name in a.slots:
            base, dxy, target = set_slot(run, name, res, data)
            path, worst = run.pl.vertical_path(base, 0.0, run.lift_of(base), step=0.002, dxy=dxy, grasp_dz=run.zoff)
            print(f"[{name}] 목표 로봇 xy ({target[0] * 1000:.1f}, {target[1] * 1000:.1f}) mm ← {base} 자세에서 "
                  f"({dxy[0] * 1000:+.1f}, {dxy[1] * 1000:+.1f}) mm 옮김, 높이 {run.zoff * 1000:+.1f} mm, "
                  f"수직 경로 IK 오차 {worst * 1000:.1f} mm", flush=True)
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
            time.sleep(1.0)
            # 내려간 상태 사진(손목·삼각대): 칸 가운데에 왔는지 사람·Claude가 확인
            import cv2
            from chessbot.real_io import REAL_DIR
            out = REAL_DIR / "strip_goto"
            out.mkdir(parents=True, exist_ok=True)
            if wrist is not None:
                cv2.imwrite(str(out / f"{name}_wrist.png"), cv2.cvtColor(wrist.grab(), cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(out / f"{name}_tripod.png"), cv2.cvtColor(tri.grab(), cv2.COLOR_RGB2BGR))
            time.sleep(0.5)
            run.vertical(base, a.dz, run.lift_of(base))
        run.dxy, run.zoff = (0.0, 0.0), 0.0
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
