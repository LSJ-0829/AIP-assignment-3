"""집기 직전 손목 맞춤(chessbot.hover_servo) 보정. 대기 자세에서 시작해 끝나면 대기 자세로 돌아옵니다.

    conda activate chess
    python scripts/hover_servo_cal.py empty                # 1) 판을 비우고: 64칸 위에서 빈 칸 손목 사진(약 10분)
    python scripts/hover_servo_cal.py empty --spots all    #    보관 sw/sb·인계 hand 자리까지(그 자리도 비울 것)
    python scripts/hover_servo_cal.py empty --only d4 e2   #    몇 자리만 다시
    python scripts/hover_servo_cal.py star --src d4        # 2) 판에 폰 하나만 d4 가운데: 로봇이 그 폰을 기울기 묶음마다
                                                           #    대표 칸에 놓아 보며 p_star(가운데 기물이 보이는 곳)·J(손 1 cm당 사진 이동) 측정
    python scripts/hover_servo_cal.py star --src d4 --squares c3 f3 b5 d5 f5 c7 e7 g8
                                                           #    칸별로 재기(잰 칸 = 그 값, 나머지 판 칸 = 거리 가중 보간).
                                                           #    끊기면 같은 명령에 --skip-done(이미 잰 칸 건너뜀)
    python scripts/hover_servo_cal.py test d4              # 3) d4 위에서 맞춤만 해 보기(내려가지 않음)
    python scripts/hover_servo_cal.py occ sw0 --only sw8   # 자리 위로 가서 차 있는지만 판단(로봇은 집지 않음)
결과: outputs/real/hover_empty/<자리>.png, outputs/real/hover_servo.json, 확인 사진 outputs/real/hover_servo_last/
집게 벌림·들기 높이는 chess_tidy와 같아야 합니다(--open 20, --lift 0.08 기본값).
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

from chessbot import hover_servo as HS  # noqa: E402
from chessbot.real_io import RealConfig, RealRobot, RemoteCamera, real_look_deg  # noqa: E402
from chessbot.taught import ORDER, SPOTS, TaughtPlanner, load_taught  # noqa: E402
from taught_pick import Runner  # noqa: E402


def grab_median(wrist, n: int = 3) -> np.ndarray:
    fs = []
    for _ in range(n):
        fs.append(wrist.grab())
        time.sleep(0.1)
    return np.median(np.stack(fs), axis=0).astype(np.uint8)


def piece_centroid(rgb: np.ndarray, empty: np.ndarray, near=None) -> tuple[np.ndarray | None, int]:
    """판에 폰 하나만 있을 때: 빈 자리 사진과 맞춘 뒤 바뀐 덩어리 중 사진 가운데 쪽에서 가장 큰 것의 중심.
    near를 주면 그 점에서 가장 가까운 덩어리(손을 옮긴 뒤 같은 폰을 따라감, 2026-12-04 80도 묶음에서 다른 덩어리를 잡음)."""
    m = HS.changed_mask(rgb, empty)
    if HS.last_ecc < HS.MIN_ECC:
        print(f"    빈 자리 사진과 잘 안 맞음(ECC {HS.last_ecc:.2f})")
        return None, 0
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m, 8)
    h, w = m.shape
    best, area = None, 0
    for k in range(1, n):
        a_, (cx, cy) = int(stats[k, cv2.CC_STAT_AREA]), cents[k]
        # 가운데 놓인 폰은 지금까지 x 272~316, y 176~267(640x480)에 보임: 가장자리·집게 앞 덩어리는 반사 등
        # (2026-12-04 d5 (242, 341), f5 (563, 352)로 잘못 잼)
        if not (300 <= a_ <= 30000 and 0.25 * w < cx < 0.75 * w and 0.2 * h < cy < 0.65 * h):
            continue
        if near is not None:
            d = float(np.hypot(cx - near[0], cy - near[1]))
            if d < 150 and (best is None or d < np.hypot(best[0] - near[0], best[1] - near[1])):
                best, area = cents[k].astype(float), a_
        elif a_ > area:
            best, area = cents[k].astype(float), a_
    return best, area


def j_ok(J: np.ndarray) -> str | None:
    """손 1 cm당 사진 이동이 말이 되는지: 두 축이 거의 수직(60~120도)이고 크기가 500~8000 px/m."""
    n = np.linalg.norm(J, axis=0)
    ang = float(np.degrees(np.arccos(np.clip(J[:, 0] @ J[:, 1] / (n[0] * n[1] + 1e-9), -1, 1))))
    if not (60 <= ang <= 120):
        return f"두 축 사이 각 {ang:.0f}도"
    if not ((500 <= n).all() and (n <= 8000).all()):
        return f"크기 {np.round(n).tolist()} px/m"
    return None


def measure_here(run, wrist, pl, r: str):
    """로봇이 방금 r에 폰을 놓고 들어 올린 상태에서: 가운데 폰이 보이는 곳 p0와 손 1 cm당 사진 이동 J.
    실패하면 이유(문자열)."""
    empty = HS.HoverServo.empty_image(r)
    A = HS.tool_axes(pl.tip(r)[1])
    time.sleep(0.6)
    p0, area = piece_centroid(grab_median(wrist), empty)
    if p0 is None:
        return "폰을 못 찾음"
    cols = []
    for k in range(2):
        pts = []
        for sgn in (+1, -1):
            run.set_offset(r, tuple(A[:, k] * 0.01 * sgn))
            time.sleep(0.6)
            p, _ = piece_centroid(grab_median(wrist), empty, near=p0)
            pts.append(p)
        cols.append(None if any(p is None for p in pts) else (pts[0] - pts[1]) / 0.02)
    run.set_offset(r, (0.0, 0.0))
    if any(c is None for c in cols):
        return "손을 옮긴 뒤 폰을 놓침"
    J = np.array(cols).T
    bad = j_ok(J)
    if bad:
        return f"측정값이 이상함({bad})"
    return p0, J, area


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("empty", "star", "test", "occ"))
    ap.add_argument("square", nargs="?", default="d4")
    ap.add_argument("--spots", choices=("board", "all"), default="board")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--src", default="d4", help="star: 폰을 처음 놓아 둘 칸")
    ap.add_argument("--bins", nargs="*", default=None, help="star: 이 기울기 묶음만(예: 80)")
    ap.add_argument("--squares", nargs="*", default=None, help="star: 기울기 묶음 대신 이 칸들을 하나씩 잼")
    ap.add_argument("--skip-done", action="store_true", help="star --squares: 이미 잰 칸은 건너뜀")
    ap.add_argument("--lift", type=float, default=0.08)
    ap.add_argument("--open", type=float, default=20.0)
    ap.add_argument("--speed", type=float, default=0.025)
    ap.add_argument("--joint-speed", type=float, default=20.0)
    a = ap.parse_args()
    ra = SimpleNamespace(lift=a.lift, open=a.open, release=None, close=0.0, speed=a.speed, joint_speed=a.joint_speed,
                         check_dz=0.01, grasp_dz=0.0)

    cfg = RealConfig.load()
    data = load_taught()
    wrist = RemoteCamera(cfg.wrist_url)
    robot = RealRobot(cfg)
    pl = TaughtPlanner(data, robot.adapter, cfg.joint_offsets_deg)
    run = Runner(robot, pl, ra)
    spots = a.only or (ORDER if a.spots == "board" else SPOTS)
    spots = [s for s in spots if pl.has(s)]
    try:
        robot.move_slowly(np.array([*np.radians(real_look_deg()), run.g]), deg_per_s=12)
        run.q = robot.read_q()[:5]
        if a.cmd == "empty":
            input(f"{len(spots)}개 자리 위에서 빈 자리 사진을 찍습니다. 그 자리들을 모두 비웠으면 Enter ")
            HS.EMPTY_DIR.mkdir(parents=True, exist_ok=True)
            for i, sq in enumerate(spots):
                run.dxy = (0.0, 0.0)
                run.go_hover(sq)
                run.grip(a.open, 0.4)
                time.sleep(0.5)
                img = grab_median(wrist)
                cv2.imwrite(str(HS.EMPTY_DIR / f"{sq}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                print(f"  [{i + 1}/{len(spots)}] {sq} 저장", flush=True)
        elif a.cmd == "star" and a.squares:
            servo = HS.HoverServo.load() or HS.HoverServo({"bins": {}})
            servo.cal.update(open_pct=a.open, lift=a.lift)
            done = servo.cal.setdefault("squares", {})
            todo = [q for q in a.squares if not (a.skip_done and q in done)]
            missing = [q for q in todo if HS.HoverServo.empty_image(q) is None or not pl.has(q)]
            if missing:
                raise SystemExit(f"빈 자리 사진 또는 기록 자세가 없는 칸: {missing} → 먼저 empty --only ...")
            # J(손 1 cm당 사진 이동)는 칸마다 재지 않음: ±1 cm 작은 이동이 관절 유격에 먹혀 들쭉날쭉(2026-12-04
            # c3·f3·b5에서 두 축 사이 각 13~56도). 맞춤은 사진을 보며 되풀이해 J가 조금 틀려도 수렴하므로
            # d4에서 잘 잰 값(90도 묶음, 두 축 93도) 하나를 모든 칸에 씀.
            J_def = servo.cal.get("J_default") or (servo.cal.get("bins", {}).get("90") or {}).get("J")
            if J_def is None:
                raise SystemExit("기본 J가 없음: 먼저 star --src d4 --bins 90")
            servo.cal["J_default"] = J_def
            print("잴 칸:", " ".join(todo))
            input(f"판에는 {a.src} 가운데 폰 하나만 두고(잴 칸들은 비우고) Enter ")
            run.pick(a.src)
            for q in todo:
                run.place(q)  # 로봇이 놓은 자리 = 가르친 자세의 가운데
                run.grip(a.open, 0.4)
                time.sleep(0.6)
                p0, area = piece_centroid(grab_median(wrist), HS.HoverServo.empty_image(q))
                if p0 is None:
                    print(f"  {q}: 폰을 못 찾음 → 저장 안 함")
                else:
                    done[q] = {"p_star": p0.tolist(), "J": J_def, "area": area}
                    servo.save()
                    print(f"  {q}: p_star {np.round(p0, 1)}  넓이 {area}")
                g = run.pick(q)
                if g < 1.05:  # 쥐면 1.2~1.9(가는 주황 폰 1.2), 빈손 0.9(2026-12-04)
                    raise SystemExit(f"{q}에서 다시 집기 실패(그리퍼 {g:.1f}): 폰은 {q}에 있을 것. "
                                     f"이어서: --src {q} --skip-done")
            run.place(a.src)
            print(f"저장: {HS.CAL_FILE} (잰 칸 {len(done)}개: {' '.join(sorted(done))})")
        elif a.cmd == "star":
            groups: dict[str, list[str]] = {}
            for sq in spots:
                groups.setdefault(HS.pitch_bin(pl.tip(sq)[1]), []).append(sq)
            reps = {}
            for b, sqs in groups.items():
                tips = np.array([pl.tip(s)[0] for s in sqs])
                reps[b] = sqs[int(np.argmin(np.linalg.norm(tips - tips.mean(0), axis=1)))]
            if a.bins:
                reps = {b: r for b, r in reps.items() if b in a.bins}
            print("기울기 묶음(도): " + ", ".join(f"{b}: {len(groups[b])}자리 → 대표 {reps[b]}" for b in sorted(reps)))
            missing = [r for r in reps.values() if HS.HoverServo.empty_image(r) is None]
            if missing:
                raise SystemExit(f"빈 자리 사진이 없는 대표 자리: {missing} → 먼저 empty")
            input(f"판(과 대표 자리)에는 {a.src} 가운데 폰 하나만 두고 Enter ")
            servo = HS.HoverServo.load() or HS.HoverServo({"bins": {}})
            servo.cal.update(open_pct=a.open, lift=a.lift)
            run.pick(a.src)
            for b in sorted(reps):
                r = reps[b]
                run.place(r)  # 로봇이 놓은 자리 = 가르친 자세의 가운데
                run.grip(a.open, 0.4)
                empty = HS.HoverServo.empty_image(r)
                _, rot = pl.tip(r)
                A = HS.tool_axes(rot)
                time.sleep(0.6)
                p0, area = piece_centroid(grab_median(wrist), empty)
                if p0 is None:
                    print(f"  {b}도 {r}: 폰을 못 찾음, 건너뜀")
                    run.pick(r)
                    continue
                cols = []
                for k in range(2):
                    pts = []
                    for sgn in (+1, -1):
                        run.set_offset(r, tuple(A[:, k] * 0.01 * sgn))
                        time.sleep(0.6)
                        p, _ = piece_centroid(grab_median(wrist), empty, near=p0)
                        pts.append(p)
                    cols.append(None if any(p is None for p in pts) else (pts[0] - pts[1]) / 0.02)
                run.set_offset(r, (0.0, 0.0))
                if any(c is None for c in cols):
                    print(f"  {b}도 {r}: 손을 옮긴 뒤 폰을 놓침, 건너뜀")
                elif j_ok(np.array(cols).T):
                    print(f"  {b}도 {r}: 측정값이 이상함({j_ok(np.array(cols).T)}) → 저장 안 함, 다시: --bins {b}")
                else:
                    J = np.array(cols).T
                    servo.cal["bins"][b] = {"p_star": p0.tolist(), "J": J.tolist(), "square": r, "area": area}
                    servo.save()
                    print(f"  {b}도 {r}: p_star {np.round(p0, 1)}  J(px/m) {np.round(J, 0).tolist()}  넓이 {area}")
                run.pick(r)
            run.place(a.src)
            print(f"저장: {HS.CAL_FILE}")
        elif a.cmd == "occ":
            # 자리마다 위로 가서 손목으로 차 있는지(task 1·2의 '보고 놓기'와 같은 판단)
            servo = HS.HoverServo.load()
            for sp in [a.square] + (a.only or []):
                occ, frac = servo.occupied(run, sp, wrist)
                c, how = servo.for_spot(sp, pl)
                state = "차 있음" if occ else ("비어 있음" if occ is not None else "판단 못 함")
                print(f"  {sp}: {state} (바뀐 비율 {frac:.2f}, 기준 {servo.OCC_FRAC}, {how})  "
                      f"사진: {HS.DEBUG_DIR / ('occ_' + sp + '.png')}")
        elif a.cmd == "test":
            servo = HS.HoverServo.load()
            if servo is None:
                raise SystemExit("보정 없음: empty → star 먼저")
            run.dxy = (0.0, 0.0)
            run.go_hover(a.square)
            run.grip(a.open, 0.4)
            dxy = servo.align(run, a.square, wrist)
            print(f"맞춘 오프셋 {np.round(np.array(dxy) * 1000, 1)} mm, 사진: {HS.DEBUG_DIR}")
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n중단")
        run.escape()
    finally:
        try:
            run.dxy = (0.0, 0.0)
            run.go_look()
        finally:
            wrist.close()
            robot.close()


if __name__ == "__main__":
    main()
