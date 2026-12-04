"""체스 정리 로봇: 한 번 실행해 두고 번호를 입력하면 그 태스크를 수행합니다.

    conda activate lerobot
    cd code
    # (Windows) 삼각대 카메라 서버: python scripts/windows_camera_server.py --index 2 --port 8765
    python scripts/chess_tidy.py

입력:
    1      태스크 1(sort): 인계 자리(흰 상자 위)에 놓인 잡힌 말을 색에 맞게 sw(흰)/sb(주황) 보관 줄로.
           '1 3' = 3개 연속으로 기다리며 정리. 말이 놓이길 최대 120초 기다림.
    2      태스크 2(clear): 판 위 모든 말을 색에 맞게 sw/sb 보관 줄 0번부터 15번까지 차례로.
           보관 줄 기록에 말이 있으면 실제로 비웠는지 물어봄(y = 기록 지우고 0번부터).
    3      태스크 3(setup): 보관 줄의 모든 말을 종류를 판별해 시작 칸으로.
    l      지금 상태 보기(판 위 말, 인계 자리, 보관 줄 기록)
    c R    종류 보정: 인계 자리에 그 종류 말(K Q R B N P)을 세워 두고 입력(태스크 3 전에 종류마다 1~2번)
    s      보관 줄 기록 보기 / 's empty' = 모두 비었다고 기록(손으로 치운 뒤)
           's w 3 b 0' = 흰 sw0~2 차 있음·주황 비움 / 's w 0,1,5' = 흰은 그 번호만 차 있음(말하지 않은 색은 그대로)
           's scan' = 손목 카메라로 보관 줄 32자리를 훑어 기록을 실제대로(약 2분)
           태스크 1·2는 말을 든 채 놓을 자리 위에 와서 손목으로 비었는지 보고, 차 있으면 다음 자리로
    w      손목 카메라 '빈손' 기준 사진: 집게를 비우고 입력(d4·e4 위에서 집게를 닫고 찍음, 처음 한 번·조명 바뀌면)
    w e2   손목 확인 시험: e2 말을 집어 손목 점수를 보여 주고 제자리에 놓음(빈손 점수보다 확실히 커야 함)
           손목 기준 사진이 있으면 모든 태스크에서 집은 직후 손목으로 쥐었는지 확인(빈손이면 놓으러 가지 않고 다시 집기).
    e      빈 자리 기준 사진 다시 찍기(보관·인계 자리를 모두 비우고; 삼각대를 옮겼을 때)
           판도 비어 있으면 '빈 판이 맞습니까(y)'에 y → 빈 판 사진도 새로 저장(흰 말 받침 찾기용)

입력을 계속 기다립니다. 끄기: 입력 대기 중 Ctrl+C (대기 자세로 돌아간 뒤 종료).
동작 중 Ctrl+C: 그 태스크만 멈추고(말을 들고 있으면 들어 올린 채) 대기 자세로 돌아와 다시 입력을 기다립니다.
각 태스크 기록: outputs/real/task_<태스크>_<시각>/log.json + 사진.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from chessbot import real_tasks as T  # noqa: E402
from chessbot.env import LOOK_DEG  # noqa: E402
from chessbot.real_io import RealConfig, RealRobot, RemoteCamera, real_look_deg, real_look_grip_pct  # noqa: E402
from chessbot.taught import HAND, N_SLOTS, SPOTS, TaughtPlanner, is_square, load_taught  # noqa: E402
from chessbot.wrist_check import REF_SQUARES, WristGripChecker, ref_path  # noqa: E402
from chessbot.hover_servo import HoverServo  # noqa: E402
from taught_pick import Runner  # noqa: E402

NAMES = {"1": "sort", "2": "clear", "3": "setup"}


def show_storage() -> None:
    st = T.load_state()
    for c, name in (("w", "sw 흰  "), ("b", "sb 주황")):
        print(f"  {name}: " + " ".join("■" if v else "·" for v in st[c]) + f"  ({sum(v is not None for v in st[c])}개)")


def parse_storage(words: list[str], st: dict) -> dict | None:
    """보관 줄 상태 입력 해석. 'w 3 b 0' / 'w3 b0' = 색마다 0번부터 그 개수만큼 차 있음,
    'w 0,1,5' = 그 번호만 차 있음, 'empty' = 모두 비움. 말하지 않은 색은 st 그대로. 잘못된 입력이면 None."""
    toks = " ".join(words).lower().replace("sw", "w").replace("sb", "b").split()
    if toks == ["empty"]:
        return {"w": [None] * N_SLOTS, "b": [None] * N_SLOTS}
    out = {c: list(st[c]) for c in ("w", "b")}
    i = 0
    while i < len(toks):
        t = toks[i]
        if t[0] not in "wb":
            return None
        c, val = t[0], t[1:]
        if not val:
            if i + 1 >= len(toks):
                return None
            i += 1
            val = toks[i]
        try:
            if "," in val:
                idx = {int(x) for x in val.split(",") if x}
            else:
                idx = set(range(int(val)))
        except ValueError:
            return None
        if any(k < 0 or k >= N_SLOTS for k in idx):
            return None
        out[c] = ["?" if k in idx else None for k in range(N_SLOTS)]
        i += 1
    return out


def print_summary(s: dict) -> None:
    keys = [k for k in s if k not in ("results", "board_before", "board_after")]
    print("\n결과: " + ("성공" if s.get("success") else "실패"))
    for k in keys:
        if k not in ("task", "success"):
            print(f"  {k}: {s[k]}")
    for r in s.get("results", []):
        print("   ", r)


def calibrate(tasks: T.RealTasks, kind: str, color: str | None) -> None:
    m, _ = tasks.measure_hand(n=5)
    if not m.present:
        print(f"  인계 자리에 말이 보이지 않습니다(사진: {tasks.out_dir})")
        return
    col = color or m.color
    d = json.loads(T.KINDS_FILE.read_text(encoding="utf-8")) if T.KINDS_FILE.exists() else {}
    e = d.setdefault(col, {}).setdefault(kind, {"samples": []})
    e["samples"].append([round(m.height_mm, 1), round(m.width_mm, 1)])
    arr = np.array(e["samples"], float)
    e.update(h=round(float(arr[:, 0].mean()), 1), w=round(float(arr[:, 1].mean()), 1),
             h_sd=round(float(arr[:, 0].std()), 2), w_sd=round(float(arr[:, 1].std()), 2))
    T.KINDS_FILE.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  {col} {kind}: 높이 {m.height_mm:.1f} mm, 폭 {m.width_mm:.1f} mm (누적 {len(arr)}번)")
    print("  종류별 평균 높이:", {k: v["h"] for k, v in sorted(d[col].items(), key=lambda kv: kv[1]["h"])})


def wrist_calibrate(run, wrist) -> None:
    """빈손으로 집게를 닫고 기준 칸 위(들어 올린 높이 = 집은 직후와 같은 곳)에서 손목 사진을 찍어 둠."""
    for sq in REF_SQUARES:
        run.go_hover(sq)
        run.grip(run.a.close, 0.8)
        time.sleep(0.8)
        frames = [wrist.grab() for _ in range(3)]
        img = np.median(np.stack(frames), axis=0).astype(np.uint8)
        cv2.imwrite(str(ref_path(sq)), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print(f"  손목 빈손 기준 저장: {ref_path(sq)}")
    chk = WristGripChecker()
    if not T.REAL_DIR.joinpath("wrist_grip.json").exists():
        chk.save_cfg()
    res = chk.check(wrist.grab())
    cv2.imwrite(str(T.REAL_DIR / "wrist_grip_roi.png"), cv2.cvtColor(chk.draw(wrist.grab(), res), cv2.COLOR_RGB2BGR))
    print(f"  지금(빈손) 점수 {res.score:.2f} (기준 {chk.frac}). 노란 사각형이 집게 끝에 있는지 확인: "
          f"{T.REAL_DIR / 'wrist_grip_roi.png'}")


def wrist_test(tasks: T.RealTasks, sq: str) -> None:
    run = tasks.run
    run.pick(sq)
    g = tasks.wrist_held(f"test_{sq}")
    run.place(sq)
    if g is None:
        print("  손목 기준 사진이 없습니다: 먼저 'w'")
    else:
        print(f"  {sq} 집은 뒤 손목 점수 {g.score:.2f} → {'쥠' if g.held else '빈손'} (기준 {tasks.grip_checker.frac}, "
              f"사진: {tasks.out_dir})")


def look(tasks: T.RealTasks, data: dict) -> None:
    v = tasks.snap("look")
    print("  판 위:", v.on_board() or "없음")
    s = tasks.see(v, HAND)
    print(f"  인계 자리: {'있음 ' + (s.color or '') + f' 높이 {s.height_mm:.0f} mm' if s.present else '비어 있음'}")
    show_storage()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lift", type=float, default=0.08)
    ap.add_argument("--open", type=float, default=20.0)
    ap.add_argument("--open-offboard", type=float, default=35.0, help="보관·인계 자리에서 집을 때 벌림(판 칸은 --open)")
    ap.add_argument("--release", type=float, default=None, help="놓을 때 집게 벌림(기본 = --open, 판 위와 같게)")
    ap.add_argument("--close", type=float, default=0.0)
    ap.add_argument("--speed", type=float, default=0.025)
    ap.add_argument("--joint-speed", type=float, default=20.0)
    ap.add_argument("--check-dz", type=float, default=0.01)
    ap.add_argument("--grasp-dz", type=float, default=0.0)
    ap.add_argument("--wait", type=float, default=120.0, help="태스크 1: 말이 놓이길 기다리는 시간(초)")
    ap.add_argument("--kind-height", action="store_true",
                    help="태스크 3 종류 판별을 키·굵기 보정값으로(기본 = 사진을 Claude에 물음, ant auth login 필요)")
    ap.add_argument("--look-offset", action="store_true",
                    help="방법 A: 대기 자세 손목 사진으로 받침이 칸 가운데서 벗어난 만큼 옮겨 집음(칸 위 손목 맞춤 대신)")
    a = ap.parse_args()

    cfg = RealConfig.load()
    data = load_taught()
    missing = [s for s in SPOTS if s not in data["squares"]]
    if missing:
        raise SystemExit(f"기록 안 된 자리: {' '.join(missing)}\n  python scripts/teach_squares.py --spots all")
    if not T.EMPTY_FILE.exists():
        print("빈 자리 기준 사진이 없습니다. 보관·인계 자리를 비우고 'e'를 먼저 입력하세요.")

    tri = RemoteCamera(cfg.tripod_url)
    try:
        wrist = RemoteCamera(cfg.wrist_url)
    except OSError as exc:
        wrist = None
        print(f"손목 카메라 없음({cfg.wrist_url}: {exc}): 손목 확인 없이 진행")
    robot = RealRobot(cfg)
    run = Runner(robot, TaughtPlanner(data, robot.adapter, cfg.joint_offsets_deg), a)
    if wrist is not None:
        run.servo, run.wrist = HoverServo.load(), wrist  # 집기 직전 손목으로 실제 기물 위치에 맞춤
    look_loc = None
    if a.look_offset and wrist is not None:
        from taught_pick import make_look_locator
        look_loc, extra_cam = make_look_locator(cfg, data)
        extra_cam.close()  # 손목 카메라는 위에서 연 것을 씀
        # 판 칸은 방법 A(대기 사진 오프셋)만. 칸 위 손목 맞춤(B)은 끔: 2026-12-04 수직으로 바꾼 칸은 B의 빈 칸 비교 사진이
        # 예전 자세라 f3에서 18 mm 엉뚱하게 옮김. 보관 칸은 파란 띠 맞춤(strip_servo)
        run.board_servo = False
    try:
        robot.move_slowly(np.array([*np.radians(real_look_deg()), run.g]), deg_per_s=12)
        run.q = robot.read_q()[:5]
        if real_look_grip_pct() is not None:
            run.grip(real_look_grip_pct(), 0.5)  # 손목 카메라 시야를 집게가 가리지 않게
        print(__doc__.split("입력:")[1].split("각 태스크")[0])
        if wrist is not None:
            print("손목 확인:", "켬" if WristGripChecker().ready else "꺼짐(빈손 기준 사진 없음: 'w')")
            print("집기 전 손목 맞춤:", "켬" if run.servo else "꺼짐(scripts/hover_servo_cal.py empty → star)")
        if T.KINDS_FILE.exists():
            k = json.loads(T.KINDS_FILE.read_text(encoding="utf-8"))
            print("종류 보정됨:", {c: sorted(v) for c, v in k.items()}, "(--kind-height일 때만 씀)")
        print("태스크 3 종류 판별:", "키·굵기 보정값" if a.kind_height else "사진을 Claude에 물음(VLM)")
        while True:
            try:
                line = input("\n태스크 번호(1/2/3, l, c, s, e, q) > ").strip().split()
            except EOFError:
                break
            if not line:
                continue
            cmd, rest = line[0].lower(), line[1:]
            if cmd == "q":
                break
            if cmd == "s" and rest and rest[0] == "scan":
                if wrist is None or run.servo is None:
                    print("  손목 카메라·맞춤 보정(hover_servo.json)이 있어야 합니다")
                    continue
                tasks = T.RealTasks(run, tri, data, "scan", wrist=wrist)
                tasks.scan_storage()
                run.go_look()
                show_storage()
                continue
            if cmd == "s":
                if rest:
                    new = parse_storage(rest, T.load_state())
                    if new is None:
                        print("  예: s empty / s w 3 b 0 / s w 0,1,5")
                        continue
                    T.save_state(new)
                show_storage()
                continue
            name = NAMES.get(cmd, {"l": "look", "c": "calibrate", "e": "empty", "w": "wrist"}.get(cmd))
            if name is None:
                print("  1 / 2 / 3 / l / c 종류 / s / e / w [칸]   (끄기: Ctrl+C)")
                continue
            try:
                if name == "wrist" and wrist is None:
                    print("  손목 카메라가 연결되지 않았습니다(windows_camera_server.py --port 8766)")
                    continue
                if name == "wrist" and not rest:
                    input("  집게가 비어 있는지 확인하고 Enter > ")
                    wrist_calibrate(run, wrist)
                    run.go_look()
                    continue
                tasks = T.RealTasks(run, tri, data, name, wrist=wrist)
                tasks.look_locator = look_loc
                if name == "wrist":
                    if not is_square(rest[0]):
                        print("  예: w e2  (판 위 말이 있는 칸)")
                        continue
                    wrist_test(tasks, rest[0])
                elif name not in ("empty", "look") and tasks.empty is None:
                    print("  빈 자리 기준 사진이 없습니다: 보관·인계 자리를 비우고 'e'")
                    continue
                if name == "sort":
                    n = int(rest[0]) if rest else 1
                    print_summary(tasks.task_sort(n, wait_s=a.wait))
                elif name == "clear":
                    # 보관 줄에 실제로 말이 있는 자리를 사람이 맞춰 줌(로봇은 자기가 놓은 것만 기록하므로)
                    while True:
                        show_storage()
                        ans = input("  보관 줄이 이대로면 Enter / 모두 비었으면 y / 직접: w 3 b 0 (흰 0~2번 차 있음) "
                                    "· w 0,1,5 (그 번호만) > ").strip()
                        if not ans:
                            break
                        new = parse_storage(["empty"] if ans.lower() == "y" else ans.split(), T.load_state())
                        if new is None:
                            print("  입력을 못 알아들음. 예: y / w 3 b 0 / w 0,1,5 b 2")
                            continue
                        T.save_state(new)
                    tasks.state = T.load_state()
                    print_summary(tasks.task_clear(wait_enter=False))
                elif name == "setup":
                    tasks.kind_mode = "height" if a.kind_height else "vlm"
                    if a.kind_height and not T.KINDS_FILE.exists():
                        print("  종류 보정값이 없습니다: 말을 인계 자리에 세우고 'c R' 처럼 입력")
                        continue
                    print_summary(tasks.task_setup())
                elif name == "look":
                    look(tasks, data)
                elif name == "empty":
                    v = tasks.save_empty()
                    print(f"  빈 자리 기준 사진 저장: {T.EMPTY_FILE}")
                    seen = v.on_board()
                    ans = input(f"  판 위 인식: {seen or '없음'}. 판이 정말 비어 있으면 y → 빈 판 사진도 저장 > ").strip().lower()
                    if ans == "y" and not seen:
                        tasks.save_board_empty(v)
                        print(f"  빈 판 사진 저장: {T.BOARD_EMPTY_FILE}")
                    elif ans == "y":
                        print("  인식에 말이 보여 빈 판 사진은 저장하지 않았습니다(판을 비우고 다시 'e')")
                    look(tasks, data)
                elif name == "calibrate":
                    if not rest or rest[0].upper() not in T.KINDS:
                        print("  예: c R  (K Q R B N P)")
                        continue
                    calibrate(tasks, rest[0].upper(), None)
                run.go_look()
                print(f"  기록: {tasks.out_dir}")
            except KeyboardInterrupt:
                print("\n  중단: 들어 올린 뒤 대기 자세로")
                run.escape()
            except Exception as exc:  # 한 태스크가 실패해도 프로그램은 계속
                print(f"\n  오류: {exc}")
                try:
                    run.escape()
                except Exception as exc2:
                    print(f"  복귀 중 오류: {exc2}")
    except KeyboardInterrupt:
        print()
    finally:
        try:
            run.go_look()
        except BaseException:
            pass
        tri.close()
        if wrist is not None:
            wrist.close()
        robot.close()
        print("끝")


if __name__ == "__main__":
    main()
