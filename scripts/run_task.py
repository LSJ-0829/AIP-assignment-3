"""실물 태스크 실행: 1 sort / 2 clear / 3 setup, 그리고 준비 명령.

    conda activate lerobot
    cd code
    # Windows 카메라 서버(삼각대 = DirectShow 2번, 손목 = MSMF 2번; 번호는 바뀔 수 있음):
    #   python scripts/windows_camera_server.py --index 2 --port 8765
    #   python scripts/windows_camera_server.py --backend msmf --index 2 --port 8766

    python scripts/run_task.py empty                   # 보관·인계 자리를 모두 비우고 기준 사진 저장(삼각대를 옮기면 다시)
    python scripts/run_task.py look                    # 사진 한 장: 판 위 기물 + 인계·보관 자리 상태(로봇은 대기 자세로)
    python scripts/run_task.py storage show            # 보관 자리 기록 보기
    python scripts/run_task.py storage empty           # 보관 자리를 모두 비었다고 기록(실제로 비운 뒤)
    python scripts/run_task.py storage set w 3 b 2     # 흰 0~2번, 주황 0~1번 자리에 기물이 있다고 기록
    python scripts/run_task.py calibrate P --color b   # 종류 보정: 그 종류 기물을 인계 자리에 세우고 실행(종류마다 2~3번)

    python scripts/run_task.py sort --count 6          # 태스크 1: 인계 자리에 놓이는 기물 6개 정리
    python scripts/run_task.py clear                   # 태스크 2: Enter('게임 끝') 후 판 위 기물을 보관 줄로
    python scripts/run_task.py setup                   # 태스크 3: 보관 줄 기물을 종류 판별해 시작 칸으로
    python scripts/run_task.py setup --colors b --max 4   # 주황만, 4개만(빠른 시험)

결과: outputs/real/task_<태스크>_<시각>/log.json (단계별 기록·성공 판정) + 단계별 사진.
멈추기: Ctrl+C, 또는 다른 창에서 touch outputs/real/STOP (지금 동작을 마치고 멈춤).
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from chessbot import real_tasks as T  # noqa: E402
from chessbot.env import LOOK_DEG  # noqa: E402
from chessbot.real_io import RealConfig, RealRobot, RemoteCamera  # noqa: E402
from chessbot.taught import HAND, N_SLOTS, SPOTS, STORAGE, TaughtPlanner, load_taught  # noqa: E402
from taught_pick import Runner  # noqa: E402


def cmd_storage(args: list[str]) -> None:
    st = T.load_state()
    if not args or args[0] == "show":
        pass
    elif args[0] == "empty":
        st = {"w": [None] * N_SLOTS, "b": [None] * N_SLOTS}
    elif args[0] == "set":
        it = iter(args[1:])
        for c, n in zip(it, it):
            st[c] = ["?" if i < int(n) else None for i in range(N_SLOTS)]
    elif args[0] == "fill":
        st = {"w": ["?"] * N_SLOTS, "b": ["?"] * N_SLOTS}
    else:
        raise SystemExit("storage show | empty | set w <개수> b <개수> | fill")
    T.save_state(st)
    for c, name in (("w", "흰"), ("b", "주황")):
        print(f"{name}: " + " ".join("■" if v else "·" for v in st[c]) + f"  ({sum(v is not None for v in st[c])}개)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["empty", "look", "storage", "calibrate", "sort", "clear", "setup"])
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--count", type=int, default=6, help="sort: 인계받을 기물 수")
    ap.add_argument("--no-wait", action="store_true", help="clear: Enter('게임 끝')를 기다리지 않음")
    ap.add_argument("--colors", default="wb", help="setup: 옮길 색(w, b, wb)")
    ap.add_argument("--max", type=int, default=None, help="setup: 옮길 최대 개수")
    ap.add_argument("--color", choices=["w", "b"], default=None, help="calibrate: 기물 색")
    # 동작값(taught_pick과 같음)
    ap.add_argument("--lift", type=float, default=0.08)
    ap.add_argument("--open", type=float, default=20.0)
    ap.add_argument("--release", type=float, default=None,
                    help="놓을 때 집게 벌림(기본 = --open: 판 위·보관 자리 모두 조금만 벌림, 2026-12-03 사용자 지정)")
    ap.add_argument("--close", type=float, default=0.0)
    ap.add_argument("--speed", type=float, default=0.025)
    ap.add_argument("--joint-speed", type=float, default=20.0)
    ap.add_argument("--check-dz", type=float, default=0.01)
    ap.add_argument("--grasp-dz", type=float, default=0.0)
    a = ap.parse_args()

    if a.cmd == "storage":
        return cmd_storage(a.rest)

    cfg = RealConfig.load()
    data = load_taught()
    need = {"sort": [HAND] + STORAGE["w"] + STORAGE["b"], "clear": STORAGE["w"] + STORAGE["b"],
            "setup": [HAND] + STORAGE["w"] + STORAGE["b"], "calibrate": [HAND], "look": [], "empty": []}[a.cmd]
    missing = [s for s in need if s not in data["squares"]]
    if missing:
        raise SystemExit(f"기록 안 된 자리 {len(missing)}개: {' '.join(missing[:8])}{' ...' if len(missing) > 8 else ''}\n"
                         "  python scripts/teach_squares.py --spots all")

    def _on_sigterm(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_sigterm)
    tri = RemoteCamera(cfg.tripod_url)
    robot = RealRobot(cfg)
    run = Runner(robot, TaughtPlanner(data, robot.adapter, cfg.joint_offsets_deg), a)
    tasks = T.RealTasks(run, tri, data, a.cmd)
    ok = False
    try:
        robot.move_slowly(np.array([*np.radians(LOOK_DEG), run.g]), deg_per_s=12)
        run.q = robot.read_q()[:5]
        if a.cmd == "empty":
            tasks.save_empty()
            print(f"빈 자리 기준 사진 저장: {T.EMPTY_FILE}")
            a.cmd = "look"
        elif a.cmd != "look" and tasks.empty is None:
            raise SystemExit("빈 자리 기준 사진이 없습니다: python scripts/run_task.py empty")
        if a.cmd == "look":
            v = tasks.snap("look")
            print("판 위:", v.on_board() or "없음")
            for name in [HAND] + [s for s in SPOTS if s != HAND]:
                if name in data["squares"]:
                    s = tasks.see(v, name)
                    if s.present or name == HAND:
                        print(f"  {name}: {'있음' if s.present else '없음'} {s.color or ''} 높이 {s.height_mm:.0f} mm "
                              f"폭 {s.width_mm:.0f} mm (채움 {s.fill:.2f})")
            print(f"사진: {tasks.out_dir}")
        elif a.cmd == "calibrate":
            if not a.rest or a.rest[0].upper() not in T.KINDS:
                raise SystemExit("calibrate <K|Q|R|B|N|P> --color <w|b>")
            kind = a.rest[0].upper()
            m, raw = tasks.measure_hand(n=5)
            if not m.present:
                raise SystemExit(f"인계 자리에 기물이 보이지 않습니다(사진: {tasks.out_dir})")
            col = a.color or m.color
            d = json.loads(T.KINDS_FILE.read_text(encoding="utf-8")) if T.KINDS_FILE.exists() else {}
            e = d.setdefault(col, {}).setdefault(kind, {"samples": []})
            e["samples"].append([round(m.height_mm, 1), round(m.width_mm, 1)])
            arr = np.array(e["samples"], float)
            e.update(h=round(float(arr[:, 0].mean()), 1), w=round(float(arr[:, 1].mean()), 1),
                     h_sd=round(float(arr[:, 0].std()), 2), w_sd=round(float(arr[:, 1].std()), 2))
            T.KINDS_FILE.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{col} {kind}: 높이 {m.height_mm:.1f} mm, 폭 {m.width_mm:.1f} mm  (누적 {len(arr)}번, "
                  f"평균 높이 {e['h']} mm)  → {T.KINDS_FILE}")
            print("  종류별 평균:", {k: v["h"] for k, v in sorted(d[col].items(), key=lambda kv: kv[1]["h"])})
        elif a.cmd == "sort":
            print(json.dumps(tasks.task_sort(a.count), ensure_ascii=False, indent=1))
        elif a.cmd == "clear":
            print(json.dumps(tasks.task_clear(wait_enter=not a.no_wait), ensure_ascii=False, indent=1))
        elif a.cmd == "setup":
            print(json.dumps(tasks.task_setup(colors=tuple(a.colors), max_pieces=a.max), ensure_ascii=False, indent=1))
        run.go_look()
        ok = True
    except KeyboardInterrupt:
        print("\n중단: 들어 올린 뒤 대기 자세로 돌아갑니다")
    finally:
        if not ok:
            try:
                run.escape()
            except BaseException as exc:
                print(f"복귀 중 오류: {exc}")
        tasks.log.save()
        tri.close()
        robot.close()
        print(f"기록: {tasks.out_dir}")


if __name__ == "__main__":
    main()
