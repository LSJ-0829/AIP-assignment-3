"""기록한 64칸 자세 전수 조사: 폰 하나를 a1 → b1 → ... → h1 → a2 → ... → h8 순서로 한 칸씩 옮깁니다.

    conda activate lerobot
    cd code
    python scripts/survey_squares.py                     # 폰을 a1에 두고 시작, h8까지
    python scripts/survey_squares.py --start c3          # 폰이 c3에 있을 때 거기서부터 이어서
    python scripts/survey_squares.py --start a1 --end h1 # 1랭크만
    python scripts/survey_squares.py --no-camera         # 사진 확인 없이 옮기기만(빠름)
    python scripts/survey_squares.py --pause             # 한 칸 놓을 때마다 Enter 기다림(눈으로 확인)

놓을 때마다 대기 자세로 가서 삼각대 사진으로 폰이 어느 칸에, 칸 중심에서 얼마나(mm) 벗어나 놓였는지 기록합니다.
결과: outputs/real/survey_<시각>/result.csv, result.json, 칸마다 사진.
멈추기: Ctrl+C, 또는 다른 창에서 `touch outputs/real/STOP` (지금 칸을 놓고 대기 자세에서 멈춤).
폰을 놓쳐 어디에도 안 보이면 멈춥니다. 다른 칸에 놓였으면 기록하고, 다음 집기는 실제로 놓인 칸에서 합니다.
"""

from __future__ import annotations

import argparse
import csv
import json
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from chessbot import board_vision as V  # noqa: E402
from chessbot.env import LOOK_DEG  # noqa: E402
from chessbot.real_io import REAL_DIR, RealConfig, RealRobot, RemoteCamera  # noqa: E402
from chessbot.scene import LAYOUT  # noqa: E402
from chessbot.taught import ORDER, TaughtPlanner, load_taught  # noqa: E402
from taught_pick import Runner  # noqa: E402

STOP = REAL_DIR / "STOP"


def save_png(path: Path, rgb: np.ndarray) -> None:
    import cv2
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def snap(cam: RemoteCamera, out_dir: Path, tag: str) -> list[V.PieceSeen] | None:
    time.sleep(0.8)
    rgb = cam.grab()
    bv = V.find_board(rgb)
    if bv is None:
        save_png(out_dir / f"{tag}_noboard.png", rgb)
        return None
    pieces, fg = V.detect(rgb, bv)
    save_png(out_dir / f"{tag}.png", V.draw(rgb, bv, pieces, fg))
    return pieces


def offset_mm(p: V.PieceSeen, sq: str) -> tuple[float, float]:
    """목표 칸 중심에서 받침 중심까지(파일 방향 mm, 랭크 방향 mm). 파일 +: h쪽, 랭크 +: 8랭크 쪽."""
    f, r = "abcdefgh".index(sq[0]), int(sq[1]) - 1
    return ((p.uv[0] - (f + 0.5)) * LAYOUT.square_y * 1000, (p.uv[1] - (r + 0.5)) * LAYOUT.square_x * 1000)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="a1", help="폰이 지금 놓인 칸")
    ap.add_argument("--end", default="h8")
    ap.add_argument("--no-camera", action="store_true")
    ap.add_argument("--pause", action="store_true")
    ap.add_argument("--lift", type=float, default=0.08)
    ap.add_argument("--open", type=float, default=20.0)
    ap.add_argument("--close", type=float, default=0.0)
    ap.add_argument("--speed", type=float, default=0.025)
    ap.add_argument("--joint-speed", type=float, default=20.0)
    ap.add_argument("--check-dz", type=float, default=0.01)
    ap.add_argument("--grasp-dz", type=float, default=0.0)
    a = ap.parse_args()
    start, end = a.start.lower(), a.end.lower()
    seq = ORDER[ORDER.index(start): ORDER.index(end) + 1]
    if len(seq) < 2:
        raise SystemExit("--start 가 --end 보다 앞이어야 합니다")

    cfg = RealConfig.load()
    data = load_taught()
    missing = [s for s in seq if s not in data["squares"]]
    if missing:
        raise SystemExit(f"기록 안 된 칸: {' '.join(missing)}")
    out_dir = REAL_DIR / f"survey_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    STOP.unlink(missing_ok=True)
    cam = None if a.no_camera else RemoteCamera(cfg.tripod_url)

    def _on_sigterm(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_sigterm)
    robot = RealRobot(cfg)
    run = Runner(robot, TaughtPlanner(data, robot.adapter, cfg.joint_offsets_deg), a)
    rows: list[dict] = []
    fields = ["step", "from", "to", "seen", "result", "off_file_mm", "off_rank_mm", "off_mm", "grip_value", "time_s"]

    def write_results():
        with open(out_dir / "result.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        (out_dir / "result.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    ok = False
    t_all = time.monotonic()
    try:
        robot.move_slowly(np.array([*np.radians(LOOK_DEG), run.g]), deg_per_s=12)
        run.q = robot.read_q()[:5]
        cur = start
        if cam is not None:
            seen = snap(cam, out_dir, f"00_{start}_start")
            if seen is not None:
                print("시작 인식:", " ".join(p.square for p in seen) or "없음")
                if seen and not any(p.square == start for p in seen):
                    print(f"주의: {start}에 폰이 안 보입니다. 보이는 칸: {[p.square for p in seen]}")
        print(f"결과 폴더: {out_dir}")
        print(f"{'단계':>4} {'집음':>4} → {'목표':>4}  {'인식':>4}  {'판정':<6} {'파일mm':>7} {'랭크mm':>7}  그리퍼")
        for k, target in enumerate(seq[1:], 1):
            if STOP.exists():
                print("STOP 파일: 멈춤")
                break
            t0 = time.monotonic()
            run.move(cur, target)
            grip_val = run.last_grip
            row = {"step": k, "from": cur, "to": target, "seen": "", "result": "", "off_file_mm": "",
                   "off_rank_mm": "", "off_mm": "", "grip_value": round(grip_val, 1)}
            if cam is not None:
                run.go_look()
                seen = snap(cam, out_dir, f"{k:02d}_{target}")
                if seen is None:
                    row["result"] = "판못찾음"
                elif not seen:
                    row["result"] = "안보임"
                else:
                    near = min(seen, key=lambda p: np.hypot(*offset_mm(p, target)))
                    of, orr = offset_mm(near, target)
                    row.update(seen=near.square, off_file_mm=round(of, 1), off_rank_mm=round(orr, 1),
                               off_mm=round(float(np.hypot(of, orr)), 1),
                               result="OK" if near.square == target and np.hypot(of, orr) <= 7.0
                               else ("벗어남" if near.square == target else "다른칸"))
            row["time_s"] = round(time.monotonic() - t0, 1)
            rows.append(row)
            write_results()
            print(f"{k:4d} {cur:>4} → {target:>4}  {row['seen']:>4}  {row['result']:<6} {str(row['off_file_mm']):>7} "
                  f"{str(row['off_rank_mm']):>7}  {row['grip_value']}", flush=True)
            if row["result"] == "안보임":
                print("폰이 판 위에 보이지 않습니다(놓침?). 멈춥니다.")
                break
            # 다음 집기는 실제로 놓인 칸에서(다른 칸에 놓였으면 그 칸 자세로 집음)
            cur = row["seen"] if row["seen"] else target
            if a.pause:
                input("  Enter → 다음 칸 ")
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
        write_results()
        if cam is not None:
            cam.close()
        robot.close()
    good = sum(r["result"] == "OK" for r in rows)
    print(f"\n{len(rows)}번 옮김, OK {good}  ({(time.monotonic() - t_all) / 60:.1f}분)  결과: {out_dir / 'result.csv'}")
    bad = [f"{r['to']}({r['result']} {r['off_mm']}mm)" for r in rows if r["result"] not in ("OK", "")]
    if bad:
        print("확인할 칸:", " ".join(bad))
        print("다시 기록: python scripts/reteach_squares.py " + " ".join(r["to"] for r in rows if r["result"] not in ("OK", "")))


if __name__ == "__main__":
    main()
