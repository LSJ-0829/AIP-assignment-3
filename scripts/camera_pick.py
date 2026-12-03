"""삼각대 카메라로 판 위 기물의 칸을 찾아, 가르친 칸 자세로 집어 목표 칸에 놓습니다.

    conda activate lerobot
    cd code
    # Windows에서 먼저: python scripts/windows_camera_server.py --index 2 --port 8765   (삼각대 C270, 번호는 바뀔 수 있음)
    python scripts/camera_pick.py --see                 # 대기 자세에서 사진 찍어 인식만(outputs/real/camera_pick_*.png)
    python scripts/camera_pick.py --to a1               # 판 위 기물(하나)을 찾아 a1로
    python scripts/camera_pick.py --to a1 --color b     # 주황(b) 기물만 / --color w 흰 기물만
    python scripts/camera_pick.py --to a1 --from e5     # 인식 결과 중 e5를 골라서

순서: 대기 자세 → 사진 → 판(7x7 꼭짓점) 찾기 → 기물 칸·색 판별 → 집기(taught_pick과 같은 동작) → 대기 자세 →
다시 사진으로 목표 칸에 기물이 있는지 확인(성공 판정).
"""

from __future__ import annotations

import argparse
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
from chessbot.taught import TaughtPlanner, load_taught  # noqa: E402
from taught_pick import Runner  # noqa: E402


def save_png(path: Path, rgb: np.ndarray) -> None:
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def look_and_detect(cam: RemoteCamera, tag: str) -> tuple[list[V.PieceSeen], Path]:
    time.sleep(0.8)  # 팔이 멈추고 노출이 안정될 때까지
    rgb = cam.grab()
    stamp = datetime.now().strftime("%H%M%S")
    raw_path = REAL_DIR / f"camera_pick_{stamp}_{tag}_raw.png"
    save_png(raw_path, rgb)
    bv = V.find_board(rgb)
    if bv is None:
        raise SystemExit(f"사진에서 체스판(7x7 꼭짓점)을 찾지 못함: {raw_path}\n"
                         "  삼각대 카메라 번호(--index)·판이 화면 안에 다 들어오는지·팔이 판을 가리는지 확인")
    pieces, fg = V.detect(rgb, bv)
    out = REAL_DIR / f"camera_pick_{stamp}_{tag}.png"
    save_png(out, V.draw(rgb, bv, pieces, fg))
    return pieces, out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--to", default="a1")
    ap.add_argument("--from", dest="src", default=None, help="집을 칸(인식 결과 중에서)")
    ap.add_argument("--color", choices=["w", "b"], default=None)
    ap.add_argument("--see", action="store_true", help="인식만 하고 움직이지 않음(대기 자세로는 감)")
    # taught_pick.Runner 동작값
    ap.add_argument("--lift", type=float, default=0.08)
    ap.add_argument("--open", type=float, default=20.0)
    ap.add_argument("--close", type=float, default=0.0)
    ap.add_argument("--speed", type=float, default=0.025)
    ap.add_argument("--joint-speed", type=float, default=20.0)
    ap.add_argument("--check-dz", type=float, default=0.01)
    ap.add_argument("--grasp-dz", type=float, default=0.0)
    a = ap.parse_args()
    a.to = a.to.lower()

    cfg = RealConfig.load()
    data = load_taught()
    cam = RemoteCamera(cfg.tripod_url)

    def _on_sigterm(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_sigterm)
    robot = RealRobot(cfg)
    planner = TaughtPlanner(data, robot.adapter, cfg.joint_offsets_deg)
    run = Runner(robot, planner, a)
    ok = False
    try:
        print("대기 자세로 이동")
        robot.move_slowly(np.array([*np.radians(LOOK_DEG), run.g]), deg_per_s=12)
        run.q = robot.read_q()[:5]
        pieces, img = look_and_detect(cam, "before")
        print(f"인식 ({img}):")
        for p in pieces:
            print(f"  {p.square} {'주황' if p.color == 'b' else '흰'}  (칸 중심에서 {p.off_center:.2f}칸, 화소 {p.area})")
        if a.see:
            ok = True
            return
        cand = [p for p in pieces if p.square != a.to and (a.color is None or p.color == a.color)]
        if a.src:
            cand = [p for p in cand if p.square == a.src.lower()]
        if any(p.square == a.to for p in pieces):
            raise SystemExit(f"{a.to}에 이미 기물이 있습니다. 비우고 다시 실행하세요.")
        if not cand:
            raise SystemExit("옮길 기물을 찾지 못했습니다(인식 사진 확인).")
        if len(cand) > 1:
            print(f"후보 {len(cand)}개 → 첫 번째({cand[0].square})를 옮깁니다. 고르려면 --from 칸")
        src = cand[0].square
        for sq in (src, a.to):
            if not planner.has(sq):
                raise SystemExit(f"{sq} 칸 자세가 기록되어 있지 않습니다(scripts/teach_squares.py --squares {sq})")
        run.move(src, a.to)
        run.go_look()
        after, img2 = look_and_detect(cam, "after")
        got = [p for p in after if p.square == a.to]
        left = [p for p in after if p.square == src]
        print(f"확인 사진: {img2}")
        print(f"결과: {src} → {a.to}  " + ("성공" if got and not left else "실패")
              + f"  (목표 칸 기물 {'있음' if got else '없음'}, 원래 칸 {'남음' if left else '비었음'})")
        ok = True
    except KeyboardInterrupt:
        print("\n중단: 들어 올린 뒤 대기 자세로 돌아갑니다")
    finally:
        if not ok:
            try:
                run.escape()
            except BaseException as exc:
                print(f"복귀 중 오류: {exc}")
        cam.close()
        robot.close()


if __name__ == "__main__":
    main()
