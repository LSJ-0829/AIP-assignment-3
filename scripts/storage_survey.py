"""손목 카메라로 보관 줄을 따라가며 자리마다 말이 있는지·색·(선택) 종류 확인. 집지 않음.

    python scripts/storage_survey.py                 # sw0~15, sb0~15 위 8 cm에서 차례로 찍음
    python scripts/storage_survey.py --color b       # 주황 줄만
    python scripts/storage_survey.py --vlm           # 잘라 낸 사진을 Claude에 보내 있는지·종류까지(자리당 몇 초)
결과: outputs/real/storage_survey/<자리>.png(전체), <자리>_crop.png, 모아 보기 contact.png, result.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from chessbot.real_io import REAL_DIR, RealConfig, RealRobot, RemoteCamera, real_look_deg  # noqa: E402
from chessbot.taught import STORAGE, TaughtPlanner, load_taught  # noqa: E402
from taught_pick import Runner  # noqa: E402

OUT = REAL_DIR / "storage_survey"
# 칸 위 8 cm에서 집게 바로 아래 말이 보이는 곳(hover_servo 보정 90도 묶음, 2026-12-04): 이 둘레를 자름
CENTER = (279, 202)
HALF = 90  # px


def crop_center(rgb: np.ndarray) -> np.ndarray:
    x, y = CENTER
    return rgb[max(0, y - HALF):y + HALF, max(0, x - HALF):x + HALF].copy()


def orange_frac(crop: np.ndarray) -> float:
    hsv = cv2.cvtColor(cv2.GaussianBlur(crop, (5, 5), 0), cv2.COLOR_RGB2HSV)
    h, w = crop.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    near = np.hypot(xx - w / 2, yy - h / 2) < 45  # 가운데(받침 둘레)만
    return float(((hsv[..., 1] > 100) & (hsv[..., 2] > 50))[near].mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--color", choices=("w", "b", "both"), default="both")
    ap.add_argument("--vlm", action="store_true")
    ap.add_argument("--open", type=float, default=20.0)
    a = ap.parse_args()
    cfg = RealConfig.load()
    wrist = RemoteCamera(cfg.wrist_url)
    robot = RealRobot(cfg)
    run = Runner(robot, TaughtPlanner(load_taught(), robot.adapter, cfg.joint_offsets_deg),
                 SimpleNamespace(lift=0.08, open=a.open, release=None, close=0.0, speed=0.025, joint_speed=20.0,
                                 check_dz=0.01, grasp_dz=0.0))
    OUT.mkdir(parents=True, exist_ok=True)
    colors = ("w", "b") if a.color == "both" else (a.color,)
    spots = [s for c in colors for s in STORAGE[c] if run.pl.has(s)]
    result = {}
    tiles = []
    try:
        robot.move_slowly(np.array([*np.radians(real_look_deg()), run.g]), deg_per_s=12)
        run.q = robot.read_q()[:5]
        for sp in spots:
            run.dxy = (0.0, 0.0)
            run.go_hover(sp)
            run.grip(a.open, 0.4)
            time.sleep(0.5)
            fr = []
            for _ in range(3):
                fr.append(wrist.grab())
                time.sleep(0.1)
            rgb = np.median(np.stack(fr), axis=0).astype(np.uint8)
            crop = crop_center(rgb)
            cv2.imwrite(str(OUT / f"{sp}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(OUT / f"{sp}_crop.png"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
            r = {"orange_frac": round(orange_frac(crop), 3)}
            r["color_guess"] = "b" if r["orange_frac"] > 0.08 else "w?"
            line = f"  {sp:5s} 주황 비율 {r['orange_frac']:.2f} → {r['color_guess']}"
            if a.vlm:
                from chessbot import vlm_kind as VK
                big = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
                g = VK.classify([big], ["close-up from a camera on the robot gripper, looking down at the piece "
                                        "directly below (two dark gripper fingers may be visible at the bottom)"],
                                allow_none=True)
                r.update(kind=g.kind, color=g.color, confidence=g.confidence, reason=g.reason[:120])
                line += f" | VLM: {g.kind} {g.color} ({g.confidence})"
            print(line, flush=True)
            result[sp] = r
            t = cv2.resize(crop, (120, 120))
            cv2.putText(t, sp, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1)
            label = r.get("kind") or r["color_guess"]
            cv2.putText(t, str(label), (3, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            tiles.append(t)
            (OUT / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    except KeyboardInterrupt:
        print("\n중단")
    finally:
        if tiles:
            while len(tiles) % 8:
                tiles.append(np.zeros_like(tiles[0]))
            sheet = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
            cv2.imwrite(str(OUT / "contact.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
            print("모아 보기:", OUT / "contact.png")
        try:
            run.dxy = (0.0, 0.0)
            run.go_look()
        finally:
            wrist.close()
            robot.close()


if __name__ == "__main__":
    main()
