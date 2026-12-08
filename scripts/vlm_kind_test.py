"""VLM 종류 판별 시험. 로봇은 움직이지 않음.

    export ANTHROPIC_API_KEY=...        # 또는 ant auth login
    python scripts/vlm_kind_test.py outputs/real/task_calibrate_20261204_032003   # 저장된 보정 사진(인계 자리 말)으로
    python scripts/vlm_kind_test.py --live                                         # 지금 삼각대 사진의 인계 자리 말로
잘라 낸 사진: outputs/real/vlm_crop.png
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chessbot import board_vision as V  # noqa: E402
from chessbot import real_tasks as T  # noqa: E402
from chessbot import vlm_kind as VK  # noqa: E402
from chessbot.real_io import REAL_DIR, RealConfig, RemoteCamera  # noqa: E402
from chessbot.taught import HAND, load_taught  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", help="task_calibrate_* 폴더(그 안의 *_raw.png 첫 장)")
    ap.add_argument("--live", action="store_true")
    a = ap.parse_args()

    class NoCam:
        def grab(self):
            raise RuntimeError

    t = T.RealTasks(SimpleNamespace(where=None, go_look=lambda: None), NoCam(), load_taught(), "vlm_test")
    shutil.rmtree(t.out_dir)
    if a.live:
        cam = RemoteCamera(RealConfig.load().tripod_url)
        rgb = cam.grab()
        cam.close()
    else:
        raw = sorted(Path(a.folder).glob("*_raw.png"))[0]
        rgb = cv2.cvtColor(cv2.imread(str(raw)), cv2.COLOR_BGR2RGB)
    bv = V.find_board(rgb) or t.board_empty[1]
    pose = V.camera_pose(bv)
    base = t.spot_base(HAND) + T.SPOT_BIAS
    crop = VK.crop_around(rgb, pose, base)
    cv2.imwrite(str(REAL_DIR / "vlm_crop.png"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
    t0 = time.time()
    g = VK.classify([crop], ["side view from a fixed camera ~60 cm away (upscaled crop, blurry)"])
    print(f"판별: {g.kind} ({VK.KIND_NAMES.get(g.kind, '?')}), 색 {g.color}, 확신 {g.confidence}, "
          f"{time.time() - t0:.1f}초, 모델 {g.model}\n  이유: {g.reason}\n  사진: {REAL_DIR / 'vlm_crop.png'}")


if __name__ == "__main__":
    main()
