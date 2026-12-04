"""삼각대로 파란 보관 띠 칸 좌표 계산 확인(1단계). 로봇은 움직이지 않음.

    python scripts/strip_slots_test.py
결과 그림: outputs/real/strip_slots.png (칸 번호와 가운데 점, 노란 점 = 가르친 보관 자리 위치)
출력: 칸마다 로봇 좌표(mm)와 가르친 자세 손끝과의 차이
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chessbot import board_vision as V  # noqa: E402
from chessbot import real_tasks as T  # noqa: E402
from chessbot import strip_slots as S  # noqa: E402
from chessbot.real_io import REAL_DIR, RealConfig, RemoteCamera  # noqa: E402
from chessbot.taught import STORAGE, load_taught  # noqa: E402


def main() -> None:
    cfg = RealConfig.load()
    cam = RemoteCamera(cfg.tripod_url)
    rgb = cam.grab()
    cam.close()
    data = load_taught()

    class NoCam:
        def grab(self):
            raise RuntimeError

    t = T.RealTasks(SimpleNamespace(where=None, go_look=lambda: None), NoCam(), data, "strip_test")
    shutil.rmtree(t.out_dir)
    bv = V.find_board(rgb) or t.board_empty[1]
    pose = V.camera_pose(bv)
    taught_px = {s: pose.project(t.spot_base(s) + T.SPOT_BIAS)[0] for s in STORAGE["w"] + STORAGE["b"]
                 if s in data["squares"]}
    res = S.compute_slots(rgb, bv, t.M, taught_px, spot_bias=T.SPOT_BIAS)
    img = rgb.copy()
    for s in res["strips"]:
        cv2.polylines(img, [s.corners.astype(np.int32)], True, (255, 0, 0), 2)
        cv2.circle(img, tuple(s.corners[0].astype(int)), 5, (255, 0, 255), -1)  # 0번 모서리(카메라쪽-판쪽)
    if "w" not in res:
        print("파란 띠를 두 개 찾지 못함:", [s.area for s in res["strips"]])
    else:
        for col in ("w", "b"):
            print(f"{'흰 sw' if col == 'w' else '주황 sb'}:  번호  로봇 x, y (mm)   가르친 손끝과 차이 (mm)")
            for idx, c in enumerate(res[col]):
                name = STORAGE[col][idx]
                x, y = c["px"]
                cv2.circle(img, (int(x), int(y)), 3, (0, 255, 0), -1)
                cv2.putText(img, str(idx), (int(x) + 4, int(y) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                            (0, 255, 0) if col == "w" else (255, 128, 0), 1)
                line = f"  {name:5s} {c['robot'][0] * 1000:7.1f} {c['robot'][1] * 1000:7.1f}"
                if name in data["squares"]:
                    tip = np.array(data["squares"][name]["tip_mm"][:2])
                    line += f"   {np.round(c['robot'] * 1000 - tip, 1)}"
                    tx, ty = taught_px[name]
                    cv2.circle(img, (int(tx), int(ty)), 2, (255, 255, 0), -1)
                print(line)
    out = REAL_DIR / "strip_slots.png"
    cv2.imwrite(str(out), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print("그림:", out)


if __name__ == "__main__":
    main()
