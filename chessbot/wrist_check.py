"""손목 카메라로 '집었는지' 확인(실물, 가르친 자세 Runner용).

손목 카메라는 그리퍼에 고정이라 집게 끝은 사진에서 늘 같은 곳(ROI)에 보입니다. 빈손으로 집게를 닫으면 두 집게가
맞닿아 그 부분이 매번 거의 같게 보이고, 기물을 쥐면 기물 몸통이 집게 사이를 채우고 집게도 벌어져 달라집니다.
그래서 '빈손으로 닫은 집게' 기준 사진과 ROI 안 차이로 판단합니다(기하 보정·학습 없음).

  보정: chess_tidy 'w' → 빈손으로 d4(어두운 칸)·e4(밝은 칸) 위에서 집게를 닫고 기준 사진 저장
        (집게 사이로 보이는 판 색이 달라도 맞게 기준 두 장 중 더 비슷한 쪽과 비교)
  시험: chess_tidy 'w e2' → e2 말을 집어 점수를 보여 주고 다시 놓음(빈손 점수와 비교해 GRIP_FRAC를 정함)
ROI가 집게 끝에 맞는지는 저장되는 wrist_*.png의 노란 사각형으로 확인하고, 다르면 wrist_grip.json의 roi를 고칩니다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import cv2
import numpy as np

from chessbot.real_io import REAL_DIR

CFG_FILE = REAL_DIR / "wrist_grip.json"
REF_SQUARES = ("d4", "e4")  # 어두운 칸 / 밝은 칸
# 집게 끝 영역(사진 폭·높이 비율 x0, y0, x1, y1). 기본값은 wrist.wrist_has_piece의 320x240 기준 142..178, 170..238
DEFAULT_ROI = (0.44, 0.71, 0.56, 0.99)
DIFF_T = 25.0  # Lab 거리: 이보다 다르면 바뀐 화소
GRIP_FRAC = 0.25  # ROI 중 바뀐 화소 비율이 이보다 크면 쥐고 있음


def ref_path(sq: str):
    return REAL_DIR / f"wrist_grip_empty_{sq}.png"


@dataclass
class GripCheck:
    held: bool
    score: float  # ROI 중 기준(빈손)과 다른 화소 비율(기준 여러 장 중 가장 작은 값)


class WristGripChecker:
    def __init__(self):
        d = json.loads(CFG_FILE.read_text(encoding="utf-8")) if CFG_FILE.exists() else {}
        self.roi = tuple(d.get("roi", DEFAULT_ROI))
        self.diff_t = float(d.get("diff_t", DIFF_T))
        self.frac = float(d.get("grip_frac", GRIP_FRAC))
        self.refs = []
        for sq in REF_SQUARES:
            p = ref_path(sq)
            if p.exists():
                self.refs.append(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB))

    @property
    def ready(self) -> bool:
        return bool(self.refs)

    def save_cfg(self) -> None:
        CFG_FILE.write_text(json.dumps({"roi": list(self.roi), "diff_t": self.diff_t, "grip_frac": self.frac},
                                       indent=1), encoding="utf-8")

    def _box(self, shape) -> tuple[int, int, int, int]:
        h, w = shape[:2]
        x0, y0, x1, y1 = self.roi
        return int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)

    def _lab(self, rgb: np.ndarray) -> np.ndarray:
        x0, y0, x1, y1 = self._box(rgb.shape)
        lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.float32)[y0:y1, x0:x1]
        lab[..., 0] -= lab[..., 0].mean()  # 노출(밝기) 차이는 빼고 비교
        return lab

    def check(self, rgb: np.ndarray) -> GripCheck:
        cur = self._lab(rgb)
        scores = []
        for ref in self.refs:
            if ref.shape != rgb.shape:
                ref = cv2.resize(ref, (rgb.shape[1], rgb.shape[0]))
            d = np.linalg.norm(cur - self._lab(ref), axis=2)
            scores.append(float((d > self.diff_t).mean()))
        s = min(scores) if scores else float("nan")
        return GripCheck(held=bool(s > self.frac), score=s)

    def draw(self, rgb: np.ndarray, res: GripCheck | None = None) -> np.ndarray:
        img = rgb.copy()
        x0, y0, x1, y1 = self._box(rgb.shape)
        cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 0), 1)
        if res is not None:
            cv2.putText(img, f"{'HELD' if res.held else 'EMPTY'} {res.score:.2f}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0) if res.held else (255, 0, 0), 2)
        return img
