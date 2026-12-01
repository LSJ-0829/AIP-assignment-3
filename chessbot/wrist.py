"""손목 카메라로 기물 종류 다시 보기(삼각대 카메라 분류가 애매할 때).

정책이 기물 바로 위(손끝을 아래로, 받침면 + WRIST_HOVER_H)로 손을 옮겨 손목 카메라 사진을 찍으면, 그 기물은
사진의 정해진 곳(WRIST_CROP 가운데)에 보입니다(카메라가 그리퍼에 고정). 그 부분을 잘라 선형 분류기
(perception.KindClassifier와 같은 능형 회귀)로 종류 점수를 내고, 삼각대 점수와 더해 다시 정합니다.

- 시뮬레이션: scripts/train_wrist_classifier.py가 무작위 장면에서 학습 → models/wrist_classifier.npz
- 실물: 손목 카메라 위치가 시뮬레이션과 다르면 WRIST_CROP을 실물 사진에 맞추고(scripts/real_setup.py wrist),
  같은 스크립트 구조로 실물 사진(시작 배치처럼 종류를 아는 상태에서 찍은 것)으로 다시 학습합니다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage

from chessbot.perception import KindClassifier

WRIST_HOVER_H = 0.08  # 손끝(TCP) 높이 = 받침면 + 8 cm (가장 큰 킹 4.8 cm 위)
# 잘라 낼 곳 (가운데 u, 가운데 v, 한 변 px) — 손목 카메라 320x240 기준, 손끝 아래 기물(받침~머리)이 들어감
WRIST_CROP = (160, 104, 96)
WRIST_FEAT = 32  # 잘라 낸 조각을 이 크기로 줄여 특징으로 씀
DEFAULT_WRIST_CLASSIFIER = Path(__file__).resolve().parents[1] / "models" / "wrist_classifier.npz"


def wrist_crop(rgb: np.ndarray, crop: tuple[int, int, int] = WRIST_CROP) -> np.ndarray:
    u, v, s = crop
    h, w = rgb.shape[:2]
    sy, sx = h / 240, w / 320  # 해상도가 달라도 같은 비율로
    u0, v0 = int((u - s / 2) * sx), int((v - s / 2) * sy)
    out = np.zeros((int(s * sy), int(s * sx), 3), np.uint8)
    y0, y1 = max(0, v0), min(h, v0 + out.shape[0])
    x0, x1 = max(0, u0), min(w, u0 + out.shape[1])
    out[y0 - v0:y1 - v0, x0 - u0:x1 - u0] = rgb[y0:y1, x0:x1]
    return out


def wrist_features(rgb: np.ndarray, crop: tuple[int, int, int] = WRIST_CROP) -> np.ndarray:
    """잘라 낸 조각 → 특징: 밝기 정규화한 흑백 32x32 + 경계 세기 + 채도(색이 다른 이웃과 구분)."""
    c = wrist_crop(rgb, crop).astype(np.float32) / 255.0
    z = (WRIST_FEAT / c.shape[0], WRIST_FEAT / c.shape[1])
    gray = ndimage.zoom(c.mean(-1), z, order=1)
    sat = ndimage.zoom((c.max(-1) - c.min(-1)), z, order=1)
    g = (gray - gray.mean()) / (gray.std() + 1e-3)
    gx, gy = np.gradient(g)
    return np.concatenate([g.ravel(), np.hypot(gx, gy).ravel(), sat.ravel()])


_CACHE: dict[str, KindClassifier] = {}


def default_wrist_classifier() -> KindClassifier | None:
    key = str(DEFAULT_WRIST_CLASSIFIER)
    if key not in _CACHE:
        if not DEFAULT_WRIST_CLASSIFIER.exists():
            return None
        _CACHE[key] = KindClassifier.load(DEFAULT_WRIST_CLASSIFIER)
    return _CACHE[key]
