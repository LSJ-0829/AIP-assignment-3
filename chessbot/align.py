"""같은 자리에서 찍은 손목 사진 두 장을 판 평면 기준으로 맞추기(2026-12-04).

가르친 관절값으로 같은 자리에 가도 어느 방향에서 왔는지에 따라 손이 조금 다르게 멈춰(기어 유격·처짐),
손목 사진이 미리 찍어 둔 기준(빈 판·빈 칸) 사진과 수십 px 어긋납니다. 판은 평면이라 두 사진은 호모그래피 하나로
맞출 수 있으므로
  1) 나뭇결(되풀이 없는 무늬) ORB 특징점 매칭 + RANSAC으로 대략,
  2) ECC(밝기 정합)로 정밀하게
맞춥니다. 집게(카메라에 고정, 판 위가 아님)처럼 아주 어두운 곳은 빼고 맞춥니다.
"""

from __future__ import annotations

import cv2
import numpy as np

SCALE = 0.5  # 맞출 때 줄이는 비율(속도)


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def plane_mask(a: np.ndarray, b: np.ndarray, dark: int = 45) -> np.ndarray:
    """두 사진 모두 아주 어두운 곳(집게·작업대 그림자)은 빼는 마스크(uint8 0/255)."""
    m = ~((_gray(a) < dark) & (_gray(b) < dark))
    m = cv2.erode(m.astype(np.uint8) * 255, np.ones((7, 7), np.uint8))
    return m


def homography(cur: np.ndarray, ref: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """cur 좌표 → ref 좌표 호모그래피 W와 ECC 상관값(1에 가까울수록 잘 맞음, 실패 시 W=단위행렬, 0)."""
    if mask is None:
        mask = plane_mask(cur, ref)
    g1 = cv2.resize(_gray(cur), None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    g0 = cv2.resize(_gray(ref), None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    ms = cv2.resize(mask, (g1.shape[1], g1.shape[0]), interpolation=cv2.INTER_NEAREST)
    W = np.eye(3, dtype=np.float32)
    # 1) 특징점으로 대략(판 칸 무늬는 되풀이라 한 칸 밀려 맞을 수 있어 나뭇결 특징점으로 먼저)
    orb = cv2.ORB_create(3000, fastThreshold=7)
    k1, d1 = orb.detectAndCompute(g1, ms)
    k0, d0 = orb.detectAndCompute(g0, ms)
    if d1 is not None and d0 is not None and len(k1) > 30 and len(k0) > 30:
        mt = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d0)
        if len(mt) >= 25:
            p1 = np.float32([k1[m.queryIdx].pt for m in mt])
            p0 = np.float32([k0[m.trainIdx].pt for m in mt])
            H, inl = cv2.findHomography(p1, p0, cv2.RANSAC, 3.0)
            if H is not None and inl is not None and int(inl.sum()) >= 20:
                W = np.linalg.inv(H).astype(np.float32)  # ECC 초기값은 ref → cur
    # 2) ECC로 정밀하게
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
    try:
        cc, W = cv2.findTransformECC(g0, g1, W, cv2.MOTION_HOMOGRAPHY, crit, ms, 5)
    except cv2.error:
        cc = 0.0
    S = np.diag([SCALE, SCALE, 1.0])
    # W는 g0(ref) 좌표 → g1(cur) 좌표로 표본을 가져오는 변환(ECC 정의) → 원래 크기로
    W_full = np.linalg.inv(S) @ W.astype(np.float64) @ S
    # 반환은 cur → ref
    return np.linalg.inv(W_full), float(cc)


def warp_ref_to_cur(ref: np.ndarray, cur_to_ref: np.ndarray, shape) -> tuple[np.ndarray, np.ndarray]:
    """ref를 cur 좌표에 맞춘 사진과 그 사진이 유효한 곳(0/1)."""
    h, w = shape[:2]
    out = cv2.warpPerspective(ref, cur_to_ref, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    valid = cv2.warpPerspective(np.ones(ref.shape[:2], np.uint8), cur_to_ref, (w, h),
                                flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    return out, valid


def warp_cur_to_ref(cur: np.ndarray, cur_to_ref: np.ndarray, shape) -> tuple[np.ndarray, np.ndarray]:
    """cur를 ref 좌표에 맞춘 사진과 유효한 곳."""
    h, w = shape[:2]
    out = cv2.warpPerspective(cur, cur_to_ref, (w, h), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.ones(cur.shape[:2], np.uint8), cur_to_ref, (w, h), flags=cv2.INTER_NEAREST)
    return out, valid
