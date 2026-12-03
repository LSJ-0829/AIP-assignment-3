"""손목 카메라로 집기 직전 위치 미세 조정(영상 기반 서보).

손목 카메라(그리퍼에 고정)는 손끝을 아래로 향한 채 기물 위에 멈추고 집게를 넓게 벌리면, 바로 아래 기물의 머리를
두 집게 사이로 봅니다. 손에 고정된 카메라라서 '손끝 축이 기물 머리 위 STANDOFF에 정확히 있을 때 머리가 보이는 곳'
(목표 픽셀 p_star)은 어느 칸에서나 같습니다. 그래서
  1) 보정(scripts/wrist_servo_cal.py): 빈 칸 위에 멈춘 손 바로 아래에 사람이 폰을 정확히 놓으면 p_star를 기록하고,
     손을 손 좌표계 x·y로 1 cm씩 움직여 '손 1 m 이동 → 머리 픽셀 이동'(J, 2x2)을 잽니다.
  2) 집을 때: 같은 높이·벌림으로 멈춰 사진에서 머리(원)를 찾고, 가장 가까운 원과 p_star의 차이 e로 손을
     d = J^-1 e 만큼(손 좌표계) 옮깁니다. 2~3번 되풀이한 위치를 그 기물의 위치로 씁니다.
머리 찾기: 흑백 사진에서 허프 원 검출(흰 기물은 밝은 칸과 색이 같아 색으로 못 가름, 둥근 머리 윤곽으로 찾음).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STANDOFF = 0.045  # 손끝(TCP) 높이 = 기물 머리 꼭대기 + 4.5 cm
OPEN_HALF = 0.024  # 보는 동안 집게 벌림(TCP 높이 안쪽 면 간격 절반, 정책 단위) = 가장 넓게
SERVO_FILE = Path(__file__).resolve().parents[1] / "outputs" / "real" / "wrist_servo.json"


HEAD_R_PX = (10, 24)  # 보는 높이(머리 + 4.5 cm)에서 머리 원 반지름(px). 목·받침의 작은 원은 빼고 머리만


def detect_heads(rgb: np.ndarray, r_px: tuple[int, int] = HEAD_R_PX) -> np.ndarray:
    """기물 머리 후보 원 (N, 3) = (u, v, r)."""
    import cv2
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 1.5)
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=20, param1=80, param2=20, minRadius=r_px[0],
                         maxRadius=r_px[1])
    return np.zeros((0, 3)) if c is None else c[0]


def nearest_head(rgb: np.ndarray, p: np.ndarray, max_px: float = 110.0) -> np.ndarray | None:
    """p에 가장 가까운 기물의 기준 원(받침/머리). 한 기물에서 원이 여러 개 잡히면 받침(r>=17) 및 위쪽(v가 작음)을 우선합니다."""
    c = detect_heads(rgb)
    if len(c) == 0:
        return None
    d = np.linalg.norm(c[:, :2] - p, axis=1)
    k = int(np.argmin(d))
    if d[k] > max_px:
        return None
    group = c[np.linalg.norm(c[:, :2] - c[k, :2], axis=1) < 55]
    bases = group[group[:, 2] >= 17.0]
    pool = bases if len(bases) else group
    return pool[int(np.argmin(pool[:, 1])), :2]


def track_or_detect(rgb: np.ndarray, prev_img: np.ndarray | None, prev_p: np.ndarray | None,
                    p_star: np.ndarray, p_pred: np.ndarray | None = None, max_px: float = 110.0) -> np.ndarray | None:
    """이전 프레임 조각 추적(track_patch)을 우선해 반복 중 받침↔머리 원 사이 튐을 막고, 실패 시 원 검출로 찾습니다."""
    if prev_img is not None and prev_p is not None:
        p_tr = track_patch(prev_img, prev_p, rgb, half=26, search=110)
        if p_tr is not None:
            ref = p_pred if p_pred is not None else p_star
            if float(np.linalg.norm(p_tr - ref)) < max_px:
                return p_tr
    return nearest_head(rgb, p_pred if p_pred is not None else p_star, max_px=max_px)


@dataclass
class WristServo:
    """pitch(도)마다 목표 픽셀과 J. 손목 카메라는 손에 고정이라 roll과는 무관하고, 손끝이 기울면(pitch) 손끝 바로 아래
    점이 손 축에서 벗어나 보이는 곳이 달라지므로 pitch별로 잽니다."""

    cal: dict  # {pitch_deg: {"p_star": [u, v], "J": [[..],[..]]}}
    tol_px: float = 5.0
    iters: int = 3
    max_step: float = 0.020  # 한 번에 고치는 최대 거리(m)

    def for_pitch(self, pitch_rad: float) -> tuple[np.ndarray, np.ndarray]:
        import math
        k = min(self.cal, key=lambda pd: abs(float(pd) - math.degrees(pitch_rad)))
        c = self.cal[k]
        return np.array(c["p_star"], float), np.array(c["J"], float)

    def correction_tool(self, p: np.ndarray, pitch_rad: float) -> np.ndarray:
        """머리 픽셀 p → 손 좌표계 (dx, dy) 이동량(m)."""
        p_star, J = self.for_pitch(pitch_rad)
        d = np.linalg.solve(J, p_star - p)
        n = np.linalg.norm(d)
        return d * (self.max_step / n) if n > self.max_step else d

    def save(self, path: Path = SERVO_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"cal": self.cal, "tol_px": self.tol_px, "standoff": STANDOFF,
                                    "open_half": OPEN_HALF}, indent=1))

    @classmethod
    def load(cls, path: Path = SERVO_FILE) -> WristServo | None:
        if not Path(path).exists():
            return None
        d = json.loads(Path(path).read_text())
        return cls({str(k): v for k, v in d["cal"].items()}, d.get("tol_px", 5.0))


def track_patch(img0: np.ndarray, p0: np.ndarray, img1: np.ndarray, half: int = 30, search: int = 110) -> np.ndarray | None:
    """img0의 p0 둘레 조각을 img1에서 찾아 옮겨 간 픽셀(보정 때 손을 조금 움직인 뒤 같은 기물 따라가기)."""
    import cv2
    u, v = int(round(p0[0])), int(round(p0[1]))
    h, w = img0.shape[:2]
    if not (half <= u < w - half and half <= v < h - half):
        return None
    tpl = cv2.cvtColor(img0[v - half:v + half, u - half:u + half], cv2.COLOR_RGB2GRAY)
    x0, y0 = max(0, u - search), max(0, v - search)
    win = cv2.cvtColor(img1[y0:min(h, v + search), x0:min(w, u + search)], cv2.COLOR_RGB2GRAY)
    r = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(r)
    if score < 0.6:
        return None
    return np.array([x0 + loc[0] + half, y0 + loc[1] + half], float)
