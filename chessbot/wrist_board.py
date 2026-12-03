"""손목 카메라로 판 위 기물 칸 찾기(대기 자세 = config/look_pose.json에서 위에서 내려다본 사진).

대기 자세는 매번 같은 관절값으로 돌아가므로 손목 사진도 거의 같은 시점입니다. 그래서
1. 보정(한 번, 판이 빌 때): 빈 판 사진에서 안쪽 꼭짓점 49개를 찾아 판 좌표(u, v) ↔ 사진(x, y) 대응을
   3차 다항식으로 맞춥니다(광각 렌즈라 가장자리가 휘어 평면 변환 하나로는 어긋남).
   빈 판 사진도 같이 저장(outputs/real/wrist_board_empty.png, wrist_board.json).
2. 인식: 지금 사진과 빈 판 사진의 차이(Lab)로 전경 덩어리를 찾고, 덩어리에서 '카메라 바로 아래 점(nadir)'에
   가장 가까운 끝 = 받침 가장자리로 봅니다(위에서 보면 키 큰 기물은 nadir에서 멀어지는 쪽으로 기울어 보임).
   그 끝에서 받침 반지름만큼 nadir 반대쪽으로 옮긴 곳이 받침 중심, 그 칸이 기물 칸.
   색: 덩어리 화소의 채도(주황 = 채도 높음).
판 방향(2026-12-04 대기 자세): 사진 아래쪽 = 1랭크(로봇 쪽), 사진 왼쪽 = a파일.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import cv2
import numpy as np

from chessbot.real_io import REAL_DIR

FILES = "abcdefgh"
CAL_FILE = REAL_DIR / "wrist_board.json"
EMPTY_FILE = REAL_DIR / "wrist_board_empty.png"
RANK1_AT_BOTTOM = True
FILE_A_AT_LEFT = True
BASE_R_SQ = 0.36  # 받침 반지름(칸 단위)
D_AB, D_L = 10.0, 18.0  # 빈 판과 다른 화소: 색 차이(Lab ab) 또는 밝아짐(L). 그림자는 어두워지기만 해서 뺌
MIN_AREA = 120
SAT_ORANGE = 100


def _poly_terms(p: np.ndarray) -> np.ndarray:
    x, y = p[:, 0], p[:, 1]
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y, x ** 3, x * x * y, x * y * y, y ** 3], 1)


@dataclass
class WristBoard:
    A: np.ndarray  # (10, 2): uv → xy 다항식 계수
    B: np.ndarray  # (10, 2): xy → uv (정규화된 xy 기준)
    size: tuple[int, int]  # (w, h)
    nadir_xy: np.ndarray  # 사진에서 카메라 바로 아래로 보는 점(근사: 사진 가운데)

    def to_img(self, uv) -> np.ndarray:
        return _poly_terms(np.asarray(uv, float).reshape(-1, 2)) @ self.A

    def to_board(self, xy) -> np.ndarray:
        w, h = self.size
        p = np.asarray(xy, float).reshape(-1, 2) / np.array([w, h])
        return _poly_terms(p) @ self.B

    @classmethod
    def fit(cls, corners_xy: np.ndarray, size: tuple[int, int]) -> "WristBoard":
        """corners_xy: (7, 7, 2) [rank 경계 1..7][file 경계 1..7] 순서의 사진 좌표."""
        uv = np.array([[u, v] for v in range(1, 8) for u in range(1, 8)], float)
        xy = np.array([corners_xy[v - 1, u - 1] for v in range(1, 8) for u in range(1, 8)], float)
        A, *_ = np.linalg.lstsq(_poly_terms(uv), xy, rcond=None)
        # 역변환은 판 바깥 조금까지(-0.5~8.5) 촘촘히 만든 점으로 맞춤
        g = np.linspace(-0.5, 8.5, 37)
        uu, vv = np.meshgrid(g, g)
        uv_d = np.stack([uu.ravel(), vv.ravel()], 1)
        xy_d = _poly_terms(uv_d) @ A
        w, h = size
        B, *_ = np.linalg.lstsq(_poly_terms(xy_d / np.array([w, h])), uv_d, rcond=None)
        return cls(A, B, size, np.array([w / 2, h / 2], float))

    def fit_error_px(self, corners_xy: np.ndarray) -> float:
        uv = np.array([[u, v] for v in range(1, 8) for u in range(1, 8)], float)
        xy = np.array([corners_xy[v - 1, u - 1] for v in range(1, 8) for u in range(1, 8)], float)
        return float(np.sqrt(np.mean(np.sum((self.to_img(uv) - xy) ** 2, 1))))

    def save(self) -> None:
        CAL_FILE.write_text(json.dumps({"A": self.A.tolist(), "B": self.B.tolist(), "size": list(self.size),
                                        "nadir_xy": self.nadir_xy.tolist()}, indent=1), encoding="utf-8")

    @classmethod
    def load(cls) -> "WristBoard | None":
        if not CAL_FILE.exists():
            return None
        d = json.loads(CAL_FILE.read_text(encoding="utf-8"))
        return cls(np.array(d["A"]), np.array(d["B"]), tuple(d["size"]), np.array(d["nadir_xy"]))


def find_corners(rgb: np.ndarray) -> np.ndarray | None:
    """안쪽 꼭짓점 49개 → (7, 7, 2) [rank 경계][file 경계]. 못 찾으면 None."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    E, L, N = cv2.CALIB_CB_EXHAUSTIVE, cv2.CALIB_CB_LARGER, cv2.CALIB_CB_NORMALIZE_IMAGE
    for flags in (E | N, E, E | L | N):
        ok, c = cv2.findChessboardCornersSB(g, (7, 7), flags=flags)
        if ok and c is not None and len(c) == 49:
            break
    else:
        return None
    G = c.reshape(7, 7, 2).astype(np.float64)
    if abs((G[6, 0] - G[0, 0])[1]) < abs((G[0, 6] - G[0, 0])[1]):
        G = G.transpose(1, 0, 2)
    if G[6, :, 1].mean() < G[0, :, 1].mean():
        G = G[::-1]
    if G[:, 6, 0].mean() < G[:, 0, 0].mean():
        G = G[:, ::-1]
    # G[row, col]: row 0 = 사진 위, col 0 = 사진 왼쪽
    C = np.zeros((7, 7, 2))
    for row in range(7):
        for col in range(7):
            v = (7 - row) if RANK1_AT_BOTTOM else (row + 1)
            u = (col + 1) if FILE_A_AT_LEFT else (7 - col)
            C[v - 1, u - 1] = G[row, col]
    return C


@dataclass
class WristPiece:
    square: str
    color: str
    uv: np.ndarray
    area: int
    off_center: float


def detect(rgb: np.ndarray, wb: WristBoard, empty: np.ndarray) -> tuple[list[WristPiece], np.ndarray]:
    h, w = rgb.shape[:2]
    blur = cv2.GaussianBlur(rgb, (5, 5), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab0 = cv2.cvtColor(cv2.GaussianBlur(empty, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
    dL = lab[..., 0] - lab0[..., 0]
    dab = np.linalg.norm(lab[..., 1:] - lab0[..., 1:], axis=2)
    ys, xs = np.mgrid[0:h, 0:w]
    uv = wb.to_board(np.stack([xs.ravel(), ys.ravel()], 1)).reshape(h, w, 2)
    inside = (uv[..., 0] > -0.6) & (uv[..., 0] < 8.6) & (uv[..., 1] > -0.6) & (uv[..., 1] < 8.6)
    fg = (((dab > D_AB) | (dL > D_L)) & inside).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    hsv = cv2.cvtColor(blur, cv2.COLOR_RGB2HSV)
    n, lab_img, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    nadir_uv = wb.to_board(wb.nadir_xy)[0]
    out = []
    for k in range(1, n):
        area = int(stats[k, cv2.CC_STAT_AREA])
        if area < MIN_AREA:
            continue
        py, px = np.nonzero(lab_img == k)
        r = np.hypot(px - wb.nadir_xy[0], py - wb.nadir_xy[1])
        near = r <= np.percentile(r, 8)  # nadir에 가장 가까운 끝(받침 가장자리)
        e_uv = wb.to_board(np.stack([px[near].mean(), py[near].mean()])[None])[0]
        d = e_uv - nadir_uv
        nd = np.linalg.norm(d)
        if nd < 0.5:  # 거의 바로 아래: 덩어리 중심을 받침 중심으로
            c_uv = wb.to_board(np.stack([px.mean(), py.mean()])[None])[0]
        else:
            c_uv = e_uv + d / nd * BASE_R_SQ
        if not (-0.5 <= c_uv[0] <= 8.5 and -0.5 <= c_uv[1] <= 8.5):
            continue
        fi, ri = int(np.clip(np.floor(c_uv[0]), 0, 7)), int(np.clip(np.floor(c_uv[1]), 0, 7))
        sat = hsv[py, px, 1]
        color = "b" if float(np.mean(sat > SAT_ORANGE)) > 0.25 else "w"
        off = float(np.hypot(c_uv[0] - fi - 0.5, c_uv[1] - ri - 0.5))
        out.append(WristPiece(FILES[fi] + str(ri + 1), color, c_uv, area, off))
    best: dict[str, WristPiece] = {}
    for p in out:
        if p.square not in best or p.area > best[p.square].area:
            best[p.square] = p
    return sorted(best.values(), key=lambda p: (p.square[1], p.square[0])), fg


def draw(rgb: np.ndarray, wb: WristBoard, pieces: list[WristPiece], fg: np.ndarray | None = None) -> np.ndarray:
    img = rgb.copy()
    if fg is not None:
        img[fg > 0] = (0.5 * img[fg > 0] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
    for u in range(9):  # 판 칸 경계(다항식 대응 확인용)
        pts = wb.to_img(np.stack([np.full(33, u), np.linspace(0, 8, 33)], 1)).astype(np.int32)
        cv2.polylines(img, [pts], False, (0, 200, 255), 1)
        pts = wb.to_img(np.stack([np.linspace(0, 8, 33), np.full(33, u)], 1)).astype(np.int32)
        cv2.polylines(img, [pts], False, (0, 200, 255), 1)
    for p in pieces:
        x, y = wb.to_img(p.uv)[0]
        cv2.circle(img, (int(x), int(y)), 4, (0, 255, 0), -1)
        cv2.putText(img, f"{p.square}{p.color}", (int(x) + 5, int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    return img
