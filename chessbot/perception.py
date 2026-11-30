"""상공 카메라(RGB-D) 인식: 기물의 위치, 색(흑/백), 종류.

실제 로봇과 같은 입력(보정된 고정 카메라 한 대)만 씁니다.
1. 깊이 영상의 모든 픽셀을 작업대 좌표 3차원 점으로 바꿉니다(카메라 내부·외부 보정값 = OverheadCameraModel).
2. 그 자리의 받침면(판 윗면, 타일 윗면, 작업대) 높이를 빼서 '받침면 위 높이'를 구하고, MIN_HEIGHT 이상인
   픽셀을 기물 후보로 묶습니다(연결 성분). 받침(5 mm)보다 높게 잘라 이웃 기물이 붙어 보이지 않게 합니다.
3. 성분마다 (기물 색은 흰색/주황색)
   - 위치: 기물 꼭대기(맨 위 3 mm) 점들의 평균 xy(옆면이 보이는 쪽으로 치우치지 않음)
   - 높이: 가장 높은 점의 받침면 위 높이 → 종류(기물 높이 표에서 가장 가까운 것)
   - 색: 위쪽 점들의 평균 색 채도 (R-B)/R가 COLOR_SPLIT보다 크면 주황(흑 진영), 아니면 흰색(백 진영)
4. 위치를 판 칸 / 보관 칸 / 인계 위치로 바꿉니다.

시뮬레이션에서는 종류를 '높이'로 가립니다(기물마다 4~5 mm 차이). 실제 팀 구현은 이미지 분류기(캡처 학습)를 쓸
계획이라, 이 모듈의 classify_kind만 바꾸면 됩니다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from chessbot.scene import COLORS, LAYOUT, PIECE_SPECS, ChessLayout

MIN_HEIGHT = 0.009  # 받침면 위 이 높이 이상을 기물로 봄(m)
MAX_HEIGHT = 0.065  # 이보다 높으면 로봇 팔(무시)
MIN_PIXELS = 25
TOP_CAP = 0.003  # 위치를 잴 때 쓰는 꼭대기 두께(m)
# 색: 기물은 흰색과 주황색. 밝기는 둘 다 높아서 채도((R-B)/R)로 가릅니다(흰 ~0.05, 주황 ~0.85).
COLOR_SPLIT = 0.35
# 로봇 받침이 보이는 영역(월드 xy): 여기 잡히는 성분은 기물이 아님
ROBOT_ZONE = ((-0.10, 0.105), (-0.085, 0.085))


@dataclass
class Detection:
    xy: np.ndarray
    height: float  # 받침면 위 높이(m)
    color: str  # "w" | "b"
    kind: str  # "K" "Q" "R" "B" "N" "P"
    place: str  # "sq:e4" | "slot:w3" | "handoff" | "table"
    surface: float  # 받침면 높이
    n_pixels: int = 0
    index: int | None = None  # 상태 기반(정답) 인식일 때 기물 번호


@dataclass
class OverheadCameraModel:
    """고정 상공 카메라의 보정값. 실제 로봇에서는 체커보드 보정으로 구합니다."""

    pos: np.ndarray
    x_axis: np.ndarray  # 영상 오른쪽 방향(월드)
    y_axis: np.ndarray  # 영상 위쪽 방향(월드)
    fovy_deg: float
    width: int
    height: int

    @classmethod
    def from_layout(cls, layout: ChessLayout = LAYOUT) -> OverheadCameraModel:
        w, h = layout.overhead_size
        return cls(np.array(layout.overhead_cam_pos, float), np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0]),
                   layout.overhead_fovy, w, h)

    @property
    def f(self) -> float:
        return (self.height / 2) / math.tan(math.radians(self.fovy_deg) / 2)

    def unproject(self, depth: np.ndarray) -> np.ndarray:
        """깊이 영상(H, W) → 월드 점(H, W, 3)."""
        h, w = depth.shape
        u = np.arange(w) + 0.5 - w / 2
        v = np.arange(h) + 0.5 - h / 2
        uu, vv = np.meshgrid(u, v)
        xc = uu / self.f * depth
        yc = -vv / self.f * depth
        z_axis = np.cross(self.x_axis, self.y_axis)
        return (self.pos + xc[..., None] * self.x_axis + yc[..., None] * self.y_axis
                - depth[..., None] * z_axis)

    def project(self, p: np.ndarray) -> tuple[float, float]:
        z_axis = np.cross(self.x_axis, self.y_axis)
        d = np.asarray(p, float) - self.pos
        depth = -d @ z_axis
        return (d @ self.x_axis / depth * self.f + self.width / 2, -(d @ self.y_axis) / depth * self.f + self.height / 2)


def surface_map(pts: np.ndarray, layout: ChessLayout) -> np.ndarray:
    """점마다 받침면 높이(판 윗면 / 타일 윗면 / 0)."""
    x, y = pts[..., 0], pts[..., 1]
    s = np.zeros(x.shape)
    half = layout.tile / 2
    for c in COLORS:
        for k in range(layout.n_slots):
            sx, sy = layout.slot_xy(c, k)
            s[(abs(x - sx) <= half) & (abs(y - sy) <= half)] = layout.tile_h
    hx, hy = layout.handoff_xy
    s[(abs(x - hx) <= half + 0.004) & (abs(y - hy) <= half + 0.004)] = layout.tile_h
    on = ((x >= layout.board_x[0]) & (x <= layout.board_x[1]) & (y >= layout.board_y[0]) & (y <= layout.board_y[1]))
    s[on] = layout.board_h
    return s


def classify_kind(height: float) -> str:
    """받침면 위 높이 → 가장 가까운 기물 종류."""
    return min(PIECE_SPECS, key=lambda k: abs(PIECE_SPECS[k].height - height))


def locate(xy: np.ndarray, layout: ChessLayout) -> str:
    x, y = float(xy[0]), float(xy[1])
    if layout.on_board(x, y):
        sq = layout.xy_to_square(x, y)
        return f"sq:{sq}" if sq else "board_edge"
    hx, hy = layout.handoff_xy
    if math.hypot(x - hx, y - hy) < 0.02:
        return "handoff"
    best, bd = None, 1e9
    for c in COLORS:
        for k in range(layout.n_slots):
            sx, sy = layout.slot_xy(c, k)
            d = math.hypot(x - sx, y - sy)
            if d < bd:
                best, bd = f"slot:{c}{k}", d
    if bd < layout.slot_pitch / 2:
        return best
    return "table"


def detect_pieces(rgb: np.ndarray, depth: np.ndarray, cam: OverheadCameraModel,
                  layout: ChessLayout = LAYOUT) -> list[Detection]:
    pts = cam.unproject(depth.astype(np.float64))
    surf = surface_map(pts, layout)
    hgt = pts[..., 2] - surf
    mask = (hgt > MIN_HEIGHT) & (hgt < MAX_HEIGHT + 0.03)
    labels, n = ndimage.label(mask)
    out: list[Detection] = []
    for lab in range(1, n + 1):
        sel = labels == lab
        cnt = int(sel.sum())
        if cnt < MIN_PIXELS:
            continue
        h = hgt[sel]
        top = float(h.max())
        if top > MAX_HEIGHT:
            continue  # 로봇 팔
        upper = sel & (hgt > top * 0.5)
        # 위치: 맨 위 3 mm 점(기물 꼭대기)의 평균. 옆면이 보이는 쪽으로 치우치지 않아 오차가 작습니다
        # (시뮬레이션 실측 최대 1.9 mm, 위쪽 절반 평균은 3.1 mm).
        cap = sel & (hgt > top - TOP_CAP)
        xy = pts[cap][:, :2].mean(axis=0)
        (x0, x1), (y0, y1) = ROBOT_ZONE
        if x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1:
            continue  # 로봇 받침
        col = rgb[upper].astype(np.float64).mean(axis=0)
        sat = (col[0] - col[2]) / max(col[0], 1.0)
        color = "b" if sat > COLOR_SPLIT else "w"  # 주황 = 흑 진영
        s = float(np.median(surf[sel]))
        out.append(Detection(xy=xy, height=top, color=color, kind=classify_kind(top), place=locate(xy, layout),
                             surface=s, n_pixels=cnt))
    return out


def detections_from_state(poses: np.ndarray, pieces: list[tuple[str, str, str]],
                          layout: ChessLayout = LAYOUT) -> list[Detection]:
    """상태 기반(정답) 인식: 기물 자세와 이미 아는 번호→(색, 종류)로 같은 형식의 목록을 만듭니다."""
    out = []
    for i, (_, c, k) in enumerate(pieces):
        p = poses[7 * i:7 * i + 3]
        if p[0] < -0.2 or p[2] < -0.05:
            continue  # 로봇 뒤 보관(태스크에 없는 기물) 또는 바닥
        xy = np.array(p[:2], float)
        surf = layout.surface_z(xy[0], xy[1])
        out.append(Detection(xy=xy, height=PIECE_SPECS[k].height, color=c, kind=k, place=locate(xy, layout),
                             surface=surf, index=i))
    return out
