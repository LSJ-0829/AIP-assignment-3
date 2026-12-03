"""상공 카메라(RGB만) 인식: 기물의 위치, 색(흰/주황), 종류.

실제 로봇과 같은 입력만 씁니다: 고정 상공 RGB 카메라 한 대, 그 카메라의 보정값(OverheadCameraModel),
그리고 보정할 때 한 번 찍어 두는 '빈 작업대 사진'(기물 없이 팔을 관측 자세에 둔 사진, background).
깊이 카메라는 쓰지 않습니다.

1. 전경: 지금 사진과 빈 작업대 사진의 픽셀 차이(채널 최댓값) > DIFF_THRESHOLD → 열기·닫기·구멍 메우기.
2. 자리: 기물은 판 칸 64개, 보관 칸 32개, 인계 위치 1개 중 한 곳에 섭니다. 자리마다 그 받침면 높이의 평면으로
   투영했을 때 중심 6 mm 원 안이 절반 이상 전경이면 기물이 있다고 봅니다.
3. 위치: 위에서 보면 기물은 카메라 바로 아래 점(nadir)에서 멀어지는 쪽으로 기울어 보입니다. 받침 원의 nadir 쪽
   절반은 자기 몸통에 가려지지 않으므로, 받침 윗면 평면에서 가운데 줄 방향 폭 윤곽을 재어 폭이 받침만큼 넓어지는
   줄로 받침 원 중심을 구합니다(_base_center). 안쪽 이웃 기물의 기울어진 머리는 폭이 좁아 섞이지 않습니다.
4. 색: 중심 원 안 전경 픽셀의 평균 채도 (R-B)/R > COLOR_SPLIT이면 주황(흑 진영).
5. 종류: 기물 중심에서 nadir 반대 방향(기울어 보이는 방향)을 위로 둔 '펴 놓은' 조각(받침 윗면 평면 기준 1 mm 격자)을
   KindClassifier(선형 분류기)로 가립니다. 분류기는 scripts/train_kind_classifier.py가 시뮬레이션 사진으로 학습하며,
   실물에서는 같은 스크립트 구조로 실제 사진에 맞춰 다시 학습합니다(팀 계획의 '캡처 학습 분류기').
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from chessbot.scene import COLORS, KINDS, LAYOUT, PIECE_SPECS, ChessLayout, camera_axes

DIFF_THRESHOLD = 8  # 빈 작업대 사진과의 픽셀 차이(0~255)
LOCAL_GAIN_SIGMA = 0.0  # >0이면 이 폭(px)의 흐린 밝기 비로 조명 변화를 맞춤(실물 30, real_config.local_gain_sigma)
CORE_R = 0.006  # 자리 판정 중심 원 반지름(m)
SEARCH_R = 0.016  # 자리 중심에서 이 거리 안의 전경만 그 기물로 봄
BASE_TOP = 0.005  # 받침 높이(m): 위치를 받침 윗면 평면에서 잼
BASE_R = 0.009  # 받침 반지름(대표값)
SIDE_Z = BASE_TOP  # 양옆 띠 검사 높이(m). 실물은 받침이 테이퍼져 있어 2 mm 높이를 봄(real_config.apply_perception)
SIDE_T = (0.0062, 0.0076)  # 양옆 띠 가로 범위(m). 실물은 (0.0045, 0.0066)
# 색: 기물은 흰색과 주황색. 밝기는 둘 다 높아서 채도((R-B)/R)로 가릅니다(흰 ~0.05, 주황 ~0.85).
COLOR_SPLIT = 0.35
# 수직 평면 조각의 범위(m): 높이 h(받침 바닥 기준 -4 mm ~ +56 mm), 옆 방향 t
# 삼각대 카메라는 비스듬히 보므로 수직 평면으로 뽑아 원근 늘어짐 없이 기물 실제 높이를 같은 행에 맞춥니다.
PATCH_S = (-0.004, 0.056)
PATCH_T = (-0.0135, 0.0135)
PATCH_STEP = 0.0015
DEFAULT_CLASSIFIER = Path(__file__).resolve().parents[1] / "models" / "kind_classifier.npz"
# 하위 호환(이전 이름)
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
    kind_scores: np.ndarray | None = None  # 분류기 점수(KINDS 순서). 개수 제약 배정(assign_kinds_by_count)에 씀
    yaw: float | None = None  # 나이트 머리가 향한 방향(월드 각, rad). 집게 닫힘축을 여기에 직각으로 맞춤


@dataclass
class CameraModel:
    """고정 카메라(핀홀)의 보정값. 픽셀 좌표는 OpenCV와 같게 픽셀 중심이 정수입니다.

    시뮬레이션은 from_layout(배치에 적힌 카메라 그대로), 실물은 align_to_board(빈 판 사진을 22 x 26 cm 체스판에
    정렬)로 만듭니다. 카메라를 옮겨도 다시 정렬만 하면 됩니다.
    """

    pos: np.ndarray  # 카메라 중심(월드, m)
    x_axis: np.ndarray  # 영상 오른쪽 방향(월드 단위 벡터)
    y_axis: np.ndarray  # 영상 위쪽 방향(월드 단위 벡터)
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))  # OpenCV 왜곡 계수(0이면 왜곡 없음)

    @classmethod
    def from_axes(cls, pos, x_axis, y_axis, fovy_deg: float, width: int, height: int) -> CameraModel:
        f = (height / 2) / math.tan(math.radians(fovy_deg) / 2)
        return cls(np.asarray(pos, float), np.asarray(x_axis, float), np.asarray(y_axis, float), f, f,
                   width / 2 - 0.5, height / 2 - 0.5, width, height)

    @classmethod
    def from_layout(cls, layout: ChessLayout = LAYOUT) -> CameraModel:
        """배치에 적힌 카메라(시뮬레이션의 정답 카메라)."""
        xa, ya = camera_axes(layout.cam_pos, layout.cam_target)
        w, h = layout.cam_size
        return cls.from_axes(layout.cam_pos, xa, ya, layout.cam_fovy, w, h)

    @property
    def forward(self) -> np.ndarray:
        return np.cross(self.y_axis, self.x_axis)

    @property
    def f(self) -> float:  # 하위 호환
        return self.fx

    def project_many(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """월드 점들 (..., 3) → 픽셀 (u, v)."""
        d = np.asarray(pts, float) - self.pos
        depth = d @ self.forward
        return (d @ self.x_axis) / depth * self.fx + self.cx, -(d @ self.y_axis) / depth * self.fy + self.cy

    def project(self, p: np.ndarray) -> tuple[float, float]:
        u, v = self.project_many(np.asarray(p, float)[None])
        return float(u[0]), float(v[0])

    def plane_points(self, z: float) -> np.ndarray:
        """픽셀마다 시선이 높이 z 평면과 만나는 월드 xy (H, W, 2)."""
        uu, vv = np.meshgrid(np.arange(self.width, dtype=float), np.arange(self.height, dtype=float))
        d = ((uu - self.cx) / self.fx)[..., None] * self.x_axis - ((vv - self.cy) / self.fy)[..., None] * self.y_axis \
            + self.forward
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (z - self.pos[2]) / d[..., 2]
        t = np.where(t > 0, t, np.nan)  # 지평선 위(평면과 안 만나는 시선)
        return self.pos[:2] + t[..., None] * d[..., :2]

    def undistort(self, rgb: np.ndarray) -> np.ndarray:
        """렌즈 왜곡을 편 사진(왜곡 계수가 0이면 그대로). 인식에 넣기 전에 사진과 빈 작업대 사진 모두 적용합니다."""
        if not np.any(self.dist):
            return rgb
        import cv2
        K = np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]])
        return cv2.undistort(rgb, K, self.dist)

    # --- 저장·불러오기(실물 정렬 결과) ---
    def to_dict(self) -> dict:
        return {"pos": self.pos.tolist(), "x_axis": self.x_axis.tolist(), "y_axis": self.y_axis.tolist(),
                "fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy, "width": self.width,
                "height": self.height, "dist": np.asarray(self.dist).tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> CameraModel:
        return cls(np.array(d["pos"]), np.array(d["x_axis"]), np.array(d["y_axis"]), d["fx"], d["fy"], d["cx"],
                   d["cy"], int(d["width"]), int(d["height"]), np.array(d.get("dist", [0] * 5), float))

    def save(self, path: str | Path) -> None:
        import json
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> CameraModel:
        import json
        return cls.from_dict(json.loads(Path(path).read_text()))


OverheadCameraModel = CameraModel  # 하위 호환(이전 이름)


# ---------------------------------------------------------------------- 체스판 정렬(카메라 자세 구하기)
def board_corner_points(layout: ChessLayout = LAYOUT) -> np.ndarray:
    """체스판 8x8 칸의 안쪽 꼭짓점 7x7 = 49개(월드, 판 윗면). 순서: x 방향 경계 i(1~7) x y 방향 경계 j(1~7)."""
    pts = []
    for i in range(1, 8):
        for j in range(1, 8):
            wx, wy = layout.board_to_world(layout.grid_x0 + layout.square_x * i, layout.grid_y0 + layout.square_y * j)
            pts.append([wx, wy, layout.board_h])
    return np.array(pts)


def board_outline_points(layout: ChessLayout = LAYOUT) -> np.ndarray:
    """판 바깥(22 x 26 cm) 네 꼭짓점: a1, h1, h8, a8 칸 쪽 모서리 순서(판 윗면)."""
    (x0, x1), (y0, y1) = layout.board_x, layout.board_y
    z = layout.board_h
    out = []
    for sq in ("a1", "h1", "h8", "a8"):
        x, y = layout.world_to_board(*layout.square_xy(sq))
        wx, wy = layout.board_to_world(x0 if x < (x0 + x1) / 2 else x1, y0 if y < (y0 + y1) / 2 else y1)
        out.append([wx, wy, z])
    return np.array(out)


def _solve_pose(obj: np.ndarray, img: np.ndarray, size: tuple[int, int], K: np.ndarray | None,
                dist: np.ndarray | None):
    """대응점 → (카메라 모델, 재투영 오차 px). K가 없으면 한 장으로 초점거리도 함께 구합니다
    (주점 = 영상 가운데, 가로세로 같은 초점거리, 왜곡 없음으로 고정)."""
    import cv2
    w, h = size
    obj = np.ascontiguousarray(obj, np.float64)
    img = np.ascontiguousarray(img, np.float64).reshape(-1, 1, 2)
    if K is None:
        f0 = (h / 2) / math.tan(math.radians(35.0) / 2)
        K0 = np.array([[f0, 0, w / 2 - 0.5], [0, f0, h / 2 - 0.5], [0, 0, 1]])
        flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO
                 | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
        _, K, dist, rv, tv = cv2.calibrateCamera([obj.astype(np.float32)], [img.astype(np.float32)], (w, h), K0,
                                                 np.zeros(5), flags=flags)
        rvec, tvec = rv[0], tv[0]
    else:
        dist = np.zeros(5) if dist is None else dist
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None, 1e9
    R, _ = cv2.Rodrigues(rvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = float(np.sqrt(((proj.reshape(-1, 2) - img.reshape(-1, 2)) ** 2).sum(1).mean()))
    pos = (-R.T @ tvec).ravel()
    cam = CameraModel(pos, R[0].copy(), -R[1].copy(), float(K[0, 0]), float(K[1, 1]), float(K[0, 2]),
                      float(K[1, 2]), w, h, np.asarray(dist, float).ravel()[:5])
    return cam, err


def find_board_corners(rgb: np.ndarray) -> np.ndarray | None:
    """체스판 안쪽 꼭짓점 7x7(49, 2). 판 위에 기물이 있어도 대개 찾습니다(실물 사진에서 확인). 못 찾으면 None."""
    import cv2
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    for flags in (cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY, cv2.CALIB_CB_EXHAUSTIVE, 0):
        ok, c = cv2.findChessboardCornersSB(gray, (7, 7), flags=flags)
        if ok:
            return c.reshape(-1, 2)
    ok, c = cv2.findChessboardCorners(gray, (7, 7), flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if ok:
        c = cv2.cornerSubPix(gray, c, (5, 5), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01))
        return c.reshape(-1, 2)
    return None


def align_to_board(rgb: np.ndarray, layout: ChessLayout = LAYOUT, K: np.ndarray | None = None,
                   dist: np.ndarray | None = None, outline_px: np.ndarray | None = None):
    """빈 판 사진을 체스판에 정렬해 카메라 자세(와 초점거리)를 구합니다. 카메라 위치를 재지 않아도 됩니다.

    - 기본: 판의 안쪽 꼭짓점 7x7(cv2.findChessboardCornersSB)을 찾아 판 좌표와 맞춥니다.
    - outline_px(4x2)를 주면 판 바깥 22 x 26 cm 네 꼭짓점(a1, h1, h8, a8 쪽 모서리 순서, 사진에서 클릭)으로 맞춥니다.
    - K(3x3), dist를 주면(체커보드로 따로 보정한 렌즈 값) 자세만 구하고, 없으면 사진 한 장으로 초점거리도 구합니다.
    7x7 격자는 90도 돌려도 같아 보이므로, 네 방향 중 카메라가 배치의 cam_pos 쪽(판 건너편)에 오는 것을 고릅니다.
    반환: (CameraModel, 재투영 오차 px, 찾은 영상 점).
    """
    import cv2
    h, w = rgb.shape[:2]
    if outline_px is not None:
        cam, err = _solve_pose(board_outline_points(layout), np.asarray(outline_px, float), (w, h), K, dist)
        if cam is None:
            raise RuntimeError("판 바깥 네 꼭짓점으로 정렬하지 못했습니다")
        return cam, err, np.asarray(outline_px, float)
    corners = find_board_corners(rgb)
    ok = corners is not None
    if not ok:
        raise RuntimeError("체스판 안쪽 꼭짓점 7x7을 찾지 못했습니다. 판 위 기물을 모두 치우고 판 전체가 보이게 찍거나, "
                           "판 바깥 네 꼭짓점을 직접 찍어 주세요(scripts/align_camera.py --click)")
    grid = np.asarray(corners).reshape(7, 7, 2)
    obj = board_corner_points(layout)
    prior = np.asarray(layout.cam_pos, float)
    best = None
    for k in range(4):
        for g in (np.rot90(grid, k), np.rot90(grid, k).transpose(1, 0, 2)):
            cam, err = _solve_pose(obj, g.reshape(-1, 2), (w, h), K, dist)
            if cam is None or cam.pos[2] <= layout.board_h or err > 5.0:
                continue  # 판 아래(거울상) 또는 맞지 않음
            score = float(np.linalg.norm(cam.pos[:2] - prior[:2]))
            if best is None or score < best[0]:
                best = (score, cam, err, g.reshape(-1, 2))
    if best is None:
        raise RuntimeError("꼭짓점은 찾았지만 판 좌표와 맞추지 못했습니다")
    return best[1], best[2], best[3]


def locate(xy: np.ndarray, layout: ChessLayout) -> str:
    x, y = float(xy[0]), float(xy[1])
    if layout.on_board(x, y):
        sq = layout.xy_to_square(x, y)
        return f"sq:{sq}" if sq else "board_edge"
    best, bd = None, 1e9
    for c in COLORS:
        for k in range(layout.n_slots):
            sx, sy = layout.slot_xy(c, k)
            d = math.hypot(x - sx, y - sy)
            if d < bd:
                best, bd = f"slot:{c}{k}", d
    hx, hy = layout.handoff_xy
    dh = math.hypot(x - hx, y - hy)
    if dh < 0.015 and dh < bd:
        return "handoff"
    if bd < layout.slot_pitch / 2:
        return best
    if dh < 0.02:
        return "handoff"
    return "table"


@dataclass(frozen=True)
class Site:
    place: str  # "sq:e4" | "slot:w3" | "handoff"
    xy: tuple[float, float]
    surface: float


def sites(layout: ChessLayout = LAYOUT) -> list[Site]:
    """기물이 설 수 있는 자리 전부(판 칸, 보관 칸, 인계 위치)."""
    out = [Site(f"sq:{sq}", layout.square_xy(sq), layout.board_h) for sq in layout.all_squares()]
    for c in COLORS:
        out += [Site(f"slot:{c}{k}", layout.slot_xy(c, k), layout.tile_h) for k in range(layout.n_slots)]
    out.append(Site("handoff", layout.handoff_xy, layout.tile_h))
    return out


def foreground_mask(rgb: np.ndarray, background: np.ndarray) -> np.ndarray:
    r = rgb.astype(np.float32)
    b = background.astype(np.float32)
    valid = b.min(axis=-1) > 25.0
    if valid.any():
        gain = np.median(r[valid] / b[valid], axis=0)
        if np.all((0.6 < gain) & (gain < 1.6)) and float(np.max(np.abs(gain - 1.0))) > 0.02:
            b = np.clip(b * gain[None, None, :], 0.0, 255.0)
    if LOCAL_GAIN_SIGMA > 0:
        # 실물: 조명이 곳곳에서 다르게 바뀌어도(창·그림자) 넓게 흐린 밝기 비로 빈 작업대 사진을 맞춤.
        # 기물(수십 px)은 흐림 폭(수십~백 px)보다 작아 비에 거의 섞이지 않습니다.
        lr = ndimage.gaussian_filter(r, (LOCAL_GAIN_SIGMA, LOCAL_GAIN_SIGMA, 0))
        lb = ndimage.gaussian_filter(b, (LOCAL_GAIN_SIGMA, LOCAL_GAIN_SIGMA, 0))
        b = np.clip(b * np.clip(lr / np.maximum(lb, 1.0), 0.6, 1.6), 0.0, 255.0)
    d = np.abs(r - b).max(axis=-1)
    m = ndimage.binary_opening(d > DIFF_THRESHOLD)
    return ndimage.binary_fill_holes(m)


class _Geometry:
    """카메라·배치에서 미리 계산해 두는 값(평면 투영 지도, 자리별 영상 창)."""

    def __init__(self, cam: CameraModel, layout: ChessLayout):
        self.cam, self.layout = cam, layout
        self.sites = sites(layout)
        self.nadir = cam.pos[:2].copy()
        self.planes: dict[float, np.ndarray] = {}
        for z in {st.surface + BASE_TOP for st in self.sites}:
            self.planes[z] = cam.plane_points(z)
        self.windows = []
        for st in self.sites:
            u, v = cam.project(np.array([st.xy[0], st.xy[1], st.surface + BASE_TOP]))
            r = 40
            if not (np.isfinite(u) and np.isfinite(v)):
                u = v = -1000
            self.windows.append((slice(max(0, int(v) - r), max(0, int(v) + r)),
                                 slice(max(0, int(u) - r), max(0, int(u) + r))))

    def axes(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """기물 자리의 가운데 줄 방향 u(nadir → 기물, 기울어 보이는 방향)와 옆 방향 t."""
        u = np.asarray(xy, float) - self.nadir
        n = np.linalg.norm(u)
        u = u / n if n > 1e-6 else np.array([1.0, 0.0])
        return u, np.array([-u[1], u[0]])


_GEOM_CACHE: dict[int, _Geometry] = {}


def _geometry(cam: CameraModel, layout: ChessLayout) -> _Geometry:
    key = hash((tuple(np.round(cam.pos, 6)), tuple(np.round(cam.x_axis, 6)), tuple(np.round(cam.y_axis, 6)),
                round(cam.fx, 3), round(cam.fy, 3), round(cam.cx, 3), round(cam.cy, 3), cam.width, cam.height, layout))
    if key not in _GEOM_CACHE:
        _GEOM_CACHE[key] = _Geometry(cam, layout)
    return _GEOM_CACHE[key]


def piece_patch(rgb: np.ndarray, mask: np.ndarray, xy: np.ndarray, surface: float,
                cam: CameraModel, geom: _Geometry | None = None) -> np.ndarray:
    """기물 중심을 지나는 수직 평면(높이 h, 가로 t)을 카메라로 투영해 뽑은 조각 (H, T, 4) = RGB + 전경.
    카메라 거리·기울기에 따른 원근 늘어짐을 없애 기물 실제 높이(mm)가 항상 같은 행에 놓입니다."""
    geom = geom or _geometry(cam, LAYOUT)
    _, t = geom.axes(xy)
    hs = np.arange(round((PATCH_S[1] - PATCH_S[0]) / PATCH_STEP) + 1) * PATCH_STEP + PATCH_S[0]
    tt = np.arange(round((PATCH_T[1] - PATCH_T[0]) / PATCH_STEP) + 1) * PATCH_STEP + PATCH_T[0]
    H, T = np.meshgrid(hs, tt, indexing="ij")
    pts_xy = np.asarray(xy, float)[None, None, :] + T[..., None] * t
    pts = np.concatenate([pts_xy, (surface + H)[..., None]], axis=-1)
    uu, vv = cam.project_many(pts)
    img = np.concatenate([rgb.astype(np.float32) / 255.0, mask[..., None].astype(np.float32)], axis=-1)
    return np.stack([ndimage.map_coordinates(img[..., c], [vv, uu], order=1, mode="nearest") for c in range(4)], -1)


@dataclass
class KindClassifier:
    """펴 놓은 조각 → 기물 종류. 표준화 + 능형 회귀 일대다(선형). numpy만 씁니다."""

    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray  # (특징, 종류)
    bias: np.ndarray
    kinds: tuple[str, ...] = KINDS
    meta: dict = field(default_factory=dict)
    # 나이트 머리 방향: 같은 특징 → (cos 2a, sin 2a), a = 조각의 가운데 줄(u) 기준 머리 방향. 180도 주기만 필요
    # (집게 닫힘축은 앞뒤 구분이 없음). 학습하지 않았으면 None.
    yaw_weights: np.ndarray | None = None
    yaw_bias: np.ndarray | None = None

    @staticmethod
    def features(patch: np.ndarray) -> np.ndarray:
        rgb, m = patch[..., :3], patch[..., 3:]
        gray = rgb.mean(-1, keepdims=True)
        # 색(흰/주황)과 무관하게: 밝기는 조각 안 전경 평균으로 나눠 정규화
        gm = (gray * m).sum() / max(1.0, float(m.sum()))
        g = gray / max(gm, 0.05) * m
        gx = np.diff(g, axis=0, append=0)
        gy = np.diff(g, axis=1, append=0)
        prof = m[..., 0].sum(1)  # 가운데 줄 방향 폭 윤곽(높이·머리 모양)
        return np.concatenate([m.ravel(), g.ravel(), np.abs(gx).ravel(), np.abs(gy).ravel(), prof / 10.0])

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, ridge: float = 10.0, meta: dict | None = None) -> KindClassifier:
        mean, scale = X.mean(0), X.std(0) + 1e-3
        Z = (X - mean) / scale
        Y = -np.ones((len(y), len(KINDS)))
        for i, k in enumerate(KINDS):
            Y[y == k, i] = 1.0
        A = Z.T @ Z + ridge * np.eye(Z.shape[1])
        W = np.linalg.solve(A, Z.T @ Y)
        return cls(mean, scale, W, np.zeros(len(KINDS)), KINDS, meta or {})

    def scores(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / self.scale) @ self.weights + self.bias

    def fit_yaw(self, X: np.ndarray, rel_yaw: np.ndarray, ridge: float = 10.0) -> None:
        Z = (X - self.mean) / self.scale
        Y = np.stack([np.cos(2 * rel_yaw), np.sin(2 * rel_yaw)], 1)
        self.yaw_bias = Y.mean(0)
        self.yaw_weights = np.linalg.solve(Z.T @ Z + ridge * np.eye(Z.shape[1]), Z.T @ (Y - self.yaw_bias))

    def rel_yaw(self, X: np.ndarray) -> np.ndarray | None:
        """조각 기준 머리 방향(rad, 180도 주기)."""
        if self.yaw_weights is None:
            return None
        Y = ((np.atleast_2d(X) - self.mean) / self.scale) @ self.yaw_weights + self.yaw_bias
        return 0.5 * np.arctan2(Y[:, 1], Y[:, 0])

    def predict(self, X: np.ndarray) -> list[str]:
        return [self.kinds[i] for i in self.scores(np.atleast_2d(X)).argmax(1)]

    def save(self, path: str | Path = DEFAULT_CLASSIFIER) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        extra = {} if self.yaw_weights is None else {"yaw_weights": self.yaw_weights, "yaw_bias": self.yaw_bias}
        np.savez_compressed(path, mean=self.mean, scale=self.scale, weights=self.weights, bias=self.bias,
                            kinds=np.array(self.kinds), meta=np.array(repr(self.meta)), **extra)

    @classmethod
    def load(cls, path: str | Path = DEFAULT_CLASSIFIER) -> KindClassifier:
        d = np.load(path)
        return cls(d["mean"], d["scale"], d["weights"], d["bias"], tuple(str(k) for k in d["kinds"]),
                   yaw_weights=d["yaw_weights"] if "yaw_weights" in d else None,
                   yaw_bias=d["yaw_bias"] if "yaw_bias" in d else None)


_CLF_CACHE: dict[str, KindClassifier] = {}


def default_classifier() -> KindClassifier | None:
    key = str(DEFAULT_CLASSIFIER)
    if key not in _CLF_CACHE:
        if not DEFAULT_CLASSIFIER.exists():
            return None
        _CLF_CACHE[key] = KindClassifier.load(DEFAULT_CLASSIFIER)
    return _CLF_CACHE[key]


PROFILE_STEP = 0.0005
NECK_WIDTH = 0.0155  # 받침 폭이 이보다 넓은 첫 줄 = 받침 원 시작 근처(이웃 머리 폭 최대 ~14.4 mm보다 넓게)


def _sample(mask_or_img: np.ndarray, pts_xy: np.ndarray, z: float, cam: CameraModel, order: int = 1) -> np.ndarray:
    uu, vv = cam.project_many(np.concatenate([pts_xy, np.full(pts_xy.shape[:-1] + (1,), z)], axis=-1))
    return ndimage.map_coordinates(mask_or_img.astype(np.float32), [vv, uu], order=order, mode="constant")


def _base_center(mask: np.ndarray, site_xy: np.ndarray, surface: float, cam: CameraModel,
                 g: _Geometry) -> tuple[np.ndarray, float] | None:
    """받침 원 중심(자리 기준 상대 xy)과 그 줄의 가운데 t. 받침이 안 보이면 None(기물 아님).

    작업대(받침 바닥) 평면에서 가운데 줄(카메라 발 → 자리) 방향 폭 윤곽을 잽니다. 받침의 카메라 쪽 가장자리는 바닥에
    닿아 있어 이 평면에서 위치가 정확하고(받침 옆벽·몸통은 평면 위에 있어 카메라 반대쪽으로 누워 보임), 받침보다
    폭이 넓은 것은 받침뿐입니다(몸통·머리 < 15 mm). 카메라 쪽에서 훑을 때 폭이 NECK_WIDTH를 처음 넘는 줄 s1은
    받침 원의 줄이고, 중심 = s1 + sqrt(R^2 - (NECK_WIDTH/2)^2). 폭과 가로 중심 tc는 가운데(t=0)를 지나는
    이어진 전경 구간 [lo, hi]만 써서 옆 자리 이웃 기물이 섞이지 않게 합니다.
    """
    u, t = g.axes(site_xy)
    ss = np.arange(-0.026, 0.010 + 1e-9, PROFILE_STEP)
    tt = np.arange(-0.014, 0.014 + 1e-9, PROFILE_STEP)
    S, T = np.meshgrid(ss, tt, indexing="ij")
    pts = site_xy[None, None, :] + S[..., None] * u + T[..., None] * t
    m = _sample(mask, pts, surface, cam) > 0.5
    c0 = len(tt) // 2
    width = np.zeros(len(ss))
    lo_arr = np.full(len(ss), -1, dtype=int)
    hi_arr = np.full(len(ss), -1, dtype=int)
    for k in range(len(ss)):
        row = m[k]
        if not row[c0 - 6:c0 + 7].any():
            continue
        j = c0 - 6 + int(np.argmax(row[c0 - 6:c0 + 7]))
        lo = j
        while lo > 0 and row[lo - 1]:
            lo -= 1
        hi = j
        while hi < len(tt) - 1 and row[hi + 1]:
            hi += 1
        lo_arr[k], hi_arr[k] = lo, hi
        width[k] = (hi - lo + 1) * PROFILE_STEP
    i0 = int(np.argmin(np.abs(ss)))
    wide = width > NECK_WIDTH
    win = range(max(0, i0 - 10), min(len(ss), i0 + 11))
    if not wide[win.start:win.stop].any():
        return None
    i = max(win, key=lambda k: width[k])
    while i > 0 and wide[i - 1] and ss[i - 1] >= -0.0095 and width[i - 1] <= width[i] + 0.001:
        i -= 1
    s1 = ss[i]
    sc = s1 + math.sqrt(max(0.0, BASE_R ** 2 - (NECK_WIDTH / 2) ** 2))
    sc = max(-0.0045, min(0.0045, sc))
    rows = np.abs(ss - sc) < 0.0020
    tcs = [0.5 * (tt[lo_arr[k]] + tt[hi_arr[k]]) for k in np.where(rows)[0]
           if lo_arr[k] >= 0 and width[k] <= 0.0225]
    if not tcs:
        tcs = [0.5 * (tt[lo_arr[k]] + tt[hi_arr[k]]) for k in np.where(rows)[0] if lo_arr[k] >= 0]
    tc = float(np.mean(tcs)) if tcs else 0.0
    tc = max(-0.0045, min(0.0045, tc))
    return sc * u + tc * t, tc


def _side_bands(rgb: np.ndarray, mask: np.ndarray, xy: np.ndarray, surface: float, cam: CameraModel,
                g: _Geometry) -> tuple[float, float, np.ndarray]:
    """받침 윗면 가운데의 양옆 띠(|t| 6.2~7.5 mm). 카메라 쪽 이웃 기물의 몸통(반지름 6.2 mm 이하)에 가려지지 않고,
    받침 원 안이라 뒤쪽 물체도 보이지 않는 곳. 반환: (왼쪽 전경 비율, 오른쪽 전경 비율, 전경 픽셀 RGB (N, 3))."""
    u, t = g.axes(xy)
    ss = np.arange(-0.0015, 0.0016, 0.001)  # 받침 원의 가장 넓은 곳(위치가 몇 mm 어긋나도 받침 안)
    out = []
    pix = []
    for side in (-1, 1):
        tt = side * np.arange(SIDE_T[0], SIDE_T[1], 0.0005)
        S, T = np.meshgrid(ss, tt, indexing="ij")
        pts = np.asarray(xy)[None, None, :] + S[..., None] * u + T[..., None] * t
        z = surface + SIDE_Z
        fg = _sample(mask, pts, z, cam) > 0.5
        out.append(float(fg.mean()))
        if fg.any():
            cols = np.stack([_sample(rgb[..., c], pts, z, cam) for c in range(3)], -1)
            pix.append(cols[fg])
    return out[0], out[1], pix


def _axis_pixels(rgb: np.ndarray, mask: np.ndarray, xy: np.ndarray, surface: float, cam: CameraModel,
                 g: _Geometry) -> np.ndarray:
    """기물 축 위 높이 10~22 mm(가장 낮은 폰 2.6 cm보다 아래)의 전경 픽셀. 비스듬히 보면 몸통은 뒤쪽 물체가 가리지 못하고,
    앞 이웃이 가리려면 그 이웃이 이 높이 + 약 2.5 cm보다 커야 합니다."""
    _, t = g.axes(xy)
    pts = np.array([[*(np.asarray(xy) + dt * t), z] for z in (surface + 0.010, surface + 0.014, surface + 0.018,
                                                              surface + 0.022) for dt in (-0.0015, 0.0, 0.0015)])
    uu, vv = cam.project_many(pts)
    fg = ndimage.map_coordinates(mask.astype(np.float32), [vv, uu], order=0, mode="constant") > 0.5
    cols = np.stack([ndimage.map_coordinates(rgb[..., c].astype(np.float32), [vv, uu], order=1, mode="nearest")
                     for c in range(3)], -1)
    return cols[fg]


def _vote_color(side_pix: list[np.ndarray], core_pix: np.ndarray) -> str:
    """색: 왼쪽 띠·오른쪽 띠·가운데 원이 각각 픽셀 다수결로 한 표씩, 세 표의 다수결. 위치가 옆으로 몇 mm 어긋나
    한 띠가 옆 기물에 걸려도 나머지 두 곳이 맞으면 맞습니다."""
    votes = []
    for pix in [*side_pix, core_pix]:
        if len(pix) >= 3:
            sat = (pix[:, 0] - pix[:, 2]) / np.maximum(pix[:, 0], 1.0)
            votes.append(float(np.mean(sat > COLOR_SPLIT)))
    if not votes:
        return "w"
    b = sum(v > 0.5 for v in votes)
    if 2 * b == len(votes):  # 동점(두 곳만 보임): 픽셀 비율 평균으로
        return "b" if np.mean(votes) > 0.5 else "w"
    return "b" if 2 * b > len(votes) else "w"


def find_pieces(rgb: np.ndarray, background: np.ndarray, cam: CameraModel,
                layout: ChessLayout = LAYOUT) -> tuple[list[tuple[Site, np.ndarray, str]], np.ndarray]:
    """자리별 기물 유무·위치·색. 반환: [(자리, 중심 xy, 색)], 전경 마스크."""
    g = _geometry(cam, layout)
    mask = foreground_mask(rgb, background)
    out = []
    for st, sl in zip(g.sites, g.windows, strict=True):
        P = g.planes[st.surface + BASE_TOP][sl] - np.asarray(st.xy)
        mm = mask[sl]
        dist = np.hypot(P[..., 0], P[..., 1])
        core = dist < CORE_R
        if not core.any() or mm[core].mean() < 0.5:
            continue
        r = _base_center(mask, np.asarray(st.xy, float), st.surface, cam, g)
        if r is None:
            continue  # 받침이 없음: 이웃 기물이 누워 보여 덮은 빈 자리
        c, _ = r
        xy = np.asarray(st.xy) + c
        fl, fr, pix = _side_bands(rgb, mask, xy, st.surface, cam, g)
        if min(fl, fr) < 0.35 or (fl + fr) < 1.1:
            continue  # 받침 양옆이 비어 있음: 받침이 아니라 이웃 기물 몸통이 겹쳐 넓어 보인 것
        ap = _axis_pixels(rgb, mask, xy, st.surface, cam, g)
        if len(ap) < 7:
            continue  # 몸통 중심 축 전경 부족: 앞 기물의 비스듬한 투영이 빈 칸에 걸친 경우
        out.append((st, xy, _vote_color([*pix, ap], rgb[sl][mm & core].astype(np.float64))))
    return out, mask


def detect_pieces(rgb: np.ndarray, background: np.ndarray, cam: CameraModel,
                  layout: ChessLayout = LAYOUT, classifier: KindClassifier | None = None) -> list[Detection]:
    """상공 RGB 사진 한 장 + 빈 작업대 사진 → 기물 목록."""
    clf = classifier or default_classifier()
    if clf is not None and len(clf.mean) != KindClassifier.features(np.zeros((round((PATCH_S[1] - PATCH_S[0]) / PATCH_STEP) + 1,
                                                                             round((PATCH_T[1] - PATCH_T[0]) / PATCH_STEP) + 1, 4))).size:
        clf = None  # 특징 크기가 다른(이전 카메라 배치로 학습한) 분류기는 쓰지 않음
    found, mask = find_pieces(rgb, background, cam, layout)
    g = _geometry(cam, layout)
    out: list[Detection] = []
    if not found:
        return out
    rel = None
    if clf is not None:
        X = np.stack([KindClassifier.features(piece_patch(rgb, mask, xy, st.surface, cam, g)) for st, xy, _ in found])
        scores = clf.scores(X)
        order = [clf.kinds.index(k) for k in KINDS]
        scores = scores[:, order]
        rel = clf.rel_yaw(X)
    else:
        scores = np.tile(np.array([1.0 if k == "K" else 0.0 for k in KINDS]), (len(found), 1))  # 없으면 가장 큰 기물로
    for j, ((st, xy, color), sc) in enumerate(zip(found, scores, strict=True)):
        kind = KINDS[int(np.argmax(sc))]
        yaw = None
        if rel is not None:  # 모든 기물에 계산해 둠(개수 제약 배정으로 나중에 나이트가 될 수 있음)
            u, _ = g.axes(xy)
            yaw = float(math.atan2(u[1], u[0]) + rel[j])
        out.append(Detection(xy=xy, height=PIECE_SPECS[kind].height, color=color, kind=kind,
                             place=locate(xy, layout), surface=layout.surface_z(xy[0], xy[1]),
                             kind_scores=sc, yaw=yaw))
    return out


def register_to_current(rgb: np.ndarray, background: np.ndarray, cam_bg: CameraModel,
                        layout: ChessLayout = LAYOUT) -> tuple[CameraModel, np.ndarray, float]:
    """삼각대가 조금 움직여도(밀림·진동) 인식이 되게: 지금 사진을 판에 다시 정렬하고, 빈 작업대 사진을 지금 시점으로 옮김.

    판 꼭짓점 49개를 두 카메라로 투영해 '빈 작업대 사진 → 지금 사진' 호모그래피를 구하고 빈 작업대 사진을 변환합니다
    (판 윗면 기준. 카메라가 1 cm 안팎 움직이면 작업대 면과의 높이 차 2.5 cm에 의한 어긋남은 1 px 미만).
    지금 사진에서 판을 못 찾으면 저장된 카메라·사진을 그대로 돌려줍니다. 반환: (카메라, 옮긴 빈 작업대 사진, 이동 px)."""
    import cv2
    try:
        cam_now, _, _ = align_to_board(rgb, layout)
    except RuntimeError:
        return cam_bg, background, 0.0
    pts = board_corner_points(layout)
    ub, vb = cam_bg.project_many(pts)
    un, vn = cam_now.project_many(pts)
    shift = float(np.hypot(un - ub, vn - vb).mean())
    if shift < 0.7:
        return cam_bg, background, shift
    H, _ = cv2.findHomography(np.stack([ub, vb], 1).astype(np.float32), np.stack([un, vn], 1).astype(np.float32))
    h, w = rgb.shape[:2]
    bg = cv2.warpPerspective(background, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cam_now, bg, shift


def nearest_detection(dets: list[Detection], xy, max_d: float = 0.02, color: str | None = None) -> Detection | None:
    """xy(예: 칸 중심)에서 max_d 안의 가장 가까운 인식 기물(색을 주면 그 색만). 집기 전에 실제 받침 위치로 고칠 때 씀."""
    best, bd = None, max_d
    for d in dets:
        if color is not None and d.color != color:
            continue
        dist = float(np.linalg.norm(np.asarray(d.xy) - np.asarray(xy)))
        if dist < bd:
            best, bd = d, dist
    return best


def assign_kinds_by_count(dets: list[Detection], counts: dict[str, int]) -> None:
    """한 색 기물들의 종류를 '종류별 개수'(예: 폰 8, 룩 2, ...) 제약 아래 분류기 점수 합이 가장 크게 다시 정합니다
    (헝가리안 배정). 초기 배치(setup)처럼 어떤 기물이 몇 개 있는지 알 때 씁니다. 개수가 모자라면 그대로 둡니다."""
    from scipy.optimize import linear_sum_assignment
    if not dets or any(d.kind_scores is None for d in dets):
        return
    cols = [k for k in KINDS for _ in range(counts.get(k, 0))]
    if len(cols) < len(dets):
        return
    sc = np.stack([d.kind_scores for d in dets])
    cost = -np.stack([sc[:, KINDS.index(k)] for k in cols], axis=1)
    r, c = linear_sum_assignment(cost)
    for i, j in zip(r, c, strict=True):
        dets[i].kind = cols[j]
        dets[i].height = PIECE_SPECS[cols[j]].height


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
        w, qx, qy, qz = poses[7 * i + 3:7 * i + 7]
        yaw = math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)) if k == "N" else None
        out.append(Detection(xy=xy, height=PIECE_SPECS[k].height, color=c, kind=k, place=locate(xy, layout),
                             surface=surf, index=i, yaw=yaw))
    return out
