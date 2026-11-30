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

from chessbot.scene import COLORS, KINDS, LAYOUT, PIECE_SPECS, ChessLayout

DIFF_THRESHOLD = 8  # 빈 작업대 사진과의 픽셀 차이(0~255)
CORE_R = 0.006  # 자리 판정 중심 원 반지름(m)
SEARCH_R = 0.016  # 자리 중심에서 이 거리 안의 전경만 그 기물로 봄
BASE_TOP = 0.005  # 받침 높이(m): 위치를 받침 윗면 평면에서 잼
BASE_R = 0.009  # 받침 반지름(대표값)
# 색: 기물은 흰색과 주황색. 밝기는 둘 다 높아서 채도((R-B)/R)로 가릅니다(흰 ~0.05, 주황 ~0.85).
COLOR_SPLIT = 0.35
# 펴 놓은 조각의 범위(m): 가운데 줄 방향 s(기울어 보이는 쪽 +), 옆 방향 t
PATCH_S = (-0.012, 0.032)
PATCH_T = (-0.014, 0.014)
PATCH_STEP = 0.001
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

    def plane_points(self, z: float) -> np.ndarray:
        """픽셀마다 시선이 높이 z 평면과 만나는 월드 xy (H, W, 2)."""
        w, h = self.width, self.height
        u = np.arange(w) + 0.5 - w / 2
        v = np.arange(h) + 0.5 - h / 2
        uu, vv = np.meshgrid(u, v)
        z_axis = np.cross(self.x_axis, self.y_axis)
        d = (uu[..., None] * self.x_axis - vv[..., None] * self.y_axis) / self.f - z_axis
        t = (z - self.pos[2]) / d[..., 2]
        return self.pos[:2] + t[..., None] * d[..., :2]

    def project(self, p: np.ndarray) -> tuple[float, float]:
        z_axis = np.cross(self.x_axis, self.y_axis)
        d = np.asarray(p, float) - self.pos
        depth = -d @ z_axis
        return (d @ self.x_axis / depth * self.f + self.width / 2, -(d @ self.y_axis) / depth * self.f + self.height / 2)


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
    d = np.abs(rgb.astype(np.int16) - background.astype(np.int16)).max(axis=-1)
    m = ndimage.binary_opening(d > DIFF_THRESHOLD)
    m = ndimage.binary_closing(m, iterations=2)
    return ndimage.binary_fill_holes(m)


class _Geometry:
    """카메라·배치에서 미리 계산해 두는 값(평면 투영 지도, 자리별 영상 창)."""

    def __init__(self, cam: OverheadCameraModel, layout: ChessLayout):
        self.cam, self.layout = cam, layout
        self.sites = sites(layout)
        self.nadir = cam.pos[:2].copy()
        self.planes: dict[float, np.ndarray] = {}
        for z in {st.surface + BASE_TOP for st in self.sites}:
            self.planes[z] = cam.plane_points(z)
        self.windows = []
        for st in self.sites:
            u, v = cam.project(np.array([st.xy[0], st.xy[1], st.surface + BASE_TOP]))
            r = 32
            self.windows.append((slice(max(0, int(v) - r), int(v) + r), slice(max(0, int(u) - r), int(u) + r)))

    def axes(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """기물 자리의 가운데 줄 방향 u(nadir → 기물, 기울어 보이는 방향)와 옆 방향 t."""
        u = np.asarray(xy, float) - self.nadir
        n = np.linalg.norm(u)
        u = u / n if n > 1e-6 else np.array([1.0, 0.0])
        return u, np.array([-u[1], u[0]])


_GEOM_CACHE: dict[int, _Geometry] = {}


def _geometry(cam: OverheadCameraModel, layout: ChessLayout) -> _Geometry:
    key = hash((tuple(cam.pos), cam.fovy_deg, cam.width, cam.height, layout))
    if key not in _GEOM_CACHE:
        _GEOM_CACHE[key] = _Geometry(cam, layout)
    return _GEOM_CACHE[key]


def piece_patch(rgb: np.ndarray, mask: np.ndarray, xy: np.ndarray, surface: float,
                cam: OverheadCameraModel, geom: _Geometry | None = None) -> np.ndarray:
    """기물 중심을 기준으로 '펴 놓은' 조각 (S, T, 4) = RGB(0~1) + 전경. 기울어 보이는 방향이 +s."""
    geom = geom or _geometry(cam, LAYOUT)
    u, t = geom.axes(xy)
    ss = np.arange(PATCH_S[0], PATCH_S[1] + 1e-9, PATCH_STEP)
    tt = np.arange(PATCH_T[0], PATCH_T[1] + 1e-9, PATCH_STEP)
    S, T = np.meshgrid(ss, tt, indexing="ij")
    pts = np.asarray(xy)[None, None, :] + S[..., None] * u + T[..., None] * t
    z = surface + BASE_TOP
    z_axis = np.cross(cam.x_axis, cam.y_axis)
    d = np.concatenate([pts, np.full(S.shape + (1,), z)], axis=-1) - cam.pos
    depth = -(d @ z_axis)
    uu = (d @ cam.x_axis) / depth * cam.f + cam.width / 2 - 0.5
    vv = -(d @ cam.y_axis) / depth * cam.f + cam.height / 2 - 0.5
    img = np.concatenate([rgb.astype(np.float32) / 255.0, mask[..., None].astype(np.float32)], axis=-1)
    out = np.stack([ndimage.map_coordinates(img[..., c], [vv, uu], order=1, mode="nearest") for c in range(4)], -1)
    return out


@dataclass
class KindClassifier:
    """펴 놓은 조각 → 기물 종류. 표준화 + 능형 회귀 일대다(선형). numpy만 씁니다."""

    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray  # (특징, 종류)
    bias: np.ndarray
    kinds: tuple[str, ...] = KINDS
    meta: dict = field(default_factory=dict)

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

    def predict(self, X: np.ndarray) -> list[str]:
        return [self.kinds[i] for i in self.scores(np.atleast_2d(X)).argmax(1)]

    def save(self, path: str | Path = DEFAULT_CLASSIFIER) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, mean=self.mean, scale=self.scale, weights=self.weights, bias=self.bias,
                            kinds=np.array(self.kinds), meta=np.array(repr(self.meta)))

    @classmethod
    def load(cls, path: str | Path = DEFAULT_CLASSIFIER) -> KindClassifier:
        d = np.load(path)
        return cls(d["mean"], d["scale"], d["weights"], d["bias"], tuple(str(k) for k in d["kinds"]))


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


def _base_center(mask: np.ndarray, site_xy: np.ndarray, surface: float, cam: OverheadCameraModel,
                 g: _Geometry) -> np.ndarray | None:
    """받침 윗면 평면에서 가운데 줄(nadir→자리) 방향 폭 윤곽으로 받침 원 중심을 찾습니다(자리 기준 상대 xy).

    받침 원의 nadir 쪽 절반은 자기 몸통에 가려지지 않습니다. 안쪽 이웃 기물의 기울어진 머리는 폭이 좁아(<15 mm),
    nadir 쪽에서 바깥으로 훑을 때 폭이 NECK_WIDTH를 처음 넘는 줄 s1은 받침 원의 줄이고,
    중심 = s1 + sqrt(R^2 - (NECK_WIDTH/2)^2).
    """
    u, t = g.axes(site_xy)
    ss = np.arange(-0.026, 0.006 + 1e-9, PROFILE_STEP)
    tt = np.arange(-0.012, 0.012 + 1e-9, PROFILE_STEP)
    S, T = np.meshgrid(ss, tt, indexing="ij")
    pts = site_xy[None, None, :] + S[..., None] * u + T[..., None] * t
    z = surface + BASE_TOP
    z_axis = np.cross(cam.x_axis, cam.y_axis)
    d = np.concatenate([pts, np.full(S.shape + (1,), z)], axis=-1) - cam.pos
    depth = -(d @ z_axis)
    uu = (d @ cam.x_axis) / depth * cam.f + cam.width / 2 - 0.5
    vv = -(d @ cam.y_axis) / depth * cam.f + cam.height / 2 - 0.5
    m = ndimage.map_coordinates(mask.astype(np.float32), [vv, uu], order=1, mode="constant") > 0.5
    width = m.sum(1) * PROFILE_STEP
    # 자리 중심 근처(|s| < 6 mm)에서 시작해 nadir 쪽으로 폭이 넓은 줄이 이어지는 끝을 찾습니다
    i0 = int(np.argmin(np.abs(ss)))
    wide = width > NECK_WIDTH
    if not wide[max(0, i0 - 12):i0 + 12].any():
        return None
    i = i0 if wide[i0] else max(range(max(0, i0 - 12), min(len(ss), i0 + 12)), key=lambda k: width[k])
    while i > 0 and wide[i - 1]:
        i -= 1
    s1 = ss[i]
    sc = s1 + math.sqrt(max(0.0, BASE_R ** 2 - (NECK_WIDTH / 2) ** 2))
    rows = np.abs(ss - sc) < 0.0015
    tcols = [tt[m[k]] for k in np.where(rows)[0] if m[k].any()]
    tc = float(np.mean([(c.min() + c.max()) / 2 for c in tcols])) if tcols else 0.0
    return sc * u + tc * t


def find_pieces(rgb: np.ndarray, background: np.ndarray, cam: OverheadCameraModel,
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
        c = _base_center(mask, np.asarray(st.xy, float), st.surface, cam, g)
        if c is None:
            u, t = g.axes(np.asarray(st.xy))
            near = mm & (dist < SEARCH_R)
            c = u * (np.percentile(P[near] @ u, 1) + BASE_R) + t * (P[near] @ t).mean()
        col = rgb[sl][mm & core].astype(np.float64).mean(axis=0)
        sat = (col[0] - col[2]) / max(col[0], 1.0)
        out.append((st, np.asarray(st.xy) + c, "b" if sat > COLOR_SPLIT else "w"))
    return out, mask


def detect_pieces(rgb: np.ndarray, background: np.ndarray, cam: OverheadCameraModel,
                  layout: ChessLayout = LAYOUT, classifier: KindClassifier | None = None) -> list[Detection]:
    """상공 RGB 사진 한 장 + 빈 작업대 사진 → 기물 목록."""
    clf = classifier or default_classifier()
    found, mask = find_pieces(rgb, background, cam, layout)
    g = _geometry(cam, layout)
    out: list[Detection] = []
    if not found:
        return out
    if clf is not None:
        X = np.stack([KindClassifier.features(piece_patch(rgb, mask, xy, st.surface, cam, g)) for st, xy, _ in found])
        scores = clf.scores(X)
        order = [clf.kinds.index(k) for k in KINDS]
        scores = scores[:, order]
    else:
        scores = np.tile(np.array([1.0 if k == "K" else 0.0 for k in KINDS]), (len(found), 1))  # 없으면 가장 큰 기물로
    for (st, xy, color), sc in zip(found, scores, strict=True):
        kind = KINDS[int(np.argmax(sc))]
        out.append(Detection(xy=xy, height=PIECE_SPECS[kind].height, color=color, kind=kind,
                             place=locate(xy, layout), surface=layout.surface_z(xy[0], xy[1]),
                             kind_scores=sc))
    return out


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
        out.append(Detection(xy=xy, height=PIECE_SPECS[k].height, color=c, kind=k, place=locate(xy, layout),
                             surface=surf, index=i))
    return out
