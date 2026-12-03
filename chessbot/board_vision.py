"""삼각대 사진에서 체스판 칸과 기물 위치를 찾습니다(빈 작업대 사진·카메라 자세 보정 없이).

1. 판 찾기: OpenCV findChessboardCornersSB로 안쪽 꼭짓점 7x7을 찾아 판 좌표(u, v) ↔ 사진 호모그래피를 만듭니다.
   u = 파일 방향(a칸 = 0~1, h칸 = 7~8), v = 랭크 방향(1랭크 = 0~1, 8랭크 = 7~8), 판 윗면 평면.
   방향(실물 배치, 2026-12-03): 삼각대가 판 건너편(8랭크 쪽)에서 로봇을 봄 → 사진 위쪽 = 1랭크(로봇 쪽),
   사진 오른쪽 = a파일. 다르게 놓으면 RANK1_AT_TOP / FILE_A_AT_RIGHT를 바꿉니다.
2. 기물 찾기: 사진의 각 판 위 화소가 속한 칸의 색(밝은 칸/어두운 칸 각각의 중앙값)과 많이 다르면 전경으로 봅니다.
   전경 덩어리마다 가장 아래(카메라 쪽) 끝 = 받침 앞쪽 가장자리가 판 위에 닿은 점 → 판 좌표로 바꾸고
   받침 반지름만큼 로봇 쪽으로 옮긴 곳이 받침 중심, 그 칸이 기물 칸입니다(기물은 서 있어서 사진에서 위로 뻗음).
3. 색: 주황(채도 높음) / 흰(밝고 채도 낮음).

집기는 이 칸 이름으로 기록한 칸 자세(chessbot.taught)를 씁니다. 그래서 여기서는 칸만 맞히면 됩니다.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

FILES = "abcdefgh"
RANK1_AT_TOP = True  # 사진 위쪽이 1랭크(로봇 쪽)
FILE_A_AT_RIGHT = True  # 사진 오른쪽이 a파일
BASE_R_SQ = 0.36  # 받침 반지름(칸 단위, 약 9 mm / 25 mm)
DIFF_T = 30.0  # 흰 기물: 그 칸 기준 밝기(Lab L, 0~255)보다 이만큼 밝으면 전경
SAT_ORANGE = 100  # 주황 기물: HSV 채도(0~255)가 이보다 높으면 전경
MIN_AREA = 180
EMPTY_DL, EMPTY_DAB = 12.0, 5.0  # 빈 판과 비교(Lab): 흰 기물 받침 찾기용
GROW_FILL = 0.5  # 2026-12-03 사진 5장(흰 기물 5개 포함) 모두 맞은 값: 틈 5~8, 채움 0.5
GROW_GAP = 6  # px


@dataclass
class BoardView:
    H: np.ndarray  # 판 좌표(u, v) → 사진(x, y)
    Hinv: np.ndarray
    corners: np.ndarray  # (7, 7, 2) 사진 좌표, [rank 경계 1..7][file 경계 1..7]

    def to_img(self, uv) -> np.ndarray:
        p = np.asarray(uv, float).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, self.H).reshape(-1, 2)

    def to_board(self, xy) -> np.ndarray:
        p = np.asarray(xy, float).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, self.Hinv).reshape(-1, 2)

    def square_center_img(self, sq: str) -> np.ndarray:
        f, r = FILES.index(sq[0]), int(sq[1]) - 1
        return self.to_img([f + 0.5, r + 0.5])[0]


@dataclass
class PieceSeen:
    square: str
    color: str  # "w" 흰 / "b" 주황
    uv: np.ndarray  # 받침 중심(판 좌표, 칸 단위)
    foot_xy: np.ndarray  # 사진에서 받침 앞 끝
    area: int
    off_center: float  # 칸 중심에서 떨어진 거리(칸 단위)


def find_board(rgb: np.ndarray) -> BoardView | None:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # ACCURACY 옵션은 가끔(판 밖 물체·조명) 실패함: 실패하면 옵션을 줄여 다시(2026-12-03)
    E, A, N = cv2.CALIB_CB_EXHAUSTIVE, cv2.CALIB_CB_ACCURACY, cv2.CALIB_CB_NORMALIZE_IMAGE
    for flags in (E | A, E | A | N, E, E | N):
        ok, c = cv2.findChessboardCornersSB(g, (7, 7), flags=flags)  # 세 번째 위치 인자는 corners(출력)라 flags= 필수
        if ok:
            break
    else:
        return None
    G = c.reshape(7, 7, 2).astype(np.float64)
    # 행 = 사진 세로 방향, 열 = 사진 가로 방향이 되게 정리
    if abs((G[6, 0] - G[0, 0])[1]) < abs((G[0, 6] - G[0, 0])[1]):
        G = G.transpose(1, 0, 2)
    if G[6, :, 1].mean() < G[0, :, 1].mean():
        G = G[::-1]
    if G[:, 6, 0].mean() < G[:, 0, 0].mean():
        G = G[:, ::-1]
    # 이제 G[row, col]: row 0 = 사진 맨 위 경계, col 0 = 사진 맨 왼쪽 경계
    uv, xy = [], []
    for row in range(7):
        for col in range(7):
            v = (row + 1) if RANK1_AT_TOP else (7 - row)
            u = (7 - col) if FILE_A_AT_RIGHT else (col + 1)
            uv.append([u, v])
            xy.append(G[row, col])
    uv, xy = np.array(uv, float), np.array(xy, float)
    H, _ = cv2.findHomography(uv, xy)
    # 판 좌표 기준 [rank 경계][file 경계] 순서로 저장
    C = np.zeros((7, 7, 2))
    for (u, v), p in zip(uv.astype(int), xy):
        C[v - 1, u - 1] = p
    return BoardView(H=H, Hinv=np.linalg.inv(H), corners=C)


def _board_mask_and_parity(shape, bv: BoardView) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = shape[:2]
    ys, xs = np.mgrid[0:h, 0:w]
    uv = bv.to_board(np.stack([xs.ravel(), ys.ravel()], 1)).reshape(h, w, 2)
    # 기물은 서 있어서 사진에서 로봇 쪽(1랭크 바깥)으로 뻗음 → 그쪽은 판 밖 1.3칸까지 봄(받침은 판 안이어야 함)
    v_lo = -1.3 if RANK1_AT_TOP else 0.06
    v_hi = 7.94 if RANK1_AT_TOP else 9.3
    inside = (uv[..., 0] >= 0.06) & (uv[..., 0] <= 7.94) & (uv[..., 1] >= v_lo) & (uv[..., 1] <= v_hi)
    fi = np.floor(uv[..., 0]).astype(int)
    ri = np.floor(uv[..., 1]).astype(int)
    dark = ((fi + ri) % 2 == 0)  # a1(0,0) = 어두운 칸
    dark &= (ri >= 0) & (ri <= 7)  # 판 밖 테두리는 밝은 칸 기준으로 봄
    return inside, dark, uv


def _grow(ys: np.ndarray, xs: np.ndarray, D: np.ndarray, sq_px: float, fill: float | None = None
          ) -> tuple[np.ndarray, np.ndarray]:
    """흰 기물 덩어리를 '빈 판과 다른 곳'(D)을 따라 위·아래로 한 줄씩 늘림(아래 끝 = 받침 앞 끝).
    덩어리 가운데 폭의 fill 이상이 D인 줄까지만 이어 감: 기물 몸통은 꽉 차 있고, 그림자·반사 띠는 듬성듬성하거나
    한쪽으로 치우쳐서 멈춤. 위아래 최대 1칸 높이까지."""
    fill = GROW_FILL if fill is None else fill
    h, w = D.shape
    cx = float(np.median(xs))
    half = max(3.0, 0.35 * (xs.max() - xs.min() + 1))
    x0, x1 = max(0, int(cx - half)), min(w, int(cx + half) + 1)
    lim = int(1.0 * sq_px)
    rows = set(ys.tolist())
    y_lo, y_hi = ys.min(), ys.max()
    def walk(start: int, stop: int, step: int) -> int:
        end, gap = start, 0
        for y in range(start + step, stop, step):
            if D[y, x0:x1].mean() >= fill:
                end, gap = y, 0
            else:
                gap += 1
                if gap > GROW_GAP:  # 칸 경계선·받침 테두리 같은 짧은 틈은 건너뜀
                    break
        return end

    y_hi = walk(y_hi, min(h, y_hi + lim), 1)
    y_lo = walk(y_lo, max(-1, y_lo - lim), -1)
    add_y = [y for y in range(y_lo, y_hi + 1) if y not in rows]
    if not add_y:
        return ys, xs
    ay = np.repeat(add_y, x1 - x0)
    ax = np.tile(np.arange(x0, x1), len(add_y))
    return np.concatenate([ys, ay]), np.concatenate([xs, ax])


def warp_to(img: np.ndarray, bv_from: "BoardView", bv_to: "BoardView") -> np.ndarray:
    """img(bv_from 시점)를 판 평면 기준으로 bv_to 사진 좌표에 맞춤(삼각대가 조금 움직여도 빈 판 사진을 씀)."""
    return cv2.warpPerspective(img, bv_to.H @ bv_from.Hinv, (img.shape[1], img.shape[0]))


def detect(rgb: np.ndarray, bv: BoardView, diff_t: float = DIFF_T,
           empty_board: np.ndarray | None = None) -> tuple[list[PieceSeen], np.ndarray]:
    """판 위 기물 목록과 전경 마스크.

    empty_board: 빈 판 사진(이 사진 좌표에 맞춘 것, warp_to). 주면 흰 기물을 '빈 판과 다른 곳'으로 찾습니다
    (밝은 칸 위 흰 기물 아랫부분이 칸과 비슷해 받침을 한 칸 로봇 쪽으로 잘못 보던 문제, 2026-12-03 f5→f4, h7→h6).
    """
    inside, dark, uv = _board_mask_and_parity(rgb.shape, bv)
    blur = cv2.GaussianBlur(rgb, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_RGB2HSV)
    L = cv2.cvtColor(blur, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    # 실측(2026-12-03, C270): 판 칸 채도 25~45, 주황 기물 190 안팎, 그림자는 채도 그대로 어두워지기만 함.
    # → 주황 = 채도 높음, 흰 기물 = 그 칸 기준보다 '밝음'(그림자는 어두워서 빠짐)
    fu, fv = uv[..., 0] % 1.0, uv[..., 1] % 1.0
    core = inside & (fu > 0.2) & (fu < 0.8) & (fv > 0.2) & (fv < 0.8)
    brighter = np.zeros(rgb.shape[:2], np.float32)
    for parity in (True, False):
        ref = np.median(L[core & (dark == parity)])
        m = inside & (dark == parity)
        brighter[m] = L[m] - ref
    orange = (hsv[..., 1] > SAT_ORANGE) & (hsv[..., 2] > 50)
    white = (brighter > diff_t) & (hsv[..., 1] < 70)
    edge = (np.minimum(fu, 1 - fu) < 0.04) | (np.minimum(fv, 1 - fv) < 0.04)
    D = None
    if empty_board is not None:
        # 빈 판과 다른 곳(밝은 칸 위 흰 기물의 아랫부분까지 잡힘). 반사·그림자도 섞이므로 '받침 찾기'에만 씀
        lab = cv2.cvtColor(blur, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab0 = cv2.cvtColor(cv2.GaussianBlur(empty_board, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
        dL = lab[..., 0] - lab0[..., 0]
        dab = np.linalg.norm(lab[..., 1:] - lab0[..., 1:], axis=2)
        # 실측(2026-12-03): 밝은 칸 위 흰 기물 = 조금 어둡고 색이 바뀜(Δab 6~8), 그림자 = 어둡기만(Δab 1~3)
        D = ((dL > EMPTY_DL) | (dab > EMPTY_DAB)).astype(np.uint8)
        D = cv2.morphologyEx(D, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    # 주황·흰 전경을 따로 덩어리로 나눔(주황 기물이 밝은 판 테두리·나뭇결과 한 덩어리로 붙지 않게, 2026-12-03 f1)
    kern_open = np.ones((3, 3), np.uint8)
    kern_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 11))  # 머리·몸통이 끊기지 않게 세로로 이음
    sq_px = float(np.linalg.norm(bv.to_img(np.array([[4.0, 4.0]]))[0] - bv.to_img(np.array([[4.0, 5.0]]))[0]))
    fg = np.zeros(rgb.shape[:2], np.uint8)
    blobs = []  # (화소 ys, xs, 면적, 주황 여부)
    for is_orange, m in ((True, inside & orange), (False, inside & white & ~edge)):
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, kern_open)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kern_close)
        fg |= m
        n, lab_img, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        for k in range(1, n):
            area = int(stats[k, cv2.CC_STAT_AREA])
            if area < MIN_AREA:
                continue
            bw, bh = stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]
            ys, xs = np.nonzero(lab_img == k)
            if not is_orange and D is not None:
                # 밝은 칸에 걸친 부분이 빠져 납작해 보이는 흰 기물: 빈 판과 다른 곳을 따라 위아래로 이어 본 뒤 모양 판정
                ys, xs = _grow(ys, xs, D, sq_px)
                bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
            if not is_orange and bh < 1.1 * bw:  # 흰 기물은 세로로 김. 나뭇결 반사는 가로로 긴 띠(실측 2026-12-03)
                continue
            blobs.append((ys, xs, area, is_orange))
    out = []
    for ys, xs, area, is_orange in blobs:
        y_max = ys.max()
        foot = ys >= y_max - 3  # 가장 아래 줄 몇 개
        foot_xy = np.array([xs[foot].mean(), float(y_max)])
        fuv = bv.to_board(foot_xy)[0]
        # 사진 아래쪽 = 카메라 쪽 = 랭크가 큰 쪽(RANK1_AT_TOP). 받침 중심은 앞 끝에서 로봇 쪽(랭크 작은 쪽)으로 반지름만큼
        c_uv = fuv + np.array([0.0, -BASE_R_SQ if RANK1_AT_TOP else BASE_R_SQ])
        # 받침 중심이 칸 영역 밖이라도 한 칸 안이면 가장 가까운 끝 칸으로 봄(판 테두리에 놓인 기물, 2026-12-03 c1·f1)
        if not (-1.0 <= c_uv[0] <= 9.0 and -1.0 <= c_uv[1] <= 9.0):
            continue
        fi = int(np.clip(np.floor(c_uv[0]), 0, 7))
        ri = int(np.clip(np.floor(c_uv[1]), 0, 7))
        color = "b" if is_orange else "w"
        off = float(np.hypot(c_uv[0] - (fi + 0.5), c_uv[1] - (ri + 0.5)))
        out.append(PieceSeen(square=FILES[fi] + str(ri + 1), color=color, uv=c_uv, foot_xy=foot_xy, area=area,
                             off_center=off))
    # 같은 칸에 여러 덩어리면 큰 것 하나
    best: dict[str, PieceSeen] = {}
    for p in out:
        if p.square not in best or p.area > best[p.square].area:
            best[p.square] = p
    return sorted(best.values(), key=lambda p: (p.square[1], p.square[0])), fg


def draw(rgb: np.ndarray, bv: BoardView, pieces: list[PieceSeen], fg: np.ndarray | None = None) -> np.ndarray:
    img = rgb.copy()
    if fg is not None:
        img[fg > 0] = (0.5 * img[fg > 0] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
    for f in range(8):
        for r in range(8):
            sq = FILES[f] + str(r + 1)
            x, y = bv.square_center_img(sq)
            if sq in ("a1", "h1", "a8", "h8") or (f == 3 and r == 3):
                cv2.putText(img, sq, (int(x) - 8, int(y) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 255), 1)
    for p in pieces:
        x, y = p.foot_xy
        cv2.circle(img, (int(x), int(y)), 4, (0, 255, 0), -1)
        cx, cy = bv.to_img(p.uv)[0]
        cv2.circle(img, (int(cx), int(cy)), 3, (255, 0, 0), -1)
        cv2.putText(img, f"{p.square}{p.color}", (int(x) + 5, int(y) + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 255, 0), 1)
    return img


# ---------------------------------------------------------------------- 3D: 판 밖 자리(작업대 위 보관·인계)
# 판 좌표계(미터): X = 파일 방향(a칸 쪽 끝 0 → h칸 쪽), Y = 랭크 방향(1랭크 쪽 끝 0 → 8랭크), Z = 판 윗면에서 위로.
SQ_U = 0.027  # 파일 방향 칸 폭(m)
SQ_V = 0.025  # 랭크 방향 칸 폭(m)
FOVY_DEG = 36.2  # C270(640x480) 세로 화각: 2026-12-01 판 정렬로 구한 초점거리 738 px


@dataclass
class CamPose:
    K: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray

    def project(self, xyz) -> np.ndarray:
        p, _ = cv2.projectPoints(np.asarray(xyz, float).reshape(-1, 1, 3), self.rvec, self.tvec, self.K, None)
        return p.reshape(-1, 2)


def camera_pose(bv: BoardView, size=(640, 480), fovy_deg: float = FOVY_DEG) -> CamPose:
    """판 안쪽 꼭짓점 49개로 삼각대 카메라의 3D 자세(판 좌표계)를 구합니다(초점거리는 고정값)."""
    w, h = size
    f = (h / 2) / np.tan(np.radians(fovy_deg) / 2)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], float)
    obj, img = [], []
    for v in range(1, 8):
        for u in range(1, 8):
            obj.append([u * SQ_U, v * SQ_V, 0.0])
            img.append(bv.corners[v - 1, u - 1])
    ok, rvec, tvec = cv2.solvePnP(np.array(obj), np.array(img), K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("solvePnP 실패")
    return CamPose(K, rvec, tvec)


@dataclass
class SpotSeen:
    present: bool
    color: str | None  # "w" / "b" / None
    height_mm: float  # 받침 바닥에서 꼭대기까지(없으면 0)
    width_mm: float  # 받침 위 8 mm 높이에서의 폭
    fill: float  # 아래쪽 띠에서 전경 비율
    top_xy: np.ndarray | None = None


def inspect_spot(rgb: np.ndarray, pose: CamPose, base_xyz, r: float = 0.009, h_max: float = 0.065,
                 hsv: np.ndarray | None = None, empty: np.ndarray | None = None,
                 diff_t: float = 22.0) -> SpotSeen:
    """작업대(어두운 나무) 위 한 자리에 기물이 있는지, 색과 높이·폭.

    base_xyz: 받침 바닥 중심(판 좌표계, m). 그 위로 세운 반지름 r 원기둥의 사진 속 띠를 높이 1 mm마다 보고,
    주황(채도 높음)이나 흰색(밝고 채도 낮음) 화소가 띠 폭의 25 % 넘는 가장 높은 줄을 꼭대기로 봅니다.
    """
    if hsv is None:
        hsv = cv2.cvtColor(cv2.GaussianBlur(rgb, (3, 3), 0), cv2.COLOR_RGB2HSV)
    S, Vv = hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    orange = (S > SAT_ORANGE) & (Vv > 50)
    white = (Vv > 140) & (S < 70)
    if empty is not None:
        # 빈 자리 사진과 다른 화소만 기물(보관 자리 흰 종이·인계 상자 위에서도 흰 기물을 구분)
        lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (3, 3), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
        lab0 = cv2.cvtColor(cv2.GaussianBlur(empty, (3, 3), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
        changed = np.linalg.norm(lab - lab0, axis=2) > diff_t
        changed = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
        orange = orange & changed
        white = changed & ~orange
    H, W = S.shape
    b = np.asarray(base_xyz, float)
    hs = np.arange(0.0, h_max, 0.001)
    rows = []  # (높이, 오/흰/전체 비율, 중심 x, y, 반폭 px)
    for hh in hs:
        c = pose.project(b + [0, 0, hh])[0]
        e = pose.project([b + [r, 0, hh], b + [-r, 0, hh], b + [0, r, hh], b + [0, -r, hh]])
        half = max(2.0, float(np.max(np.abs(e[:, 0] - c[0]))))
        y = int(round(c[1]))
        x0, x1 = int(round(c[0] - half)), int(round(c[0] + half))
        if not (0 <= y < H) or x1 <= 0 or x0 >= W:
            rows.append((hh, 0.0, 0.0, 0.0, c, half))
            continue
        x0, x1 = max(0, x0), min(W, x1 + 1)
        o = float(orange[y, x0:x1].mean())
        wv = float(white[y, x0:x1].mean())
        rows.append((hh, o, wv, max(o, wv), c, half))
    fills = np.array([r_[3] for r_ in rows])
    low = fills[(hs >= 0.002) & (hs <= 0.015)]
    fill = float(low.mean()) if len(low) else 0.0
    present = fill > 0.25
    if not present:
        return SpotSeen(False, None, 0.0, 0.0, fill)
    # 주황은 배경과 헷갈리지 않으므로 아래 띠에 주황이 충분하면 주황(밝은 판·종이는 '흰색'으로 잡힐 수 있음)
    o_low = np.array([r_[1] for r_ in rows])[(hs >= 0.002) & (hs <= 0.015)]
    color = "b" if len(o_low) and float(o_low.mean()) > 0.2 else "w"
    idx = 1 if color == "b" else 2
    on = np.array([r_[idx] > 0.2 for r_ in rows])
    # 아래에서부터 이어진 마지막 줄(위에 떨어진 잡음은 무시: 3 mm 넘게 끊기면 멈춤)
    top_i, gap = 0, 0
    for i, v in enumerate(on):
        if v:
            top_i, gap = i, 0
        else:
            gap += 1
            if gap > 3 and i > 5:
                break
    k8 = int(np.argmin(np.abs(hs - 0.008)))
    hh, o8, w8, _, c8, half8 = rows[k8]
    frac8 = o8 if color == "b" else w8
    width = 2 * r * frac8 * 1000  # 띠 폭(2r) 중 전경 비율
    return SpotSeen(True, color, float(hs[top_i] * 1000), float(width), fill, rows[top_i][4])
