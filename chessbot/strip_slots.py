"""삼각대 사진에서 파란 보관 띠를 찾아 칸(보관 자리) 좌표를 계산(2026-12-04, 1단계: 대략 위치).

보관 띠를 파랗게 칠해(흰 말이 흰 종이 위에서 안 보여서) 색으로 띠를 갈라낼 수 있게 됨. 띠마다
  1) 파란 덩어리의 네 모서리 → 2열 x 8행 격자(평면 원근 변환) → 칸 가운데 사진 좌표,
  2) 삼각대 3D 자세(판 꼭짓점으로 구함)로 그 픽셀을 책상 면(판 윗면 - 판 두께)에 투영 → 판 좌표계(m),
  3) 가르친 64칸 손끝으로 맞춘 '칸 번호 → 로봇 xy' 1차식으로 로봇 좌표.
번호: 카메라 쪽 끝 줄이 0·1, 그 줄에서 바깥쪽 칸이 짝수(0), 판 쪽 칸이 홀수(1), 다음 줄 2·3 ... 로봇 쪽으로.
(2026-12-04 사용자 결정: 문서의 '0 = 판 쪽'이 아니라 지금까지 텔레옵으로 가르쳐 로봇이 놓아 온 대로 '0 = 바깥쪽')
어느 띠가 흰(sw)/주황(sb)인지는 가르친 sw0·sb0 위치가 어느 띠에 가까운지로 정함.
판 밖은 1차식을 바깥으로 늘려 쓰는 것이라 1 cm 안팎 치우칠 수 있음(예전 SPOT_BIAS) → 2단계에서 손목으로 맞춤.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from chessbot import board_vision as V

ROWS, COLS = 8, 2
ADJUST_FILE = Path(__file__).resolve().parents[1] / "config" / "strip_slot_adjust.json"  # 칸별 수동 보정(mm, 판 방향)


def load_adjust() -> dict:
    if ADJUST_FILE.exists():
        return json.loads(ADJUST_FILE.read_text(encoding="utf-8"))
    return {}


def save_adjust(d: dict) -> None:
    ADJUST_FILE.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


_Z_SLOPE: tuple | None = None


def model_z_slope(pl) -> tuple[float, float]:
    """판 64칸 손끝(실제로는 모두 판 윗면 같은 높이)에 맞춘 평면의 기울기(dz/dx, dz/dy). 팔 모델 높이 오차가 위치에 따라
    기울어 있음(2026-12-04: x 1 cm당 +1.1 mm → 같은 모델 높이면 로봇 가까운 sw14가 sw0보다 약 17 mm 높게 내려감)."""
    global _Z_SLOPE
    if _Z_SLOPE is None:
        from chessbot.taught import ORDER
        P = np.array([pl.tip(s)[0] for s in ORDER if pl.has(s)])
        A = np.column_stack([P[:, 0], P[:, 1], np.ones(len(P))])
        c, *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
        _Z_SLOPE = (float(c[0]), float(c[1]))
    return _Z_SLOPE


def storage_z(pl, xy=None, name: str | None = None) -> float:
    """보관 칸 집기·놓기 손끝 모델 높이(m). 기본은 평평(사용자가 좋다고 한 sw0의 모델 z 39.8 mm) + 칸별 높이 보정(_z_mm).
    2026-12-04: 판 64칸 기울기(1 cm당 +1.1 mm)를 보관 칸에 적용했더니 sw14가 18 mm 낮아져 놓을 때 폰이 쓰러짐.
    보관 32칸(책상 높이에서 직접 가르침)은 기울기가 거의 0이라 평평하게. "_z_anchor_xy"가 있을 때만 기울기를 씀(지금은 지움)."""
    adj = load_adjust()
    if "_z_m" not in adj:
        adj["_z_m"] = round(float(pl.tip("sw1")[0][2]), 4)
        adj["_z_note"] = "sw0(출발점 sw1 자세 높이)에서 사용자가 좋다고 한 높이"
        save_adjust(adj)
    z0 = float(adj["_z_m"])
    if name:
        zmm = adj.get("_z_mm", {})
        if name in zmm:  # 사람이 맞춘 칸별 높이
            z0 += float(zmm[name]) / 1000
        elif len(name) > 2 and name[:2] in ("sw", "sb") and name[2:].isdigit():
            # 줄(행)에 따라 고르게: 카메라 쪽 끝 줄 0 mm(sw0에서 맞음) → 로봇 쪽 끝 줄 _z_row_end_mm(sw14·sb14에서 맞음).
            # 2026-12-04: 가운데 sb8이 너무 높았음(보정 0)
            row = int(name[2:]) // 2
            z0 += float(adj.get("_z_row_end_mm", -10.0)) * row / 7.0 / 1000
    if xy is None or "_z_anchor_xy" not in adj:
        return z0
    sx, sy = model_z_slope(pl)
    ax, ay = adj["_z_anchor_xy"]
    return z0 + sx * (float(xy[0]) - ax) + sy * (float(xy[1]) - ay)


def board_dirs(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """로봇 xy에서 판 방향 단위벡터(오른쪽 = a→h 파일, 앞 = 1→8 랭크)."""
    return M[0] / np.linalg.norm(M[0]), M[1] / np.linalg.norm(M[1])
BOARD_THICK = 0.025  # m, chessbot.taught.BOARD_H와 같음


@dataclass
class Strip:
    corners: np.ndarray  # (4, 2) 사진 좌표: [카메라쪽-판쪽, 카메라쪽-바깥, 로봇쪽-바깥, 로봇쪽-판쪽]
    H: np.ndarray  # 격자(u = 열 0~2, v = 행 0~8) → 사진
    area: int


def blue_mask(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(cv2.GaussianBlur(rgb, (5, 5), 0), cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, (90, 50, 60), (130, 255, 255))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))


def _quad(mask_k: np.ndarray) -> np.ndarray:
    """덩어리 → 네 모서리(볼록 껍질을 4점으로 줄임, 안 되면 최소 사각형)."""
    cnt, _ = cv2.findContours(mask_k, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(cnt, key=cv2.contourArea))
    peri = cv2.arcLength(hull, True)
    for eps in (0.02, 0.03, 0.05, 0.08):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            return ap.reshape(4, 2).astype(float)
    return cv2.boxPoints(cv2.minAreaRect(hull)).astype(float)


CACHE_FILE = Path(__file__).resolve().parents[1] / "outputs" / "real" / "strip_cache.json"


def _good(s: Strip) -> bool:
    """띠 모양이 그럴듯한지: 긴 변 / 짧은 변이 3~6(2 x 8칸)."""
    q = s.corners
    short = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[3] - q[2])) / 2
    long = (np.linalg.norm(q[2] - q[1]) + np.linalg.norm(q[0] - q[3])) / 2
    return short > 5 and 2.5 < long / short < 6.5


def stable_strips(rgb: np.ndarray, bv: V.BoardView) -> list[Strip]:
    """find_strips + 저장한 모양: 말이 많이 서 있어 파란 부분이 가려지면(넓이가 저장한 것의 80 % 미만이거나 모양이 이상)
    저장한 모양을 씀. 잘 보일 때 모양은 저장(2026-12-04 흰 띠에 흰 말이 가득해 모서리를 잘못 잡음)."""
    found = find_strips(rgb, bv)
    cache = []
    if CACHE_FILE.exists():
        for d in json.loads(CACHE_FILE.read_text(encoding="utf-8")):
            q = np.array(d["corners"], float)
            src = np.array([[0, 0], [COLS, 0], [COLS, ROWS], [0, ROWS]], float)
            H, _ = cv2.findHomography(src, q)
            cache.append(Strip(q, H, int(d["area"])))
    out = []
    for c in cache:
        m = [f for f in found if np.linalg.norm(f.corners.mean(0) - c.corners.mean(0)) < 60]
        f = m[0] if m else None
        if f is not None and _good(f) and f.area >= 0.8 * c.area:
            out.append(f)
        else:
            out.append(c)
    for f in found:  # 저장에 없던 띠
        if all(np.linalg.norm(f.corners.mean(0) - o.corners.mean(0)) >= 60 for o in out):
            out.append(f)
    out = out[:2]
    if len(out) == 2 and all(_good(s) for s in out):
        CACHE_FILE.write_text(json.dumps([{"corners": s.corners.tolist(), "area": s.area} for s in out]), encoding="utf-8")
    return out


def find_strips(rgb: np.ndarray, bv: V.BoardView, min_area: int = 2000) -> list[Strip]:
    m = blue_mask(rgb)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    ks = sorted((k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= min_area), key=lambda k: -st[k, cv2.CC_STAT_AREA])[:2]
    board_c = bv.to_img([[4.0, 4.0]])[0]
    out = []
    for k in ks:
        q = _quad((lab == k).astype(np.uint8))
        # 긴 변 방향 = 행(8칸). 꼭짓점 순서를 [카메라쪽-판쪽, 카메라쪽-바깥, 로봇쪽-바깥, 로봇쪽-판쪽]으로
        c = q.mean(0)
        ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
        q = q[np.argsort(ang)]  # 둘레 순서
        e = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
        if e[0] + e[2] > e[1] + e[3]:  # q0→q1이 짧은 변(칸 2개 폭)이 되게
            q = np.roll(q, -1, axis=0)
        # 짧은 변 두 개: (q0,q1), (q2,q3). 카메라 쪽(사진 아래, y 큼) 짧은 변을 앞에
        if q[0:2, 1].mean() < q[2:4, 1].mean():
            q = q[[2, 3, 0, 1]]
        # 그 짧은 변에서 판 쪽 점을 [0]으로
        if np.linalg.norm(q[0] - board_c) > np.linalg.norm(q[1] - board_c):
            q = q[[1, 0, 3, 2]]
        src = np.array([[0, 0], [COLS, 0], [COLS, ROWS], [0, ROWS]], float)  # (열, 행)
        H, _ = cv2.findHomography(src, q)
        out.append(Strip(q, H, int(st[k, cv2.CC_STAT_AREA])))
    return out


def cell_px(strip: Strip, idx: int) -> np.ndarray:
    """칸 번호(0~15) → 사진 좌표. 행 = idx // 2(카메라 쪽 0). 격자 열 0 = 판 쪽이라 짝수 번호(바깥쪽) = 격자 열 1."""
    r, k = divmod(idx, 2)
    c = 1 - k
    p = np.array([[[c + 0.5, r + 0.5]]], float)
    return cv2.perspectiveTransform(p, strip.H)[0, 0]


def piece_in_cell(rgb: np.ndarray, strip: Strip, idx: int, radius_cells: float = 0.36) -> tuple[np.ndarray, np.ndarray] | None:
    """삼각대 사진에서 칸 idx 근처에 놓인 말의 받침 중심을 격자 좌표(열 u, 행 v)로. 반환 (받침 격자 좌표, 칸 가운데 격자 좌표).
    파란 띠 위에서 파랗지 않은 덩어리 중 칸 가까이 있는 것 → 가장 아래(카메라 쪽) 끝 = 받침 앞 끝 → 받침 반지름만큼 로봇 쪽."""
    r, k = divmod(idx, 2)
    cell = np.array([1 - k + 0.5, r + 0.5])
    hsv = cv2.cvtColor(cv2.GaussianBlur(rgb, (5, 5), 0), cv2.COLOR_RGB2HSV)
    blue = cv2.inRange(hsv, (90, 25, 60), (130, 255, 255)) > 0
    Hs = hsv[..., 1].astype(int)
    piece = (~blue) & (((Hs < 40) & (hsv[..., 2] > 110)) | (((hsv[..., 0] < 25) | (hsv[..., 0] > 160)) & (Hs > 80)))
    hh, ww = piece.shape
    ys, xs = np.mgrid[0:hh, 0:ww]
    g = cv2.perspectiveTransform(np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2).astype(np.float64),
                                 np.linalg.inv(strip.H)).reshape(hh, ww, 2)
    near = (np.abs(g[..., 0] - cell[0]) < 1.0) & (g[..., 1] > cell[1] - 1.6) & (g[..., 1] < cell[1] + 1.0)
    m = (piece & near).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    kk = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[kk, cv2.CC_STAT_AREA] < 15:
        return None
    py, px = np.nonzero(lab == kk)
    gv = g[py, px]
    # 카메라 쪽 = 행 v가 작은 쪽(행 0이 카메라 쪽 끝). 받침 앞 끝 = v가 가장 작은 화소들
    front = gv[:, 1] <= np.percentile(gv[:, 1], 5)
    base = np.array([float(np.median(gv[front, 0])), float(gv[front, 1].mean()) + radius_cells])
    return base, cell


def pixel_to_table(pose: V.CamPose, xy, z: float = -BOARD_THICK) -> np.ndarray:
    """사진 픽셀 → 판 좌표계(m)에서 높이 z 평면 위의 점."""
    R, _ = cv2.Rodrigues(pose.rvec)
    t = pose.tvec.reshape(3)
    C = -R.T @ t
    d = R.T @ (np.linalg.inv(pose.K) @ np.array([xy[0], xy[1], 1.0]))
    s = (z - C[2]) / d[2]
    return C + s * d


def board_m_to_robot(p_board: np.ndarray, M: np.ndarray) -> np.ndarray:
    """판 좌표계(m) → 로봇 xy(m). M: [f, r, 1] → 로봇 xy(가르친 64칸 손끝으로 맞춘 1차식, 칸 가운데 = 번호)."""
    fr = np.array([p_board[0] / V.SQ_U - 0.5, p_board[1] / V.SQ_V - 0.5, 1.0])
    return fr @ M


def slot_target(name: str, res: dict, data: dict) -> tuple[str, tuple[float, float], np.ndarray]:
    """계산한 칸 → (출발점 자세 이름: 가르친 판 밖 자리 중 가장 가까운 것, 그 자세에서 옮길 xy(m), 목표 xy)."""
    from chessbot.taught import is_square
    col, idx = ("w" if name.startswith("sw") else "b"), int(name[2:])
    target = np.asarray(res[col][idx]["robot"], float)
    offs = {k: np.array(v["tip_mm"][:2]) / 1000 for k, v in data["squares"].items()
            if not is_square(k) and "tip_mm" in v}
    base = min(offs, key=lambda k: np.linalg.norm(offs[k] - target))
    d = target - offs[base]
    return base, (float(d[0]), float(d[1])), target


def set_slot(run, name: str, res: dict, data: dict) -> tuple[str, tuple[float, float], np.ndarray]:
    """run(taught_pick.Runner)의 수평 오프셋·높이 보정을 계산 칸에 맞춰 두고 (출발점, dxy, 목표 xy) 반환."""
    base, dxy, target = slot_target(name, res, data)
    run.dxy = dxy
    run.zoff = storage_z(run.pl, target, name) - float(run.pl.tip(base)[0][2])
    return base, dxy, target


def compute_slots(rgb: np.ndarray, bv: V.BoardView, M: np.ndarray, taught_px: dict[str, np.ndarray],
                  spot_bias=(0.0, 0.0, 0.0)) -> dict:
    """{'w': [16개 {'px', 'board', 'robot'}], 'b': [...]} 와 띠 목록. taught_px: 가르친 sw0·sb0의 사진 좌표(색 정하기용)."""
    pose = V.camera_pose(bv)
    spot_bias = np.asarray(spot_bias, float)
    adjust = load_adjust()
    strips = stable_strips(rgb, bv)
    if len(strips) < 2:
        return {"strips": strips}
    # 가르친 sw0가 더 가까운 띠 = 흰 줄
    d0 = [np.linalg.norm(s.corners.mean(0) - taught_px["sw0"]) for s in strips]
    w_i = int(np.argmin(d0))
    res = {"strips": strips, "w_strip": w_i}
    for col, si in (("w", w_i), ("b", 1 - w_i)):
        cells = []
        for idx in range(16):
            px = cell_px(strips[si], idx)
            pb = pixel_to_table(pose, px)
            # 판 밖 치우침 보정: 가르친 손끝→판 좌표 1차식이 카메라와 파일 방향으로 약 1 cm 어긋남(real_tasks.SPOT_BIAS,
            # 2026-12-04 두 띠 모두 y가 +15 mm 안팎으로 같은 쪽에 치우쳐 나옴 → 띠가 아니라 식의 치우침)
            robot = board_m_to_robot(pb - spot_bias, M)
            name = ("sw" if col == "w" else "sb") + str(idx)
            u_r, u_f = board_dirs(M)
            strip_adj = adjust.get("_strip", {}).get(col)  # 띠 전체 보정(mm, 오른쪽·앞): 2026-12-04 주황 띠가 통째로 바깥쪽으로 어긋남
            if isinstance(strip_adj, list):
                robot = robot + (strip_adj[0] * u_r + strip_adj[1] * u_f) / 1000
            if isinstance(adjust.get(name), list):  # 사람이 보고 맞춘 칸별 보정(mm, 오른쪽·앞)
                robot = robot + (adjust[name][0] * u_r + adjust[name][1] * u_f) / 1000
            cells.append({"px": px, "board": pb, "robot": robot})
        res[col] = cells
    return res
