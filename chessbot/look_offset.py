"""대기 자세 손목 사진 한 장으로 말 받침이 칸 가운데서 벗어난 만큼(mm)을 재서 집기 자세를 옮기기(방법 A, 2026-12-04).

칸 위에서 다시 보고 맞추는 hover_servo(방법 B)와 달리 사진 한 장으로 판 전체를 한 번에 봅니다.
1. 지금 사진을 빈 판 사진 좌표로 맞추고(chessbot.align) 바뀐 화소(무늬 상관, hover_servo._changed)를 구함.
2. 칸마다 그 칸 가운데를 덮는 덩어리를 고르고, 덩어리 화소를 판 좌표(칸 단위)로 바꿈.
3. 위에서 보면 키 큰 말은 카메라 바로 아래 점(nadir)에서 바깥쪽으로 기울어 보이므로, nadir 쪽 끝 = 받침 가장자리로 보고
   받침 반지름만큼 바깥쪽이 받침 중심. 옆 방향은 받침 쪽 화소의 가운데. nadir 가까운 칸은 덩어리 중심.
   nadir는 대기 자세 관절값의 손끝 위치(카메라가 손 가까이 있음)를 판 좌표로 바꾼 근사값.
4. 칸 단위 차이 → 로봇 xy(m): 가르친 칸 손끝 위치에 맞춘 1차식(칸 번호 → xy)의 기울기.
"""

from __future__ import annotations

import numpy as np

from chessbot import align as AL
from chessbot import hover_servo as HS
from chessbot import wrist_board as WB

BASE_R_SQ = 0.36  # 받침 반지름(칸 단위, 약 9 mm)
NEAR_NADIR_SQ = 0.7  # 이보다 nadir에 가까운 칸은 덩어리 중심을 받침 중심으로
MAX_OFFSET = 0.012  # m: 이보다 크게 벗어났다고 나오면 믿지 않음(옆 칸 말과 붙어 보이는 경우 등)


class LookLocator:
    def __init__(self, wb: WB.WristBoard, empty: np.ndarray, data: dict, look_deg):
        from chessbot.kinematics import ArmKinematics
        from chessbot.taught import is_square
        self.wb, self.empty = wb, empty
        sq = {k: v for k, v in data["squares"].items() if is_square(k) and "tip_mm" in v}
        A = np.array([["abcdefgh".index(k[0]), int(k[1]) - 1, 1.0] for k in sq])
        B = np.array([v["tip_mm"][:2] for v in sq.values()]) / 1000
        self.M, *_ = np.linalg.lstsq(A, B, rcond=None)  # [f, r, 1] → 로봇 xy(m)
        p, _ = ArmKinematics().fk(np.radians(np.asarray(look_deg, float)))
        fr = np.linalg.solve(self.M[:2].T, p[:2] - self.M[2])
        self.nadir_uv = fr + 0.5  # 칸 번호(0부터) → 판 좌표(칸 가운데 = 번호 + 0.5)
        h, w = empty.shape[:2]
        ys, xs = np.mgrid[0:h, 0:w]
        self.uv = wb.to_board(np.stack([xs.ravel(), ys.ravel()], 1)).reshape(h, w, 2)

    def uv_to_xy_offset(self, d_uv) -> np.ndarray:
        return np.asarray(d_uv, float) @ self.M[:2]

    def base_uv(self, mask: np.ndarray, square: str) -> np.ndarray | None:
        import cv2
        f, r = "abcdefgh".index(square[0]), int(square[1]) - 1
        c = np.array([f + 0.5, r + 0.5])
        win = (np.abs(self.uv[..., 0] - c[0]) < 1.2) & (np.abs(self.uv[..., 1] - c[1]) < 1.2)
        m = (mask > 0) & win
        n, lab = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
        if n <= 1:
            return None
        disc = np.hypot(self.uv[..., 0] - c[0], self.uv[..., 1] - c[1]) < 0.3
        over = np.bincount(lab[disc].ravel(), minlength=n)
        over[0] = 0
        k = int(np.argmax(over))
        if over[k] < 15:
            return None
        pts = self.uv[lab == k]
        d = c - self.nadir_uv
        dist = float(np.linalg.norm(d))
        if dist < NEAR_NADIR_SQ:
            return pts.mean(0)
        u = d / dist  # nadir → 칸 방향(바깥쪽)
        v = np.array([-u[1], u[0]])
        t = (pts - self.nadir_uv) @ u
        s = (pts - self.nadir_uv) @ v
        t_near = float(np.percentile(t, 3))
        base = t < t_near + 2 * BASE_R_SQ  # 받침 쪽(nadir 쪽 끝에서 받침 지름만큼)
        lat = float(np.median(s[base]))
        return self.nadir_uv + u * (t_near + BASE_R_SQ) + v * lat

    def locate(self, rgb: np.ndarray, squares) -> dict[str, dict]:
        """지금 대기 자세 사진에서 squares(기물이 있다고 본 칸)마다 받침 판 좌표와 로봇 xy 오프셋(m)."""
        M, ecc = AL.homography(rgb, self.empty)
        al, valid = AL.warp_cur_to_ref(rgb, M, self.empty.shape)
        mask = HS._changed(al, self.empty) * valid
        out = {}
        for sq in squares:
            b = self.base_uv(mask, sq)
            if b is None:
                continue
            f, r = "abcdefgh".index(sq[0]), int(sq[1]) - 1
            d_uv = b - np.array([f + 0.5, r + 0.5])
            dxy = self.uv_to_xy_offset(d_uv)
            out[sq] = {"uv": b, "d_uv": d_uv, "dxy": dxy, "ok": bool(np.linalg.norm(dxy) <= MAX_OFFSET)}
        return out

    MIN_BLOB_PX = 650  # 이보다 작은 덩어리는 잡음(2026-12-04: 폰 761~1557 px, 그림자·판 자국 166~572 px)
    SAT_ORANGE = 100

    def find_pieces(self, rgb: np.ndarray) -> dict[str, dict]:
        """칸 가운데를 보지 않고, 바뀐 덩어리마다 받침 위치를 추정해 그 받침이 놓인 칸을 기물 칸으로.
        칸 가운데서 벗어나 놓인 말도 잡힘(2026-12-04 b2 주황 폰이 8 mm 비껴 있어 칸 가운데 원의 14%만 덮어 놓침)."""
        import cv2
        M, ecc = AL.homography(rgb, self.empty)
        al, valid = AL.warp_cur_to_ref(rgb, M, self.empty.shape)
        mask = HS._changed(al, self.empty) * valid
        inside = (self.uv[..., 0] > -0.4) & (self.uv[..., 0] < 8.4) & (self.uv[..., 1] > -0.4) & (self.uv[..., 1] < 8.4)
        mask = mask * inside.astype(np.uint8)
        sat = cv2.cvtColor(cv2.GaussianBlur(al, (5, 5), 0), cv2.COLOR_RGB2HSV)[..., 1]
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
        out: dict[str, dict] = {}
        for k in range(1, n):
            if st[k, cv2.CC_STAT_AREA] < self.MIN_BLOB_PX:
                continue
            sel = lab == k
            pts = self.uv[sel]
            b = self._base_from_pts(pts)
            f, r = int(np.floor(b[0])), int(np.floor(b[1]))
            if not (0 <= f <= 7 and 0 <= r <= 7):
                continue
            sq = "abcdefgh"[f] + str(r + 1)
            d_uv = b - np.array([f + 0.5, r + 0.5])
            dxy = self.uv_to_xy_offset(d_uv)
            color = "b" if float(np.mean(sat[sel] > self.SAT_ORANGE)) > 0.25 else "w"
            area = int(st[k, cv2.CC_STAT_AREA])
            if sq not in out or area > out[sq]["area"]:
                out[sq] = {"uv": b, "d_uv": d_uv, "dxy": dxy, "ok": bool(np.linalg.norm(dxy) <= MAX_OFFSET),
                           "color": color, "area": area}
        self.last_mask, self.last_aligned, self.last_ecc = mask, al, ecc
        return out

    def leaning_head_of(self, square: str, found) -> str | None:
        """square가 found(받침으로 찾은 칸) 중 어떤 말의 바로 바깥쪽 이웃이면 그 칸. 위에서 보면 키 큰 말의 머리가
        nadir 반대쪽 이웃 칸 가운데를 덮어 칸 가운데 방식이 그 칸도 잡음(2026-12-04 e5 말 → e6 오검출)."""
        f, r = "abcdefgh".index(square[0]), int(square[1]) - 1
        c = np.array([f + 0.5, r + 0.5])
        for s in found:
            if s == square:
                continue
            cs = np.array(["abcdefgh".index(s[0]) + 0.5, int(s[1]) - 0.5])
            d = cs - self.nadir_uv
            n = float(np.linalg.norm(d))
            if n < NEAR_NADIR_SQ:
                continue
            if np.linalg.norm(c - (cs + d / n)) < 0.75:
                return s
        return None

    def _base_from_pts(self, pts: np.ndarray) -> np.ndarray:
        c = pts.mean(0)
        d = c - self.nadir_uv
        dist = float(np.linalg.norm(d))
        if dist < NEAR_NADIR_SQ:
            return c
        u = d / dist
        v = np.array([-u[1], u[0]])
        t = (pts - self.nadir_uv) @ u
        s = (pts - self.nadir_uv) @ v
        t_near = float(np.percentile(t, 3))
        base = t < t_near + 2 * BASE_R_SQ
        return self.nadir_uv + u * (t_near + BASE_R_SQ) + v * float(np.median(s[base]))
