"""집기 직전 손목 카메라로 실제 기물 위치에 손을 맞추기(가르친 자세 Runner용, 2026-12-04).

가르친 집기 자세는 '칸 가운데에 놓인 기물'을 쥐는 자세라, 기물이 칸 안에서 몇 mm 벗어나 있으면 못 집습니다.
그래서 집기 직전, 그 자리 위(기록 자세 + 들기 높이, 집게 벌린 채)에서 손목 사진을 찍어
  1) 같은 자세에서 미리 찍어 둔 '빈 자리 사진'과 비교해 기물 화소를 찾고(국소 무늬 상관: 그림자·조명 변화에 강함,
     밝은 칸 위 흰 기물도 무늬를 가려서 잡힘),
  2) 기물 중심(평균 이동으로 이웃 기물과 붙어도 가운데를 따라감)이 '가운데 놓인 기물이 보이는 곳'(p_star)에 오도록
     손을 수평으로 옮깁니다: 손 이동 d(도구 수평축 m) → 사진 이동 J d. d = J^-1 (p_star - p). 1~3번 되풀이.
p_star·J는 손목 카메라가 손에 고정이라 기울기(pitch)가 같으면 어느 자리에서나 거의 같아서, 기울기 10도 묶음마다 한 번
잽니다(scripts/hover_servo_cal.py star: 로봇이 폰을 직접 놓으면 그 자리가 곧 가운데).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from chessbot import align as AL
from chessbot.real_io import REAL_DIR

CAL_FILE = REAL_DIR / "hover_servo.json"
EMPTY_DIR = REAL_DIR / "hover_empty"
DEBUG_DIR = REAL_DIR / "hover_servo_last"
WIN = 11  # 국소 상관 창(px)
NCC_T = 0.4  # 이보다 안 닮으면 바뀐 화소(무늬 있는 곳)
FLAT_VAR = 20.0  # 두 사진 모두 이보다 밋밋하면 상관 대신 밝기·색 차이로
DL_T, DAB_T = 25.0, 12.0
PIECE_R_M = 0.010  # 평균 이동 반경(기물 받침 반지름 정도)
# 가르친 자세에서 최대 이만큼(m)까지만 옮김: 이웃 칸 기물(25 mm)보다 가까움. 넘으면 잘못 찾은 것
# (2026-12-04 시험: 보정 J가 관절 유격으로 실제보다 작게 재져 필요한 이동이 1.3배쯤 크게 계산됨 → 12 mm는 빠듯)
MAX_OFFSET = 0.020
TOL_PX = 4.0
ITERS = 4
GAIN = 0.8  # 한 번에 계산값의 이만큼만 옮김(J가 부정확해도 되풀이하며 수렴)


def pitch_bin(rot: np.ndarray) -> str:
    pitch = math.degrees(math.asin(float(np.clip(-rot[2, 2], -1, 1))))
    return str(int(round(pitch / 10.0) * 10))


def tool_axes(rot: np.ndarray) -> np.ndarray:
    """도구 x·y축을 수평면에 내려 정규화한 2x2(열 = 월드 xy 방향). 손목 카메라 사진 축은 이 축과 같이 돔."""
    A = rot[:2, :2].copy()
    for k in range(2):
        n = np.linalg.norm(A[:, k])
        A[:, k] = A[:, k] / n if n > 1e-6 else A[:, k]
    return A


JAW_DARK = 40  # 집게(카메라에 고정, 판 위가 아님): 이보다 어두운 곳 둘레는 뺌
EDGE_PX = 12  # 사진 가장자리(정렬 뒤 경계)는 뺌
MIN_ECC = 0.6  # 빈 자리 사진과 맞춘 정도가 이보다 낮으면 믿지 않음
last_ecc = 0.0


def changed_mask(cur: np.ndarray, empty: np.ndarray) -> np.ndarray:
    """빈 자리 사진을 지금 사진에 판 평면 기준으로 맞춘 뒤(chessbot.align) 바뀐 화소.
    2026-12-04: 같은 관절값으로 가도 손이 멈추는 곳이 달라 손목 사진이 10~20 px 어긋남 → 맞추지 않으면 칸 경계가 모두 잡힘."""
    global last_ecc
    M, last_ecc = AL.homography(cur, empty)
    ref, valid = AL.warp_ref_to_cur(empty, M, cur.shape)
    jaw = (cv2.cvtColor(cur, cv2.COLOR_RGB2GRAY) < JAW_DARK) | (cv2.cvtColor(empty, cv2.COLOR_RGB2GRAY) < JAW_DARK)
    jaw = cv2.dilate(jaw.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    keep = cv2.erode(valid, np.ones((2 * EDGE_PX + 1, 2 * EDGE_PX + 1), np.uint8)) > 0
    keep[:EDGE_PX], keep[-EDGE_PX:], keep[:, :EDGE_PX], keep[:, -EDGE_PX:] = False, False, False, False
    return _changed(cur, ref) * (keep & ~jaw).astype(np.uint8)


def _changed(cur: np.ndarray, empty: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(cv2.GaussianBlur(cur, (3, 3), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab0 = cv2.cvtColor(cv2.GaussianBlur(empty, (3, 3), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
    a, b = lab[..., 0], lab0[..., 0]
    k = (WIN, WIN)
    ma, mb = cv2.boxFilter(a, -1, k), cv2.boxFilter(b, -1, k)
    va = cv2.boxFilter(a * a, -1, k) - ma * ma
    vb = cv2.boxFilter(b * b, -1, k) - mb * mb
    cov = cv2.boxFilter(a * b, -1, k) - ma * mb
    ncc = cov / np.sqrt(np.maximum(va, 1e-3) * np.maximum(vb, 1e-3))
    flat = (va < FLAT_VAR) & (vb < FLAT_VAR)
    dL = a - b
    dL = dL - cv2.GaussianBlur(dL, (0, 0), 25)  # 넓게 바뀐 밝기(조명)는 뺌
    dab = np.linalg.norm(lab[..., 1:] - lab0[..., 1:], axis=2)
    # 무늬 있는 곳 = 상관(그림자는 무늬를 남겨 빠짐), 밋밋한 곳(어두운 칸 등) = 밝기 차이, 색이 바뀐 곳 = 주황 기물
    m = ((ncc < NCC_T) & ~flat) | ((np.abs(dL) > DL_T) & flat) | (dab > DAB_T)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))


def mean_shift(mask: np.ndarray, start: np.ndarray, r_px: float, iters: int = 15) -> tuple[np.ndarray, float]:
    """start에서 시작해 반경 r_px 안 바뀐 화소의 평균으로 옮겨 가기. (중심, 원 안 채움 비율)"""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return start, 0.0
    pts = np.stack([xs, ys], 1).astype(np.float64)
    c = np.asarray(start, float).copy()
    fill = 0.0
    for _ in range(iters):
        inside = np.sum((pts - c) ** 2, 1) < r_px * r_px
        n = int(inside.sum())
        fill = n / (math.pi * r_px * r_px)
        if n < 20:
            break
        c_new = pts[inside].mean(0)
        if np.linalg.norm(c_new - c) < 0.3:
            c = c_new
            break
        c = c_new
    return c, fill


class HoverServo:
    def __init__(self, cal: dict):
        self.cal = cal  # {"bins": {"90": {"p_star": [u, v], "J": [[..], [..]]}}, "open_pct": .., "lift": ..}

    @classmethod
    def load(cls) -> "HoverServo | None":
        if not CAL_FILE.exists():
            return None
        return cls(json.loads(CAL_FILE.read_text(encoding="utf-8")))

    def save(self) -> None:
        CAL_FILE.write_text(json.dumps(self.cal, indent=1), encoding="utf-8")

    def for_rot(self, rot: np.ndarray) -> dict | None:
        bins = self.cal.get("bins", {})
        if not bins:
            return None
        return bins.get(pitch_bin(rot))  # 다른 기울기 값은 빌려 쓰지 않음(p_star가 수십 px 다름)

    MAX_PITCH_DIFF = 3.0  # 도: 잰 자리와 기울기가 이보다 다르면 빌려 쓰지 않음(맞춤 안 함)
    MAX_HEIGHT_DIFF = 0.005  # m: 보는 높이(로봇 가까운 칸은 8 cm까지 못 올라감)

    @staticmethod
    def spot_geom(pl, name: str) -> tuple[float, float]:
        """(집기 자세 기울기 도, 들기 높이 m). 목표 위치(p_star)는 주로 이 둘로 정해짐."""
        _, rot = pl.tip(name)
        pitch = math.degrees(math.asin(float(np.clip(-rot[2, 2], -1, 1))))
        from chessbot.taught import BOARD_H, is_square
        lift = 0.08 + (0.0 if is_square(name) else BOARD_H)  # Runner.lift_of와 같게: 판 밖 자리는 판 두께만큼 더 들어 봄
        path, _ = pl.vertical_path(name, 0.0, lift, step=0.002)
        h = float(pl.kin.fk(path[-1])[0][2] - pl.tip(name)[0][2])
        return pitch, h

    def measured(self) -> dict[str, dict]:
        """잰 자리 → 값. 칸별로 잰 것(squares)과 기울기 묶음 대표 자리(bins의 square)를 모두."""
        out = {c["square"]: c for c in self.cal.get("bins", {}).values() if "square" in c}
        out.update(self.cal.get("squares", {}))
        return out

    def for_spot(self, name: str, pl) -> tuple[dict | None, str]:
        """잰 자리면 그 값. 아니면 기울기·들기 높이가 가장 비슷한 잰 자리의 값을 빌려 씀(차이가 크면 None = 맞춤 안 함).
        2026-12-04: 판 위 거리로 보간하면 기울기가 다른 칸 값이 섞임(칸마다 79~89도, 목표 위치가 30~40 px 다름)."""
        meas = self.measured()
        if name in meas:
            return meas[name], "잰 자리"
        if not meas:
            return None, "보정 없음"
        pitch, h = self.spot_geom(pl, name)
        best, cost = None, None
        for k in meas:
            if not pl.has(k):
                continue
            pk, hk = self.spot_geom(pl, k)
            dp, dh = abs(pk - pitch), abs(hk - h)
            if dp > self.MAX_PITCH_DIFF or dh > self.MAX_HEIGHT_DIFF:
                continue
            c = dp + dh * 1000 / 2.0
            if cost is None or c < cost:
                best, cost = k, c
        if best is None:
            return None, f"기울기 {pitch:.0f}도·높이 {h * 100:.1f} cm와 비슷한 잰 자리 없음"
        return meas[best], f"{best} 값 빌림(기울기 {pitch:.0f}도)"

    @staticmethod
    def empty_image(name: str) -> np.ndarray | None:
        p = EMPTY_DIR / f"{name}.png"
        if not p.exists():
            return None
        return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)

    def locate(self, rgb: np.ndarray, empty: np.ndarray, c: dict, start=None) -> tuple[np.ndarray | None, float]:
        p_star = np.array(c["p_star"], float)
        r_px = float(np.linalg.norm(np.array(c["J"], float), axis=0).mean()) * PIECE_R_M
        m = changed_mask(rgb, empty)
        if last_ecc < MIN_ECC:
            return None, 0.0
        p, fill = mean_shift(m, p_star if start is None else start, r_px)
        if fill < 0.15:
            return None, fill
        return p, fill

    OCC_FRAC = 0.25  # 말이 놓일 곳 둘레(원) 중 바뀐 화소 비율이 이보다 크면 '차 있음'

    def occupied(self, run, name: str, wrist, open_grip: bool = True) -> tuple[bool | None, float]:
        """name 자리 위(들기 높이, 집게 벌림)로 가서 손목 사진을 빈 자리 사진과 맞춰 비교: 말이 놓일 곳(p_star) 둘레가
        바뀌었으면 차 있음. (True/False, 비율) 또는 판단 못 하면(빈 자리 사진·보정 없음, 정렬 실패) (None, 0)."""
        empty = self.empty_image(name)
        c, _ = self.for_spot(name, run.pl)
        if empty is None or c is None:
            return None, 0.0
        run.dxy = (0.0, 0.0)
        run.go_hover(name)
        if open_grip:  # 말을 들고 확인할 때는 벌리지 않음(집게는 어두워서 비교에서 빠짐)
            run.grip(run.a.open, 0.4)
        time.sleep(0.4)
        rgb = wrist.grab()
        m = changed_mask(rgb, empty)
        if last_ecc < MIN_ECC:
            return None, 0.0
        p = np.array(c["p_star"], float)
        r_px = float(np.linalg.norm(np.array(c["J"], float), axis=0).mean()) * PIECE_R_M * 1.2
        h, w = m.shape
        yy, xx = np.mgrid[0:h, 0:w]
        disc = np.hypot(xx - p[0], yy - p[1]) < r_px
        frac = float(m[disc].mean()) if disc.any() else 0.0
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.circle(vis, tuple(int(v) for v in p), int(r_px), (0, 0, 255) if frac > self.OCC_FRAC else (0, 255, 0), 2)
        cv2.imwrite(str(DEBUG_DIR / f"occ_{name}.png"), vis)
        return frac > self.OCC_FRAC, frac

    def align(self, run, name: str, wrist, log=print) -> tuple[float, float]:
        """run(taught_pick.Runner)이 name 위(go_hover, 집게 벌림)에 있을 때 호출. 손을 옮기고 최종 dxy(월드 m)를 반환.
        못 찾거나 너무 멀면 (0, 0)(가르친 자세 그대로)."""
        empty = self.empty_image(name)
        _, rot = run.pl.tip(name)
        c, how = self.for_spot(name, run.pl)
        if empty is None or c is None:
            log(f"  [손목 맞춤] {name}: 맞춤 안 함({how if c is None else '빈 자리 사진 없음'}) → 기록 자세로")
            return 0.0, 0.0
        A = tool_axes(rot)
        J = np.array(c["J"], float)
        p_star = np.array(c["p_star"], float)
        dxy = np.array(run.dxy, float)  # 이미 옮긴 곳(방법 A 오프셋 등)에서 이어 맞춤
        start = dxy.copy()
        prev = None
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        for it in range(ITERS):
            time.sleep(0.4)
            rgb = wrist.grab()
            p, fill = self.locate(rgb, empty, c, start=prev)
            vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.drawMarker(vis, tuple(int(v) for v in p_star), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
            if p is not None:
                cv2.circle(vis, tuple(int(v) for v in p), 6, (0, 0, 255), 2)
            cv2.imwrite(str(DEBUG_DIR / f"{name}_{it}.png"), vis)
            if p is None:
                log(f"  [손목 맞춤] {name}: 기물을 못 찾음(채움 {fill:.2f}, 빈 자리 사진 맞춤 {last_ecc:.2f}) "
                    f"→ 지금까지 {np.round(dxy * 1000, 1)} mm")
                break
            e = p_star - p
            log(f"  [손목 맞춤] {name} {it + 1}번째: 남은 오차 {np.linalg.norm(e):.0f} px")
            if np.linalg.norm(e) < TOL_PX:
                break
            d_tool = GAIN * np.linalg.solve(J, e)
            new = dxy + A @ d_tool
            if np.linalg.norm(new - start) > MAX_OFFSET:
                log(f"  [손목 맞춤] {name}: {np.linalg.norm(new) * 1000:.0f} mm 옮겨야 함(한도 {MAX_OFFSET * 1000:.0f}) "
                    "→ 잘못 찾았을 수 있어 기록 자세로")
                run.set_offset(name, tuple(start))
                return float(start[0]), float(start[1])
            dxy = new
            run.set_offset(name, tuple(dxy))
            prev = p + J @ d_tool  # 옮긴 뒤 기물이 보일 곳에서 다시 찾기 시작
        log(f"  [손목 맞춤] {name}: 옮김 ({dxy[0] * 1000:+.1f}, {dxy[1] * 1000:+.1f}) mm ({how})")
        return float(dxy[0]), float(dxy[1])
