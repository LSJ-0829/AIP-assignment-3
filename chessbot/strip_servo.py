"""파란 보관 띠 위에서 손목 카메라로 칸 가운데·말 가운데에 손을 맞추기(2026-12-04, 3단계).

띠를 파랗게 칠해 빈 자리 사진 없이 손목 사진 한 장으로 가를 수 있음:
  - 파란 화소 = 칸(흰 칸 선으로 나뉘어 칸마다 덩어리 하나)
  - 띠 영역(파란 덩어리들의 볼록 껍질) 안에서 파랗지도 어둡지도 않은 큰 덩어리 = 말(흰·주황 모두). 가는 흰 칸 선은
    열림 연산과 크기로 뺌.
놓을 때는 목표 픽셀(p_star: 집게 바로 아래 말이 보이는 곳, chessbot.hover_servo 보정)에서 가장 가까운 파란 칸의 가운데로,
집을 때는 가장 가까운 말의 가운데로 손을 옮김(사진 오차 → 손 이동: J, 되풀이). 비었는지도 같은 사진으로 판단.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np

from chessbot import hover_servo as HS

DEBUG_DIR = HS.DEBUG_DIR
MIN_CELL_PX = 400
MIN_PIECE_PX = 500
TOL_PX = 4.0
ITERS = 4
GAIN = 0.8
MAX_OFFSET = 0.020  # m: 계산한 칸 위치에서 이보다 많이 옮겨야 하면 잘못 찾은 것


def analyze(rgb: np.ndarray, in_strip: bool = True) -> dict:
    """{'blue': 마스크, 'cells': [(중심, 넓이)], 'pieces': [(중심, 넓이)], 'hull': 띠 영역 마스크}"""
    hsv = cv2.cvtColor(cv2.GaussianBlur(rgb, (5, 5), 0), cv2.COLOR_RGB2HSV)
    # 연한 칠(하늘색 줄무늬, 채도 34~38)도 칸으로: 채도 25 이상(2026-12-04 주황 띠에서 말로 잘못 잡힘)
    blue = cv2.inRange(hsv, (90, 25, 60), (130, 255, 255))
    blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    out = {"blue": blue, "cells": [], "pieces": [], "hull": np.zeros_like(blue)}
    n, lab, st, cen = cv2.connectedComponentsWithStats(blue, 8)
    big = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= MIN_CELL_PX]
    out["cells"] = [(cen[k].astype(float), int(st[k, cv2.CC_STAT_AREA])) for k in big]
    if not big:
        return out
    pts = np.column_stack(np.nonzero(np.isin(lab, big)))[:, ::-1].astype(np.int32)
    hull = cv2.convexHull(pts)
    cv2.fillConvexPoly(out["hull"], hull, 255)
    # 말: 띠 안에서 흰 말(거의 무채색: 채도 < 25, 밝음) 또는 주황 말(색상 주황, 채도 > 60). 가는 흰 칸 선은 열림으로 뺌
    H, Sat, Val = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    white = (Sat < 25) & (Val > 90)
    orange = ((H < 25) | (H > 160)) & (Sat > 60) & (Val > 60)
    region = out["hull"] > 0 if in_strip else np.ones_like(blue, bool)  # star: 폰이 띠 밖에 놓여도 찾게
    notblue = region & (blue == 0) & (white | orange)
    m = cv2.morphologyEx(notblue.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n2, lab2, st2, cen2 = cv2.connectedComponentsWithStats(m, 8)
    out["pieces"] = [(cen2[k].astype(float), int(st2[k, cv2.CC_STAT_AREA])) for k in range(1, n2)
                     if st2[k, cv2.CC_STAT_AREA] >= MIN_PIECE_PX]
    out["piece_mask"] = m
    return out


def nearest(items, p, max_px: float):
    best = None
    for c, a in items:
        d = float(np.linalg.norm(c - p))
        if d <= max_px and (best is None or d < best[1]):
            best = (c, d)
    return None if best is None else best[0]


def cal_for(servo: HS.HoverServo, run, base: str) -> tuple[dict | None, str]:
    """base 자세의 p_star·J. 잰·빌린 값이 없으면 판 밖 잰 자리 중 기울기가 가장 가까운 값(높이는 같음)."""
    c, how = servo.for_spot(base, run.pl)
    if c is not None:
        return c, how
    meas = {k: v for k, v in servo.measured().items() if not (len(k) == 2 and k[0] in "abcdefgh") and run.pl.has(k)}
    if not meas:
        return None, "판 밖 잰 자리 없음"
    pitch, _ = servo.spot_geom(run.pl, base)
    k = min(meas, key=lambda s: abs(servo.spot_geom(run.pl, s)[0] - pitch))
    return meas[k], f"{k} 값(기울기 {pitch:.0f}도, 가장 가까운 판 밖 잰 자리)"


def look(run, base: str, wrist, c: dict, tag: str) -> tuple[np.ndarray, dict]:
    time.sleep(0.4)
    rgb = wrist.grab()
    res = analyze(rgb)
    p_star = np.array(c["p_star"], float)
    vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    vis[res["blue"] > 0] = (0.6 * vis[res["blue"] > 0] + 0.4 * np.array([255, 255, 0])).astype(np.uint8)
    for cc, _ in res["cells"]:
        cv2.circle(vis, tuple(int(v) for v in cc), 4, (255, 0, 0), -1)
    for pc, _ in res["pieces"]:
        cv2.circle(vis, tuple(int(v) for v in pc), 7, (0, 0, 255), 2)
    cv2.drawMarker(vis, tuple(int(v) for v in p_star), (0, 255, 0), cv2.MARKER_CROSS, 22, 2)
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(DEBUG_DIR / f"strip_{tag}.png"), vis)
    cv2.imwrite(str(DEBUG_DIR / f"strip_{tag}_raw.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return rgb, res


def occupied(run, base: str, dxy, wrist, servo: HS.HoverServo, tag: str = "") -> tuple[bool | None, str]:
    """그 칸 위(지금 손 위치)에서 말이 있는지: p_star 둘레(반 칸)에 말 덩어리가 있으면 차 있음."""
    c, how = cal_for(servo, run, base)
    if c is None:
        return None, how
    _, res = look(run, base, wrist, c, f"occ_{tag or base}")
    J = np.array(c["J"], float)
    half_cell_px = float(np.linalg.norm(J, axis=0).mean()) * 0.013
    p = nearest(res["pieces"], np.array(c["p_star"], float), half_cell_px)
    return p is not None, how


def align(run, base: str, wrist, servo: HS.HoverServo, mode: str, tag: str = "", log=print) -> tuple[float, float]:
    """run이 base 자세(+ run.dxy) 위에 있을 때: mode='place'면 칸 가운데, 'pick'이면 말 가운데에 맞춤. 최종 dxy 반환."""
    c, how = cal_for(servo, run, base)
    if c is None:
        log(f"  [띠 맞춤] {tag or base}: 보정 없음({how}) → 계산 위치 그대로")
        return run.dxy
    p_star = np.array(c["p_star"], float)
    J = np.array(c["J"], float)
    cell_px = float(np.linalg.norm(J, axis=0).mean()) * 0.026  # 칸 폭(약 26 mm)의 픽셀
    _, rot = run.pl.tip(base)
    A = HS.tool_axes(rot)
    start = np.array(run.dxy, float)
    dxy = start.copy()
    for it in range(ITERS):
        _, res = look(run, base, wrist, c, f"{mode}_{tag or base}_{it}")
        items = res["cells"] if mode == "place" else res["pieces"]
        p = nearest(items, p_star, 0.75 * cell_px)
        if p is None:
            log(f"  [띠 맞춤] {tag or base}: {'칸' if mode == 'place' else '말'}을 못 찾음 → 지금 위치로")
            break
        e = p_star - p
        log(f"  [띠 맞춤] {tag or base} {it + 1}번째: 남은 오차 {np.linalg.norm(e):.0f} px")
        if np.linalg.norm(e) < TOL_PX:
            break
        new = dxy + A @ (GAIN * np.linalg.solve(J, e))
        if np.linalg.norm(new - start) > MAX_OFFSET:
            log(f"  [띠 맞춤] {tag or base}: 계산 위치에서 {np.linalg.norm(new - start) * 1000:.0f} mm 넘게 옮겨야 함 → 멈춤")
            break
        dxy = new
        run.set_offset(base, tuple(dxy))
    log(f"  [띠 맞춤] {tag or base}: 계산 위치에서 ({(dxy - start)[0] * 1000:+.1f}, {(dxy - start)[1] * 1000:+.1f}) mm ({how})")
    return float(dxy[0]), float(dxy[1])
