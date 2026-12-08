"""두 카메라(삼각대 + 손목) 판 인식 시험. 로봇은 움직이지 않음(대기 자세에서 실행).

    python scripts/vision_test.py                 # 한 번 보고 결과
    python scripts/vision_test.py --truth a1w,a2w,h6b   # 정답과 비교(칸+색 w/b, 쉼표로)
결과 사진: outputs/real/vision_test_tripod.png, vision_test_wrist.png
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chessbot import board_vision as V  # noqa: E402
from chessbot import wrist_board as W  # noqa: E402
from chessbot.real_io import REAL_DIR, RealConfig  # noqa: E402


def grab(url: str, n: int = 3) -> np.ndarray:
    fs = []
    for _ in range(n):
        d = urllib.request.urlopen(url + "/frame.png", timeout=3).read()
        fs.append(cv2.imdecode(np.frombuffer(d, np.uint8), cv2.IMREAD_COLOR))
        time.sleep(0.1)
    return cv2.cvtColor(np.median(np.stack(fs), axis=0).astype(np.uint8), cv2.COLOR_BGR2RGB)


def bv_from_corners(C: np.ndarray) -> V.BoardView:
    uv = np.array([[u, v] for v in range(1, 8) for u in range(1, 8)], float)
    xy = np.array([C[v - 1, u - 1] for v in range(1, 8) for u in range(1, 8)], float)
    H, _ = cv2.findHomography(uv, xy)
    return V.BoardView(H=H, Hinv=np.linalg.inv(H), corners=C)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", default="")
    a = ap.parse_args()
    cfg = RealConfig.load()
    t = grab(cfg.tripod_url)
    w = grab(cfg.wrist_url)

    bv = V.find_board(t)
    emp = cv2.cvtColor(cv2.imread(str(REAL_DIR / "board_empty.png")), cv2.COLOR_BGR2RGB)
    emp_bv = bv_from_corners(np.load(REAL_DIR / "board_empty_corners.npy"))
    L_now = float(cv2.cvtColor(t, cv2.COLOR_RGB2LAB)[..., 0].mean())
    L_ref = float(cv2.cvtColor(emp, cv2.COLOR_RGB2LAB)[..., 0].mean())
    if abs(L_now - L_ref) > 15:
        print(f"주의: 삼각대 밝기가 빈 판 사진과 다름(지금 L {L_now:.0f}, 기준 {L_ref:.0f}): 조명이 바뀌었으면 기준과 같게")
    if bv is None:
        print("삼각대: 판 꼭짓점을 못 찾음(어둡거나 손·말이 가림) → 빈 판 사진 때 판 위치로 봄")
        bv = emp_bv
    tp, tfg = V.detect(t, bv, empty_board=V.warp_to(emp, emp_bv, bv))
    tri = {p.square: p.color for p in tp}

    wb = W.WristBoard.load()
    wemp = cv2.cvtColor(cv2.imread(str(W.EMPTY_FILE)), cv2.COLOR_BGR2RGB)
    C = W.find_corners(w)
    shift = None if C is None else float(np.mean(np.linalg.norm(wb.to_img(
        np.array([[u, v] for v in range(1, 8) for u in range(1, 8)], float))
        - np.array([C[v - 1, u - 1] for v in range(1, 8) for u in range(1, 8)]), axis=1)))
    wp, wfg = W.detect(w, wb, wemp)
    wr = {p.square: p.color for p in wp}

    cv2.imwrite(str(REAL_DIR / "vision_test_tripod.png"), cv2.cvtColor(V.draw(t, bv, tp, tfg), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(REAL_DIR / "vision_test_wrist.png"), cv2.cvtColor(W.draw(W.last_aligned, wb, wp, wfg), cv2.COLOR_RGB2BGR))

    print("삼각대:", tri or "없음")
    print("손목  :", wr or "없음", "" if shift is None else f"(꼭짓점 어긋남 {shift:.1f} px)")
    # 방법 A: 받침이 칸 가운데서 벗어난 만큼(mm, 판 방향: +오른쪽 = h파일 쪽, +앞 = 8랭크 쪽)
    from chessbot.look_offset import LookLocator
    from chessbot.real_io import real_look_deg
    from chessbot.taught import load_taught
    loc = LookLocator(wb, wemp, load_taught(), real_look_deg())
    offs = loc.find_pieces(w)  # 덩어리마다 받침 → 칸(칸 가운데서 벗어난 말도)
    print("손목(받침 기준):", {k: v["color"] for k, v in sorted(offs.items(), key=lambda kv: (kv[0][1], kv[0][0]))} or "없음")
    for sq in [s for s in wr if s not in offs and loc.leaning_head_of(s, offs)]:
        print(f"    {sq}: {loc.leaning_head_of(sq, offs)} 말의 기울어 보인 머리로 보고 뺌")
        wr.pop(sq)
    for sq, o in offs.items():
        wr.setdefault(sq, o["color"])
    for sq in sorted(offs, key=lambda s: (s[1], s[0])):
        o = offs[sq]
        d_mm = o["d_uv"] * np.array([27.0, 25.0])  # 칸 폭(파일 27 mm, 랭크 25 mm)
        print(f"    {sq}: 받침 칸 가운데서 오른쪽 {d_mm[0]:+5.1f} mm, 앞 {d_mm[1]:+5.1f} mm"
              f"  → 로봇 xy {np.round(o['dxy'] * 1000, 1)} mm{'' if o['ok'] else ' (한도 넘음)'}")
    print(f"    (카메라 바로 아래 점: 판 좌표 {np.round(loc.nadir_uv, 2)})")
    both = sorted(set(tri) | set(wr), key=lambda s: (s[1], s[0]))
    print("합침  :", {s: (wr.get(s) or tri.get(s)) for s in both})
    if a.truth:
        truth = {x[:2]: x[2] for x in a.truth.split(",") if x}
        for name, seen in (("삼각대", tri), ("손목", wr), ("합침", {s: (wr.get(s) or tri.get(s)) for s in both})):
            hit = [s for s in truth if s in seen]
            miss = [s for s in truth if s not in seen]
            extra = [s for s in seen if s not in truth]
            col = [s for s in hit if seen[s] != truth[s]]
            print(f"  {name}: 맞음 {len(hit)}/{len(truth)}  놓침 {miss}  헛검출 {extra}  색 틀림 {col}")


if __name__ == "__main__":
    main()
