"""기물 종류 분류기(perception.KindClassifier) + 나이트 머리 방향 학습, 삼각대 RGB 인식 점검.

시뮬레이션에서 기물을 자리(판 칸·보관 칸·인계 위치)에 무작위로 세운 장면을 찍어 학습 자료를 만듭니다.
실물에서는 같은 흐름으로 '실제 상공 사진 + 사람이 단 종류'를 모아 다시 학습하면 됩니다(팀 계획의 캡처 학습).

    python scripts/train_kind_classifier.py                 # 학습 장면 300, 시험 장면 60
    python scripts/train_kind_classifier.py --train 100 --test 20

결과: models/kind_classifier.npz, 시험 장면에서의 검출(놓침·헛검출)·위치 오차·색·종류 정확도.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import chessbot  # noqa: E402,F401
from chessbot.env import ChessConfig  # noqa: E402
from chessbot.perception import (DEFAULT_CLASSIFIER, KindClassifier, _geometry,  # noqa: E402
                                 align_to_board, find_pieces, piece_patch, sites)
from chessbot.rollout import make_env  # noqa: E402


def random_scene(env, rng: np.random.Generator, fill: float) -> None:
    """모든 기물을 치운 뒤 자리의 fill 비율에 기물을 무작위(종류·색·방향·조금 어긋남)로 세웁니다."""
    L = env.config.layout
    for i in range(len(env.pieces)):
        env._park(i)
    st = sites(L)
    n = min(len(env.pieces), int(len(st) * fill))
    chosen = rng.choice(len(st), size=n, replace=False)
    ids = rng.permutation(len(env.pieces))[:n]
    for i, k in zip(ids, chosen, strict=True):
        x, y = st[k].xy
        j = 0.003 if st[k].place.startswith("sq:") else 0.002
        env._put(int(i), x + rng.uniform(-j, j), y + rng.uniform(-j, j), yaw=rng.uniform(-math.pi, math.pi))
    mujoco.mj_forward(env.model, env.data)


def packed_setup_scene(env, rng: np.random.Generator) -> None:
    """setup 태스크처럼 흑·백 보관 줄 32칸(26 mm 간격)을 모두 채운 밀집 장면을 만듭니다."""
    L = env.config.layout
    for c in ("w", "b"):
        ids = [i for i, (_, col, _) in enumerate(env.pieces) if col == c]
        rng.shuffle(ids)
        for slot, i in enumerate(ids):
            x, y = L.slot_xy(c, slot)
            env._put(int(i), x + rng.uniform(-0.002, 0.002), y + rng.uniform(-0.002, 0.002),
                     yaw=rng.uniform(-math.pi, math.pi))
    mujoco.mj_forward(env.model, env.data)


def collect(env, bg, cam, n_scenes: int, seed: int, fill: float):
    rng = np.random.default_rng(seed)
    X, y, yaw, stats = [], [], [], {"gt": 0, "found": 0, "miss": 0, "false": 0, "pos_err": [], "color_ok": 0}
    g = _geometry(cam, env.config.layout)
    for sc_i in range(n_scenes):
        if sc_i % 2 == 0:
            random_scene(env, rng, fill)
        else:
            packed_setup_scene(env, rng)
        rgb = env.render_tripod()
        found, mask = find_pieces(rgb, bg, cam, env.config.layout)
        gt = []
        for i in range(len(env.pieces)):
            p = env.piece_pose(i)
            if p[0] > -0.2:
                w, qx, qy, qz = p[3:7]
                gt.append((p[:2], env.pieces[i][1], env.pieces[i][2],
                           math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))))
        stats["gt"] += len(gt)
        used = set()
        for st, xy, color in found:
            d = [np.linalg.norm(g[0] - xy) for g in gt]
            j = int(np.argmin(d))
            if d[j] > 0.012 or j in used:
                stats["false"] += 1
                continue
            used.add(j)
            stats["found"] += 1
            stats["pos_err"].append(d[j])
            stats["color_ok"] += color == gt[j][1]
            X.append(KindClassifier.features(piece_patch(rgb, mask, xy, st.surface, cam, g)))
            y.append(gt[j][2])
            u, _ = g.axes(xy)
            yaw.append(gt[j][3] - math.atan2(u[1], u[0]))
        stats["miss"] += len(gt) - len(used)
    return np.array(X), np.array(y), np.array(yaw), stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=300)
    ap.add_argument("--test", type=int, default=60)
    ap.add_argument("--fill", type=float, default=0.35, help="자리 중 기물을 세우는 비율")
    ap.add_argument("--ridge", type=float, default=30.0)
    ap.add_argument("--out", default=str(DEFAULT_CLASSIFIER))
    a = ap.parse_args()

    env = make_env(ChessConfig(task="setup", cameras=True))
    env.reset(seed=0)
    bg = env.capture_background()
    cam, err, _ = align_to_board(bg, env.config.layout)  # 실물과 같게: 빈 판 사진을 체스판에 정렬한 카메라
    print(f"체스판 정렬: 재투영 오차 {err:.2f} px, 카메라 위치 {np.round(cam.pos, 3)}")
    t0 = time.time()
    Xtr, ytr, wtr, _ = collect(env, bg, cam, a.train, 1000, a.fill)
    Xte, yte, wte, st = collect(env, bg, cam, a.test, 2000, a.fill)
    clf = KindClassifier.fit(Xtr, ytr, ridge=a.ridge, meta={"train_scenes": a.train, "fill": a.fill})
    clf.fit_yaw(Xtr[ytr == "N"], wtr[ytr == "N"], ridge=a.ridge)
    pred = np.array(clf.predict(Xte))
    acc = float((pred == yte).mean())
    kn = yte == "N"
    d = (clf.rel_yaw(Xte[kn]) - wte[kn] + math.pi / 2) % math.pi - math.pi / 2  # 180도 주기 오차
    yerr = np.degrees(np.abs(d))
    clf.save(a.out)
    err = np.array(st["pos_err"]) * 1000
    print(f"학습 {len(ytr)}개, 시험 {len(yte)}개 ({time.time() - t0:.0f}s)")
    print(f"검출: 정답 {st['gt']}, 찾음 {st['found']}, 놓침 {st['miss']}, 헛검출 {st['false']}")
    print(f"위치 오차 mm: 평균 {err.mean():.2f}, 95% {np.percentile(err, 95):.2f}, 최대 {err.max():.2f}")
    print(f"색 정확도 {st['color_ok'] / max(1, st['found']):.4f}, 종류 정확도 {acc:.4f}")
    print(f"나이트 머리 방향(180도 주기) 오차: 중앙값 {np.median(yerr):.1f}도, 80% {np.percentile(yerr, 80):.1f}도, "
          f"30도 안 {np.mean(yerr < 30):.3f} ({kn.sum()}개)")
    kinds = sorted(set(yte))
    print("혼동(행=정답, 열=예측):", kinds)
    for k in kinds:
        print(k, [int(((yte == k) & (pred == q)).sum()) for q in kinds])
    print("저장:", a.out)
    env.close()


if __name__ == "__main__":
    main()
