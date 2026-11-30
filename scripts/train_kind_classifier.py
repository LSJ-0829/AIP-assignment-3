"""기물 종류 분류기(perception.KindClassifier) 학습 + 상공 RGB 인식 점검.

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
from chessbot.perception import (DEFAULT_CLASSIFIER, KindClassifier, OverheadCameraModel,  # noqa: E402
                                 find_pieces, piece_patch, sites)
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


def collect(env, bg, cam, n_scenes: int, seed: int, fill: float):
    rng = np.random.default_rng(seed)
    X, y, stats = [], [], {"gt": 0, "found": 0, "miss": 0, "false": 0, "pos_err": [], "color_ok": 0}
    for _ in range(n_scenes):
        random_scene(env, rng, fill)
        rgb = env.render_overhead()
        found, mask = find_pieces(rgb, bg, cam, env.config.layout)
        gt = [(env.piece_pose(i)[:2], env.pieces[i][1], env.pieces[i][2]) for i in range(len(env.pieces))
              if env.piece_pose(i)[0] > -0.2]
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
            X.append(KindClassifier.features(piece_patch(rgb, mask, xy, st.surface, cam)))
            y.append(gt[j][2])
        stats["miss"] += len(gt) - len(used)
    return np.array(X), np.array(y), stats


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
    cam = OverheadCameraModel.from_layout(env.config.layout)
    t0 = time.time()
    Xtr, ytr, _ = collect(env, bg, cam, a.train, 1000, a.fill)
    Xte, yte, st = collect(env, bg, cam, a.test, 2000, a.fill)
    clf = KindClassifier.fit(Xtr, ytr, ridge=a.ridge, meta={"train_scenes": a.train, "fill": a.fill})
    pred = np.array(clf.predict(Xte))
    acc = float((pred == yte).mean())
    clf.save(a.out)
    err = np.array(st["pos_err"]) * 1000
    print(f"학습 {len(ytr)}개, 시험 {len(yte)}개 ({time.time() - t0:.0f}s)")
    print(f"검출: 정답 {st['gt']}, 찾음 {st['found']}, 놓침 {st['miss']}, 헛검출 {st['false']}")
    print(f"위치 오차 mm: 평균 {err.mean():.2f}, 95% {np.percentile(err, 95):.2f}, 최대 {err.max():.2f}")
    print(f"색 정확도 {st['color_ok'] / max(1, st['found']):.4f}, 종류 정확도 {acc:.4f}")
    kinds = sorted(set(yte))
    print("혼동(행=정답, 열=예측):", kinds)
    for k in kinds:
        print(k, [int(((yte == k) & (pred == q)).sum()) for q in kinds])
    print("저장:", a.out)
    env.close()


if __name__ == "__main__":
    main()
