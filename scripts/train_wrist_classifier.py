"""손목 카메라 종류 분류기(chessbot.wrist) 학습. 무작위 장면에서 기물마다 정책의 '다시 보기' 자세(inspect_pose)로
손을 옮겨 손목 카메라 사진을 찍고, 잘라 낸 조각으로 능형 회귀 분류기를 학습합니다.

    python scripts/train_wrist_classifier.py                 # 학습 장면 40, 시험 장면 10
    python scripts/train_wrist_classifier.py --train 80 --test 20

결과: models/wrist_classifier.npz, 시험 정확도·혼동표.
실물: 손목 카메라 위치가 다르면 chessbot.wrist.WRIST_CROP을 맞추고, 종류를 아는 배치(시작 배치)에서 같은 자세로
찍은 실제 사진으로 다시 학습합니다(scripts/real_setup.py wrist-collect).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import chessbot  # noqa: E402,F401
from chessbot.env import ChessConfig  # noqa: E402
from chessbot.perception import KindClassifier  # noqa: E402
from chessbot.policy import ChessPolicy  # noqa: E402
from chessbot.rollout import make_env  # noqa: E402
from chessbot.wrist import DEFAULT_WRIST_CLASSIFIER, wrist_features  # noqa: E402
from train_kind_classifier import packed_setup_scene, random_scene  # noqa: E402


def collect(env, pol, n_scenes: int, seed: int, fill: float):
    rng = np.random.default_rng(seed)
    qadr = [env.model.jnt_qposadr[env.model.actuator_trnid[k, 0]] for k in range(5)]
    X, y = [], []
    for sc_i in range(n_scenes):
        if sc_i % 2 == 0:
            random_scene(env, rng, fill)
        else:
            packed_setup_scene(env, rng)
        for i in range(len(env.pieces)):
            p = env.piece_pose(i)
            if p[0] < -0.2:
                continue
            surf = env.config.layout.surface_z(p[0], p[1])
            for dx in (np.zeros(2), rng.uniform(-0.005, 0.005, size=2)):
                pol.pose = None
                pose = pol.inspect_pose(p[:2] + dx, surf)
                if pose is None:
                    continue
                q = pol.reachable(pose.pos, pose.pitch, pose.roll)
                env.data.qpos[qadr] = q
                mujoco.mj_forward(env.model, env.data)
                X.append(wrist_features(env.render_wrist()))
                y.append(env.pieces[i][2])
    return np.array(X), np.array(y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=40)
    ap.add_argument("--test", type=int, default=10)
    ap.add_argument("--fill", type=float, default=0.35)
    ap.add_argument("--ridge", type=float, default=30.0)
    ap.add_argument("--out", default=str(DEFAULT_WRIST_CLASSIFIER))
    a = ap.parse_args()
    cfg = ChessConfig(task="setup", cameras=True)
    env = make_env(cfg)
    env.reset(seed=0)
    pol = ChessPolicy(cfg, control_dt=env.control_dt)
    t0 = time.time()
    Xtr, ytr = collect(env, pol, a.train, 3000, a.fill)
    Xte, yte = collect(env, pol, a.test, 4000, a.fill)
    clf = KindClassifier.fit(Xtr, ytr, ridge=a.ridge, meta={"wrist": True, "train_scenes": a.train})
    pred = np.array(clf.predict(Xte))
    print(f"학습 {len(ytr)}개, 시험 {len(yte)}개 ({time.time() - t0:.0f}s), 종류 정확도 {(pred == yte).mean():.4f}")
    kinds = sorted(set(yte))
    print("혼동(행=정답, 열=예측):", kinds)
    for k in kinds:
        print(k, [int(((yte == k) & (pred == q)).sum()) for q in kinds])
    clf.save(a.out)
    print("저장:", a.out)
    env.close()


if __name__ == "__main__":
    main()
