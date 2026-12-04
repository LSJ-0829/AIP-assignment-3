"""손으로 가르친 64칸 집기 자세(scripts/teach_squares.py)를 읽고, 그 자세로 내려가고 올라가는 경로를 만듭니다.

배치 좌표 → IK 로 칸을 찾으면 판 위치·관절 영점·집게 길이 오차(4~8 mm)가 그대로 쌓입니다. 여기서는 칸마다
실물 팔을 직접 맞춰 기록한 관절값(= 그 칸에서 기물을 쥐는 자세)을 정답으로 쓰고, 기구학은 '그 자세에서 위로
몇 cm' 같은 상대 이동에만 씁니다. 순기구학 FK(q_t)를 기준점으로 삼으므로 절대 오차는 상대 이동에 거의 들어가지 않습니다.

파일 형식(config/taught_squares.json):
    {"version": 1, "order": [...64칸...], "squares": {"d4": {"raw": {"shoulder_pan.pos": 도, ..., "gripper.pos": 0~100},
     "q_model_deg": [5개], "tip_mm": [x, y, z], "time": "..."}, ...}}
raw = lerobot 관절값(캘리브레이션 기준). 실행할 때는 raw → 모델 각(RealRobot과 같은 변환)으로 바꿔 씁니다.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TAUGHT_FILE = ROOT / "config" / "taught_squares.json"
ORDER = [f + str(r) for r in range(1, 9) for f in "abcdefgh"]  # a1, b1, ..., h1, a2, ..., h8
BODY = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
BOARD_H = 0.025  # 판 두께(m): 판 밖 자리(작업대 위)는 이만큼 더 들어 올림
# 판 밖 자리(2026-12-03 사용자 결정): 보관 자리는 판 양옆에 색마다 2줄 x 8칸, 인계 자리는 로봇 오른쪽 앞.
#   sw0..sw15 = 흰 기물 보관(로봇 왼쪽 = a파일 쪽), sb0..sb15 = 주황 기물 보관(로봇 오른쪽 = h파일 쪽)
#   0~7 = 판에 가까운 줄(로봇 쪽 → 카메라 쪽), 8~15 = 바깥 줄. hand = 인계 자리.
N_SLOTS = 16
STORAGE = {c: [f"s{c}{k}" for k in range(N_SLOTS)] for c in ("w", "b")}
HAND = "hand"
SPOTS = STORAGE["w"] + STORAGE["b"] + [HAND]


def is_square(name: str) -> bool:
    return len(name) == 2 and name[0] in "abcdefgh" and name[1] in "12345678"


def slot_name(color: str, k: int) -> str:
    return STORAGE[color][k]


CAP_ERR = 0.002  # 수직 경로 IK 오차가 이보다 커지면
CAP_MIN_H = 0.03  # 이 높이(m) 위에서는 더 올리지 않고 멈춤


def load_taught(path: Path = TAUGHT_FILE) -> dict:
    path = Path(path)
    if not path.exists():
        return {"version": 1, "order": ORDER, "squares": {}}
    d = json.loads(path.read_text(encoding="utf-8"))
    d.setdefault("squares", {})
    d["order"] = ORDER
    return d


def save_taught(data: dict, path: Path = TAUGHT_FILE) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)  # 기록 도중 끊겨도 파일이 깨지지 않게


def grid_check(tips_mm: dict[str, list], exclude: str | None = None, inlier_mm: float = 8.0):
    """기록한 손끝 위치(x, y mm)에 고른 격자(칸 번호 → 위치, 1차식)를 맞춰 칸마다 예상 위치와 차이를 구합니다.

    팔 모델 오차 때문에 잘 기록해도 4~5 mm 정도는 차이가 납니다. 크게 벗어난 칸(예: a1이 b1 자리에 기록됨)을 찾는 용도.
    exclude: 맞출 때 뺄 칸(그 칸을 새로 기록할 때 이전 값에 끌려가지 않게).
    반환: (예상 위치 함수 sq → (x, y), {칸: 차이 mm})
    """
    names = [sq for sq in tips_mm if sq != exclude]
    if len(names) < 6:
        return None, {}
    A = np.array([["abcdefgh".index(sq[0]), int(sq[1]) - 1, 1.0] for sq in names], float)
    B = np.array([tips_mm[sq][:2] for sq in names], float)
    w = np.ones(len(A))
    for _ in range(3):  # 크게 벗어난 칸은 빼고 다시 맞춤
        X, *_ = np.linalg.lstsq(A * w[:, None], B * w[:, None], rcond=None)
        res = np.linalg.norm(A @ X - B, axis=1)
        w = (res < inlier_mm).astype(float)
        if w.sum() < 6:
            w = np.ones(len(A))

    def predict(sq: str) -> np.ndarray:
        return np.array(["abcdefgh".index(sq[0]), int(sq[1]) - 1, 1.0]) @ X

    return predict, {sq: float(np.linalg.norm(predict(sq) - np.asarray(tips_mm[sq][:2]))) for sq in tips_mm}


def raw_to_model_q(raw: dict, adapter, offsets_deg) -> np.ndarray:
    """lerobot 관절값 dict → 모델 관절각 5개(rad). RealRobot.read_q와 같은 변환."""
    obs = {f"{n}.pos": float(raw[f"{n}.pos"]) for n in BODY}
    obs["gripper.pos"] = float(raw.get("gripper.pos", 0.0))
    q = adapter.action_to_sim(obs)
    return q[:5] - np.radians(np.asarray(offsets_deg, float))


class TaughtPlanner:
    """기록한 칸 자세 + 그 자세 기준 수직 이동 경로."""

    def __init__(self, data: dict, adapter, offsets_deg, kin=None):
        from chessbot.kinematics import ArmKinematics
        self.kin = kin or ArmKinematics()
        self.q = {sq: raw_to_model_q(v["raw"], adapter, offsets_deg) for sq, v in data["squares"].items()}
        self._cache: dict[tuple, list[np.ndarray]] = {}

    def has(self, sq: str) -> bool:
        return sq in self.q

    def grasp_q(self, sq: str) -> np.ndarray:
        if sq not in self.q:
            raise KeyError(f"{sq} 칸은 아직 기록하지 않았습니다(scripts/teach_squares.py --squares {sq})")
        return self.q[sq].copy()

    def tip(self, sq: str) -> tuple[np.ndarray, np.ndarray]:
        return self.kin.fk(self.grasp_q(sq))

    # ---- 자세(방향)를 그대로 두고 손끝 위치만 옮기는 IK
    def solve_keep_orientation(self, pos: np.ndarray, rot: np.ndarray, seed: np.ndarray,
                               iters: int = 60) -> tuple[np.ndarray, float, float]:
        import mujoco
        from chessbot.kinematics import _rot_error
        k = self.kin
        m, d = k.model, k.data
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        q = np.asarray(seed, float).copy()
        # 관절 한계: 실물 범위(k.lo/hi). 기록 자세가 그 밖이면 기록 자세까지는 허용.
        lo = np.minimum(k.lo, q)
        hi = np.maximum(k.hi, q)
        # 위치가 우선, 방향은 그다음(팔이 5축이라 손목이 한계에 닿으면 기울기를 조금 바꿔서라도 위치를 맞춤)
        ep = er = np.zeros(3)
        for _ in range(iters):
            d.qpos[k.qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            cur = d.site_xmat[k.site].reshape(3, 3)
            ep = pos - d.site_xpos[k.site]
            er = _rot_error(rot, cur)
            if np.linalg.norm(ep) < 2e-4 and np.linalg.norm(er) < 5e-3:
                break
            mujoco.mj_jacSite(m, d, jp, jr, k.site)
            Jp, Jr = jp[:, k.vadr], jr[:, k.vadr]
            free = np.ones(5, bool)
            for _pass in range(3):  # 한계에 붙어 바깥으로 밀리는 관절은 빼고 다시 풂(active set)
                # 우선순위 IK: 1) 위치를 정확히, 2) 남는 자유도(영공간)로 방향을 최대한
                P = Jp * free
                Pp = P.T @ np.linalg.inv(P @ P.T + 1e-6 * np.eye(3))
                dq = Pp @ ep
                N = (np.eye(5) - Pp @ P) * free[None, :]
                R = Jr @ N
                dq = dq + N @ (R.T @ np.linalg.solve(R @ R.T + 1e-3 * np.eye(3), er - Jr @ dq))
                blocked = ((q <= lo + 1e-6) & (dq < 0)) | ((q >= hi - 1e-6) & (dq > 0))
                if not (blocked & free).any():
                    break
                free &= ~blocked
            q = np.clip(q + np.clip(dq, -0.15, 0.15), lo, hi)
        return q, float(np.linalg.norm(ep)), float(np.linalg.norm(er))

    def vertical_path(self, sq: str, dz_from: float, dz_to: float, step: float = 0.0005,
                      grasp_dz: float = 0.0, dxy=(0.0, 0.0)) -> tuple[list[np.ndarray], float]:
        """칸 sq의 기록 자세(+grasp_dz)에서 위로 dz_from → dz_to(m)까지 손끝이 곧게 움직이는 관절각 열.

        dz = 0이고 grasp_dz = 0인 끝점은 기록한 관절값 그대로입니다. (경로, 가장 큰 위치 오차 m).
        dxy: 기록 자세에서 수평으로 옮긴 만큼(월드 x, y m). 손목 카메라로 본 실제 기물 위치에 맞출 때(hover_servo)."""
        dxy = (round(float(dxy[0]), 4), round(float(dxy[1]), 4))
        shifted = dxy != (0.0, 0.0)
        key = (sq, round(dz_from, 5), round(dz_to, 5), round(step, 6), round(grasp_dz, 5), dxy)
        if key in self._cache:
            return [q.copy() for q in self._cache[key][0]], self._cache[key][1]
        q_t = self.grasp_q(sq)
        p_t, r_t = self.kin.fk(q_t)
        if shifted:
            # 기록 자세에서 수평으로 조금씩 이어 풀어 옮긴 자세를 시작점으로(해가 튀지 않게)
            off = np.array([dxy[0], dxy[1], 0.0])
            for t in np.linspace(0.0, 1.0, max(2, int(np.linalg.norm(off) / 0.002) + 2))[1:]:
                q_t, _, _ = self.solve_keep_orientation(p_t + t * off, r_t, q_t)
            p_t = p_t + off
        lo, hi = sorted((dz_from, dz_to))
        n = max(1, int(math.ceil((hi - lo) / step)))
        heights = np.linspace(lo, hi, n + 1)
        # 기록 자세에서 시작해 위로 이어 풀면 해가 연속(관절이 튀지 않음)
        seq, worst = [], 0.0
        q = q_t.copy()
        if grasp_dz != 0.0 or lo > 0.0:
            # 시작 높이까지 미리 한 번 이어 풂
            for h in np.linspace(0.0, lo + grasp_dz, max(2, int(abs(lo + grasp_dz) / 0.002) + 2))[1:]:
                q, _, _ = self.solve_keep_orientation(p_t + np.array([0, 0, h]), r_t, q)
        for h in heights:
            dz = h + grasp_dz
            if abs(dz) < 1e-9:
                q = q_t.copy()
                ep = 0.0
            else:
                q, ep, _ = self.solve_keep_orientation(p_t + np.array([0, 0, dz]), r_t, q)
            if ep > CAP_ERR and h > CAP_MIN_H and seq:
                # 로봇 가까운 칸(d1·e1·f1)은 4.5 cm쯤 위부터 손목이 한계에 닿아 곧게 못 올라감 →
                # 거기서 멈춤(그 높이면 쥔 폰이 이웃 기물보다 충분히 높음). 2026-12-03 실측
                break
            worst = max(worst, ep)
            seq.append(q.copy())
        if dz_from > dz_to:
            seq.reverse()
        self._cache[key] = ([q.copy() for q in seq], worst)
        return seq, worst

    def hover_q(self, sq: str, lift: float) -> np.ndarray:
        path, _ = self.vertical_path(sq, 0.0, lift)
        return path[-1]
