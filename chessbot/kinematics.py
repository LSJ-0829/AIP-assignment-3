"""정책이 쓰는 로봇 기구학: 손끝(TCP) 자세 표현, 순기구학, 역기구학(IK).

정책은 환경 내부에 접근하지 않고, 로봇 모델 파일(V자 그리퍼로 개조한 SO-101 MJCF, chessbot.gripper)만 따로 읽어 계산합니다.
(과제 2 dishbot.kinematics를 그대로 가져와 모델 경로만 바꿨습니다.)
실제 로봇에서도 자기 팔의 기구학은 알고 있으므로 정당한 정보입니다.

손끝 자세는 (위치, bearing, pitch, roll) 네 값으로 씁니다. SO-101은 팔 관절이 5개라
손끝이 향하는 방향(approach)은 항상 어깨 회전축을 지나는 연직면 안에 있어야 하기 때문입니다.
- bearing: 어깨 회전축에서 본 손끝의 방위각. 위치에서 자동으로 정합니다.
- pitch: approach가 수평에서 아래로 기운 각도. 90도 = 아래를 향함, 0도 = 수평 바깥쪽.
- roll: approach 축 둘레의 회전. 0이면 그리퍼가 닫히는 축(TCP x축)이 수평 접선 방향,
  +-90도면 위아래(연직면 안) 방향입니다.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
from so101_nexus import SO101_TCP_SITE_NAME

from chessbot.gripper import gripper_model_path, half_gap_to_angle

ARM_JOINTS = 5
PAN_AXIS_XY = np.array([0.0388353, 0.0])  # shoulder_pan 축의 위치 (로봇 모델의 shoulder body)
# 실물 팔로워 캘리브레이션(2026-12-01, lerobot-calibrate)의 관절 범위를 모델 각으로 옮긴 것(2도 여유).
# 모델 각 = 실물 각 - 관절 영점 차(판 꼭짓점 8곳으로 맞춘 값: 어깨 들기 12.36, 팔꿈치 -0.36, 손목 13.06도).
# 정책의 IK는 시뮬레이션 관절 한계와 이 범위가 겹치는 곳만 씁니다(실물 모터가 한계에서 잘라 내지 않게).
REAL_LIMITS_DEG = ((-92.3, 92.3), (-105.1, 80.3), (-95.3, 96.1), (-112.4, 86.2), (-178.0, 178.0))


def tcp_rotation(bearing: float, pitch: float, roll: float) -> np.ndarray:
    """TCP 회전행렬. 열 = (x: 그리퍼 닫힘축, y, z: approach)."""
    cb, sb = math.cos(bearing), math.sin(bearing)
    cp, sp = math.cos(pitch), math.sin(pitch)
    a = np.array([cp * cb, cp * sb, -sp])
    t = np.array([-sb, cb, 0.0])
    n = np.cross(a, t)
    x = math.cos(roll) * t + math.sin(roll) * n
    y = np.cross(a, x)
    return np.column_stack([x, y, a])


def bearing_of(pos: np.ndarray) -> float:
    return math.atan2(pos[1] - PAN_AXIS_XY[1], pos[0] - PAN_AXIS_XY[0])


def _rot_error(r_target: np.ndarray, r_cur: np.ndarray) -> np.ndarray:
    """r_cur를 r_target으로 돌리는 회전벡터 (월드 좌표)."""
    r = r_target @ r_cur.T
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, r.flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


class ArmKinematics:
    """로봇 단독 모델로 순기구학과 감쇠 최소제곱(DLS) IK를 계산합니다."""

    def __init__(self, orientation_weight: float = 0.35):
        self.model = mujoco.MjModel.from_xml_path(str(gripper_model_path()))
        self.data = mujoco.MjData(self.model)
        self.site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, SO101_TCP_SITE_NAME)
        names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
        jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
        self.qadr = np.array([self.model.jnt_qposadr[j] for j in jids])
        self.vadr = np.array([self.model.jnt_dofadr[j] for j in jids])
        real = np.radians(np.array(REAL_LIMITS_DEG))
        self.lo = np.maximum(self.model.jnt_range[jids, 0], real[:, 0])
        self.hi = np.minimum(self.model.jnt_range[jids, 1], real[:, 1])
        self.w = orientation_weight

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[self.qadr] = q[:ARM_JOINTS]
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, pos: np.ndarray, pitch: float, roll: float, q_seed: np.ndarray, iters: int = 60,
              tol: float = 5e-4) -> tuple[np.ndarray, float, float]:
        """손끝을 pos, pitch, roll로 보내는 관절각 5개와 (위치 오차 m, 자세 오차 rad)를 돌려줍니다.

        팔이 움직이는 연직면은 어깨 회전축에서 약간 비켜 있어서, approach의 수평 방향은
        목표 위치만으로 정할 수 없습니다. 그래서 매 반복마다 현재 approach의 수평 방향을
        그대로 목표 자세에 써서, pitch와 roll만 맞추고 수평 방향은 IK가 정하게 둡니다.
        (손끝이 거의 아래를 향하면 수평 방향이 정의되지 않으므로 목표 위치의 방위각을 씁니다.)
        """
        q = np.clip(np.asarray(q_seed[:ARM_JOINTS], dtype=np.float64), self.lo, self.hi)
        jp = np.zeros((3, self.model.nv))
        jr = np.zeros((3, self.model.nv))
        ep = er = np.zeros(3)
        b_pos = bearing_of(pos)
        mix = min(1.0, max(0.0, (math.cos(pitch) - 0.15) / 0.35))
        for _ in range(iters):
            self.data.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            cur = self.data.site_xmat[self.site].reshape(3, 3)
            a = cur[:, 2]
            b_cur = math.atan2(a[1], a[0]) if math.hypot(a[0], a[1]) > 1e-3 else b_pos
            d = (b_cur - b_pos + math.pi) % (2 * math.pi) - math.pi
            rot = tcp_rotation(b_pos + mix * d, pitch, roll)
            ep = pos - self.data.site_xpos[self.site]
            er = _rot_error(rot, cur)
            if np.linalg.norm(ep) < tol and np.linalg.norm(er) < 0.01:
                break
            mujoco.mj_jacSite(self.model, self.data, jp, jr, self.site)
            jac = np.vstack([jp[:, self.vadr], self.w * jr[:, self.vadr]])
            err = np.concatenate([ep, self.w * er])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), err)
            q = np.clip(q + np.clip(dq, -0.3, 0.3), self.lo, self.hi)
        return q, float(np.linalg.norm(ep)), float(np.linalg.norm(er))

    SEEDS_DEG = ([0, -30, 30, 90, -90], [0, 0, 0, 0, -90], [0, 40, -40, 60, -90], [0, -60, 60, -20, -90],
                 [0, 20, 20, -60, -90], [0, 90, -70, 70, -90], [0, 60, -90, 90, -90], [0, 90, -40, 30, -90])

    def solve_global(self, pos, pitch, roll, iters: int = 150):
        """여러 시작점에서 풀어 가장 좋은 해를 고릅니다. 계획 단계의 도달 가능성 검사에 씁니다."""
        pan = -bearing_of(pos)  # shoulder_pan은 양수가 -y 쪽으로 돌립니다
        best = None
        for s in self.SEEDS_DEG:
            seed = np.radians(s)
            seed[0] = pan
            seed[4] = np.clip(np.radians(-90) - roll, self.lo[4], self.hi[4])  # roll 매개변수 +1 = 관절 -1
            res = self.solve(np.asarray(pos, float), pitch, roll, seed, iters=iters)
            if best is None or res[1] + 0.02 * res[2] < best[1] + 0.02 * best[2]:
                best = res
        return best

    def track_line(self, a, b, pitch, roll, q0, n: int = 20):
        """a에서 b까지 직선을 q0부터 이어서 따라갈 때 (마지막 관절각, 가장 큰 위치 오차)."""
        q, worst = np.asarray(q0, float), 0.0
        for w in np.linspace(0.0, 1.0, n + 1)[1:]:
            q, ep, _ = self.solve(np.asarray(a) + (np.asarray(b) - np.asarray(a)) * w, pitch, roll, q)
            worst = max(worst, ep)
        return q, worst

    def self_collision(self, q: np.ndarray, grip: float = 0.012) -> bool:
        """관절각 q(팔 5개)에서 로봇 몸체끼리 부딪히는지(예: 손목 카메라 받침이 어깨에 닿음)."""
        self.data.qpos[self.qadr] = q[:ARM_JOINTS]
        g = self.model.jnt_qposadr[self.model.actuator_trnid[5, 0]]
        a = half_gap_to_angle(grip)  # grip = 집게 벌림(안쪽 면 간격 절반, m)
        self.data.qpos[g] = a
        if self.model.njnt > 6:
            self.data.qpos[g + 1] = a
        mujoco.mj_forward(self.model, self.data)
        return any(self.data.contact[i].dist < 0 for i in range(self.data.ncon))

    def path_self_collision(self, qs, grip: float = 0.016, stride: int = 2) -> bool:
        """궤적 qs 전체에서 로봇 몸체끼리 부딪히는 구간이 있는지 검사합니다(첫·끝 자세 포함)."""
        qs_list = list(qs)
        if not qs_list:
            return False
        idxs = list(range(0, len(qs_list), max(1, stride)))
        if idxs[-1] != len(qs_list) - 1:
            idxs.append(len(qs_list) - 1)
        return any(self.self_collision(qs_list[i], grip=grip) for i in idxs)

    def reachable(self, pos, pitch, roll=0.0, pos_tol=0.003, rot_tol=0.03) -> bool:
        _, ep, er = self.solve_global(pos, pitch, roll)
        return ep < pos_tol and er < rot_tol
