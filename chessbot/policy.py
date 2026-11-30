"""직접 작성한 정책: 집기·놓기 스킬 + 태스크별 상태 기계.

정책의 입력은 관측(obs)뿐입니다. info는 평가에만 씁니다.
- 상태 기반(cameras=False): 관절각 + 기물 자세(번호 → 색·종류는 알려짐). 인식이 완벽할 때의 기준 성능.
- 카메라 기반(cameras=True): 관절각 + 상공 카메라 RGB(+ 보정 때 찍은 빈 작업대 사진). 기물 위치·색·종류는 perception.detect_pieces.
행동은 control_mode="pd_joint_pos"의 관절 목표각 6개(마지막 = 그리퍼 한쪽 손가락 이동량, m)입니다.

구조
- 태스크 흐름은 파이썬 제너레이터로 씁니다. 제너레이터가 step마다 행동을 하나 내보내고(yield), 다음 관측을 받습니다.
- 손끝 경로는 손끝 자세(위치, pitch, roll) 사이를 어깨 회전축 기준 원기둥 좌표(방위·반지름·높이)로 보간하고,
  매 step IK(chessbot.kinematics)를 앞 해에서 이어 풀어 관절각을 만듭니다. 받침 위를 가로지르지 않고 둘레로 돕니다.
- 집기: 위(가능하면 pitch 90도)에서 접근 → 손가락을 기물 굵기 + 7 mm로 벌림 → 내려가 쥠 → 거슬러 올라감.
  손가락이 이웃 칸 기물에 닿지 않도록 집게 닫힘축을 판의 대각선 방향(45도)으로 둡니다(대각선 이웃이 가장 멂).
  판의 먼 줄처럼 아래를 향한 채 닿지 않는 곳은 pitch를 10도씩 낮춰(최소 40도) 닿는 자세를 찾습니다.
- 잡기 확인: 쥔 뒤 그리퍼 손가락 위치(관절각 피드백)가 기물 굵기만큼 벌어져 있으면 잡힘, 거의 닫혔으면 놓침.
  실제 로봇에서도 그리퍼 모터 위치로 똑같이 확인할 수 있습니다. 놓치면 다시 보고 다시 집습니다(최대 max_retries).

태스크 흐름
- sort : 대기 자세에서 인계 위치를 봄 → 말이 있으면 색 판별 → 그 색 줄의 다음 칸으로 → 반복
- clear: 보관 줄에서 색별로 다음 빈칸을 셈 → 판 위 기물을 로봇에 가까운 것부터(clear_order) 회수 → 다시 보고 반복
- setup: 보관 줄의 기물 종류를 모두 판별 → 색·종류에 맞는 빈 시작 칸을 정함 → setup_order 순서로 배치
  ("storage": 줄 앞에서부터 = 초안의 계획, "far_first": 로봇에서 먼 칸부터 = 이미 놓은 기물 위로 손이 지나가지 않음)
"""

from __future__ import annotations

import math
from collections.abc import Generator
from dataclasses import dataclass

import numpy as np
from so101_nexus import component_slice
from so101_nexus.observations import JointPositions

from chessbot.env import LOOK_DEG, ChessConfig, PiecePoses
from chessbot.gripper import GRIP_HALF_MAX, angle_to_half_gap, half_gap_to_angle
from chessbot.kinematics import PAN_AXIS_XY, ArmKinematics, bearing_of
from chessbot.perception import (Detection, OverheadCameraModel, assign_kinds_by_count, detect_pieces,
                                 detections_from_state)
from chessbot.scene import COLORS, GRASP_Z, LAYOUT, PIECE_SPECS, ChessLayout, piece_names, start_squares

DEG = math.pi / 180
ROLL_RANGE = (-4.2, 1.1)  # 손목 roll 관절 한계(±2.74 rad)에 해당하는 roll 매개변수 범위(여유 포함)


@dataclass
class TcpPose:
    pos: np.ndarray
    pitch: float
    roll: float


@dataclass
class PolicyParams:
    speed: float = 0.15  # 손끝 이동 속도 (m/s)
    slow_speed: float = 0.04  # 집기·놓기 마지막 구간 속도
    rot_speed: float = 1.5  # 손끝 회전 속도 (rad/s)
    joint_speed: float = 1.0  # 관절 공간 이동 속도 (rad/s)
    carry_z: float = 0.11  # 옮길 때 손끝 높이 목표(든 기물 바닥이 가장 높은 킹 위로 3.5 cm)
    approach_d: float = 0.045  # 집기·놓기 직전 자세(접근 방향 뒤로 이만큼)
    open_margin: float = 0.007  # 접근할 때 기물 표면과 손가락 사이 틈
    grip_close: float = -0.002  # 쥐기 목표(물체에 막혀 멈추며 힘으로 쥠)
    close_steps: int = 20
    open_steps: int = 12
    settle_steps: int = 6
    place_lift: float = 0.0015  # 놓을 때 기물 바닥과 받침면 사이 높이
    # 시도할 pitch 순서. 90도 초과는 손목을 로봇 반대쪽으로 젖히는 자세(받침 가까운 칸용).
    pitches_deg: tuple[float, ...] = (90.0, 80.0, 100.0, 70.0, 110.0, 60.0, 120.0, 50.0, 40.0)
    diagonal: bool = True  # 집게 닫힘축을 판 대각선 방향으로
    # 배치·회수 순서. "far_first"/"near_first" = 접근 방향을 고려한 순서(approach_order_key), "storage"/"far_first"(clear)
    # = 초안 계획(줄 앞에서부터 / 먼 것부터).
    setup_order: str = "far_first"  # "far_first" | "storage"
    clear_order: str = "near_first"  # "near_first" | "far_first"
    max_retries: int = 2
    # 카메라 기반: 놓은 뒤 상공 카메라로 위치를 확인해 목표에서 이보다 벗어나 있으면 다시 집어 놓음(최대 fix_attempts번)
    fix_tol: float = 0.004
    fix_attempts: int = 1
    look_wait: int = 14  # 대기 자세에서 새 카메라 프레임을 기다리는 step(카메라 5 Hz = 10 step)
    idle_poll: int = 10  # sort: 인계 위치가 비었을 때 다시 볼 간격(step)


def v1_params(**kw) -> PolicyParams:
    """초안(중간발표) 계획 그대로: 집게 방향 고정(대각선 아님), 줄 앞에서부터 배치, 판 회수는 먼 것부터."""
    return PolicyParams(**{"diagonal": False, "setup_order": "storage", "clear_order": "far_first", **kw})


class ChessPolicy:
    def __init__(self, config: ChessConfig, params: PolicyParams | None = None, control_dt: float = 0.02,
                 background: np.ndarray | None = None):
        """background: 카메라 모드에서 쓰는 빈 작업대 상공 사진(보정 때 한 번 찍음, env.capture_background)."""
        self.cfg = config
        self.background = background
        self.task = config.task
        self.L: ChessLayout = config.layout or LAYOUT
        self.p = params or PolicyParams()
        self.dt = control_dt
        self.kin = ArmKinematics()
        self.cameras = config.cameras
        self.cam = OverheadCameraModel.from_layout(self.L)
        self.pieces = piece_names()
        if not self.cameras:
            obs_list = config.observations
            self.sl_q = component_slice(obs_list, JointPositions)
            self.sl_pieces = component_slice(obs_list, PiecePoses)
        self.look_q = np.array(LOOK_DEG) * DEG
        self._reach_cache: dict = {}
        self._hit_cache: dict = {}
        self.reset()

    # ------------------------------------------------------------------ 상태
    def reset(self) -> None:
        self.q: np.ndarray | None = None  # 마지막으로 명령한 팔 관절각(5)
        self.grip = 0.0  # 집게 벌림 = TCP 높이의 안쪽 면 간격 절반(m). 행동으로 낼 때 각(rad)으로 바꿈
        self.pose: TcpPose | None = None  # 마지막으로 명령한 손끝 자세(None이면 대기 자세 등 관절 공간)
        self.obs = None
        self.gen: Generator | None = None
        self.done = False
        self.idle = False
        self.log: list[dict] = []  # 집기·놓기 기록(평가·실패 분석용)
        self.next_slot = {c: 0 for c in COLORS}
        self.game_over = False  # clear 시작 신호(운영자의 '게임 끝' 입력)
        self.last_scan: list[Detection] = []  # 마지막으로 본 인식 결과(영상 표시용)
        self.waiting_for: str | None = None  # 지금 기다리는 외부 입력(영상 자막·실물 화면 표시용)

    def act(self, obs) -> np.ndarray:
        self.obs = obs
        if self.gen is None:
            self.q = self._measured_q()[:5].copy()
            self.grip = self._measured_half_gap()
            self.gen = {"sort": self._sort_flow, "clear": self._clear_flow, "setup": self._setup_flow}[self.task]()
            return next(self.gen)
        try:
            return self.gen.send(obs)
        except StopIteration:
            self.done = True
            return self._action()

    # ------------------------------------------------------------------ 관측
    def _measured_q(self) -> np.ndarray:
        if self.cameras:
            return np.asarray(self.obs["state"], dtype=np.float64)
        return np.asarray(self.obs[self.sl_q], dtype=np.float64)

    def _measured_half_gap(self) -> float:
        return angle_to_half_gap(float(self._measured_q()[5]))

    def scan(self) -> list[Detection]:
        if self.cameras:
            if self.background is None:
                raise RuntimeError("카메라 모드에는 빈 작업대 사진(background)이 필요합니다")
            self.last_scan = detect_pieces(self.obs["overhead"], self.background, self.cam, self.L)
            return self.last_scan
        return detections_from_state(np.asarray(self.obs[self.sl_pieces], dtype=np.float64), self.pieces, self.L)

    # ------------------------------------------------------------------ 저수준 실행
    def _action(self) -> np.ndarray:
        return np.concatenate([self.q, [half_gap_to_angle(self.grip)]]).astype(np.float32)

    def _run(self, qs) -> Generator:
        for q in qs:
            self.q = np.asarray(q, dtype=np.float64)
            yield self._action()

    def wait(self, n: int) -> Generator:
        for _ in range(n):
            yield self._action()

    def set_grip(self, target: float, steps: int) -> Generator:
        start = self.grip
        for k in range(1, steps + 1):
            self.grip = start + (target - start) * min(1.0, k / max(1, steps * 0.6))
            yield self._action()

    def joint_move(self, q_goal: np.ndarray) -> Generator:
        q0 = self.q.copy()
        n = max(5, int(math.ceil(np.max(np.abs(q_goal - q0)) / self.p.joint_speed / self.dt)))
        yield from self._run(q0 + (q_goal - q0) * (k / n) for k in range(1, n + 1))

    def go_look(self) -> Generator:
        """대기 자세(카메라 시야 밖)로 가서 새 프레임을 기다립니다."""
        if self.pose is not None:
            # 지금 자리에서 곧게 올라간 뒤 관절 공간으로
            up = TcpPose(np.array([*self.pose.pos[:2], max(self.pose.pos[2], self.p.carry_z)]),
                         self.pose.pitch, self.pose.roll)
            qs, _ = self.line_qs(self.pose, up, self.p.speed)
            yield from self._run(qs)
        yield from self.joint_move(self.look_q)
        self.pose = None
        yield from self.wait(self.p.look_wait)

    # ------------------------------------------------------------------ 손끝 경로
    def _cyl(self, pos):
        d = np.asarray(pos[:2]) - PAN_AXIS_XY
        return math.atan2(d[1], d[0]), math.hypot(d[0], d[1]), pos[2]

    def interp(self, a: TcpPose, b: TcpPose, w: float) -> TcpPose:
        ba, ra, za = self._cyl(a.pos)
        bb, rb, zb = self._cyl(b.pos)
        db = (bb - ba + math.pi) % (2 * math.pi) - math.pi
        bear, r, z = ba + db * w, ra + (rb - ra) * w, za + (zb - za) * w
        pos = np.array([PAN_AXIS_XY[0] + r * math.cos(bear), PAN_AXIS_XY[1] + r * math.sin(bear), z])
        return TcpPose(pos, a.pitch + (b.pitch - a.pitch) * w, a.roll + (b.roll - a.roll) * w)

    def line_qs(self, a: TcpPose, b: TcpPose, speed: float, q0=None) -> tuple[list[np.ndarray], float]:
        """a → b 손끝 경로의 step별 관절각과 가장 큰 위치 오차."""
        dist = float(np.linalg.norm(b.pos - a.pos))
        rot = max(abs(b.pitch - a.pitch), abs(b.roll - a.roll))
        n = max(3, int(math.ceil(max(dist / speed, rot / self.p.rot_speed) / self.dt)))
        q = np.asarray(self.q if q0 is None else q0, dtype=np.float64)
        out, worst = [], 0.0
        for k in range(1, n + 1):
            t = self.interp(a, b, k / n)
            q, ep, _ = self.kin.solve(t.pos, t.pitch, t.roll, q, iters=40)
            worst = max(worst, ep)
            out.append(q.copy())
        return out, worst

    def reachable(self, pos, pitch, roll) -> np.ndarray | None:
        key = (round(pos[0], 3), round(pos[1], 3), round(pos[2], 3), round(pitch, 3), round(roll, 2))
        if key not in self._reach_cache:
            q, ep, er = self.kin.solve_global(np.asarray(pos, float), pitch, roll, iters=80)
            self._reach_cache[key] = q if (ep < 0.002 and er < 0.03) else None
        return self._reach_cache[key]

    # ------------------------------------------------------------------ 자세 고르기
    def _rolls_for(self, xy, near: float, pitch: float) -> list[float]:
        """집게 닫힘축 방향을 정하는 roll 후보(가까운 것부터).

        - 손끝이 아래를 향하면(pitch 90도) 닫힘축을 판 대각선(45도)으로: 이웃 칸 기물에서 가장 멉니다.
          대각선 2개 x 180도 뒤집기 = 후보 4개. 손목 카메라 받침이 어깨에 닿는 roll은 stations에서 뺍니다.
        - 기울여 잡을 때는 닫힘축을 수평 접선 방향(roll 0 / -180도)으로 둡니다. 팔 관절이 5개라 기울인 채 닫힘축을
          다른 방향으로 돌리면 닫힘축이 수평에서 기울어, 쥘 때 기물을 비스듬히 눌러 넘어뜨립니다.
        """
        b = bearing_of(np.array([xy[0], xy[1], 0.0]))
        if self.p.diagonal and pitch > 85 * DEG and pitch < 95 * DEG:
            bases = [b + math.pi / 2 - th for th in (math.pi / 4, -math.pi / 4)]
        else:
            bases = [0.0]
        cands = [r + k * math.pi for r in bases for k in range(-3, 4)
                 if ROLL_RANGE[0] <= r + k * math.pi <= ROLL_RANGE[1]]
        return sorted(cands, key=lambda r: abs(r - near))

    def _approach(self, pos, pitch, roll, d: float) -> np.ndarray:
        from chessbot.kinematics import tcp_rotation
        a = tcp_rotation(bearing_of(np.asarray(pos)), pitch, roll)[:, 2]
        return np.asarray(pos) - a * d

    def stations(self, xy, surface: float, roll_near: float):
        """(잡기/놓기 자세, 직전 자세) 후보를 pitch 시도 순서대로.

        받침 가까운 곳이나 먼 곳은 손끝을 아래로 향한 채 높이 들 수 없어서(SO-101 작업 공간), 직전 자세의 거리를
        approach_d → 2.5 cm로 닿는 만큼 줄입니다. 그 위로 옮기는 높이는 hover()가 pitch와 따로 정합니다.
        """
        out = []
        for pd in self.p.pitches_deg:
            pitch = pd * DEG
            for roll in self._rolls_for(xy, roll_near, pitch):
                st = self._station(xy, surface, pitch, roll)
                if st is not None:
                    out.append(st)
                    break
        return out

    def _ok(self, pos, pitch, roll) -> bool:
        """닿고, 그 자세에서 로봇 몸체끼리 부딪히지 않음."""
        q = self.reachable(pos, pitch, roll)
        return q is not None and not self._self_hit(q)

    def _self_hit(self, q) -> bool:
        key = tuple(np.round(q, 3))
        if key not in self._hit_cache:
            self._hit_cache[key] = self.kin.self_collision(q)
        return self._hit_cache[key]

    def _station(self, xy, surface: float, pitch: float, roll: float):
        g = np.array([xy[0], xy[1], surface + GRASP_Z])
        if not self._ok(g, pitch, roll):
            return None
        for d in (self.p.approach_d, 0.035, 0.025):
            pre = self._approach(g, pitch, roll, d)
            if self._ok(pre, pitch, roll):
                break
        else:
            return None
        return (TcpPose(g, pitch, roll), TcpPose(pre, pitch, roll))

    def hover(self, xy, roll_near: float, z_min: float) -> TcpPose:
        """xy 위에서 닿는 가장 높은 자세(carry_z 이하, pitch는 상관없음). 옮기는 동안의 높이를 pitch와 떼어 놓습니다.

        든 기물은 손과 함께 기울지만, 옮기는 동안의 기울기는 문제없고 놓는 순간(직전 자세 → 놓기)에만 곧으면 됩니다.
        """
        best = None
        for z in np.arange(self.p.carry_z, z_min - 1e-6, -0.005):
            for pd in self.p.pitches_deg:
                pitch = pd * DEG
                for roll in self._rolls_for(xy, roll_near, pitch)[:2]:
                    pos = np.array([xy[0], xy[1], z])
                    if self._ok(pos, pitch, roll):
                        best = TcpPose(pos, pitch, roll)
                        break
                if best:
                    break
            if best:
                break
        return best

    def best_pitch(self, xy, surface: float) -> float | None:
        st = self.stations(xy, surface, -math.pi / 2)
        return st[0][0].pitch if st else None

    def approach_order_key(self, xy, surface: float, placing: bool) -> tuple:
        """접근 방향을 고려한 순서 키. 손이 이미 놓인(또는 아직 남은) 기물 위를 지나지 않게 합니다.

        pitch 90도 이하(손목이 로봇 쪽, 손끝이 바깥으로 기울어 내려감): 로봇 쪽 칸 위를 지나므로
          놓을 때는 먼 칸부터, 치울 때는 가까운 칸부터.
        pitch 90도 초과(손목이 바깥쪽): 바깥 칸 위를 지나므로 놓을 때는 가까운 칸부터, 치울 때는 먼 칸부터.
        """
        pitch = self.best_pitch(xy, surface) or math.pi / 2
        r = math.hypot(*(np.asarray(xy) - PAN_AXIS_XY))
        back = pitch > 91 * DEG
        if placing:
            return (int(back), r if back else -r)
        return (int(not back), -r if back else r)

    # ------------------------------------------------------------------ 스킬: 집어서 놓기
    def pick_place(self, src: Detection, dst_xy, dst_surface: float, label: str = "") -> Generator:
        """src 기물을 dst에 옮깁니다. 반환값(제너레이터 return): 'ok' | 'miss' | 'drop' | 'unreachable'."""
        P = self.p
        kind = src.kind
        open_half = min(GRIP_HALF_MAX, PIECE_SPECS[kind].grip_r + P.open_margin)
        # 판 위처럼 붐비는 곳에서 기울여 잡을 때는 닫힘축이 이웃 칸(같은 랭크) 쪽이라 덜 벌립니다.
        roll_near = self.pose.roll if self.pose is not None else -math.pi / 2
        s_cands = self.stations(src.xy, src.surface, roll_near)
        if not s_cands:
            self.log.append({"label": label, "result": "unreachable_src", "src": src.place})
            return "unreachable"
        d_cands = self.stations(dst_xy, dst_surface, s_cands[0][0].roll)
        if not d_cands:
            self.log.append({"label": label, "result": "unreachable_dst", "src": src.place})
            return "unreachable"
        # 든 기물은 손과 함께 기울므로, 집을 때와 놓을 때 pitch가 같아야 기물이 곧게 내려앉습니다.
        # 두 자리에서 모두 되는 pitch 중 시도 순서가 가장 앞선 것을 쓰고, 없으면 차이가 가장 작은 쌍을 씁니다.
        order = {round(pd * DEG, 4): k for k, pd in enumerate(self.p.pitches_deg)}
        common = [(sc, dc) for sc in s_cands for dc in d_cands if abs(sc[0].pitch - dc[0].pitch) < 1e-6]
        if common:
            (g, pre), (g2, pre2) = min(common, key=lambda t: order[round(t[0][0].pitch, 4)])
        else:
            (g, pre), (g2, pre2) = min(((sc, dc) for sc in s_cands for dc in d_cands),
                                       key=lambda t: abs(t[0][0].pitch - t[1][0].pitch))
        # 옮기는 높이: 두 자리 위에서 각각 닿는 가장 높은 자세(든 기물 바닥이 가장 높은 기물 위로 넘어가야 함)
        hov = self.hover(pre.pos[:2], pre.roll, pre.pos[2]) or pre
        hov2 = self.hover(pre2.pos[:2], pre2.roll, pre2.pos[2]) or pre2
        g2 = TcpPose(g2.pos + np.array([0, 0, P.place_lift]), g2.pitch, g2.roll)

        # 1) 위 자세까지: 지금 손끝 자세가 있으면 원기둥 보간, 없으면(대기 자세) 관절 공간
        if self.pose is None:
            q_goal, _, _ = self.kin.solve(hov.pos, hov.pitch, hov.roll, self.reachable(hov.pos, hov.pitch, hov.roll))
            yield from self.joint_move(q_goal)
        else:
            high = TcpPose(np.array([*self.pose.pos[:2], max(self.pose.pos[2], P.carry_z)]), self.pose.pitch,
                           self.pose.roll)
            for a, b in ((self.pose, high), (high, hov)):
                qs, _ = self.line_qs(a, b, P.speed)
                yield from self._run(qs)
        self.pose = hov
        # 2) 벌리고 내려가 쥠
        yield from self.set_grip(open_half, 8)
        for a, b, sp in ((hov, pre, P.speed), (pre, g, P.slow_speed)):
            qs, _ = self.line_qs(a, b, sp)
            yield from self._run(qs)
        self.pose = g
        yield from self.wait(P.settle_steps)
        yield from self.set_grip(P.grip_close, P.close_steps)
        held = self._measured_half_gap()
        if held < 0.35 * PIECE_SPECS[kind].body_r:
            # 빈손: 벌리고 올라감
            yield from self.set_grip(open_half, P.open_steps)
            qs, _ = self.line_qs(g, pre, P.slow_speed)
            yield from self._run(qs)
            self.pose = pre
            self.log.append({"label": label, "result": "miss", "src": src.place, "grip": held})
            return "miss"
        # 3) 들어 올려 옮김
        for a, b, sp in ((g, pre, P.slow_speed), (pre, hov, P.speed), (hov, hov2, P.speed), (hov2, pre2, P.speed)):
            qs, _ = self.line_qs(a, b, sp)
            yield from self._run(qs)
        self.pose = pre2
        if self._measured_half_gap() < 0.35 * PIECE_SPECS[kind].body_r:
            self.log.append({"label": label, "result": "drop", "src": src.place})
            return "drop"
        # 4) 내려놓고 벌림
        qs, _ = self.line_qs(pre2, g2, P.slow_speed)
        yield from self._run(qs)
        self.pose = g2
        yield from self.wait(P.settle_steps)
        yield from self.set_grip(open_half, P.open_steps)
        for a, b, sp in ((g2, pre2, P.slow_speed), (pre2, hov2, P.speed)):
            qs, _ = self.line_qs(a, b, sp)
            yield from self._run(qs)
        self.pose = hov2
        self.grip = open_half
        self.log.append({"label": label, "result": "ok", "src": src.place, "pitch_src": round(g.pitch / DEG),
                         "pitch_dst": round(g2.pitch / DEG)})
        return "ok"

    def place_checked(self, src: Detection, dst_xy, dst_surface: float, label: str) -> Generator:
        """pick_place + (카메라 기반) 놓은 위치 확인·재배치. 반환값은 pick_place와 같습니다."""
        res = yield from self.pick_place(src, dst_xy, dst_surface, label)
        if res != "ok" or not self.cameras:
            return res
        for _ in range(self.p.fix_attempts):
            dets = yield from self._fresh_scan()
            near = [d for d in dets if np.linalg.norm(d.xy - np.asarray(dst_xy)) < 0.015]
            if not near:
                return res
            d = min(near, key=lambda d: np.linalg.norm(d.xy - np.asarray(dst_xy)))
            err = float(np.linalg.norm(d.xy - np.asarray(dst_xy)))
            if err <= self.p.fix_tol:
                return res
            self.log.append({"label": label, "result": "fix", "err_mm": round(err * 1000, 1)})
            d.kind = src.kind
            res = yield from self.pick_place(d, dst_xy, dst_surface, label + ":fix")
            if res != "ok":
                return res
        return res

    def _fresh_scan(self) -> Generator:
        """카메라 기반이면 팔을 시야 밖으로 빼고 새 프레임으로 봅니다. 상태 기반이면 바로 봅니다."""
        if self.cameras:
            yield from self.go_look()
        return self.scan()

    # ------------------------------------------------------------------ 보관 줄 셈
    def _count_slots(self, dets: list[Detection]) -> dict[str, int]:
        """색마다 '다음 빈칸' = 차 있는 칸 중 가장 큰 번호 + 1."""
        nxt = {c: 0 for c in COLORS}
        for d in dets:
            if d.place.startswith("slot:"):
                c, k = d.place[5], int(d.place[6:])
                nxt[c] = max(nxt[c], k + 1)
        return nxt

    # ------------------------------------------------------------------ 태스크 1: 잡힌 말 정리
    def _sort_flow(self) -> Generator:
        yield from self.go_look()
        self.next_slot = self._count_slots(self.scan())
        tries = 0
        while True:
            dets = yield from self._fresh_scan()
            here = [d for d in dets if d.place == "handoff"]
            if not here:
                if self.pose is not None:
                    yield from self.go_look()
                self.idle = True
                yield from self.wait(self.p.idle_poll)
                continue
            self.idle = False
            d = here[0]
            k = self.next_slot[d.color]
            if k >= self.L.n_slots:
                self.log.append({"label": "sort", "result": "full"})
                yield from self.wait(self.p.idle_poll)
                continue
            res = yield from self.place_checked(d, self.L.slot_xy(d.color, k), self.L.tile_h, f"sort:{d.color}{k}")
            if res == "ok":
                self.next_slot[d.color] += 1
                tries = 0
            else:
                tries += 1
                if tries > self.p.max_retries:
                    self.log.append({"label": "sort", "result": "give_up"})
                    tries = 0
            yield from self.go_look()

    # ------------------------------------------------------------------ 태스크 2: 판 위 기물 회수
    def notify_game_over(self) -> None:
        """운영자가 '게임 끝'을 알림(실물: 키 입력, 시뮬레이션: rollout이 config.game_over_at에 부름). clear를 시작합니다."""
        self.game_over = True

    def _clear_flow(self) -> Generator:
        yield from self.go_look()
        # 게임이 끝났다는 입력을 받을 때까지 판을 건드리지 않고 관측 자세로 기다림
        while not self.game_over:
            self.waiting_for = "game_over"
            yield self._action()
        self.waiting_for = None
        self.next_slot = self._count_slots(self.scan())
        fails: dict[str, int] = {}
        while True:
            dets = yield from self._fresh_scan()
            board = [d for d in dets if d.place.startswith("sq:") or d.place == "board_edge"]
            board = [d for d in board if fails.get(self._key(d), 0) <= self.p.max_retries]
            if not board:
                break
            if self.p.clear_order == "far_first":
                board.sort(key=lambda d: -math.hypot(*(d.xy - PAN_AXIS_XY)))
            else:
                board.sort(key=lambda d: self.approach_order_key(d.xy, d.surface, placing=False))
            d = board[0]
            k = self.next_slot[d.color]
            res = yield from self.place_checked(d, self.L.slot_xy(d.color, k), self.L.tile_h, f"clear:{d.place}")
            if res == "ok":
                self.next_slot[d.color] += 1
            else:
                fails[self._key(d)] = fails.get(self._key(d), 0) + 1
                if res == "drop":
                    yield from self.set_grip(GRIP_HALF_MAX * 0.6, self.p.open_steps)
        yield from self.go_look()

    @staticmethod
    def _key(d: Detection) -> str:
        return f"{round(d.xy[0], 2)},{round(d.xy[1], 2)}"

    # ------------------------------------------------------------------ 태스크 3: 초기 배치
    def plan_setup(self, dets: list[Detection]) -> list[tuple[Detection, str]]:
        """보관 줄 기물마다 목표 시작 칸을 정하고 실행 순서를 돌려줍니다."""
        stored = [d for d in dets if d.place.startswith("slot:")]
        # 줄 앞에서부터(백 줄 → 흑 줄, 칸 번호 순)
        stored.sort(key=lambda d: (COLORS.index(d.place[5]), int(d.place[6:])))
        free = {(c, k): start_squares(c, k) for c in COLORS for k in PIECE_SPECS}
        occupied = {d.place[3:] for d in dets if d.place.startswith("sq:")}
        # 카메라 인식: 색마다 '남은 시작 칸 수 = 그 종류 기물 수'라는 개수 제약으로 종류를 다시 배정(분류기 점수 합 최대)
        for c in COLORS:
            counts = {k: sum(s not in occupied for s in start_squares(c, k)) for k in PIECE_SPECS}
            assign_kinds_by_count([d for d in stored if d.color == c], counts)
        plan = []
        for d in stored:
            sqs = [s for s in free[(d.color, d.kind)] if s not in occupied]
            if not sqs:
                self.log.append({"label": "setup", "result": "no_square", "src": d.place, "kind": d.kind})
                continue
            # 같은 종류 칸이 둘 이상이면 로봇에서 먼 칸부터 채움
            sq = max(sqs, key=lambda s: math.hypot(*(np.array(self.L.square_xy(s)) - PAN_AXIS_XY)))
            free[(d.color, d.kind)].remove(sq)
            plan.append((d, sq))
        if self.p.setup_order == "far_first":
            plan.sort(key=lambda t: self.approach_order_key(self.L.square_xy(t[1]), self.L.board_h, placing=True))
        return plan

    def _setup_flow(self) -> Generator:
        yield from self.go_look()
        plan = self.plan_setup(self.scan())
        self.setup_plan = [(d.place, d.color + d.kind, sq) for d, sq in plan]
        for d, sq in plan:
            for attempt in range(self.p.max_retries + 1):
                # 다시 보고 같은 자리의 기물을 찾음(밀렸을 수 있음)
                dets = yield from self._fresh_scan()
                cur = [e for e in dets if e.color == d.color and np.linalg.norm(e.xy - d.xy) < 0.012
                       and not e.place.startswith("sq:")]
                if not cur:
                    self.log.append({"label": f"setup:{sq}", "result": "lost", "src": d.place})
                    break
                src = cur[0]
                src.kind = d.kind  # 종류는 처음 판별값을 씀(손으로 가려질 일 없음)
                res = yield from self.place_checked(src, self.L.square_xy(sq), self.L.board_h, f"setup:{sq}")
                if res == "ok":
                    break
                if res == "unreachable":
                    break
        yield from self.go_look()
