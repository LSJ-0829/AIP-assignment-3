"""직접 작성한 정책: 집기·놓기 스킬 + 태스크별 상태 기계.

정책의 입력은 관측(obs)뿐입니다. info는 평가에만 씁니다.
- 상태 기반(cameras=False): 관절각 + 기물 자세(번호 → 색·종류는 알려짐). 인식이 완벽할 때의 기준 성능.
- 카메라 기반(cameras=True): 관절각 + 삼각대 카메라 RGB(+ 보정 때 찍은 빈 작업대 사진, 판에 정렬한 카메라 값). 기물 위치·색·종류는 perception.detect_pieces.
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
from chessbot.gripper import GRIP_HALF_MAX, JAW_LEN, PIVOT_HALF, angle_to_half_gap, half_gap_to_angle
from chessbot.kinematics import PAN_AXIS_XY, ArmKinematics, bearing_of, tcp_rotation
from chessbot.perception import (CameraModel, Detection, assign_kinds_by_count, detect_pieces,
                                 detections_from_state)
from chessbot.scene import COLORS, GRASP_Z, LAYOUT, PIECE_SPECS, ChessLayout, piece_names, start_squares
from chessbot.wrist import wrist_has_piece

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
    open_margin: float = 0.005  # 접근할 때 기물 표면과 손가락 사이 틈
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
    # 쥔 뒤 집게 벌림(위치 피드백)으로 빈손을 판단. 실물 V자 그리퍼는 기물을 쥐어도 거의 닫힌 값으로 읽혀(폰 0.9 mm vs
    # 빈손 0.2 mm) 구분이 안 되므로 실물에서는 끄고, 손목 카메라 확인(visual_grasp_check)과 놓은 뒤 확인(place_checked)을 씁니다.
    grasp_check: bool = True
    # 닫힌 루프 시각적 잡기 확인(카메라 모드): 집어 든 직후와 놓기 직전에 손목 카메라로 기물을 실제 쥐고 있는지 확인
    visual_grasp_check: bool = True
    grasp_check_wait: int = 12  # 손목 카메라 새 프레임 대기 step (5 Hz 기준 >= 1프레임)
    # 실물: 관절 한계를 시뮬레이션 모델(손목 ±95도)이 아니라 실물 캘리브레이션 범위(손목 -91~107도)로. 손목을 더 굽힐
    # 수 있어 손끝을 아래로 향한 채(수직) 닿는 칸이 늘어남(1~8랭크 중 5~8랭크와 4랭크 일부)
    real_limits: bool = False
    # 카메라 기반: 놓은 뒤 카메라로 위치를 확인해 목표에서 이보다 벗어나 있으면 다시 집어 놓음(최대 fix_attempts번)
    fix_tol: float = 0.0048
    fix_attempts: int = 1
    look_wait: int = 14  # 대기 자세에서 새 카메라 프레임을 기다리는 step(카메라 5 Hz = 10 step)
    # 손목 카메라로 다시 보기(setup, 카메라 모드): 삼각대 분류 점수 1등과 2등의 차이가 이보다 작은 기물만
    wrist_margin: float = 0.25
    wrist_max: int = 12  # 한 번에 다시 볼 기물 수 상한(시간)
    idle_poll: int = 10  # sort: 인계 위치가 비었을 때 다시 볼 간격(step)


def v1_params(**kw) -> PolicyParams:
    """초안(중간발표) 계획 그대로: 집게 방향 고정(대각선 아님), 줄 앞에서부터 배치, 판 회수는 먼 것부터."""
    return PolicyParams(**{"diagonal": False, "setup_order": "storage", "clear_order": "far_first", **kw})


class ChessPolicy:
    def __init__(self, config: ChessConfig, params: PolicyParams | None = None, control_dt: float = 0.02,
                 background: np.ndarray | None = None, cam: CameraModel | None = None):
        """background: 카메라 모드에서 쓰는 빈 작업대 사진(보정 때 한 번 찍음, env.capture_background).
        cam: 카메라 보정값. 빈 작업대 사진을 체스판에 정렬해 구한 것(perception.align_to_board)을 넘깁니다.
        없으면 배치에 적힌 카메라 값(시뮬레이션 정답)을 씁니다."""
        self.cfg = config
        self.background = background
        self.task = config.task
        self.L: ChessLayout = config.layout or LAYOUT
        self.p = params or PolicyParams()
        self.dt = control_dt
        self.kin = ArmKinematics()
        if self.p.real_limits:
            from chessbot.kinematics import REAL_LIMITS_DEG
            real = np.radians(np.array(REAL_LIMITS_DEG))
            self.kin.lo, self.kin.hi = real[:, 0], real[:, 1]
        self.cameras = config.cameras
        self.cam = cam or CameraModel.from_layout(self.L)
        self.classifier = None  # 삼각대 종류 분류기(None = models/kind_classifier.npz). 실물은 실물 사진으로 학습한 것
        self.wrist_classifier = None  # 손목 분류기(None = models/wrist_classifier.npz)
        self.realign = False  # 실물: 인식할 때마다 삼각대 사진을 판에 다시 정렬(register_to_current)
        self.servo = None  # 손목 카메라 위치 미세 조정(chessbot.wrist_servo.WristServo). 실물에서 보정 후 씀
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
            rgb = self.cam.undistort(np.asarray(self.obs["tripod"]))
            cam, bg = self.cam, self.background
            if self.realign:
                # 실물: 삼각대가 조금 밀려도 매번 판에 다시 정렬하고 빈 작업대 사진을 지금 시점으로 옮김
                from chessbot.perception import register_to_current
                cam, bg, _ = register_to_current(rgb, self.background, self.cam, self.L)
            self.last_scan = detect_pieces(rgb, bg, cam, self.L, classifier=self.classifier)
            return self.last_scan
        self.last_scan = detections_from_state(np.asarray(self.obs[self.sl_pieces], dtype=np.float64),
                                               self.pieces, self.L)
        return self.last_scan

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
        dq = float(np.max(np.abs(q_goal - q0)))
        # 코사인 S-커브 가감속(최대 속도가 joint_speed를 넘지 않게 pi/2 보정)
        n = max(6, int(math.ceil(dq * (math.pi / 2) / self.p.joint_speed / self.dt)))
        yield from self._run(q0 + (q_goal - q0) * (0.5 - 0.5 * math.cos(math.pi * k / n)) for k in range(1, n + 1))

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
        """a → b 손끝 경로의 step별 관절각과 가장 큰 위치 오차. IK 해가 급변할 때는 관절 속도 상한으로 세분합니다."""
        dist = float(np.linalg.norm(b.pos - a.pos))
        rot = max(abs(b.pitch - a.pitch), abs(b.roll - a.roll))
        n = max(3, int(math.ceil(max(dist / speed, rot / self.p.rot_speed) / self.dt)))
        q = np.asarray(self.q if q0 is None else q0, dtype=np.float64)
        q_prev = q.copy()
        max_dq = self.p.joint_speed * self.dt
        out, worst = [], 0.0
        for k in range(1, n + 1):
            t = self.interp(a, b, k / n)
            q, ep, _ = self.kin.solve(t.pos, t.pitch, t.roll, q, iters=40)
            worst = max(worst, ep)
            jump = float(np.max(np.abs(q - q_prev)))
            if jump > max_dq * 1.05:
                m = int(math.ceil(jump / max_dq))
                for j in range(1, m + 1):
                    out.append((q_prev + (q - q_prev) * (j / m)).copy())
            else:
                out.append(q.copy())
            q_prev = q.copy()
        return out, worst

    def reachable(self, pos, pitch, roll) -> np.ndarray | None:
        key = (round(pos[0], 3), round(pos[1], 3), round(pos[2], 3), round(pitch, 3), round(roll, 2))
        if key not in self._reach_cache:
            q, ep, er = self.kin.solve_global(np.asarray(pos, float), pitch, roll, iters=80)
            self._reach_cache[key] = q if (ep < 0.002 and er < 0.03) else None
        return self._reach_cache[key]

    # ------------------------------------------------------------------ 자세 고르기
    def _rolls_for(self, xy, near: float, pitch: float, axis: float | None = None) -> list[float]:
        """집게 닫힘축 방향을 정하는 roll 후보(가까운 것부터).

        - 손끝이 아래를 향하면(pitch 90도) 닫힘축을 판 대각선(45도)으로: 이웃 칸 기물에서 가장 멉니다.
          대각선 2개 x 180도 뒤집기 = 후보 4개. 손목 카메라 받침이 어깨에 닿는 roll은 stations에서 뺍니다.
        - axis(닫힘축 월드 각)를 주면 아래를 향해 잡을 때 그 방향으로 둡니다(나이트: 머리 방향과 직각).
        - 기울여 잡을 때는 닫힘축을 수평 접선 방향(roll 0 / -180도)으로 둡니다. 팔 관절이 5개라 기울인 채 닫힘축을
          다른 방향으로 돌리면 닫힘축이 수평에서 기울어, 쥘 때 기물을 비스듬히 눌러 넘어뜨립니다.
        """
        b = bearing_of(np.array([xy[0], xy[1], 0.0]))
        vertical = 85 * DEG < pitch < 95 * DEG
        off_board = not self.L.on_board(xy[0], xy[1], margin=0.005)
        if axis is not None and vertical:
            # 닫힘축을 정해 준 방향(월드 각, 180도 주기)으로. 나이트: 머리가 향한 방향과 직각 = 머리 양옆 평평한 면을 쥠
            # 단, 이웃 기물·손목 카메라와 닿으면 대각선·축 방향 보조 각도로 비켜 갑니다.
            bases = [b + math.pi / 2 - axis]
            n_pref = 1
            extra = (35 * DEG, -35 * DEG, 0.0, math.pi / 2) if off_board else (0.0, math.pi / 2)
            bases.extend(b + math.pi / 2 - th for th in (math.pi / 4, -math.pi / 4, *extra))
        elif self.p.diagonal and vertical:
            bases = [b + math.pi / 2 - th for th in (math.pi / 4, -math.pi / 4)]
            n_pref = len(bases)
            extra = (35 * DEG, -35 * DEG, 0.0, math.pi / 2) if off_board else (0.0, math.pi / 2)
            bases.extend(b + math.pi / 2 - th for th in extra)
        else:
            bases = [0.0]
            n_pref = 1
        cands = [(0 if i < n_pref else 1, r + k * math.pi)
                 for i, r in enumerate(bases) for k in range(-3, 4)
                 if ROLL_RANGE[0] <= r + k * math.pi <= ROLL_RANGE[1]]
        # 손목 roll 관절각(q_wroll = -pi/2 - r)이 +45도 이하(손목 카메라가 어깨 쪽이 아닌 바깥쪽을 향함)인 후보를 우선해
        # 이동 중 +90도 부근에서 손목 카메라 받침이 어깨와 자기 충돌하는 경로를 피합니다.
        cands.sort(key=lambda t: (0 if (-math.pi / 2 - t[1]) <= 45 * DEG else 1, t[0], abs(t[1] - near)))
        return [r for _, r in cands]

    def _approach(self, pos, pitch, roll, d: float) -> np.ndarray:
        from chessbot.kinematics import tcp_rotation
        a = tcp_rotation(bearing_of(np.asarray(pos)), pitch, roll)[:, 2]
        return np.asarray(pos) - a * d

    def _neighbor_clearance(self, g_pos: np.ndarray, pitch: float, roll: float, open_half: float,
                            outer_r: float) -> float:
        """열린 양 집게 끝(바닥 벌어짐 포함) 및 손목 카메라 받침(camera_box2)과 주변 기물 사이의 최소 XY 여유(m)."""
        if not self.last_scan:
            return 1.0
        R = tcp_rotation(bearing_of(g_pos), pitch, roll)
        u = R[:2, 0]
        un = float(np.linalg.norm(u))
        u = u / un if un > 1e-6 else np.array([1.0, 0.0])
        v = np.array([-u[1], u[0]])
        a_open = half_gap_to_angle(open_half)
        tip_outer = max(outer_r, PIVOT_HALF * (1.0 - math.cos(a_open)) + JAW_LEN * math.sin(a_open) + 0.004)
        cam_p = g_pos + R @ np.array([0.001, 0.060, -0.0397])
        best = 1.0
        for e in self.last_scan:
            d = e.xy - g_pos[:2]
            if float(np.hypot(d[0], d[1])) < 0.008:
                continue
            r_other = PIECE_SPECS[e.kind].base_r if e.kind in PIECE_SPECS else 0.009
            h_other = PIECE_SPECS[e.kind].height if e.kind in PIECE_SPECS else 0.048
            if abs(e.surface - (g_pos[2] - GRASP_Z)) <= 0.03:
                du = abs(float(np.dot(d, u)))
                dv = abs(float(np.dot(d, v)))
                dx = max(open_half - du, 0.0, du - tip_outer)
                dy = max(0.0, dv - 0.005)
                best = min(best, math.hypot(dx, dy) - r_other)
            if e.surface + h_other > cam_p[2] - 0.008:
                cam_clr = math.hypot(float(e.xy[0] - cam_p[0]), float(e.xy[1] - cam_p[1])) - (0.024 + r_other)
                best = min(best, cam_clr)
        return best

    def stations(self, xy, surface: float, roll_near: float, axis: float | None = None,
                 outer_r: float = 0.0155, open_half: float = 0.0115):
        """(잡기/놓기 자세, 직전 자세) 후보를 pitch 시도 순서대로.

        받침 가까운 곳이나 먼 곳은 손끝을 아래로 향한 채 높이 들 수 없어서(SO-101 작업 공간), 직전 자세의 거리를
        approach_d → 2.5 cm로 닿는 만큼 줄입니다. 그 위로 옮기는 높이는 hover()가 pitch와 따로 정합니다.
        """
        out = []
        for pd in self.p.pitches_deg:
            pitch = pd * DEG
            tilted = abs(pitch - math.pi / 2) > 5 * DEG
            valid = []
            best_st = None
            best_clr = -1.0
            for i, roll in enumerate(self._rolls_for(xy, roll_near, pitch, axis)):
                st = self._station(xy, surface, pitch, roll, outer_r=outer_r)
                if st is None:
                    continue
                clr = self._neighbor_clearance(st[0].pos, pitch, roll, open_half, outer_r)
                if tilted:
                    valid.append((clr, i, st))
                else:
                    if clr >= 0.0035:
                        best_st = st
                        break
                    if clr > best_clr:
                        best_clr, best_st = clr, st
            if tilted and valid:
                valid.sort(key=lambda t: (0 if t[0] >= 0.0035 else 1, -t[0] if t[0] < 0.0035 else 0.0, t[1]))
                out.extend(t[2] for t in valid)
            elif best_st is not None:
                out.append(best_st)
        return out

    def _ok(self, pos, pitch, roll, grip: float = 0.016) -> bool:
        """닿고, 그 자세에서 로봇 몸체끼리 부딪히지 않음."""
        q = self.reachable(pos, pitch, roll)
        return q is not None and not self._self_hit(q, grip=grip)

    def _self_hit(self, q, grip: float = 0.016) -> bool:
        key = (tuple(np.round(q, 3)), round(grip, 3))
        if key not in self._hit_cache:
            self._hit_cache[key] = self.kin.self_collision(q, grip=grip)
        return self._hit_cache[key]

    def _board_hit(self, g_pos: np.ndarray, pitch: float, roll: float, outer_r: float = 0.0155) -> bool:
        """보관 줄·인계 위치에서 벌린 집게가 2.5 cm 높이 체스판 옆벽에 부딪히는지 검사합니다."""
        if self.L.on_board(g_pos[0], g_pos[1], margin=0.005):
            return False
        if g_pos[2] - GRASP_Z >= self.L.board_h - 0.002:
            return False
        R = tcp_rotation(bearing_of(g_pos), pitch, roll)
        for sx in (-outer_r, outer_r):
            for sy in (-0.005, 0.005):
                p = g_pos[:2] + R[:2, 0] * sx + R[:2, 1] * sy
                if self.L.on_board(float(p[0]), float(p[1]), margin=0.0):
                    return True
        return False

    def _station(self, xy, surface: float, pitch: float, roll: float, outer_r: float = 0.0155):
        g = np.array([xy[0], xy[1], surface + GRASP_Z])
        if self._board_hit(g, pitch, roll, outer_r=outer_r) or not self._ok(g, pitch, roll):
            return None
        off_board = not self.L.on_board(xy[0], xy[1], margin=0.005)
        for d in (self.p.approach_d, 0.035, 0.025, 0.018):
            pre_list = ([np.array([g[0], g[1], g[2] + d]), self._approach(g, pitch, roll, d)]
                        if off_board else [self._approach(g, pitch, roll, d)])
            for pre in pre_list:
                if off_board and pre[2] > self.L.board_h + 0.010 > g[2]:
                    t_edge = (self.L.board_h + 0.010 - g[2]) / (pre[2] - g[2])
                    p_edge = g + (pre - g) * t_edge
                    if self._board_hit(p_edge, pitch, roll, outer_r=outer_r):
                        continue
                q_pre = self.reachable(pre, pitch, roll)
                if q_pre is None or self._self_hit(q_pre):
                    continue
                qs, worst = self.line_qs(TcpPose(pre, pitch, roll), TcpPose(g, pitch, roll),
                                         self.p.slow_speed, q0=q_pre)
                if worst < 0.004 and not self.kin.path_self_collision(qs, grip=0.016):
                    return (TcpPose(g, pitch, roll), TcpPose(pre, pitch, roll))
        return None

    def servo_pose(self, xy, surface: float, z: float, roll_near: float, axis: float | None = None) -> TcpPose | None:
        """손목 카메라로 볼 자세: 집기 자세 후보(pitch 순서) 중 높이 z에서 닿는 첫 자세."""
        for g, _ in self.stations(xy, surface, roll_near, axis):
            pos = np.array([xy[0], xy[1], z])
            if self._ok(pos, g.pitch, g.roll):
                return TcpPose(pos, g.pitch, g.roll)
        return None

    def servo_xy(self, src: Detection, roll_near: float, label: str = "") -> Generator:
        """손목 카메라로 기물 위치를 다시 맞춤(chessbot.wrist_servo). 반환값(제너레이터 return): 고친 xy."""
        from chessbot.kinematics import tcp_rotation
        from chessbot.wrist_servo import OPEN_HALF, STANDOFF, detect_heads, track_or_detect
        sv = self.servo
        xy = np.asarray(src.xy, float).copy()
        top = src.surface + PIECE_SPECS[src.kind].height
        moved = np.zeros(2)
        prev_img = prev_p = p_pred = None
        for it in range(sv.iters + 1):
            pose = self.servo_pose(xy, src.surface, top + STANDOFF, roll_near, self.grip_axis(src))
            if pose is None:
                self.log.append({"label": label, "result": "servo_unreachable", "src": src.place})
                break
            yield from self.move_to(pose)
            yield from self.set_grip(OPEN_HALF, 8)
            yield from self.wait(self.p.look_wait)
            p_star, _ = sv.for_pitch(pose.pitch)
            img = np.asarray(self.obs["wrist_camera"])
            p = track_or_detect(img, prev_img, prev_p, p_star, p_pred=p_pred)
            if getattr(self, "debug_dir", None):
                import cv2
                out = cv2.cvtColor(img, cv2.COLOR_RGB2BGR).copy()
                for cu, cv_, cr in detect_heads(img):
                    cv2.circle(out, (int(cu), int(cv_)), int(cr), (0, 0, 255), 1)
                cv2.drawMarker(out, (int(p_star[0]), int(p_star[1])), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
                if p is not None:
                    cv2.drawMarker(out, (int(p[0]), int(p[1])), (255, 0, 0), cv2.MARKER_CROSS, 20, 2)
                cv2.imwrite(f"{self.debug_dir}/servo_{label.replace(':', '_')}_{it}.png", out)
            if p is None:
                self.log.append({"label": label, "result": "servo_lost", "src": src.place})
                break
            err = float(np.linalg.norm(p_star - p))
            if err < sv.tol_px or it == sv.iters:
                self.log.append({"label": label, "result": "servo", "src": src.place, "err_px": round(err, 1),
                                 "moved_mm": np.round(moved * 1000, 1).tolist()})
                break
            d = sv.correction_tool(p, pose.pitch)
            _, J = sv.for_pitch(pose.pitch)
            p_pred = p + J @ d
            prev_img, prev_p = img, p
            R = tcp_rotation(bearing_of(pose.pos), pose.pitch, pose.roll)
            dw = (R[:, 0] * d[0] + R[:, 1] * d[1])[:2]
            xy += dw
            moved += dw
        return xy

    def lift_pose(self, g: TcpPose, z_top: float) -> TcpPose:
        """g에서 연직으로 올라간 자세(같은 pitch·roll). z_top부터 2 cm 위까지 닿는 가장 높은 곳, 없으면 g 그대로."""
        for z in np.arange(z_top, g.pos[2] + 0.02 - 1e-6, -0.005):
            pos = np.array([g.pos[0], g.pos[1], z])
            if self._ok(pos, g.pitch, g.roll):
                return TcpPose(pos, g.pitch, g.roll)
        return g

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

    @staticmethod
    def grip_axis(det: Detection) -> float | None:
        """집게 닫힘축 방향(월드 각). 나이트는 머리가 향한 방향(det.yaw)과 직각, 나머지는 None(기본 규칙)."""
        if det.kind == "N" and det.yaw is not None:
            return det.yaw + math.pi / 2
        return None

    def best_pitch(self, xy, surface: float) -> float | None:
        st = self.stations(xy, surface, -math.pi / 2)
        return st[0][0].pitch if st else None

    def approach_order_key(self, xy, surface: float, placing: bool) -> tuple:
        """접근 방향을 고려한 순서 키. 손이 이미 놓인(또는 아직 남은) 기물 위를 지나지 않게 합니다.

        - 놓기(placing): 앞으로 기울여 잡는 칸은 먼 칸부터, 뒤로 젖혀 잡는 칸은 가까운 칸부터.
        - 회수(clear): 수직(90도)으로 바로 집는 칸은 카메라 쪽(먼 칸)부터 먼저 비워 가림 오인식을 줄이고,
          기울여 잡는 칸은 그 뒤에 가까운 칸부터 회수해 손이 서 있는 기물 위를 지나지 않게 합니다.
        """
        pitch = self.best_pitch(xy, surface) or math.pi / 2
        r = math.hypot(*(np.asarray(xy) - PAN_AXIS_XY))
        back = pitch > 91 * DEG
        if placing:
            return (int(back), r if back else -r)
        vertical = 85 * DEG <= pitch <= 95 * DEG
        if vertical:
            return (0, -r)
        return (1 if not back else 2, r if not back else -r)

    # ------------------------------------------------------------------ 스킬: 집어서 놓기
    def pick_place(self, src: Detection, dst_xy, dst_surface: float, label: str = "") -> Generator:
        """src 기물을 dst에 옮깁니다. 반환값(제너레이터 return): 'ok' | 'miss' | 'drop' | 'unreachable'."""
        P = self.p
        kind = src.kind
        open_half = min(GRIP_HALF_MAX, PIECE_SPECS[kind].grip_r + P.open_margin)
        # 판 위처럼 붐비는 곳에서 기울여 잡을 때는 닫힘축이 이웃 칸(같은 랭크) 쪽이라 덜 벌립니다.
        roll_near = self.pose.roll if self.pose is not None else -math.pi / 2
        if self.servo is not None and self.cameras and "wrist_camera" in (self.obs or {}):
            src.xy = yield from self.servo_xy(src, roll_near, label)
            roll_near = self.pose.roll if self.pose is not None else roll_near
        outer_r = open_half + 0.004
        s_cands = self.stations(src.xy, src.surface, roll_near, self.grip_axis(src),
                                outer_r=outer_r, open_half=open_half)
        if not s_cands and self.grip_axis(src) is not None:
            s_cands = self.stations(src.xy, src.surface, roll_near, None,
                                    outer_r=outer_r, open_half=open_half)
        if kind == "N" and src.yaw is not None:
            # 나이트는 아래를 향해(머리 방향에 맞춰) 잡을 수 있는 자세를 먼저 씀. 기울여 잡으면 닫힘축을 돌릴 수 없음
            s_cands.sort(key=lambda st: 0 if abs(st[0].pitch - math.pi / 2) < 5 * DEG else 1)
        if not s_cands:
            self.log.append({"label": label, "result": "unreachable_src", "src": src.place})
            return "unreachable"
        # 든 기물은 손과 함께 기울므로, 집을 때와 놓을 때 pitch가 같아야 기물이 곧게 내려앉습니다.
        # 단, 붐비는 보관 줄(slot:*)에서 수직(90도) 집기가 가능하고 목표가 70~80도면 수직으로 집어 이웃 접촉을 피합니다.
        pairs = []
        d_cache: dict[float, list] = {}
        for sc in s_cands:
            r_key = round(sc[0].roll, 3)
            if r_key not in d_cache:
                d_cache[r_key] = self.stations(dst_xy, dst_surface, sc[0].roll,
                                               outer_r=outer_r, open_half=open_half)
            for dc in d_cache[r_key]:
                tilted = (abs(sc[0].pitch - math.pi / 2) > 5 * DEG
                          and abs(dc[0].pitch - math.pi / 2) > 5 * DEG)
                if tilted:
                    dr = abs(((dc[0].roll - sc[0].roll + math.pi) % (2 * math.pi)) - math.pi)
                    if dr > 0.5:
                        continue
                pairs.append((sc, dc))
        if not pairs:
            d_fallback = self.stations(dst_xy, dst_surface, s_cands[0][0].roll,
                                       outer_r=outer_r, open_half=open_half)
            if not d_fallback:
                self.log.append({"label": label, "result": "unreachable_dst", "src": src.place})
                return "unreachable"
            pairs = [(sc, dc) for sc in s_cands for dc in d_fallback]
        order = {round(pd * DEG, 4): k for k, pd in enumerate(self.p.pitches_deg)}
        common = [(sc, dc) for sc, dc in pairs if abs(sc[0].pitch - dc[0].pitch) < 1e-6]
        vert_80 = ([(sc, dc) for sc, dc in pairs
                    if src.place.startswith("slot:") and abs(sc[0].pitch - math.pi / 2) < 1e-3
                    and abs(dc[0].pitch - 80 * DEG) < 1e-3]
                   if not any(abs(t[0][0].pitch - math.pi / 2) < 1e-3 for t in common) else [])
        if vert_80:
            (g, pre), (g2, pre2) = vert_80[0]
        elif common:
            (g, pre), (g2, pre2) = min(common, key=lambda t: order[round(t[0][0].pitch, 4)])
        else:
            (g, pre), (g2, pre2) = min(pairs, key=lambda t: abs(t[0][0].pitch - t[1][0].pitch))
        # 옮기는 높이: 두 자리 위에서 각각 닿는 가장 높은 자세(든 기물 바닥이 가장 높은 기물 위로 넘어가야 함)
        hov = self.hover(pre.pos[:2], pre.roll, pre.pos[2]) or pre
        hov2 = self.hover(pre2.pos[:2], pre2.roll, pre2.pos[2]) or pre2
        if abs(g.pitch - g2.pitch) > 1e-3:
            R_pick = tcp_rotation(bearing_of(g.pos), g.pitch, g.roll)
            R_place = tcp_rotation(bearing_of(g2.pos), g2.pitch, g2.roll)
            d_world_place = R_place @ (R_pick.T @ np.array([0.0, 0.0, -GRASP_Z]))
            g2_pos = np.array([dst_xy[0], dst_xy[1], dst_surface + P.place_lift]) - d_world_place
            delta = g2_pos - g2.pos
            if self._ok(g2_pos, g2.pitch, g2.roll) and self._ok(pre2.pos + delta, pre2.pitch, pre2.roll):
                g2 = TcpPose(g2_pos, g2.pitch, g2.roll)
                pre2 = TcpPose(pre2.pos + delta, pre2.pitch, pre2.roll)
            else:
                g2 = TcpPose(g2.pos + np.array([0, 0, P.place_lift]), g2.pitch, g2.roll)
        else:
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
        if P.grasp_check and held < 0.35 * PIECE_SPECS[kind].body_r:
            # 닫힌 루프 확인 1(쥔 직후): 빈손이면 벌리고 연직으로 올라감
            yield from self.set_grip(open_half, P.open_steps)
            up = self.lift_pose(g, hov.pos[2])
            qs, _ = self.line_qs(g, up, P.slow_speed)
            yield from self._run(qs)
            self.pose = up
            self.log.append({"label": label, "result": "miss", "src": src.place, "grip": held})
            return "miss"
        # 3) 곧게 위로 들어 올린 뒤 닫힌 루프 확인 2(들고 난 직후: 물리 + 손목 카메라 시각 확인)
        up = self.lift_pose(g, hov.pos[2])
        qs, _ = self.line_qs(g, up, P.slow_speed)
        yield from self._run(qs)
        self.pose = up
        if P.grasp_check and self._measured_half_gap() < 0.35 * PIECE_SPECS[kind].body_r:
            yield from self.set_grip(open_half, P.open_steps)
            qs, _ = self.line_qs(up, hov, P.speed)
            yield from self._run(qs)
            self.pose = hov
            self.log.append({"label": label, "result": "miss", "src": src.place, "stage": "post_lift"})
            return "miss"
        if self.cameras and P.visual_grasp_check and "wrist_camera" in (self.obs or {}):
            yield from self.wait(P.grasp_check_wait)
            held_vis, vis_score = wrist_has_piece(np.asarray(self.obs["wrist_camera"]), src.color)
            if not held_vis:
                yield from self.set_grip(open_half, P.open_steps)
                qs, _ = self.line_qs(up, hov, P.speed)
                yield from self._run(qs)
                self.pose = hov
                self.log.append({"label": label, "result": "miss_visual", "src": src.place,
                                 "vis_score": round(vis_score, 3)})
                return "miss"
        for a, b, sp in ((up, hov, P.speed), (hov, hov2, P.speed), (hov2, pre2, P.speed)):
            qs, _ = self.line_qs(a, b, sp)
            yield from self._run(qs)
        self.pose = pre2
        # 닫힌 루프 확인 3(놓기 직전: 이동 중 떨어졌는지 물리 + 손목 카메라 확인)
        if P.grasp_check and self._measured_half_gap() < 0.35 * PIECE_SPECS[kind].body_r:
            yield from self.set_grip(open_half, P.open_steps)
            self.log.append({"label": label, "result": "drop", "src": src.place, "stage": "pre_place"})
            return "drop"
        if self.cameras and P.visual_grasp_check and "wrist_camera" in (self.obs or {}):
            yield from self.wait(P.grasp_check_wait)
            held_vis, vis_score = wrist_has_piece(np.asarray(self.obs["wrist_camera"]), src.color)
            if not held_vis:
                yield from self.set_grip(open_half, P.open_steps)
                self.log.append({"label": label, "result": "drop", "src": src.place, "stage": "pre_place_visual",
                                 "vis_score": round(vis_score, 3)})
                return "drop"
        # 4) 내려놓고 벌림
        qs, _ = self.line_qs(pre2, g2, P.slow_speed)
        yield from self._run(qs)
        self.pose = g2
        yield from self.wait(P.settle_steps)
        yield from self.set_grip(open_half, P.open_steps)
        up2 = self.lift_pose(g2, hov2.pos[2])
        for a, b, sp in ((g2, up2, P.slow_speed), (up2, hov2, P.speed)):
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
                self.log.append({"label": label, "result": "place_missing"})
                still_at_src = any(np.linalg.norm(d.xy - np.asarray(src.xy)) < 0.012 for d in dets)
                return "drop" if still_at_src else "placed_missing"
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
            if res in ("ok", "placed_missing"):
                self.next_slot[d.color] += 1
            if res == "ok":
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
            if res in ("ok", "placed_missing"):
                self.next_slot[d.color] += 1
            if res != "ok":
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
        free = {(c, k): start_squares(c, k, self.L) for c in COLORS for k in PIECE_SPECS}
        occupied = {d.place[3:] for d in dets if d.place.startswith("sq:")}
        # 카메라 인식: 색마다 '남은 시작 칸 수 = 그 종류 기물 수'라는 개수 제약으로 종류를 다시 배정(분류기 점수 합 최대)
        for c in COLORS:
            counts = {k: sum(s not in occupied for s in start_squares(c, k, self.L)) for k in PIECE_SPECS}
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

    # ------------------------------------------------------------------ 손목 카메라로 다시 보기
    def inspect_pose(self, xy, surface: float) -> TcpPose | None:
        """기물 바로 위(손끝 아래로, 받침면 + WRIST_HOVER_H). 손목 카메라 사진의 정해진 곳에 그 기물이 보입니다."""
        from chessbot.wrist import WRIST_HOVER_H
        pos = np.array([xy[0], xy[1], surface + WRIST_HOVER_H])
        for roll in self._rolls_for(xy, self.pose.roll if self.pose is not None else -math.pi / 2, math.pi / 2):
            if self._ok(pos, math.pi / 2, roll):
                return TcpPose(pos, math.pi / 2, roll)
        return None

    def move_to(self, target: TcpPose) -> Generator:
        """지금 자세에서 옮기는 높이로 올라갔다가 target으로(대기 자세면 관절 공간으로 바로)."""
        if self.pose is None:
            q_goal, _, _ = self.kin.solve(target.pos, target.pitch, target.roll,
                                         self.reachable(target.pos, target.pitch, target.roll))
            yield from self.joint_move(q_goal)
        else:
            high = TcpPose(np.array([*self.pose.pos[:2], max(self.pose.pos[2], self.p.carry_z)]), self.pose.pitch,
                           self.pose.roll)
            for a, b in ((self.pose, high), (high, target)):
                qs, _ = self.line_qs(a, b, self.p.speed)
                yield from self._run(qs)
        self.pose = target

    def inspect_uncertain(self, dets: list[Detection]) -> Generator:
        """삼각대 카메라로 종류가 애매한 기물(점수 1·2등 차이 < wrist_margin)을 손목 카메라로 위에서 다시 봅니다.
        손목 분류 점수를 삼각대 점수에 더해 종류를 다시 정합니다(이후 개수 제약 배정에도 쓰임)."""
        from chessbot.wrist import default_wrist_classifier, wrist_features
        clf = self.wrist_classifier or default_wrist_classifier()
        if not self.cameras or clf is None or "wrist_camera" not in (self.obs or {}):
            return
        def margin(d):
            s = np.sort(d.kind_scores)
            return s[-1] - s[-2]
        todo = [d for d in dets if d.kind_scores is not None and not d.place.startswith("sq:")
                and margin(d) < self.p.wrist_margin]
        todo = sorted(todo, key=margin)[:self.p.wrist_max]
        todo.sort(key=lambda d: math.atan2(d.xy[1], d.xy[0]))  # 팔이 덜 돌게 방위 순서로
        from chessbot.scene import KINDS
        order = [clf.kinds.index(k) for k in KINDS]
        for d in todo:
            pose = self.inspect_pose(d.xy, d.surface)
            if pose is None:
                continue
            yield from self.move_to(pose)
            yield from self.wait(self.p.look_wait)
            ws = clf.scores(wrist_features(np.asarray(self.obs["wrist_camera"]))[None])[0][order]
            before = d.kind
            d.kind_scores = d.kind_scores + 0.25 * ws
            d.kind = KINDS[int(np.argmax(d.kind_scores))]
            d.height = PIECE_SPECS[d.kind].height
            self.log.append({"label": "inspect", "result": "ok", "src": d.place, "tripod": before, "after": d.kind,
                             "wrist": KINDS[int(np.argmax(ws))]})
        if todo:
            yield from self.go_look()

    def _setup_flow(self) -> Generator:
        yield from self.go_look()
        dets = self.scan()
        yield from self.inspect_uncertain(dets)
        plan = self.plan_setup(dets)
        self.setup_plan = [(d.place, d.color + d.kind, sq) for d, sq in plan]
        for d, sq in plan:
            for attempt in range(self.p.max_retries + 1):
                # 다시 보고 같은 자리의 기물을 찾음(밀렸을 수 있음)
                dets = yield from self._fresh_scan()
                cur = [e for e in dets if e.color == d.color and np.linalg.norm(e.xy - d.xy) < 0.012
                       and not e.place.startswith("sq:")]
                if not cur:
                    if attempt == 0:
                        src = d
                    else:
                        self.log.append({"label": f"setup:{sq}", "result": "lost", "src": d.place})
                        break
                else:
                    src = min(cur, key=lambda e: float(np.linalg.norm(e.xy - d.xy)))
                src.kind = d.kind  # 종류는 처음 판별값을 씀(손으로 가려질 일 없음)
                res = yield from self.place_checked(src, self.L.square_xy(sq), self.L.board_h, f"setup:{sq}")
                if res in ("ok", "placed_missing", "unreachable"):
                    break
        yield from self.go_look()
