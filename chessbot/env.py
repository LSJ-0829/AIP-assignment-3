"""ChessTidy-v0: 보드게임 카페 체스 정리·재세팅 환경 (태스크 3개).

SO101-Nexus 0.8.1의 MuJoCo 기본 환경(SO101NexusMuJoCoBaseEnv)을 상속합니다(과제 2와 같은 구조).
로봇은 두 집게가 함께 V자로 벌어지는 그리퍼로 개조한 SO-101(chessbot.gripper)입니다.

    import gymnasium as gym
    import chessbot
    env = gym.make("ChessTidy-v0", config=ChessConfig(task="sort"), render_mode="rgb_array")

태스크 (config.task)
- "sort"  (태스크 1, 게임 도중): 플레이어가 잡힌 말을 인계 위치에 한 개씩 놓습니다(환경이 대신 놓음). 로봇은
  색을 판별해 같은 색 보관 줄의 다음 빈칸에 놓습니다.
  성공: 인계한 말이 모두 자기 색 줄에 '잡힌(인계된) 순서대로' 놓이고, 판 위의 경기 중 기물이 그대로 있음.
- "clear" (태스크 2, 경기 종료): 판 위에 남은 기물을 모두 회수해 색에 맞는 보관 줄 뒤(이미 있는 말 다음 칸)에 붙입니다.
  성공: 판이 비고, 원래 보관 줄의 말은 제자리, 새로 회수한 말은 그 뒤 칸에 이어서 놓임(색 일치).
- "setup" (태스크 3, 다음 경기 시작): 흑·백 보관 줄에 임의 순서로 놓인 기물을 종류에 맞는 시작 칸에 놓습니다.
  성공: 모든 대상 기물의 색·종류·칸이 시작 배치와 일치(같은 종류끼리는 어느 칸이든 됨), 보관 줄이 빔.

공통 판정: 기물이 목표 자리 중심에서 place_tol(기본 7 mm) 안, 세워져 있음(기울기 upright_tol_deg 이하), 멈춤.
기물이 판 밖 작업대나 다른 자리로 떨어지면 해당 기물은 실패입니다.

관측
- 상태 기반(기본, cameras=False): 관절각·관절 속도·손끝 자세·잡힘 + 기물 32개의 자세(PiecePoses, 7x32).
  기물 번호 → (색, 종류)는 scene.piece_names() 순서로 알려져 있다고 봅니다(정답 인식, 비교 기준).
- 카메라 기반(cameras=True): 관절각(6)과 상공 카메라 RGB, 손목 카메라 RGB만(모든 카메라는 RGB, 깊이 없음). 기물 위치·색·종류는
  chessbot.perception이 상공 카메라로 판별합니다(실제 로봇과 같은 입력).
"""

from __future__ import annotations

import math
import tempfile
from typing import ClassVar

import gymnasium as gym
import mujoco
import numpy as np
from so101_nexus.config import EnvironmentConfig, PhysicsConfig, Pose, RenderConfig, RobotConfig
from so101_nexus.mujoco.base_env import SO101NexusMuJoCoBaseEnv
from so101_nexus.observations import EndEffectorPose, GraspState, JointPositions, JointVelocities, Observation
from so101_nexus.scene import MUJOCO_SCENE_OPTION_XML

from chessbot.gripper import GRIP_HALF_MAX, gripper_model_path
from chessbot.scene import (
    COLORS,
    LAYOUT,
    PIECE_SPECS,
    ChessLayout,
    build_scene_xml,
    piece_names,
    start_squares,
)

ENV_ID = "ChessTidy-v0"
TASKS = ("sort", "clear", "setup")

# 시작·대기 자세: 팔을 위로 세워 판·보관 줄 위를 비웁니다(삼각대 카메라에서 판보다 뒤·위로 보임). 그리퍼는 닫음.
LOOK_DEG = (0.0, -90.0, 0.0, 70.0, 0.0)  # 팔 관절 5개(도). 실물 캘리브레이션 범위(어깨 들기 ±94.7도) 안
LOOK = Pose(name="look", shoulder_pan_deg=LOOK_DEG[0], shoulder_lift_deg=LOOK_DEG[1], elbow_flex_deg=LOOK_DEG[2],
            wrist_flex_deg=LOOK_DEG[3], wrist_roll_deg=LOOK_DEG[4], gripper_deg=0.0)


class PiecePoses(Observation):
    """기물 32개 x (위치 3 + 방향 쿼터니언 4) = 224차원. 기물 순서 = scene.piece_names()."""

    def __init__(self, n: int = 32) -> None:
        self.n = n

    @property
    def name(self) -> str:
        return "piece_poses"

    @property
    def size(self) -> int:
        return 7 * self.n


class ChessConfig(EnvironmentConfig):
    """태스크 설정.

    task: "sort" | "clear" | "setup"
    n_captures: sort에서 플레이어가 인계하는 말 수 (킹 제외, 색 무작위)
    midgame_pieces: sort에서 판 위에 놓아 둘 경기 중 기물 수(건드리면 안 됨)
    board_pieces: clear에서 판 위에 남은 기물 수 범위(양 킹 포함)
    prefill_max: clear에서 보관 줄에 미리 있는 말 수의 최댓값(색마다)
    setup_kinds: setup에서 한 색당 배치할 종류 목록(기본 16개 전부). 빨리 돌릴 때 줄여 씁니다.
    handoff_delay: 인계 위치가 비고 손이 떠난 뒤 플레이어가 다음 말을 놓기까지 시간(s)
    game_over_at: clear에서 운영자가 '게임 끝' 입력을 주는 시각(s). 정책은 이 입력을 받을 때까지 관측 자세로
        기다립니다(실물에서는 키 입력 등으로 ChessPolicy.notify_game_over()를 부름). rollout이 이 시각에 전달합니다.
    place_tol / upright_tol_deg: 자리 허용 오차(m), 세워짐 허용 기울기
    cameras: 카메라 관측(삼각대 RGB + 손목 RGB) 사용
    camera_hz: 카메라 프레임 속도
    """

    def __init__(
        self,
        task: str = "sort",
        layout: ChessLayout = LAYOUT,
        n_captures: int = 6,
        midgame_pieces: int = 12,
        board_pieces: tuple[int, int] = (6, 14),
        prefill_max: int = 5,
        setup_kinds: tuple[str, ...] | None = None,
        handoff_delay: float = 1.0,
        game_over_at: float = 3.0,
        place_tol: float = 0.007,
        upright_tol_deg: float = 15.0,
        static_lin: float = 0.01,
        cameras: bool = False,
        camera_hz: float = 5.0,
        wrist_size: tuple[int, int] = (320, 240),
        camera: str = "overview",
        **kwargs,
    ) -> None:
        if task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}")
        kwargs.setdefault("render", RenderConfig(width=640, height=480))
        kwargs.setdefault("robot", RobotConfig(init_pose=LOOK))
        kwargs.setdefault("reset_settle_frames", 25)
        kwargs.setdefault("robot_init_qpos_noise", 0.0)
        # 기물이 작아(지름 1.7~1.9 cm, 8~12 g) 기본 5 ms보다 짧은 2 ms 물리 간격을 씁니다(제어 주기 20 ms 그대로).
        kwargs.setdefault("physics", PhysicsConfig(timestep_s=0.002, control_period_s=0.02, noslip_iterations=3))
        kwargs.setdefault("observations", [JointPositions(), JointVelocities(), EndEffectorPose(), GraspState(),
                                           PiecePoses()])
        super().__init__(**kwargs)
        self.task = task
        self.layout = layout
        self.n_captures = n_captures
        self.midgame_pieces = midgame_pieces
        self.board_pieces = board_pieces
        self.prefill_max = prefill_max
        self.setup_kinds = setup_kinds
        self.handoff_delay = handoff_delay
        self.game_over_at = game_over_at
        self.place_tol = place_tol
        self.upright_tol_deg = upright_tol_deg
        self.static_lin = static_lin
        self.cameras = cameras
        self.camera_hz = camera_hz
        self.wrist_size = wrist_size
        self.camera = camera
        self.task_description = {
            "sort": "Sort each captured piece from the hand-off tile into the next free slot of its colour row.",
            "clear": "Clear the remaining pieces from the board and append them to the matching colour rows.",
            "setup": "Set up the chessboard: place every stored piece on its starting square.",
        }[task]


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, dtype=np.float64))
    return m.reshape(3, 3)


class ChessTidyEnv(SO101NexusMuJoCoBaseEnv):
    config: ChessConfig
    default_config_cls: ClassVar[type[ChessConfig]] = ChessConfig
    _TASK_COMPONENTS = SO101NexusMuJoCoBaseEnv._TASK_COMPONENTS + (PiecePoses,)

    def __init__(self, config: ChessConfig | None = None, render_mode: str | None = None,
                 control_mode: str = "pd_joint_pos"):
        config = config or ChessConfig()
        self._init_common(config=config, render_mode=render_mode, control_mode=control_mode,
                          robot_init_qpos_noise=config.robot_init_qpos_noise)
        robot = gripper_model_path()
        xml = build_scene_xml(str(robot), MUJOCO_SCENE_OPTION_XML, config.layout)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", dir=robot.parent, delete=True) as f:
            f.write(xml)
            f.flush()
            self.model = mujoco.MjModel.from_xml_path(f.name)
        self.data = mujoco.MjData(self.model)
        m = self.model

        self.pieces = piece_names()  # (이름, 색, 종류)
        self._pbody = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n, _, _ in self.pieces]
        self._pqpos = [int(m.jnt_qposadr[m.body_jntadr[b]]) for b in self._pbody]
        self._pdof = [int(m.jnt_dofadr[m.body_jntadr[b]]) for b in self._pbody]
        self._pgeoms = [[g for g in range(m.ngeom) if m.geom_bodyid[g] == b] for b in self._pbody]
        self._set_target_geoms([g for gs in self._pgeoms for g in gs])
        self.task_description = config.task_description
        self._finish_model_setup()
        # V자 그리퍼: 잡기 판정의 두 집게 = finger_a, finger_b
        fa = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "finger_a")
        fb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "finger_b")
        self._jaw_body_id = fb
        self._gripper_geom_ids = self._get_finger_geoms(fa)
        self._jaw_geom_ids = self._get_finger_geoms(fb)
        self._finger_geom_mask = np.zeros(m.ngeom, dtype=bool)
        self._finger_geom_mask[list(self._gripper_geom_ids | self._jaw_geom_ids)] = True

        # 카메라
        self._tripod_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "tripod")
        self._cam_renderers: dict[str, mujoco.Renderer] = {}
        self._last_frames: dict[str, np.ndarray] = {}
        self._frame_count = 0
        self._frame_time = 0.0
        if config.cameras:
            w, h = config.layout.cam_size
            ww, wh = config.wrist_size
            self.observation_space = gym.spaces.Dict({
                "state": gym.spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float32),
                "tripod": gym.spaces.Box(0, 255, shape=(h, w, 3), dtype=np.uint8),
                "wrist_camera": gym.spaces.Box(0, 255, shape=(wh, ww, 3), dtype=np.uint8),
            })
        # 에피소드 상태
        self.role: dict[int, str] = {}
        self.targets: dict[int, tuple[str, object]] = {}
        self.handoff_queue: list[int] = []
        self.handed: list[int] = []
        self._handoff_clear_t = 0.0
        self._start_xy: dict[int, np.ndarray] = {}

    # ------------------------------------------------------------------ 기물 배치 도구
    def piece_pose(self, i: int) -> np.ndarray:
        qa = self._pqpos[i]
        return self.data.qpos[qa:qa + 7].copy()

    def piece_vel(self, i: int) -> np.ndarray:
        da = self._pdof[i]
        return self.data.qvel[da:da + 6].copy()

    def _put(self, i: int, x: float, y: float, z: float | None = None, yaw: float | None = None) -> None:
        rng = self.np_random
        z = self.config.layout.surface_z(x, y) + 0.0003 if z is None else z
        yaw = rng.uniform(-math.pi, math.pi) if yaw is None else yaw
        qa, da = self._pqpos[i], self._pdof[i]
        self.data.qpos[qa:qa + 3] = (x, y, z)
        self.data.qpos[qa + 3:qa + 7] = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        self.data.qvel[da:da + 6] = 0.0

    def _park(self, i: int) -> None:
        L = self.config.layout
        self._put(i, L.park_x + 0.03 * (i % 8), -0.12 + 0.03 * (i // 8), z=0.0003, yaw=0.0)

    def _jitter(self, s: float = 0.002) -> np.ndarray:
        return self.np_random.uniform(-s, s, size=2)

    def _idx(self, color: str, kinds: list[str] | None = None) -> list[int]:
        return [i for i, (_, c, k) in enumerate(self.pieces) if c == color and (kinds is None or k in kinds)]

    # ------------------------------------------------------------------ reset
    def _task_reset(self) -> None:
        cfg, L, rng = self.config, self.config.layout, self.np_random
        for i in range(len(self.pieces)):
            self._park(i)
        self.role, self.targets = {}, {}
        self.handoff_queue, self.handed = [], []
        self._handoff_clear_t = 0.0
        self.prefill = {c: [] for c in COLORS}  # 처음부터 보관 줄에 있던 말 (칸 순서)
        squares = L.all_squares()

        if cfg.task == "sort":
            # 판 위 경기 중 기물(건드리면 안 됨) + 인계할 잡힌 말(킹 제외)
            kings = [self._idx(c, ["K"])[0] for c in COLORS]
            rest = [i for i in range(len(self.pieces)) if i not in kings]
            rng.shuffle(rest)
            caps = rest[:cfg.n_captures]
            board = kings + rest[cfg.n_captures:cfg.n_captures + max(0, cfg.midgame_pieces - 2)]
            for i, sq in zip(board, rng.choice(squares, size=len(board), replace=False), strict=True):
                x, y = L.square_xy(sq)
                d = self._jitter(0.003)
                self._put(i, x + d[0], y + d[1])
                self.role[i] = "board_static"
            self.handoff_queue = list(caps)
        elif cfg.task == "clear":
            n = int(rng.integers(cfg.board_pieces[0], cfg.board_pieces[1] + 1))
            kings = [self._idx(c, ["K"])[0] for c in COLORS]
            rest = [i for i in range(len(self.pieces)) if i not in kings]
            rng.shuffle(rest)
            board = kings + rest[:n - 2]
            for i, sq in zip(board, rng.choice(squares, size=len(board), replace=False), strict=True):
                x, y = L.square_xy(sq)
                d = self._jitter(0.003)
                self._put(i, x + d[0], y + d[1])
                self.role[i] = "board"
            # 경기 중 이미 정리된 말: 판에 없는 말 중에서 색마다 0..prefill_max개, 0번 칸부터
            for c in COLORS:
                off = [i for i in self._idx(c) if i not in board]
                rng.shuffle(off)
                k = int(rng.integers(0, min(cfg.prefill_max, len(off)) + 1))
                for slot, i in enumerate(off[:k]):
                    x, y = L.slot_xy(c, slot)
                    d = self._jitter()
                    self._put(i, x + d[0], y + d[1])
                    self.role[i] = "prefill"
                    self.prefill[c].append(i)
        else:  # setup
            kinds = list(cfg.setup_kinds) if cfg.setup_kinds else None
            for c in COLORS:
                ids = self._idx(c)
                if kinds is not None:
                    chosen, pool = [], list(ids)
                    for k in kinds:
                        j = next(j for j in pool if self.pieces[j][2] == k)
                        chosen.append(j)
                        pool.remove(j)
                    ids = chosen
                ids = list(ids)
                rng.shuffle(ids)
                for slot, i in enumerate(ids):
                    x, y = L.slot_xy(c, slot)
                    d = self._jitter()
                    self._put(i, x + d[0], y + d[1])
                    self.role[i] = "setup"
        self._frame_count, self._last_frames = 0, {}

    def _refresh_reset_reference_state(self) -> None:
        self._start_xy = {i: self.piece_pose(i)[:2] for i in range(len(self.pieces))}

    # ------------------------------------------------------------------ 플레이어(인계) 시뮬레이션
    def _handoff_occupied(self) -> bool:
        hx, hy = self.config.layout.handoff_xy
        for i in range(len(self.pieces)):
            p = self.piece_pose(i)[:3]
            if math.hypot(p[0] - hx, p[1] - hy) < 0.025 and p[2] < 0.08:
                return True
        return False

    def _player_step(self) -> None:
        if not self.handoff_queue:
            return
        hx, hy = self.config.layout.handoff_xy
        tcp = self._get_tcp_pose()[:3]
        hand_away = math.hypot(tcp[0] - hx, tcp[1] - hy) > 0.08 or tcp[2] > 0.15
        if self._handoff_occupied() or not hand_away:
            self._handoff_clear_t = 0.0
            return
        self._handoff_clear_t += self.control_dt
        if self._handoff_clear_t >= self.config.handoff_delay:
            i = self.handoff_queue.pop(0)
            d = self._jitter(0.003)
            self._put(i, hx + d[0], hy + d[1])
            mujoco.mj_forward(self.model, self.data)
            self.role[i] = "captured"
            self.handed.append(i)
            self._handoff_clear_t = 0.0

    def _advance_physics(self) -> None:
        super()._advance_physics()
        if self.config.task == "sort":
            self._player_step()

    @property
    def player_done(self) -> bool:
        return not self.handoff_queue

    # ------------------------------------------------------------------ 관측
    def _get_component_data(self, component: object) -> np.ndarray:
        if isinstance(component, PiecePoses):
            return np.concatenate([self.piece_pose(i) for i in range(len(self.pieces))])
        return super()._get_component_data(component)

    def _gaze_target_pos(self) -> np.ndarray:
        return np.array([0.2, 0.0, 0.0])

    def _renderer_for(self, key: str, w: int, h: int) -> mujoco.Renderer:
        r = self._cam_renderers.get(key)
        if r is None:
            r = mujoco.Renderer(self.model, height=h, width=w)
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            self._cam_renderers[key] = r
        return r

    def render_tripod(self) -> np.ndarray:
        """삼각대 카메라 RGB(uint8). 깊이는 쓰지 않습니다(실물 카메라가 RGB만)."""
        w, h = self.config.layout.cam_size
        r = self._renderer_for("tripod", w, h)
        r.update_scene(self.data, camera=self._tripod_id)
        return r.render().copy()

    def capture_background(self) -> np.ndarray:
        """'빈 작업대 사진': 기물을 모두 치우고 팔을 관측 자세(LOOK)에 둔 삼각대 카메라 사진. 실물에서는 카메라 보정 때
        한 번 찍어 두는 사진에 해당합니다. 시뮬레이션 상태는 원래대로 되돌립니다."""
        qpos, qvel = self.data.qpos.copy(), self.data.qvel.copy()
        for i in range(len(self.pieces)):
            self._park(i)
        look = np.radians(np.array(LOOK_DEG))
        qadr = [self.model.jnt_qposadr[self.model.actuator_trnid[k, 0]] for k in range(5)]
        self.data.qpos[qadr] = look
        mujoco.mj_forward(self.model, self.data)
        img = self.render_tripod()
        self.data.qpos[:], self.data.qvel[:] = qpos, qvel
        mujoco.mj_forward(self.model, self.data)
        return img

    def render_wrist(self) -> np.ndarray:
        w, h = self.config.wrist_size
        r = self._renderer_for("wrist", w, h)
        r.update_scene(self.data, camera=self._wrist_cam_id)
        return r.render().copy()

    def _get_obs(self):
        if not self.config.cameras:
            return super()._get_obs()
        every = max(1, round(1.0 / (self.config.camera_hz * self.control_dt)))
        if self._frame_count % every == 0 or not self._last_frames:
            self._last_frames = {"tripod": self.render_tripod(), "wrist_camera": self.render_wrist()}
            self._frame_time = float(self.data.time)
        self._frame_count += 1
        self._privileged_state = self._compute_obs_components()
        return {"state": self._get_current_qpos().astype(np.float32),
                **{k: v.copy() for k, v in self._last_frames.items()}}

    @property
    def frame_time(self) -> float:
        """마지막 카메라 프레임을 찍은 시뮬레이션 시각(s)."""
        return self._frame_time

    # ------------------------------------------------------------------ 판정
    def piece_state(self, i: int) -> dict:
        L, cfg = self.config.layout, self.config
        pose, vel = self.piece_pose(i), self.piece_vel(i)
        axis = quat_to_mat(pose[3:])[:, 2]
        tilt = math.degrees(math.acos(float(np.clip(axis[2], -1.0, 1.0))))
        x, y, z = pose[:3]
        where = "other"
        if z < -0.05:
            where = "floor"
        elif x < -0.2:
            where = "park"
        elif L.on_board(x, y):
            where = "board"
        else:
            hx, hy = L.handoff_xy
            if math.hypot(x - hx, y - hy) < 0.02:
                where = "handoff"
            for c in COLORS:
                for k in range(L.n_slots):
                    sx, sy = L.slot_xy(c, k)
                    if math.hypot(x - sx, y - sy) < L.slot_pitch / 2:
                        where = f"slot:{c}{k}"
            if where == "other":
                where = "table"
        return {"xy": np.array([x, y]), "z": z, "tilt": tilt, "upright": tilt <= cfg.upright_tol_deg,
                "static": bool(np.linalg.norm(vel[:3]) < cfg.static_lin), "where": where,
                "square": L.xy_to_square(x, y) if where == "board" else None}

    def _at(self, st: dict, xy) -> bool:
        return bool(np.linalg.norm(st["xy"] - np.asarray(xy)) <= self.config.place_tol and st["upright"]
                    and st["static"])

    def _get_info(self) -> dict:
        cfg, L = self.config, self.config.layout
        states = {i: self.piece_state(i) for i in range(len(self.pieces))}
        grasped = self._is_grasping()
        info: dict = {"task": cfg.task, "is_grasped": grasped}
        ok_list: list[bool] = []
        if cfg.task == "sort":
            # j번째로 인계된 색 c의 말 → 색 c 줄의 j번 칸
            count = {c: 0 for c in COLORS}
            for i in self.handed:
                c = self.pieces[i][1]
                ok_list.append(self._at(states[i], L.slot_xy(c, count[c])))
                count[c] += 1
            disturbed = [i for i, r in self.role.items() if r == "board_static"
                         and np.linalg.norm(states[i]["xy"] - self._start_xy[i]) > 0.005]
            info.update(n_handed=len(self.handed), n_total=len(self.handed) + len(self.handoff_queue),
                        player_done=self.player_done, n_disturbed=len(disturbed))
            success = self.player_done and all(ok_list) and not disturbed and len(ok_list) > 0
        elif cfg.task == "clear":
            pre_ok = []
            for c in COLORS:
                for k, i in enumerate(self.prefill[c]):
                    pre_ok.append(self._at(states[i], L.slot_xy(c, k)))
            # 새로 회수한 말: 자기 색 줄의 prefill 다음 칸들(순서 무관)을 하나씩 차지해야 함
            for c in COLORS:
                new = [i for i, r in self.role.items() if r == "board" and self.pieces[i][1] == c]
                base = len(self.prefill[c])
                slots = [L.slot_xy(c, base + k) for k in range(len(new))]
                used: set[int] = set()
                for i in new:
                    hit = next((k for k, s in enumerate(slots) if k not in used and self._at(states[i], s)), None)
                    if hit is not None:
                        used.add(hit)
                    ok_list.append(hit is not None)
            left = sum(states[i]["where"] == "board" for i in range(len(self.pieces)))
            info.update(n_board_left=left, prefill_ok=all(pre_ok), n_prefill=len(pre_ok))
            success = left == 0 and all(pre_ok) and all(ok_list)
        else:
            taken: set[str] = set()
            for i, r in self.role.items():
                _, c, k = self.pieces[i]
                st = states[i]
                good = False
                if st["square"] in start_squares(c, k, L) and st["square"] not in taken:
                    if self._at(st, L.square_xy(st["square"])):
                        good = True
                        taken.add(st["square"])
                ok_list.append(good)
            left = sum(states[i]["where"].startswith("slot") for i in self.role)
            info.update(n_storage_left=left)
            success = all(ok_list) and left == 0
        info.update(
            success=bool(success and grasped < 0.5),
            n_ok=int(sum(ok_list)), n_target=len(ok_list),
            n_fallen=int(sum(not s["upright"] for i, s in states.items() if s["where"] != "park")),
            n_dropped=int(sum(s["where"] in ("table", "floor") for s in states.values())),
            piece_where={self.pieces[i][0]: s["where"] for i, s in states.items() if s["where"] != "park"},
        )
        if self._privileged_state is not None:
            info["privileged_state"] = self._privileged_state
        return info

    def _compute_reward(self, info: dict) -> float:
        """SO101-Nexus reward 구성: 진행률(자리 맞춘 기물 비율) + 잡기 + 완료 보너스. 직접 작성 정책은 쓰지 않음."""
        components = self.config.reward.compute_components(
            reach_progress=0.0,
            is_grasped=float(info["is_grasped"]),
            task_progress=info["n_ok"] / max(1, info["n_target"]),
            is_complete=info["success"],
            action_delta_norm=info.get("action_delta_norm", 0.0),
            energy_norm=info.get("energy_norm", 0.0),
        )
        return float(sum(components.values()))

    def render(self, camera: str | None = None) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return super().render()
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.config.render.height,
                                             width=self.config.render.width)
        self._renderer.update_scene(self.data, camera=camera or self.config.camera)
        return self._renderer.render()


GRIP_OPEN_MAX = GRIP_HALF_MAX


def register() -> None:
    if ENV_ID not in gym.registry:
        gym.register(id=ENV_ID, entry_point="chessbot.env:ChessTidyEnv", max_episode_steps=60000)
