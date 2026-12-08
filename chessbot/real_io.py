"""실물 입출력: 카메라(Windows 프레임 서버), SO-101 팔로워(lerobot), 정책과 같은 관측 dict.

정책(ChessPolicy)은 시뮬레이션과 같은 관측을 받습니다:
    {"state": 관절 5개(rad, 시뮬레이션 규약) + 집게 각(rad), "tripod": 삼각대 RGB, "wrist_camera": 손목 RGB}
행동(관절 5개 rad + 집게 각 rad)은 RealAdapter로 lerobot 값(도, 0~100)으로 바꿔 보냅니다.

카메라: WSL 기본 커널에는 웹캠 드라이버가 없어 Windows에서 scripts/windows_camera_server.py를 띄우고 받습니다
(삼각대 C270 = 카메라 1번 → :8765, 손목 Innomaker = 0번 → :8766).
"""

from __future__ import annotations

import json
import math
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from chessbot.gripper import GRIP_ANGLE_MAX, half_gap_to_angle
from chessbot.real_adapter import DEFAULT_CALIBRATION, RealAdapter

ROOT = Path(__file__).resolve().parents[1]
REAL_DIR = ROOT / "outputs" / "real"  # 실물 보정 결과(카메라 정렬, 빈 작업대 사진, 수집 자료). git에 넣지 않음
REAL_CONFIG = REAL_DIR / "real_config.json"
# 실물 집기 자세 pitch 순서: 수직(90도)을 먼저, 안 되는 먼 칸만 덜 기울인 순서로(뒤로 젖히는 100도 이상은 쓰지 않음)
REAL_PITCHES = (90.0, 80.0, 70.0, 60.0, 50.0, 40.0)
# 실물 대기·사진 자세(관절 5개, 모델 각 도). 손목 카메라로 판이 보이게 맞춘 값(scripts/look_jog.py), 없으면 env.LOOK_DEG
LOOK_POSE_FILE = ROOT / "config" / "look_pose.json"


def real_look_deg() -> tuple[float, ...]:
    if LOOK_POSE_FILE.exists():
        return tuple(float(x) for x in json.loads(LOOK_POSE_FILE.read_text(encoding="utf-8"))["look_deg"])
    from chessbot.env import LOOK_DEG
    return tuple(LOOK_DEG)


def real_look_grip_pct() -> float | None:
    """대기·사진 자세의 집게 벌림(lerobot 0~100). 손목 카메라 시야를 집게가 가리지 않게 벌림. 없으면 None(그대로 둠)."""
    if LOOK_POSE_FILE.exists():
        v = json.loads(LOOK_POSE_FILE.read_text(encoding="utf-8")).get("grip_pct")
        return None if v is None else float(v)
    return None


@dataclass
class RealConfig:
    port: str = "/dev/ttyACM0"
    robot_id: str = "follower"
    calibration: str = str(DEFAULT_CALIBRATION)
    tripod_url: str = "http://127.0.0.1:8765"
    wrist_url: str = "http://127.0.0.1:8766"
    # 그리퍼: lerobot 값(0~100)과 집게 각의 대응. closed_pct = 집게가 맞닿는 값, open_pct = 가장 벌린 값.
    # 방향은 scripts/real_setup.py gripper 로 확인해 적습니다(0이 닫힘이면 closed 0 / open 100).
    gripper_closed_pct: float = 0.0
    gripper_open_pct: float = 100.0
    # 100일 때의 (가상) 집게 각(rad). 실측(2026-12-01): 값 8 → 집게 끝 간격 20 mm, 20 → 50 mm (각 약 1.2도/1)
    gripper_open_angle: float = 2.103
    # 관절 영점 보정(도): 실물 각 = 시뮬레이션 각 + offset. 자세 점검(real_setup.py pose)에서 손끝이 어긋나면 고침
    joint_offsets_deg: list = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    speed_scale: float = 0.3  # 정책 속도 배율(실물은 천천히: 손끝 4.5 cm/s, 관절 0.3 rad/s)
    # 삼각대 사진과 빈 작업대 사진의 차이 기준(0~255). 실물은 카메라가 1~2 px 흔들려 판 테두리가 차이로 잡히므로
    # 시뮬레이션(8)보다 높게. 조명 변화는 넓게 흐린 밝기 비(local_gain_sigma px)로 맞춤.
    # 2026-12-01 실물 사진 시험: 12 / 60에서 판 위 기물 6개 모두(칸 경계로 밀린 폰 포함), 헛검출 1개.
    diff_threshold: float = 12.0
    local_gain_sigma: float = 60.0

    def apply_perception(self) -> None:
        """실물 인식 설정을 perception 모듈에 적용."""
        import chessbot.perception as P
        P.DIFF_THRESHOLD = self.diff_threshold
        P.LOCAL_GAIN_SIGMA = self.local_gain_sigma
        P.SIDE_Z = 0.002
        P.SIDE_T = (0.0045, 0.0066)

    @classmethod
    def load(cls, path: Path = REAL_CONFIG) -> RealConfig:
        """outputs/real/real_config.json(이 컴퓨터에서 고친 값) → 없으면 저장소의 config/real_config.json(2026-12-01 값)."""
        for p in (Path(path), ROOT / "config" / "real_config.json"):
            if p.exists():
                d = json.loads(p.read_text())
                d["calibration"] = str(Path(d.get("calibration", DEFAULT_CALIBRATION)).expanduser())
                return cls(**d)
        return cls()

    def save(self, path: Path = REAL_CONFIG) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.__dict__, indent=2, ensure_ascii=False) + "\n")


class RemoteCamera:
    """windows_camera_server.py에서 프레임(PNG)을 받아 둡니다(백그라운드 스레드, 최신 프레임만)."""

    def __init__(self, url: str, hz: float = 8.0):
        self.url = url.rstrip("/")
        self.frame: np.ndarray | None = None
        self.t = 0.0
        self._stop = False
        self._hz = hz
        self.grab()  # 처음 한 장은 바로(서버가 안 떠 있으면 여기서 오류)
        threading.Thread(target=self._loop, daemon=True).start()

    def grab(self) -> np.ndarray:
        import cv2
        data = urllib.request.urlopen(self.url + "/frame.png", timeout=3).read()
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        self.frame, self.t = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), time.time()
        return self.frame

    def _loop(self):
        while not self._stop:
            try:
                self.grab()
            except OSError:
                pass
            time.sleep(1.0 / self._hz)

    def latest(self, max_age: float = 1.0) -> np.ndarray:
        if self.frame is None or time.time() - self.t > max_age:
            return self.grab()
        return self.frame

    def close(self):
        self._stop = True


class RealRobot:
    """lerobot SO101 팔로워 + RealAdapter. 시뮬레이션 규약의 관절값(rad)으로 읽고 씁니다."""

    def __init__(self, cfg: RealConfig, dry_run: bool = False):
        from chessbot.gripper import GRIP_ANGLE_MIN  # noqa: F401
        self.cfg = cfg
        self.dry_run = dry_run
        g0 = half_gap_to_angle(0.0)  # 집게가 맞닿는 각
        self.adapter = RealAdapter(cfg.calibration, gripper_closed=g0, gripper_open=cfg.gripper_open_angle)
        self.off = np.radians(np.array(cfg.joint_offsets_deg, float))
        self.robot = None
        if not dry_run:
            self._connect()
        self._last = None
        self._last_cmd_q: np.ndarray | None = None

    def _connect(self) -> None:
        from lerobot.robots.so_follower import SO101FollowerConfig, SOFollower
        rc = SO101FollowerConfig(port=self.cfg.port, id=self.cfg.robot_id, use_degrees=True,
                                 calibration_dir=Path(self.cfg.calibration).parent,
                                 disable_torque_on_disconnect=False)
        self.robot = SOFollower(rc)
        for k in range(4):  # 토크 켜기·설정 쓰기가 가끔 시간 초과(버스 잡음) → 다시 시도
            try:
                self.robot.connect(calibrate=False)
                break
            except ConnectionError:
                if k == 3:
                    raise
                try:
                    self.robot.bus.disconnect(disable_torque=False)
                except Exception:
                    pass
                time.sleep(0.5)

    def reconnect(self, wait_s: float = 20.0) -> None:
        """USB 독이 리셋돼 포트가 끊겼을 때(2026-12-04 하루 여러 번): 옛 포트를 닫고, 포트가 다시 생기길 기다려 다시 연결.
        모터 전원은 그대로라 마지막 목표 자세를 유지하고 있음. dock_watch.ps1이 usbipd attach를 다시 해 줘야 함."""
        import os
        print(f"\n  [로봇] USB 연결이 끊김 → {wait_s:.0f}초 안에 다시 연결 시도", flush=True)
        try:
            self.robot.bus.port_handler.closePort()
        except Exception:
            pass
        t0 = time.monotonic()
        last = None
        while time.monotonic() - t0 < wait_s:
            if os.path.exists(self.cfg.port):
                try:
                    self._connect()
                    print("  [로봇] 다시 연결됨", flush=True)
                    return
                except Exception as exc:  # 포트는 생겼지만 아직 준비 안 됨
                    last = exc
            time.sleep(1.0)
        raise ConnectionError(f"로봇 다시 연결 실패({wait_s:.0f}초): {last}")

    def _io(self, fn):
        """로봇 읽기·쓰기. 포트가 끊긴 오류면 한 번 다시 연결해서 다시 함."""
        import termios
        try:
            return fn()
        except (ConnectionError, OSError, termios.error) as exc:
            if "Port is in use" not in str(exc) and not isinstance(exc, (OSError, termios.error)) \
                    and "There is no status packet" not in str(exc):
                raise
            self.reconnect()
            return fn()

    # 그리퍼 lerobot 값 ↔ adapter의 0~100(0 = 맞닿음, 100 = 가장 벌림)
    def _grip_to_real(self, g: float) -> float:
        c, o = self.cfg.gripper_closed_pct, self.cfg.gripper_open_pct
        return c + (o - c) * g / 100.0

    def _grip_from_real(self, v: float) -> float:
        c, o = self.cfg.gripper_closed_pct, self.cfg.gripper_open_pct
        return (v - c) / (o - c) * 100.0

    def read_q(self) -> np.ndarray:
        if self.robot is None:
            q = self._last if self._last is not None else np.zeros(6)
        else:
            obs = self._io(lambda: self.robot.get_observation())
            obs = dict(obs)
            obs["gripper.pos"] = self._grip_from_real(float(obs["gripper.pos"]))
            q = self.adapter.action_to_sim(obs)
            q[:5] -= self.off
        if self._last_cmd_q is None:
            self._last_cmd_q = q.copy()
        return q

    def send_q(self, q: np.ndarray, _direct: bool = False) -> dict:
        q_in = np.asarray(q, float).copy()
        if self.robot is not None and not _direct:
            if self._last_cmd_q is None:
                self._last_cmd_q = self.read_q()
            start = self._last_cmd_q.copy()
            jump = float(np.max(np.abs(q_in[:5] - start[:5])))
            if jump > math.radians(3.0):
                # 한 스텝에 3도 이상 크게 튀는 명령이 오면 하드웨어 보호를 위해 부드럽게 세분해 보냅니다.
                max_rad_s = min(0.45, max(0.20, self.cfg.speed_scale * 1.2))
                dt = 0.02
                m = max(2, int(math.ceil(jump / (max_rad_s * dt))))
                act = {}
                nxt = time.monotonic()
                for j in range(1, m + 1):
                    act = self.send_q(start + (q_in - start) * (j / m), _direct=True)
                    nxt += dt
                    rem = nxt - time.monotonic()
                    if rem > 0:
                        time.sleep(rem)
                return act
        self._last_cmd_q = q_in.copy()
        q_hw = q_in.copy()
        q_hw[:5] += self.off
        act = self.adapter.sim_to_action(q_hw)
        act["gripper.pos"] = self._grip_to_real(act["gripper.pos"])
        self._last = q_in.copy()
        if self.robot is not None:
            self._io(lambda: self.robot.send_action(act))
        return act

    def move_slowly(self, q_goal: np.ndarray, deg_per_s: float = 10.0, hz: float = 50.0) -> None:
        """지금 자세에서 q_goal까지 코사인 S-커브로 천천히(시작·대기 자세로 갈 때)."""
        q0 = self.read_q()
        q_goal = np.asarray(q_goal, float)
        max_deg = float(np.max(np.abs(np.degrees(q_goal[:5] - q0[:5]))))
        n = max(12, int(math.ceil(max_deg * (math.pi / 2) / deg_per_s * hz)))
        dt = 1.0 / hz
        nxt = time.monotonic()
        for k in range(1, n + 1):
            u = 0.5 - 0.5 * math.cos(math.pi * k / n)
            self.send_q(q0 + (q_goal - q0) * u, _direct=True)
            now = time.monotonic()
            if nxt < now - dt:
                nxt = now
            nxt += dt
            rem = nxt - time.monotonic()
            if rem > 0:
                time.sleep(rem)

    def release(self) -> None:
        if self.robot is not None:
            self.robot.bus.disable_torque()

    def close(self) -> None:
        if self.robot is not None:
            self.robot.disconnect()
