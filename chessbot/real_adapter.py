"""시뮬레이션 관절값 ↔ 실물 SO-101(lerobot) 관절값 어댑터.

팀 로봇의 캘리브레이션 파일(lerobot `lerobot-calibrate` 결과, 기본 ~/.cache/huggingface/lerobot/calibration/
robots/so_follower/follower.json)에 맞춰 시뮬레이션 정책의 출력
(관절 5개 rad + 그리퍼 집게 회전각 rad)을 lerobot `SO101Follower.send_action()`이 받는 값으로 바꿉니다.

lerobot SO101Follower의 단위(use_degrees=True, 기본값)
- 몸체 관절 5개: MotorNormMode.DEGREES. 값(도) = (모터 tick - mid) x 360 / 4095, mid = (range_min + range_max) / 2.
  모터에 보내는 tick = int(값 x 4095 / 360 + mid). lerobot이 range_min/max를 모터의 위치 한계 레지스터에 써 두므로
  이 범위 밖 목표는 모터가 스스로 잘라 냅니다.
- 그리퍼: MotorNormMode.RANGE_0_100. tick = int(값 / 100 x (max - min) + min).

시뮬레이션 ↔ lerobot 대응(SO101-Nexus lerobot_adapter.normalization.sim_rad_to_motor_ticks와 같은 규약)
- 몸체: 시뮬레이션 관절각(rad) = lerobot 값(도)을 rad로 바꾼 것. 0도 = 캘리브레이션 범위의 가운데.
  drive_mode = 1이면 부호를 뒤집습니다.
- 그리퍼: 시뮬레이션은 V자 집게 한쪽의 회전각(rad, chessbot.gripper). 모터 각과 집게 각이 비례한다고 보고
  lerobot 0~100에 선형 대응시키되, 두 끝점(gripper_closed, gripper_open, rad)은 실물 개조 그리퍼를 재서
  정합니다(기본: 시뮬레이션 관절 범위 GRIP_ANGLE_MIN → 0, GRIP_ANGLE_MAX → 100).

이 모듈은 lerobot을 import하지 않고 같은 식을 그대로 옮겨 두어, 시뮬레이션 환경과 lerobot 환경 양쪽에서 쓸 수 있습니다.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from chessbot.gripper import GRIP_ANGLE_MAX, GRIP_ANGLE_MIN

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
BODY = JOINTS[:5]
MAX_RES = 4095  # STS3215 12비트 엔코더 최댓값
# lerobot-calibrate --robot.type=so101_follower --robot.id=follower 가 저장하는 곳(2026-12-01 캘리브레이션).
LEROBOT_CALIBRATION = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower/follower.json"
DEFAULT_CALIBRATION = LEROBOT_CALIBRATION


@dataclass(frozen=True)
class MotorCal:
    id: int
    drive_mode: int
    homing_offset: int
    range_min: int
    range_max: int

    @property
    def mid(self) -> float:
        return (self.range_min + self.range_max) / 2

    @property
    def span(self) -> int:
        return self.range_max - self.range_min


def load_calibration(path: str | Path = DEFAULT_CALIBRATION) -> dict[str, MotorCal]:
    raw = json.loads(Path(path).read_text())
    cal = {name: MotorCal(**{k: int(v) for k, v in raw[name].items()}) for name in JOINTS}
    for name, c in cal.items():
        if c.range_max <= c.range_min:
            raise ValueError(f"{name}: range_min({c.range_min}) >= range_max({c.range_max})")
    return cal


class RealAdapter:
    """시뮬레이션 행동(6) ↔ lerobot 행동 dict({"shoulder_pan.pos": 도, ..., "gripper.pos": 0~100})."""

    def __init__(self, calibration: dict[str, MotorCal] | str | Path = DEFAULT_CALIBRATION,
                 gripper_closed: float = GRIP_ANGLE_MIN, gripper_open: float = GRIP_ANGLE_MAX, clip: bool = True):
        self.cal = load_calibration(calibration) if isinstance(calibration, (str, Path)) else calibration
        self.g0, self.g1 = gripper_closed, gripper_open
        self.clip = clip

    # ---------------- 범위
    def limits_deg(self, name: str) -> tuple[float, float]:
        """캘리브레이션 범위를 lerobot 도 단위로(= 시뮬레이션 각도, 부호 반영)."""
        c = self.cal[name]
        lo = (c.range_min - c.mid) * 360 / MAX_RES
        hi = (c.range_max - c.mid) * 360 / MAX_RES
        return (-hi, -lo) if c.drive_mode else (lo, hi)

    def limits_sim_rad(self) -> np.ndarray:
        return np.radians(np.array([self.limits_deg(n) for n in BODY]))

    # ---------------- 시뮬레이션 → 실물
    def sim_to_action(self, q: np.ndarray) -> dict[str, float]:
        """시뮬레이션 행동(관절 5개 rad + 집게 회전각 rad) → lerobot send_action 입력."""
        q = np.asarray(q, dtype=np.float64)
        out = {}
        for i, name in enumerate(BODY):
            sign = -1.0 if self.cal[name].drive_mode else 1.0
            deg = sign * math.degrees(q[i])
            if self.clip:
                lo, hi = self.limits_deg(name)
                deg = min(hi, max(lo, deg))
            out[f"{name}.pos"] = deg
        frac = (q[5] - self.g0) / (self.g1 - self.g0)
        g = 100.0 * frac
        if self.cal["gripper"].drive_mode:
            g = 100.0 - g
        out["gripper.pos"] = min(100.0, max(0.0, g)) if self.clip else g
        return out

    def action_to_ticks(self, action: dict[str, float]) -> dict[str, int]:
        """lerobot이 모터에 쓰는 tick(lerobot MotorsBus._unnormalize와 같은 식). 점검용."""
        out = {}
        for name in BODY:
            c = self.cal[name]
            out[name] = int(action[f"{name}.pos"] * MAX_RES / 360 + c.mid)
        c = self.cal["gripper"]
        v = min(100.0, max(0.0, action["gripper.pos"]))
        out["gripper"] = int(v / 100 * c.span + c.range_min)
        return out

    # ---------------- 실물 → 시뮬레이션
    def action_to_sim(self, obs: dict[str, float]) -> np.ndarray:
        """lerobot 관측/행동 dict → 시뮬레이션 관절값(6)."""
        q = np.zeros(6)
        for i, name in enumerate(BODY):
            sign = -1.0 if self.cal[name].drive_mode else 1.0
            q[i] = math.radians(sign * float(obs[f"{name}.pos"]))
        g = float(obs["gripper.pos"])
        if self.cal["gripper"].drive_mode:
            g = 100.0 - g
        q[5] = self.g0 + g / 100.0 * (self.g1 - self.g0)
        return q

    # ---------------- 점검
    def check_trajectory(self, actions: np.ndarray, margin_deg: float = 0.0) -> dict:
        """시뮬레이션 행동 열(N, 6)이 캘리브레이션 범위 안에 있는지. 관절별 사용 범위와 벗어난 비율."""
        a = np.asarray(actions, dtype=np.float64)
        rep = {}
        for i, name in enumerate(BODY):
            sign = -1.0 if self.cal[name].drive_mode else 1.0
            deg = sign * np.degrees(a[:, i])
            lo, hi = self.limits_deg(name)
            out = (deg < lo + margin_deg) | (deg > hi - margin_deg)
            rep[name] = {"used_deg": [round(float(deg.min()), 1), round(float(deg.max()), 1)],
                         "calib_deg": [round(lo, 1), round(hi, 1)], "out_frac": round(float(out.mean()), 3)}
        c = self.cal["gripper"]
        rep["gripper"] = {"calib_ticks": [c.range_min, c.range_max], "span_ticks": c.span,
                          "warning": "캘리브레이션 범위가 10 tick 미만: 그리퍼가 거의 움직이지 않습니다. 다시 캘리브레이션 필요"
                          if c.span < 10 else ""}
        return rep
