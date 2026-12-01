"""SO-101 로봇 모델을 '두 집게가 함께 다이아몬드(V) 형태로 벌어지는 개조 그리퍼'로 바꿉니다.

팀 로봇은 그리퍼를 개조해 한쪽 집게만 도는 기본형이 아니라 두 집게가 대칭으로 함께 움직입니다.
실물 사진(검정 다이아몬드형 집게 + 끝단 안쪽 회색 폼 패드)에 맞춰:
- 상부 두 회전축이 떨어져 있고(PIVOT_HALF = 1.0 cm), 위쪽 팔은 바깥으로 꺾여 아치 공간을 만들고
  아래쪽 집게가 안쪽으로 모아지며 끝단 안쪽에 회색 폼 패드가 붙어 있습니다.
- 한쪽 집게는 관절 "gripper", 다른 쪽은 "gripper_mimic"이고 등식 구속으로 같은 각을 따라갑니다.

캘리브레이션 불변량(실측값 그대로 유지):
- 회전축 높이 PIVOT_Z = -0.0297, 집게 길이 JAW_LEN = 0.060, 패드 중심 TCP_FROM_TIP = 0.010
- 따라서 TCP(site gripperframe) 위치는 (0, 0, PIVOT_Z - GRIP_DEPTH) = (0, 0, -0.0797)로 기존과 동일합니다.

관절 "gripper"의 값은 집게 한쪽의 회전각(rad)이며 +가 벌림입니다. 0이면 두 패드 안쪽 면이 x=0에서 맞닿습니다.
TCP 높이(z = PIVOT_Z - GRIP_DEPTH)에서 안쪽 면 간격의 절반 h(m)와 회전각 a(rad)의 정확한 관계:
  h(a) = PIVOT_HALF * (1 - cos(a)) + GRIP_DEPTH * sin(a)
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from so101_nexus import get_so101_mujoco_model_dir, get_so101_mujoco_model_path

# --- 집게 치수 (m, 그리퍼 몸체 좌표). 캘리브레이션 기준점(PIVOT_Z, JAW_LEN, TCP_FROM_TIP)은 실측값 그대로 유지 ---
PIVOT_Z = -0.0297
PIVOT_HALF = 0.010  # 두 회전축 사이 간격의 절반 (25~26 mm 칸 간격 안에서 이웃 기물을 치지 않는 폭)
JAW_LEN = 0.060  # 회전축 → 집게 끝
KNEE_OUT = 0.0015  # 회전축에서 무릎(바깥 꺾임)까지 바깥 방향 오프셋
KNEE_Z = -0.020  # 무릎 높이(회전축 기준)
PAD_THICK = 0.002  # 끝단 회색 폼 패드 두께 (2 mm)
BACK_THICK = 0.002  # 패드 바깥쪽 검정 지지대 두께 (2 mm)
FINGER_THICK = PAD_THICK + BACK_THICK  # 패드 + 지지대 전체 두께 (4 mm)
FINGER_WIDTH = 0.010  # 닫힘축에 수직인 폭 (10 mm)
PAD_LEN = 0.024  # 끝단 회색 폼 패드 길이 (회전축 기준 -0.036 ~ -0.060)
TCP_FROM_TIP = 0.010  # TCP는 집게 끝에서 1 cm 위(패드 가운데)
GRIP_DEPTH = JAW_LEN - TCP_FROM_TIP  # 회전축 → TCP 높이 (0.050 m)
CENTER_X = 0.0  # 두 집게의 가운데 (그리퍼 몸체 x)

# 잡는 높이에서 안쪽 면 간격의 절반(m). 정책은 이 단위로 벌림을 정합니다.
GRIP_HALF_MAX = 0.024  # 최대 벌림 4.8 cm (TCP 높이에서)
GRIP_HALF_MIN = -0.002  # 물체가 없을 때 더 조여 들어가는 여유(꽉 쥐기 목표)

# 하위 호환(이전 평행 그리퍼 상수 이름)
FINGER_TOP_Z = PIVOT_Z
FINGER_TIP_Z = PIVOT_Z - JAW_LEN

GRIPPER_XML_NAME = "so101_v_gripper.xml"

_PINCER_R = math.hypot(GRIP_DEPTH, PIVOT_HALF)
_PINCER_PHI = math.atan2(PIVOT_HALF, GRIP_DEPTH)


def half_gap_to_angle(h: float) -> float:
    """TCP 높이의 안쪽 면 간격 절반(m) → 집게 회전각(rad)."""
    s = max(-1.0, min(1.0, (h - PIVOT_HALF) / _PINCER_R))
    return _PINCER_PHI + math.asin(s)


def angle_to_half_gap(a: float) -> float:
    """집게 회전각(rad) → TCP 높이의 안쪽 면 간격 절반(m)."""
    return PIVOT_HALF * (1.0 - math.cos(a)) + GRIP_DEPTH * math.sin(a)


# 집게 동역학: 회전축에서 GRIP_DEPTH 떨어진 잡는 점에서 기본 모델과 같은 힘(2.94 N)·속도가 나오도록 환산
GRIP_FORCE = 2.94
_D2 = GRIP_DEPTH ** 2
GRIP_KP, GRIP_KV = 998.22 * _D2, 2.731 * _D2
GRIP_TORQUE = GRIP_FORCE * GRIP_DEPTH
JAW_DAMPING, JAW_FRICTIONLOSS, JAW_ARMATURE = 0.60 * _D2, 0.052 * GRIP_DEPTH, 0.028 * _D2

GRIP_ANGLE_MIN = half_gap_to_angle(GRIP_HALF_MIN)
GRIP_ANGLE_MAX = half_gap_to_angle(GRIP_HALF_MAX)


def _strut(p0: tuple[float, float, float], p1: tuple[float, float, float], half_t: float, half_w: float,
           rgba: str, cls: str, name: str = "", extra: str = "") -> str:
    """두 점 p0→p1을 잇는 직사각 막대(box) geom XML."""
    dx, dz = p1[0] - p0[0], p1[2] - p0[2]
    cx, cz = (p0[0] + p1[0]) / 2, (p0[2] + p1[2]) / 2
    length = math.hypot(dx, dz)
    # 기본 box의 z축(0,0,-1)이 (dx, 0, dz)를 향하도록 y축 회전
    pitch_y = math.atan2(-dx, -dz)
    nm = f'name="{name}" ' if name else ""
    return (f'<geom {nm}class="{cls}" type="box" size="{half_t:.5f} {half_w:.5f} {length / 2:.5f}" '
            f'pos="{cx:.5f} {p0[1]:.5f} {cz:.5f}" euler="0 {pitch_y:.5f} 0" rgba="{rgba}" {extra}/>')


def _finger_body(name: str, joint: str, sign: int) -> str:
    """sign=+1이면 +x 쪽 집게(끝이 +x로 벌어짐), -1이면 -x 쪽. 몸체 원점 = 회전축, 각 0일 때 패드 안쪽 면이 x_body=0."""
    # 패드 안쪽 면이 -sign * PIVOT_HALF에 오도록, 총 두께 FINGER_THICK = 4 mm (폼 2 mm + 지지대 2 mm)
    pad_inner_x = -sign * PIVOT_HALF
    pad_cx = pad_inner_x + sign * (PAD_THICK / 2)
    back_cx = pad_inner_x + sign * (PAD_THICK + BACK_THICK / 2)
    col_cx = pad_inner_x + sign * (FINGER_THICK / 2)
    knee = (sign * KNEE_OUT, 0.0, KNEE_Z)
    shoulder = (sign * 0.001, 0.0, 0.0)
    ankle = (pad_inner_x + sign * 0.0022, 0.0, -(JAW_LEN - PAD_LEN))
    knee_col = (sign * 0.0005, 0.0, KNEE_Z)
    ankle_col = (pad_inner_x + sign * 0.0030, 0.0, -(JAW_LEN - PAD_LEN))
    lo, hi = GRIP_ANGLE_MIN, GRIP_ANGLE_MAX
    black = "0.12 0.12 0.14 1"
    foam = "0.34 0.36 0.38 1"
    w_arm = FINGER_WIDTH / 2 + 0.0005
    w_col = FINGER_WIDTH / 2
    return f"""
                <body name="{name}" pos="{CENTER_X + sign * PIVOT_HALF} 0 {PIVOT_Z}">
                  <joint name="{joint}" type="hinge" axis="0 {-sign} 0" range="{lo:.5f} {hi:.5f}" class="sts3215"
                    damping="{JAW_DAMPING:.6g}" frictionloss="{JAW_FRICTIONLOSS:.6g}" armature="{JAW_ARMATURE:.6g}"/>
                  <inertial pos="{sign * 0.002} 0 {-JAW_LEN / 2}" mass="0.014" diaginertia="5e-6 5e-6 1.5e-6"/>
                  <geom type="cylinder" class="visual" size="0.0040 {w_arm + 0.0005:.5f}" pos="0 0 0"
                    quat="0.7071068 0.7071068 0 0" rgba="0.24 0.24 0.26 1"/>
                  {_strut(shoulder, knee, 0.0020, w_arm, black, "visual")}
                  {_strut(knee, ankle, 0.0018, w_arm, black, "visual")}
                  <geom type="box" class="visual" size="{BACK_THICK / 2:.5f} {FINGER_WIDTH / 2:.5f} {PAD_LEN / 2:.5f}"
                    pos="{back_cx:.5f} 0 {-(JAW_LEN - PAD_LEN / 2):.5f}" rgba="{black}"/>
                  <geom type="box" class="visual" size="{PAD_THICK / 2:.5f} {FINGER_WIDTH / 2:.5f} {PAD_LEN / 2:.5f}"
                    pos="{pad_cx:.5f} 0 {-(JAW_LEN - PAD_LEN / 2):.5f}" rgba="{foam}"/>
                  {_strut(shoulder, knee_col, 0.0010, w_col, black, "collision", name=f"{name}_upper")}
                  {_strut(knee_col, ankle_col, 0.0010, w_col, black, "collision", name=f"{name}_mid")}
                  <geom name="{name}_pad" class="collision_gripper" type="box"
                    size="{FINGER_THICK / 2:.5f} {FINGER_WIDTH / 2:.5f} {PAD_LEN / 2:.5f}"
                    pos="{col_cx:.5f} 0 {-(JAW_LEN - PAD_LEN / 2):.5f}"
                    friction="1.4 0.02 0.002"/>
                </body>"""


def build_gripper_xml() -> str:
    src = Path(get_so101_mujoco_model_path()).read_text()
    # 1) 고정 집게: 보이는 메시(손가락 포함)를 지우고 검정 손바닥 하우징으로 바꿉니다.
    src = re.sub(r'<geom type="mesh" class="visual" pos="0 -0.000218 0.00095" quat="0 1 0 0"\s*'
                 r'mesh="wrist_roll_follower_so101_v1" material="wrist_roll_follower_so101_v1_material"/>',
                 '<geom type="box" class="visual" size="0.028 0.016 0.012" pos="0 0 -0.024" '
                 'rgba="0.12 0.12 0.14 1"/>', src, count=1)
    # 고정 집게 손가락 충돌 형상(상자 2~7, 끝 구, 메시)을 지웁니다. 상자 1(손바닥)은 손가락이 아닌 충돌로 남깁니다.
    src = re.sub(r'<geom name="fixed_jaw_(box[2-7]|sph_tip\d)"[^>]*/>\s*', "", src)
    src = re.sub(r'<geom type="mesh" class="collision_gripper_mesh" pos="0 -0.000218 0.00095" quat="0 1 0 0"\s*'
                 r'mesh="wrist_roll_follower_so101_gripper_part0_v1"/>\s*', "", src)
    src = src.replace('<geom name="fixed_jaw_box1" class="collision_gripper"',
                      '<geom name="palm_box" class="collision"')
    # 2) 도는 집게 몸체 전체를 지우고 다이아몬드(V)형 집게 2개 + 축 받침을 붙입니다.
    src, n = re.subn(r'<!-- Link moving_jaw_so101_v1 -->.*?</body>\s*(?=</body>)',
                     _finger_body("finger_a", "gripper", +1) + _finger_body("finger_b", "gripper_mimic", -1)
                     + f"""
                <geom type="box" class="visual" size="{PIVOT_HALF + 0.006:.5f} 0.009 0.0035" pos="{CENTER_X} 0 {PIVOT_Z + 0.007}"
                  rgba="0.14 0.14 0.16 1"/>
                <geom name="rail_box" class="collision" type="box" size="{PIVOT_HALF + 0.006:.5f} 0.009 0.0035"
                  pos="{CENTER_X} 0 {PIVOT_Z + 0.007}"/>
              """, src, count=1, flags=re.S)
    if n != 1:
        raise RuntimeError("SO-101 모델에서 moving_jaw 몸체를 찾지 못했습니다 (so101-nexus 버전 확인)")
    # 3) TCP를 두 집게 가운데, 회전축에서 GRIP_DEPTH 아래로 (기존과 동일: 0 0 -0.0797)
    src = re.sub(r'<site group="3" name="gripperframe" pos="[^"]*"',
                 f'<site group="3" name="gripperframe" pos="{CENTER_X} 0 {PIVOT_Z - GRIP_DEPTH}"', src)
    # 4) 액추에이터 범위(rad)와 두 집게 연동
    src = re.sub(r'<position class="sts3215" name="gripper" joint="gripper" ctrlrange="[^"]*"/>',
                 f'<position class="sts3215" name="gripper" joint="gripper" ctrlrange="{GRIP_ANGLE_MIN:.5f} {GRIP_ANGLE_MAX:.5f}" '
                 f'kp="{GRIP_KP:.6g}" kv="{GRIP_KV:.6g}" forcerange="{-GRIP_TORQUE:.6g} {GRIP_TORQUE:.6g}"/>',
                 src)
    src = src.replace("</actuator>", """</actuator>
  <equality>
    <joint name="gripper_sync" joint1="gripper_mimic" joint2="gripper" polycoef="0 1 0 0 0" solref="0.004 1"/>
  </equality>""", 1)
    # 집게가 손바닥·축 받침·서로와 부딪히지 않게(같은 로봇 몸체 사이 충돌 제외)
    src = src.replace("</actuator>", "</actuator>\n  <contact>\n"
                      '    <exclude body1="gripper" body2="finger_a"/>\n'
                      '    <exclude body1="gripper" body2="finger_b"/>\n'
                      '    <exclude body1="finger_a" body2="finger_b"/>\n'
                      '    <exclude body1="wrist" body2="finger_a"/>\n'
                      '    <exclude body1="wrist" body2="finger_b"/>\n'
                      "  </contact>", 1)
    return src


def gripper_model_path() -> Path:
    """개조 모델 파일 경로(메시 경로가 맞도록 원본 모델 폴더에 씁니다). 내용이 바뀌었을 때만 다시 씁니다."""
    path = Path(get_so101_mujoco_model_dir()) / GRIPPER_XML_NAME
    xml = build_gripper_xml()
    if not path.exists() or path.read_text() != xml:
        path.write_text(xml)
    return path
