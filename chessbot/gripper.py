"""SO-101 로봇 모델을 '두 집게가 함께 V자로 벌어지는 그리퍼'로 바꿉니다.

팀 로봇은 그리퍼를 개조해 한쪽 집게만 도는 기본형이 아니라 두 집게가 대칭으로 함께 움직입니다. 집게는 평행하게
미끄러지는(H형) 것이 아니라, 각 집게가 윗부분의 축을 중심으로 돌아 끝이 V자로 벌어집니다.
SO101-Nexus의 기본 모델(MuJoCo Menagerie SO-101)에서
- 고정 집게(그리퍼 몸체의 손가락 부분)의 보이는 메시와 충돌 형상을 지우고,
- 도는 집게(moving_jaw_so101_v1 몸체)를 지운 뒤,
- 손바닥 아래 두 축(닫힘축 x 방향으로 PIVOT_HALF씩 떨어짐)에 도는 집게 2개를 붙입니다. 한쪽 집게는 관절
  "gripper"(기존 액추에이터가 그대로 구동), 다른 쪽은 "gripper_mimic"이고 등식 구속으로 같은 각을 따라갑니다.

관절 "gripper"의 값은 집게 한쪽의 회전각(rad)이며 +가 벌림입니다. 0이면 두 집게가 나란히 아래를 향하고
(안쪽 면 간격 2 x PIVOT_HALF), 음수면 끝이 서로 모입니다. 행동(action)의 마지막 값도 같은 단위(rad)입니다.
정책은 '잡는 높이(TCP)에서 안쪽 면 간격의 절반' h(m)로 생각하고 half_gap_to_angle / angle_to_half_gap으로
바꿉니다:  h = PIVOT_HALF + GRIP_DEPTH x sin(각).

손끝 기준점(TCP, 사이트 gripperframe)은 두 축 사이 가운데에서 GRIP_DEPTH 아래(손끝에서 TCP_FROM_TIP 위)입니다.
기본 모델처럼 TCP 좌표계 x = 닫힘축, z = 손목 → 손끝 방향입니다(kinematics.tcp_rotation과 같은 규약).

치수(축 위치·간격, 집게 길이·폭·두께, 최대 벌림 각)는 실제 개조 그리퍼를 재서 아래 상수를 바꾸면 됩니다.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from so101_nexus import get_so101_mujoco_model_dir, get_so101_mujoco_model_path

# --- 집게 치수 (m, 그리퍼 몸체 좌표). 실측값으로 바꿀 것 ---
# 집게 회전축 높이. 실물에서 집게 끝을 판 꼭짓점 8곳(판 옮기기 전·후)에 대어 관절 영점과 함께 맞춘 값(2026-12-01):
# 집게 끝이 기본 모델(-0.040)보다 1.0 cm 손목 쪽. 실물 그리퍼를 자로 재면(손목 굽힘 축 → 집게 끝) 다시 확인하세요.
PIVOT_Z = -0.0297
PIVOT_HALF = 0.005  # 두 회전축 사이 간격의 절반 (각 0일 때 안쪽 면 간격의 절반)
JAW_LEN = 0.060  # 회전축 → 집게 끝
FINGER_THICK = 0.004  # 닫힘축 방향 두께
FINGER_WIDTH = 0.012  # 닫힘축에 수직인 폭
TCP_FROM_TIP = 0.010  # TCP는 집게 끝에서 1 cm 위(패드 가운데쯤)
GRIP_DEPTH = JAW_LEN - TCP_FROM_TIP  # 회전축 → TCP 높이
CENTER_X = 0.0  # 두 집게의 가운데 (그리퍼 몸체 x)

# 잡는 높이에서 안쪽 면 간격의 절반(m). 정책은 이 단위로 벌림을 정합니다.
GRIP_HALF_MAX = 0.024  # 최대 벌림 4.8 cm (TCP 높이에서)
GRIP_HALF_MIN = -0.002  # 물체가 없을 때 더 조여 들어가는 여유(꽉 쥐기 목표)

# 하위 호환(이전 평행 그리퍼 상수 이름)
FINGER_TOP_Z = PIVOT_Z
FINGER_TIP_Z = PIVOT_Z - JAW_LEN

GRIPPER_XML_NAME = "so101_v_gripper.xml"


def half_gap_to_angle(h: float) -> float:
    """TCP 높이의 안쪽 면 간격 절반(m) → 집게 회전각(rad)."""
    return math.asin(max(-1.0, min(1.0, (h - PIVOT_HALF) / GRIP_DEPTH)))


def angle_to_half_gap(a: float) -> float:
    """집게 회전각(rad) → TCP 높이의 안쪽 면 간격 절반(m)."""
    return PIVOT_HALF + GRIP_DEPTH * math.sin(a)


# 집게 동역학: STS3215 기본값(kp, kv, 힘 한계, 감쇠, 관성)은 미끄럼 관절 기준으로 맞춰 둔 값이라, 회전축에서
# GRIP_DEPTH 떨어진 잡는 점에서 같은 힘·속도가 나오도록 GRIP_DEPTH^2(토크=힘xd, 각=거리/d)로 환산합니다.
# 잡는 힘 한계 2.94 N(기본 모델의 슬라이드 기준과 같음). 실물 쥐는 힘을 재면 GRIP_FORCE만 바꿉니다.
GRIP_FORCE = 2.94
_D2 = GRIP_DEPTH ** 2
GRIP_KP, GRIP_KV = 998.22 * _D2, 2.731 * _D2
GRIP_TORQUE = GRIP_FORCE * GRIP_DEPTH
JAW_DAMPING, JAW_FRICTIONLOSS, JAW_ARMATURE = 0.60 * _D2, 0.052 * GRIP_DEPTH, 0.028 * _D2

GRIP_ANGLE_MIN = half_gap_to_angle(GRIP_HALF_MIN)
GRIP_ANGLE_MAX = half_gap_to_angle(GRIP_HALF_MAX)


def _finger_body(name: str, joint: str, sign: int) -> str:
    """sign=+1이면 +x 쪽 집게(끝이 +x로 벌어짐), -1이면 -x 쪽. 몸체 원점 = 회전축, 안쪽 면이 x=0."""
    half_len = JAW_LEN / 2
    gx = sign * FINGER_THICK / 2
    size = f"{FINGER_THICK / 2} {FINGER_WIDTH / 2} {half_len}"
    pad = f"{FINGER_THICK / 2} {FINGER_WIDTH / 2} {0.012}"
    lo, hi = GRIP_ANGLE_MIN, GRIP_ANGLE_MAX
    return f"""
                <body name="{name}" pos="{CENTER_X + sign * PIVOT_HALF} 0 {PIVOT_Z}">
                  <joint name="{joint}" type="hinge" axis="0 {-sign} 0" range="{lo:.5f} {hi:.5f}" class="sts3215"
                    damping="{JAW_DAMPING:.6g}" frictionloss="{JAW_FRICTIONLOSS:.6g}" armature="{JAW_ARMATURE:.6g}"/>
                  <inertial pos="{gx} 0 {-half_len}" mass="0.012" diaginertia="4e-6 4e-6 1e-6"/>
                  <geom type="box" class="visual" size="{size}" pos="{gx} 0 {-half_len}" rgba="0.95 0.78 0.15 1"/>
                  <geom type="cylinder" class="visual" size="0.004 {FINGER_WIDTH / 2 + 0.001}" pos="{gx} 0 0"
                    quat="0.7071068 0.7071068 0 0" rgba="0.3 0.3 0.3 1"/>
                  <geom name="{name}_pad" class="collision_gripper" type="box" size="{pad}"
                    pos="{gx} 0 {-JAW_LEN + 0.012}"/>
                  <geom name="{name}_upper" class="collision_gripper" type="box"
                    size="{FINGER_THICK / 2} {FINGER_WIDTH / 2} {half_len - 0.012}"
                    pos="{gx} 0 {-(JAW_LEN - 0.024) / 2}"/>
                </body>"""

def build_gripper_xml() -> str:
    src = Path(get_so101_mujoco_model_path()).read_text()
    # 1) 고정 집게: 보이는 메시(손가락 포함)를 지우고 손바닥 판(보이는 상자)으로 바꿉니다.
    src = re.sub(r'<geom type="mesh" class="visual" pos="0 -0.000218 0.00095" quat="0 1 0 0"\s*'
                 r'mesh="wrist_roll_follower_so101_v1" material="wrist_roll_follower_so101_v1_material"/>',
                 '<geom type="box" class="visual" size="0.030 0.016 0.012" pos="0 0 -0.026" '
                 'material="wrist_roll_follower_so101_v1_material"/>', src, count=1)
    # 고정 집게 손가락 충돌 형상(상자 2~7, 끝 구, 메시)을 지웁니다. 상자 1(손바닥)은 손가락이 아닌 충돌로 남깁니다.
    src = re.sub(r'<geom name="fixed_jaw_(box[2-7]|sph_tip\d)"[^>]*/>\s*', "", src)
    src = re.sub(r'<geom type="mesh" class="collision_gripper_mesh" pos="0 -0.000218 0.00095" quat="0 1 0 0"\s*'
                 r'mesh="wrist_roll_follower_so101_gripper_part0_v1"/>\s*', "", src)
    src = src.replace('<geom name="fixed_jaw_box1" class="collision_gripper"',
                      '<geom name="palm_box" class="collision"')
    # 2) 도는 집게 몸체 전체를 지우고 V자 집게 2개 + 축 받침(보이는 판)을 붙입니다.
    src, n = re.subn(r'<!-- Link moving_jaw_so101_v1 -->.*?</body>\s*(?=</body>)',
                     _finger_body("finger_a", "gripper", +1) + _finger_body("finger_b", "gripper_mimic", -1)
                     + f"""
                <geom type="box" class="visual" size="0.016 0.008 0.003" pos="{CENTER_X} 0 {PIVOT_Z + 0.007}"
                  rgba="0.25 0.25 0.25 1"/>
                <geom name="rail_box" class="collision" type="box" size="0.016 0.008 0.003"
                  pos="{CENTER_X} 0 {PIVOT_Z + 0.007}"/>
              """, src, count=1, flags=re.S)
    if n != 1:
        raise RuntimeError("SO-101 모델에서 moving_jaw 몸체를 찾지 못했습니다 (so101-nexus 버전 확인)")
    # 3) TCP를 두 집게 가운데, 회전축에서 GRIP_DEPTH 아래로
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
                      # 짧아진 실물 그리퍼에 맞춰 집게를 올리면 모델의 손목 몸체와 겹침(실물은 모양이 달라 닿지 않음)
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
