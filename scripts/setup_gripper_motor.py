"""SO-101 팔로워의 그리퍼 모터만 새로 등록·캘리브레이션합니다 (다른 관절은 건드리지 않음).

lerobot 0.7.1 (conda env `lerobot`)에서 실행합니다.

    conda activate lerobot
    lerobot-find-port                                   # 포트 확인 (예: /dev/ttyACM0)

    # 1) 등록: 새 모터에 ID 6과 통신 속도(1,000,000)를 씁니다.
    #    컨트롤러 보드에 새 그리퍼 모터 '하나만' 연결한 상태에서 실행합니다.
    python scripts/setup_gripper_motor.py setup --port /dev/ttyACM0

    # 2) 캘리브레이션: 팔 전체(모터 6개)를 다시 연결한 뒤, 그리퍼 값만 새로 잽니다.
    #    나머지 관절은 기존 파일 값을 그대로 둡니다.
    python scripts/setup_gripper_motor.py calibrate --port /dev/ttyACM0 \
        --calib calibration/follower.json --robot-id follower

calibrate는 기존 파일을 follower.before_gripper.json 으로 남기고, 그리퍼 값만 바꾼 파일을 같은 이름으로 저장합니다.
--robot-id를 주면 lerobot이 읽는 위치(~/.cache/huggingface/lerobot/calibration/robots/so_follower/<id>.json)에도
복사하므로, 이후 lerobot-teleoperate·record에서 --robot.id=<id> 로 바로 씁니다.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

ROOT = Path(__file__).resolve().parents[1]
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def arm_motors(only: list[str] | None = None) -> dict[str, Motor]:
    m = {name: Motor(i + 1, "sts3215", MotorNormMode.DEGREES) for i, name in enumerate(ARM)}
    m["gripper"] = Motor(6, "sts3215", MotorNormMode.RANGE_0_100)
    return {k: v for k, v in m.items() if only is None or k in only}


def cmd_setup(a) -> None:
    bus = SerialMotorsBus(port=a.port, motors=arm_motors(["gripper"]))
    input("컨트롤러 보드에 새 그리퍼 모터 하나만 연결했는지 확인하고 ENTER...")
    bus.setup_motor("gripper")
    print(f"그리퍼 모터: ID 6, {bus.default_baudrate} baud 로 설정했습니다.")
    bus.disconnect(disable_torque=False)


def cmd_calibrate(a) -> None:
    calib_path = Path(a.calib)
    if not calib_path.is_absolute():
        calib_path = ROOT / calib_path
    old = json.loads(calib_path.read_text())
    calib = {k: MotorCalibration(**v) for k, v in old.items()}

    bus = SerialMotorsBus(port=a.port, motors=arm_motors(), calibration=calib)
    bus.connect()  # 모터 6개(ID 1~6)가 모두 응답해야 통과
    # 다른 관절은 기존 값을 모터에 다시 써 둠(그리퍼 외에는 바뀌는 것 없음)
    bus.write_calibration({k: v for k, v in calib.items() if k != "gripper"})

    print("그리퍼만 캘리브레이션합니다. 다른 관절은 움직이지 않아도 됩니다.")
    print("1) 그리퍼를 벌림 범위의 가운데쯤에 두고 ENTER")
    print("2) 그리퍼를 끝까지 닫았다가 끝까지 벌린 뒤 ENTER")
    new = bus.record_calibration("position", full_turn_motors=[], motors=["gripper"])["gripper"]
    span = new.range_max - new.range_min
    if span < 300:
        print(f"경고: 그리퍼 범위가 {span} tick 뿐입니다. 끝까지 움직였는지 확인하고 다시 실행하세요. 저장하지 않습니다.")
        bus.disconnect()
        return
    bus.write_calibration({"gripper": new}, cache=False)
    calib["gripper"] = new
    bus.disconnect()

    backup = calib_path.with_name(calib_path.stem + ".before_gripper.json")
    if not backup.exists():
        shutil.copy(calib_path, backup)
    out = {k: vars(v) for k, v in calib.items()}
    calib_path.write_text(json.dumps(out, indent=4) + "\n")
    print(f"그리퍼: homing_offset {new.homing_offset}, 범위 {new.range_min} ~ {new.range_max} ({span} tick)")
    print(f"저장: {calib_path} (이전 파일: {backup.name})")
    if a.robot_id:
        dst = HF_LEROBOT_CALIBRATION / "robots" / "so_follower" / f"{a.robot_id}.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(calib_path, dst)
        print(f"lerobot 위치에도 복사: {dst}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup", help="새 그리퍼 모터에 ID 6·통신 속도 쓰기 (모터 하나만 연결)")
    s.add_argument("--port", required=True)
    c = sub.add_parser("calibrate", help="팔 전체 연결 상태에서 그리퍼만 캘리브레이션")
    c.add_argument("--port", required=True)
    c.add_argument("--calib", default="calibration/follower.json")
    c.add_argument("--robot-id", default=None, help="lerobot 캘리브레이션 위치에도 복사할 로봇 id")
    a = ap.parse_args()
    {"setup": cmd_setup, "calibrate": cmd_calibrate}[a.cmd](a)


if __name__ == "__main__":
    main()
