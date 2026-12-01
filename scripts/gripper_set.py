"""그리퍼만 lerobot 값(0~100)으로 천천히 옮김: python scripts/gripper_set.py 20"""
import sys, time
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from chessbot.real_io import RealConfig, RealRobot
r = RealRobot(RealConfig.load()); bus = r.robot.bus
t = float(sys.argv[1]); cur = float(bus.read("Present_Position", "gripper"))
for k in range(1, 41):
    bus.write("Goal_Position", "gripper", cur + (t - cur) * k / 40); time.sleep(0.03)
time.sleep(0.5); print("그리퍼", round(float(bus.read("Present_Position", "gripper")), 1))
