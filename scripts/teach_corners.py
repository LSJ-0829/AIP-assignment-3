"""손으로 집게 끝을 판의 칸 영역 네 꼭짓점에 대어 로봇↔판 위치(와 관절 영점)를 맞춥니다.

    python scripts/teach_corners.py release        # 팔 관절 5개 토크 끔(그리퍼는 닫은 채 유지). 팔을 받치고 실행
    python scripts/teach_corners.py read a8        # 집게 끝을 a8 쪽 꼭짓점에 댄 채로 관절 읽기(토크는 건드리지 않음)
    python scripts/teach_corners.py read h8 / h1 / a1
    python scripts/teach_corners.py fit            # 네 점으로 판 위치·관절 영점 맞춤 → outputs/real/teach_fit.json
    python scripts/teach_corners.py fit-board      # 판을 옮긴 뒤: 관절 영점·집게 길이는 그대로 두고 판 위치(x, y, 회전)만
    python scripts/teach_corners.py hold           # 지금 자세에서 토크 다시 켬

꼭짓점 = 8x8 칸 영역의 바깥 꼭짓점(예: a8 = a8 칸의 판 모서리 쪽 꼭짓점). 집게는 닫은 상태, 끝이 판 윗면에 닿게.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chessbot.real_io import REAL_DIR, RealConfig  # noqa: E402
from chessbot.scene import LAYOUT  # noqa: E402

DATA = REAL_DIR / "teach_corners.json"
NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def bus_and_adapter():
    from lerobot.motors import Motor, MotorCalibration, MotorNormMode
    try:
        from lerobot.motors import SerialMotorsBus  # lerobot 0.7.1
    except ImportError:  # 0.6.x: SerialMotorsBus는 추상 클래스라 Feetech 버스를 씀
        from lerobot.motors.feetech import FeetechMotorsBus as SerialMotorsBus
    from chessbot.real_adapter import RealAdapter
    cfg = RealConfig.load()
    cal = json.loads(Path(cfg.calibration).read_text())
    motors = {n: Motor(i + 1, "sts3215", MotorNormMode.RANGE_0_100 if n == "gripper" else MotorNormMode.DEGREES)
              for i, n in enumerate(NAMES)}
    bus = SerialMotorsBus(port=cfg.port, motors=motors, calibration={n: MotorCalibration(**cal[n]) for n in NAMES})
    bus.connect()
    return bus, RealAdapter(cfg.calibration), cfg


def corner_xy(sq: str) -> tuple[float, float]:
    """칸 영역의 바깥 꼭짓점(그 칸의 판 모서리 쪽)."""
    L = LAYOUT
    x, y = L.square_xy(sq)
    cx = L.grid_x0 if x < (L.grid_x0 + L.grid_x1) / 2 else L.grid_x1
    cy = L.grid_y0 if y < (L.grid_y0 + L.grid_y1) / 2 else L.grid_y1
    return cx, cy


def main() -> None:
    cmd = sys.argv[1]
    if cmd == "fit":
        return fit()
    if cmd == "fit-board":
        return fit_board()
    bus, ad, cfg = bus_and_adapter()
    if cmd == "release":
        arm = NAMES[:5]
        pos = bus.sync_read("Present_Position", arm)
        bus.sync_write("Goal_Position", pos)
        bus.disable_torque(arm)
        print("팔 관절 5개 토크 끔(그리퍼는 그대로)")
    elif cmd == "hold":
        pos = bus.sync_read("Present_Position", NAMES)
        bus.sync_write("Goal_Position", pos)
        bus.enable_torque(NAMES)
        print("모든 관절 토크 켬(지금 자세 유지)")
    elif cmd == "read":
        sq = sys.argv[2]
        vals = [bus.sync_read("Present_Position", NAMES) for _ in range(5)]
        obs = {f"{n}.pos": float(np.median([v[n] for v in vals])) for n in NAMES}
        q = ad.action_to_sim(obs)
        d = json.loads(DATA.read_text()) if DATA.exists() else {}
        d[sq] = {"q_deg": np.degrees(q[:5]).round(2).tolist(), "corner": corner_xy(sq)}
        DATA.parent.mkdir(parents=True, exist_ok=True)
        DATA.write_text(json.dumps(d, indent=1))
        print(f"{sq}: 관절(도) {np.round(np.degrees(q[:5]), 1)}, 꼭짓점(배치 좌표) {np.round(corner_xy(sq), 3)}")
    bus.disconnect(disable_torque=False)


def fit() -> None:
    """미지수: 판의 위치(dx, dy), 방향(yaw), 판 윗면 높이 dz, 관절 영점(어깨 들기·팔꿈치·손목), 집게 길이 보정.
    관절 영점은 작게(사전 0, 표준편차 5도) 묶어 네 점만으로도 안정되게 합니다."""
    from scipy.optimize import least_squares
    from chessbot.gripper import TCP_FROM_TIP
    from chessbot.kinematics import ArmKinematics
    k = ArmKinematics()
    d = json.loads(DATA.read_text())
    pts = [(np.radians(v["q_deg"]), np.array(v["corner"])) for v in d.values()]
    cx, cy = (LAYOUT.grid_x0 + LAYOUT.grid_x1) / 2, (LAYOUT.grid_y0 + LAYOUT.grid_y1) / 2

    def tip(q, dl):
        p, R = k.fk(q)
        return p + R[:, 2] * (TCP_FROM_TIP + dl)

    def res(v, use_off=True):
        dx, dy, yaw, dz, ol, oe, ow, dl = v
        out = []
        c, s = math.cos(yaw), math.sin(yaw)
        for q, (x, y) in pts:
            qq = q.copy()
            if use_off:
                qq[1:4] += np.radians([ol, oe, ow])  # 실물이 읽은 각 + 오프셋 = 모델 각
            t = tip(qq, dl)
            # 배치 좌표의 꼭짓점을 판 중심 기준으로 돌리고 옮긴 실제 위치
            wx = cx + dx + c * (x - cx) - s * (y - cy)
            wy = cy + dy + s * (x - cx) + c * (y - cy)
            out += [(t[0] - wx) * 1000, (t[1] - wy) * 1000, (t[2] - (LAYOUT.board_h + dz)) * 1000]
        if use_off:
            out += [ol / 5 * 3, oe / 5 * 3, ow / 5 * 3, dl * 1000 / 20 * 3]  # 사전(작게)
        return np.array(out)

    for use_off in (False, True):
        s = least_squares(lambda v: res(v, use_off), np.zeros(8))
        r = res(s.x, use_off)[:3 * len(pts)].reshape(-1, 3)
        print(("관절 영점 포함" if use_off else "판 위치만"), "해:", dict(zip(
            ["dx_mm", "dy_mm", "yaw_deg", "dz_mm", "lift_off", "elbow_off", "wrist_off", "tip_len_mm"],
            np.round([s.x[0] * 1000, s.x[1] * 1000, math.degrees(s.x[2]), s.x[3] * 1000, *s.x[4:7], s.x[7] * 1000],
                     2))))
        print("  점별 잔차 mm (x, y, z):", np.round(r, 1).tolist())
    (REAL_DIR / "teach_fit.json").write_text(json.dumps({"x": s.x.tolist()}, indent=1))



def fit_board() -> None:
    """real_config의 관절 영점(이미 맞춘 값)을 적용한 모델 손끝으로 판 위치(dx, dy, yaw)만 맞춥니다."""
    from scipy.optimize import least_squares
    from chessbot.gripper import TCP_FROM_TIP
    from chessbot.kinematics import ArmKinematics
    k = ArmKinematics()
    off = np.radians(RealConfig.load().joint_offsets_deg)
    d = json.loads(DATA.read_text())
    pts = [(np.radians(v["q_deg"]) - off, np.array(v["corner"])) for v in d.values()]
    cx, cy = (LAYOUT.grid_x0 + LAYOUT.grid_x1) / 2, (LAYOUT.grid_y0 + LAYOUT.grid_y1) / 2

    def res(v):
        dx, dy, yaw = v
        c, s = math.cos(yaw), math.sin(yaw)
        out = []
        for q, (x, y) in pts:
            p, R = k.fk(q)
            t = p + R[:, 2] * TCP_FROM_TIP
            out += [(t[0] - (cx + dx + c * (x - cx) - s * (y - cy))) * 1000,
                    (t[1] - (cy + dy + s * (x - cx) + c * (y - cy))) * 1000]
        return np.array(out)

    sol = least_squares(res, np.zeros(3))
    r = res(sol.x).reshape(-1, 2)
    z = [round(float((k.fk(q)[0] + k.fk(q)[1][:, 2] * TCP_FROM_TIP)[2] - LAYOUT.board_h) * 1000, 1) for q, _ in pts]
    print(f"판 이동: dx {sol.x[0] * 1000:+.1f} mm, dy {sol.x[1] * 1000:+.1f} mm, 회전 {math.degrees(sol.x[2]):+.2f}도")
    print("점별 잔차 mm (x, y):", np.round(r, 1).tolist(), " 높이(판 윗면 기준) mm:", z)
    (REAL_DIR / "teach_board.json").write_text(json.dumps({"dx": sol.x[0], "dy": sol.x[1], "yaw": sol.x[2]}))


if __name__ == "__main__":
    main()
