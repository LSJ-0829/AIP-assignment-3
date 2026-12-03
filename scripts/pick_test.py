"""실물 집기 시험: 정해 준 칸의 기물 하나를 정책의 집기·놓기 동작(ChessPolicy.pick_place)으로 집어 dst 칸에 놓습니다.
인식 없이 칸 좌표와 종류를 직접 줍니다(배치 점검용).

    python scripts/pick_test.py g5 P            # g5의 폰을 집었다가 같은 칸에 다시 놓기
    python scripts/pick_test.py g5 P --to e5    # e5로 옮기기
"""

from __future__ import annotations

import argparse
import math
import signal
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from chessbot.env import ChessConfig  # noqa: E402
from chessbot.gripper import angle_to_half_gap  # noqa: E402
from chessbot.perception import Detection  # noqa: E402
from chessbot.policy import ChessPolicy, PolicyParams  # noqa: E402
from chessbot.real_io import REAL_PITCHES, RealConfig, RealRobot, RemoteCamera  # noqa: E402
from chessbot.wrist_servo import WristServo  # noqa: E402
from chessbot.scene import LAYOUT, PIECE_SPECS  # noqa: E402
from real_setup import look_q  # noqa: E402

DT = 0.02


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("square")
    ap.add_argument("kind", choices=list(PIECE_SPECS))
    ap.add_argument("--color", default="w")
    ap.add_argument("--to", default=None)
    ap.add_argument("--speed", type=float, default=0.3)
    ap.add_argument("--no-servo", action="store_true", help="손목 카메라 위치 조정 끔")
    ap.add_argument("--servo-only", action="store_true", help="위치 조정까지만 하고 집지 않음")
    ap.add_argument("--visual-check", action="store_true", help="손목 카메라로 쥠 여부 닫힌 루프 확인 켬")
    ap.add_argument("--wrist-url", default=None, help="손목 카메라 URL 덮어쓰기")
    ap.add_argument("--offset", type=float, nargs=2, default=(0.0, 0.0), help="시험용: 일부러 어긋난 위치(m, x y)")
    ap.add_argument("--locate", action="store_true",
                    help="집기 전에 삼각대 카메라로 칸 근처(2 cm 안) 실제 기물 받침 위치를 찾아 그곳을 집음")
    a = ap.parse_args()
    cfg = RealConfig.load()
    cfg.apply_perception()
    b = PolicyParams()
    s = a.speed
    p = replace(b, speed=b.speed * s, slow_speed=b.slow_speed * s, rot_speed=b.rot_speed * s,
                joint_speed=b.joint_speed * s, close_steps=int(b.close_steps / s), open_steps=int(b.open_steps / s),
                settle_steps=int(b.settle_steps / s) + 10, grasp_check=False, visual_grasp_check=a.visual_check,
                look_wait=50, real_limits=True, pitches_deg=REAL_PITCHES)
    pol = ChessPolicy(ChessConfig(task="setup", cameras=True), p, control_dt=DT)
    need_wrist = (not a.no_servo) or a.visual_check or a.servo_only
    wr = RemoteCamera(a.wrist_url or cfg.wrist_url) if need_wrist else None
    if not a.no_servo:
        pol.servo = WristServo.load()
        print("손목 위치 조정:", "켬" if pol.servo else "보정 파일 없음")
    pol.debug_dir = str(ROOT / "outputs" / "real")

    def _on_sigterm(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_sigterm)
    robot = RealRobot(cfg)
    completed = False
    try:
        robot.move_slowly(look_q(), deg_per_s=10)
        xy = np.array(LAYOUT.square_xy(a.square)) + np.array(a.offset)
        if a.locate:
            # 팔이 대기 자세(시야 밖)에 있을 때 삼각대로 찍어 실제 받침 위치를 구함
            from chessbot.perception import CameraModel, detect_pieces, nearest_detection, register_to_current
            from real_setup import BG_PNG, CAM_JSON, load_rgb, overlay_layout, save_rgb
            cam = CameraModel.load(CAM_JSON)
            tri = RemoteCamera(cfg.tripod_url)
            time.sleep(1.0)
            rgb = tri.grab()
            cam, bg, shift = register_to_current(rgb, load_rgb(BG_PNG), cam, LAYOUT)
            if shift > 0.7:
                print(f"삼각대가 {shift:.1f} px 움직임: 지금 사진에 다시 정렬함")
            dets = detect_pieces(rgb, bg, cam, LAYOUT)
            save_rgb(ROOT / "outputs" / "real" / "locate.png", overlay_layout(rgb, cam, dets))
            near = nearest_detection(dets, xy, 0.02, a.color)
            if near is None:
                raise SystemExit(f"{a.square} 근처 2 cm 안에 {a.color} 기물을 찾지 못함(outputs/real/locate.png 확인)")
            print(f"삼각대 인식: 받침 위치 {np.round(near.xy, 4)} (칸 중심에서 "
                  f"{np.round((near.xy - np.array(LAYOUT.square_xy(a.square))) * 1000, 1)} mm)")
            xy = np.asarray(near.xy, float)
        det = Detection(xy=xy, height=PIECE_SPECS[a.kind].height, color=a.color, kind=a.kind, place=f"sq:{a.square}",
                        surface=LAYOUT.board_h)
        dst = LAYOUT.square_xy(a.to or a.square)

        def read_obs() -> dict:
            obs = {"state": robot.read_q()}
            if wr is not None:
                obs["wrist_camera"] = wr.latest()
            return obs

        q = robot.read_q()
        pol.obs = read_obs()
        pol.q, pol.grip = q[:5].copy(), angle_to_half_gap(float(q[5]))

        def flow():
            if a.servo_only:
                det.xy = yield from pol.servo_xy(det, -math.pi / 2, f"pick_test:{a.square}")
                for e in pol.log:
                    print(" ", e)
                print("고친 위치", np.round(det.xy, 4), "칸 중심", np.round(LAYOUT.square_xy(a.square), 4))
                yield from pol.go_look()
                return
            res = yield from pol.pick_place(det, dst, LAYOUT.board_h, f"pick_test:{a.square}")
            for e in pol.log:
                print(" ", e)
            print("결과:", res)
            yield from pol.go_look()

        gen = flow()
        nxt = time.monotonic()
        try:
            act = next(gen)
            while True:
                robot.send_q(act)
                now = time.monotonic()
                if nxt < now - DT:
                    nxt = now
                nxt += DT
                rem = nxt - time.monotonic()
                if rem > 0:
                    time.sleep(rem)
                pol.obs = read_obs()
                act = gen.send(pol.obs)
        except StopIteration:
            pass
        completed = True
        print("끝, 관절(모델 각)", np.round(np.degrees(robot.read_q()[:5]), 1))
    finally:
        if not completed:
            print("\n중단/오류: 수직 상승 후 대기 자세로 복귀합니다...")
            try:
                if pol.pose is not None and pol.pose.pos[2] < p.carry_z - 0.01:
                    up = pol.lift_pose(pol.pose, p.carry_z)
                    qs, _ = pol.line_qs(pol.pose, up, p.slow_speed)
                    nxt = time.monotonic()
                    for q_step in qs:
                        pol.q = np.asarray(q_step, dtype=np.float64)
                        robot.send_q(pol._action())
                        now = time.monotonic()
                        if nxt < now - DT:
                            nxt = now
                        nxt += DT
                        rem = nxt - time.monotonic()
                        if rem > 0:
                            time.sleep(rem)
            except BaseException as exc:
                print(f"수직 상승 중 오류(대기 자세 복귀 계속): {exc}")
            try:
                robot.move_slowly(look_q(), deg_per_s=10)
            except BaseException as exc:
                print(f"대기 자세 복귀 중 오류: {exc}")
        robot.close()


if __name__ == "__main__":
    main()
