"""가르친 칸 자세(config/taught_squares.json)로 실물 기물을 집어 옮깁니다.

    conda activate lerobot
    cd code
    python scripts/taught_pick.py list                  # 기록 현황·손끝 위치·위로 들기 경로 점검(로봇 안 씀)
    python scripts/taught_pick.py check d4              # d4 위에서 기록 자세 1 cm 위까지 내려가 보고 올라옴(쥐지 않음)
    python scripts/taught_pick.py check a1 h1 h8 a8     # 여러 칸 차례로
    python scripts/taught_pick.py move d4 d4            # d4를 집어 들었다가 d4에 다시 놓기
    python scripts/taught_pick.py move d4 e5            # d4 → e5
    python scripts/taught_pick.py move d2 d4 e7 e5      # 쌍으로 여러 번(d2→d4, e7→e5)

옵션: --lift 0.08 (들어 올리는 높이 m)  --open 20 / --close 0 (집게 lerobot 0~100)
      --speed 0.025 (수직 이동 m/s)  --joint-speed 20 (칸 사이 이동 도/s)  --check-dz 0.01
      --grasp-dz 0.0 (기록 자세보다 이만큼 위/아래에서 쥠, 종류별 높이 맞춤용)  --dry-run (로봇 없이 경로만)
Ctrl+C: 지금 칸에서 곧게 들어 올린 뒤 대기 자세로 돌아갑니다.
"""

from __future__ import annotations

import argparse
import math
import signal
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chessbot.env import LOOK_DEG  # noqa: E402
from chessbot.real_io import RealConfig, RealRobot, real_look_deg, real_look_grip_pct  # noqa: E402
from chessbot.taught import BOARD_H, ORDER, TAUGHT_FILE, TaughtPlanner, is_square, load_taught  # noqa: E402

DT = 0.02


class Runner:
    """관절값 열을 50 Hz로 보내는 실행기. 그리퍼는 lerobot 0~100 값으로 다룹니다."""

    def __init__(self, robot: RealRobot, planner: TaughtPlanner, a):
        self.r, self.pl, self.a = robot, planner, a
        q = robot.read_q()
        self.q = q[:5].copy()
        self.g = float(q[5])
        self.where: tuple[str, float] | None = None  # (칸, 기록 자세 위 높이 m): 중단 시 들어 올리기용
        self.last_grip = float("nan")  # 마지막으로 집어 2 cm 든 뒤 그리퍼 값(빈손이면 0 근처)
        # 집기 직전 손목 카메라로 실제 기물 위치에 맞추기(chessbot.hover_servo). servo·wrist를 넣으면 켜짐
        self.servo = None
        self.wrist = None
        self.dxy = (0.0, 0.0)  # 지금 자리에서 기록 자세로부터 수평으로 옮긴 양(월드 m)
        self.zoff = 0.0  # 지금 자리에서 기록 자세보다 집기·놓기 높이를 이만큼 위로(m). 보관 칸 높이 고정용(strip_slots)
        self.last_offset = (0.0, 0.0)
        self.preset: dict[str, tuple[float, float]] = {}  # 대기 자세 사진으로 미리 잰 오프셋(chessbot.look_offset, 방법 A)

    def pct_to_angle(self, pct: float) -> float:
        ad = self.r.adapter
        return ad.g0 + self.r._grip_from_real(pct) / 100.0 * (ad.g1 - ad.g0)

    def _send(self, q5: np.ndarray) -> None:
        self.q = np.asarray(q5, float).copy()
        self.r.send_q(np.array([*self.q, self.g]), _direct=True)

    def play(self, qs: list[np.ndarray]) -> None:
        nxt = time.monotonic()
        for q in qs:
            self._send(q)
            nxt += DT
            rem = nxt - time.monotonic()
            if rem > 0:
                time.sleep(rem)
            elif rem < -DT:
                nxt = time.monotonic()

    def joint_move(self, q_goal: np.ndarray, deg_s: float | None = None) -> None:
        deg_s = deg_s or self.a.joint_speed
        q0 = self.q.copy()
        dmax = float(np.max(np.abs(np.degrees(q_goal - q0))))
        n = max(10, int(math.ceil(dmax * (math.pi / 2) / deg_s / DT)))
        self.play([q0 + (q_goal - q0) * (0.5 - 0.5 * math.cos(math.pi * k / n)) for k in range(1, n + 1)])

    def grip(self, pct: float, secs: float = 0.8) -> None:
        g0, g1 = self.g, self.pct_to_angle(pct)
        n = max(5, int(secs / DT))
        nxt = time.monotonic()
        for k in range(1, n + 1):
            self.g = g0 + (g1 - g0) * k / n
            self._send(self.q)
            nxt += DT
            time.sleep(max(0.0, nxt - time.monotonic()))
        for _ in range(int(0.3 / DT)):  # 닫힌 뒤 잠깐 기다림
            self._send(self.q)
            time.sleep(DT)

    def grip_reading(self) -> float:
        """실물 그리퍼 lerobot 값(0~100). 로봇이 없으면 nan."""
        if self.r.robot is None:
            return float("nan")
        return float(self.r._io(lambda: self.r.robot.get_observation())["gripper.pos"])

    def lift_of(self, name: str) -> float:
        """자리별 들기 높이(기록 자세 위, m). 판 밖(작업대 위 보관·인계 자리)은 판 두께만큼 더 들어
        판 가장자리 기물 위로 지나가게 합니다."""
        return self.a.lift + (0.0 if is_square(name) else BOARD_H)

    def vertical(self, sq: str, dz_from: float, dz_to: float) -> None:
        step = self.a.speed * DT
        path, worst = self.pl.vertical_path(sq, dz_from, dz_to, step=step, grasp_dz=self.a.grasp_dz + self.zoff,
                                            dxy=self.dxy)
        if worst > 0.003:
            print(f"  주의: {sq} 수직 경로 IK 오차 {worst * 1000:.1f} mm")
        self.where = (sq, dz_from)
        self.play(path)
        self.where = (sq, dz_to)

    def go_hover(self, sq: str) -> None:
        q_h = self.pl.vertical_path(sq, 0.0, self.lift_of(sq), step=self.a.speed * DT,
                                    grasp_dz=self.a.grasp_dz + self.zoff, dxy=self.dxy)[0][-1]
        self.joint_move(q_h)
        self.where = (sq, self.lift_of(sq))

    def set_offset(self, sq: str, dxy) -> None:
        """sq 위(들기 높이)에 있을 때 기록 자세에서 수평으로 dxy(월드 m)만큼 옮긴 곳으로 손을 옮김."""
        self.dxy = (float(dxy[0]), float(dxy[1]))
        self.go_hover(sq)

    def go_look(self, open_grip: bool = True) -> None:
        """대기·사진 자세로. open_grip: 저장된 집게 벌림(config/look_pose.json grip_pct)으로 벌려 손목 카메라 시야 확보
        (말을 들고 있을 수 있는 escape에서는 벌리지 않음)."""
        q_look = np.radians(np.array(real_look_deg()))
        self.joint_move(q_look, deg_s=min(self.a.joint_speed, 15.0))
        self.where = None
        pct = real_look_grip_pct()
        if open_grip and pct is not None:
            self.grip(pct, 0.5)

    def escape(self) -> None:
        """중단 시: 칸 위에 내려가 있으면 곧게 올린 뒤 대기 자세로."""
        if self.where is not None and self.where[1] < self.lift_of(self.where[0]) - 1e-3:
            sq, _ = self.where
            # 지금 높이를 모르면(경로 중간) 가장 가까운 높이에서 이어 올림
            p_now = self.pl.kin.fk(self.q)[0]
            p_t = self.pl.tip(sq)[0]
            dz_now = float(np.clip(p_now[2] - p_t[2] - self.a.grasp_dz, 0.0, self.lift_of(sq)))
            self.vertical(sq, dz_now, self.lift_of(sq))
        self.go_look(open_grip=False)  # 말을 들고 있을 수 있음

    # ---- 동작
    def check(self, sq: str) -> None:
        print(f"[check] {sq}: 위로 이동")
        self.go_hover(sq)
        self.grip(self.a.open, 0.5)
        print(f"[check] {sq}: 기록 자세 {self.a.check_dz * 100:.1f} cm 위까지 내려감")
        self.vertical(sq, self.lift_of(sq), self.a.check_dz)
        time.sleep(1.5)
        self.vertical(sq, self.a.check_dz, self.lift_of(sq))

    def pick(self, src: str) -> float:
        """src 자리의 기물을 집어 들어 올림. 반환: 2 cm 든 뒤 그리퍼 값.
        servo·wrist가 있으면 내려가기 전에 손목 카메라로 실제 기물 위치에 손을 맞춤(chessbot.hover_servo)."""
        pre = self.preset.pop(src, None)
        self.dxy = (0.0, 0.0) if pre is None else (float(pre[0]), float(pre[1]))
        self.go_hover(src)
        # 보관·인계 자리(판 밖)는 더 벌려 내려감: 팔을 많이 뻗는 곳이라 내려가며 2~3 mm 흘러 한쪽 날이 말 머리를 침(2026-12-04 sb2)
        open_pct = self.a.open if is_square(src) else getattr(self.a, "open_offboard", self.a.open)
        self.grip(open_pct, 0.6)
        skip = getattr(self, "skip_servo_once", False)
        self.skip_servo_once = False
        # 판 칸: 방법 A 오프셋(pre)에서 시작해 칸 위에서 손목으로 한 번 더 맞춤(B). 2026-12-04 f3: A 오프셋 1 mm 이하인데 옆으로 빗나감
        if (not skip and is_square(src) and getattr(self, "board_servo", True) and self.servo is not None
                and self.wrist is not None):
            try:
                self.servo.align(self, src, self.wrist)
            except Exception as exc:  # 맞춤이 실패해도 기록 자세로 집기는 계속
                print(f"  [손목 맞춤] 오류: {exc} → 기록 자세로")
                self.set_offset(src, (0.0, 0.0))
        self.last_offset = self.dxy
        self.vertical(src, self.lift_of(src), 0.0)
        self.grip(self.a.close, 1.2)
        time.sleep(0.6)  # 집게가 다 조일 때까지(바로 들면 빠짐, 2026-12-03 e5 실패)
        # 처음 2 cm는 천천히 들어 올림
        v = self.a.speed
        self.a.speed = v * 0.4
        try:
            self.vertical(src, 0.0, 0.02)
        finally:
            self.a.speed = v
        self.last_grip = self.grip_reading()
        print(f"  2 cm 든 뒤 그리퍼 값 {self.last_grip:.1f}")
        self.vertical(src, 0.02, self.lift_of(src))
        self.dxy = (0.0, 0.0)  # 놓을 때는 기록 자세 그대로
        return self.last_grip

    def place(self, dst: str) -> None:
        """들고 있는 기물을 dst 자리에 내려놓고 위로."""
        self.go_hover(dst)
        self.vertical(dst, self.lift_of(dst), 0.0)
        rel = getattr(self.a, "release", None)
        self.grip(self.a.open if rel is None else rel, 0.8)
        self.vertical(dst, 0.0, self.lift_of(dst))

    def move(self, src: str, dst: str) -> None:
        print(f"[move] {src} → {dst}")
        g = self.pick(src)
        off = self.last_offset
        # 2 cm 든 뒤 그리퍼 값: 폰을 쥐면 1.2~1.9(가는 주황 폰 1.2), 빈손 0.9 안팎(2026-12-04 실측) → 차이가 작아 참고용
        verdict = "잡음" if g >= 1.05 else "못 잡음(빈손)"
        print(f"  → {verdict} (그리퍼 {g:.1f}, 손목 맞춤 {off[0] * 1000:+.1f}, {off[1] * 1000:+.1f} mm)")
        self.place(dst)


def make_look_locator(cfg, data):
    """(LookLocator, 손목 카메라). 손목 판 보정(wrist_board.json·빈 판 사진)이 있어야 함."""
    import cv2
    from chessbot import wrist_board as WB
    from chessbot.look_offset import LookLocator
    from chessbot.real_io import RemoteCamera
    wb = WB.WristBoard.load()
    if wb is None or not WB.EMPTY_FILE.exists():
        raise SystemExit("손목 판 보정이 없음(outputs/real/wrist_board.json, wrist_board_empty.png)")
    empty = cv2.cvtColor(cv2.imread(str(WB.EMPTY_FILE)), cv2.COLOR_BGR2RGB)
    return LookLocator(wb, empty, data, real_look_deg()), RemoteCamera(cfg.wrist_url)


def look_preset(run, look, src: str) -> None:
    """대기 자세로 가서 손목 사진을 찍고 src 받침의 오프셋을 run.preset에 넣음."""
    loc, wrist = look
    run.dxy = (0.0, 0.0)
    run.go_look()
    time.sleep(0.8)
    frames = []
    for _ in range(3):
        frames.append(wrist.grab())
        time.sleep(0.1)
    rgb = np.median(np.stack(frames), axis=0).astype(np.uint8)
    r = loc.find_pieces(rgb).get(src)  # 덩어리마다 받침 → 칸(칸 가운데서 벗어난 말도)
    if r is None:
        print(f"  [대기 사진] {src}: 받침을 못 찾음 → 기록 자세로")
    elif not r["ok"]:
        print(f"  [대기 사진] {src}: {np.round(r['dxy'] * 1000, 1)} mm(한도 넘음) → 기록 자세로")
    else:
        run.preset[src] = tuple(r["dxy"])
        print(f"  [대기 사진] {src}: 받침이 칸 가운데서 {np.round(r['dxy'] * 1000, 1)} mm → 그만큼 옮겨 집음")


def cmd_list(planner: TaughtPlanner | None, data: dict, lift: float, path: Path = TAUGHT_FILE) -> None:
    have = data["squares"]
    print(f"기록 {len(have)}/64칸 ({path})")
    for r in range(8, 0, -1):
        print(f" {r} " + " ".join("■" if f + str(r) in have else "·" for f in "abcdefgh"))
    print("   a b c d e f g h")
    if planner is None or not have:
        return
    print("\n칸    손끝 x,y,z(mm)          기울기  들기 경로 IK 오차")
    for sq in ORDER + [k for k in have if not is_square(k)]:
        if sq not in have:
            continue
        p, rot = planner.tip(sq)
        pitch = math.degrees(math.asin(float(np.clip(-rot[2, 2], -1, 1))))
        _, worst = planner.vertical_path(sq, 0.0, lift, step=0.002)
        flag = "  ← 확인" if worst > 0.003 else ""
        print(f"{sq:4s} ({p[0] * 1000:6.1f},{p[1] * 1000:6.1f},{p[2] * 1000:5.1f})   {pitch:5.0f}   "
              f"{worst * 1000:4.1f} mm{flag}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "check", "move"])
    ap.add_argument("squares", nargs="*")
    ap.add_argument("--lift", type=float, default=0.08)
    ap.add_argument("--open", type=float, default=20.0)
    ap.add_argument("--open-offboard", type=float, default=35.0, help="보관·인계 자리에서 집을 때 벌림")
    ap.add_argument("--release", type=float, default=None,
                    help="놓을 때 집게 벌림(기본 = --open: 판 위·보관 자리 모두 조금만 벌림, 2026-12-03 사용자 지정)")
    ap.add_argument("--close", type=float, default=0.0)
    ap.add_argument("--speed", type=float, default=0.025, help="수직 이동 속도(m/s)")
    ap.add_argument("--joint-speed", type=float, default=20.0, help="칸 사이 이동 관절 속도(도/s)")
    ap.add_argument("--check-dz", type=float, default=0.01)
    ap.add_argument("--grasp-dz", type=float, default=0.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--file", type=Path, default=TAUGHT_FILE)
    ap.add_argument("--look", action="store_true",
                    help="집기 전 대기 자세 손목 사진으로 받침이 칸 가운데서 벗어난 만큼 옮겨 집음(방법 A, chessbot.look_offset)")
    ap.add_argument("--servo", action="store_true",
                    help="집기 직전 손목 카메라로 실제 기물 위치에 맞춤(chess_tidy와 같음, outputs/real/hover_servo.json)")
    a = ap.parse_args()

    cfg = RealConfig.load()
    data = load_taught(a.file)
    sqs = [s.lower() for s in a.squares]
    missing = [s for s in sqs if s not in data["squares"]]
    if a.cmd == "list":
        robot = RealRobot(cfg, dry_run=True)
        planner = TaughtPlanner(data, robot.adapter, cfg.joint_offsets_deg) if data["squares"] else None
        return cmd_list(planner, data, a.lift, a.file)
    if not sqs:
        raise SystemExit("칸을 적어 주세요. 예: check d4 / move d4 e5")
    if missing:
        raise SystemExit(f"아직 기록하지 않은 칸: {' '.join(missing)} → python scripts/teach_squares.py --squares "
                         + " ".join(missing))
    if a.cmd == "move" and len(sqs) % 2:
        raise SystemExit("move 는 (집을 칸, 놓을 칸) 쌍으로 적어 주세요. 예: move d4 e5")

    def _on_sigterm(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_sigterm)
    robot = RealRobot(cfg, dry_run=a.dry_run)
    if a.dry_run:
        robot._last = np.array([*np.radians(LOOK_DEG), 0.0])
    planner = TaughtPlanner(data, robot.adapter, cfg.joint_offsets_deg)
    run = Runner(robot, planner, a)
    wrist = None
    look = None
    if a.look and not a.dry_run:
        look = make_look_locator(cfg, data)
        wrist = look[1]
    if a.servo and not a.dry_run:
        from chessbot.hover_servo import HoverServo
        from chessbot.real_io import RemoteCamera
        run.servo = HoverServo.load()
        wrist = run.wrist = wrist or RemoteCamera(cfg.wrist_url)
        print("손목 맞춤:", "켬" if run.servo else "보정 파일 없음(hover_servo_cal.py)")
    ok = False
    try:
        if a.cmd == "check":
            for sq in sqs:
                run.check(sq)
        else:
            for src, dst in zip(sqs[0::2], sqs[1::2]):
                if look is not None:
                    look_preset(run, look, src)
                run.move(src, dst)
        run.go_look()
        ok = True
        print("끝")
    except KeyboardInterrupt:
        print("\n중단: 들어 올린 뒤 대기 자세로 돌아갑니다")
    finally:
        if not ok:
            try:
                run.escape()
            except BaseException as exc:
                print(f"복귀 중 오류: {exc}")
        if wrist is not None:
            wrist.close()
        robot.close()


if __name__ == "__main__":
    main()
