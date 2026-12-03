"""체스판 64칸 집기 자세를 손으로 하나씩 가르쳐 기록합니다(a1, b1, ..., h1, a2, ..., h8 순서).

    conda activate lerobot
    cd code
    python scripts/teach_squares.py                 # 아직 기록 안 한 칸부터 이어서
    python scripts/teach_squares.py --redo          # a1부터 다시(이미 있는 값도 덮어씀, 시작 전 백업)
    python scripts/teach_squares.py --redo --from d5   # 다시 찍다가 끊겼을 때 d5부터 이어서
    python scripts/teach_squares.py --squares d4 e5 # 몇 칸만 다시
    python scripts/teach_squares.py --grip 25       # 가르치는 동안 집게 벌림(lerobot 0~100, 기본 20)
    python scripts/teach_squares.py --spots all     # 판 밖 자리: 흰 보관 sw0~15, 주황 보관 sb0~15, 인계 hand
    python scripts/teach_squares.py --spots hand    # 인계 자리만 (white / orange 로 보관 자리 한쪽만)

각 칸에서: 그 칸 가운데에 폰을 두고, 벌린 집게가 폰을 '쥘 높이·위치'에 오도록 팔을 손으로 맞춘 뒤 Enter.
(집게 두 날 사이 한가운데에 폰 몸통이 오게, 집게 끝이 판에 닿지 않게.) 이 자세가 그대로 집기·놓기 자세가 됩니다.

입력:  Enter = 기록 후 다음 칸   s = 건너뜀   b = 이전 칸으로   j d4 = d4로 이동
       g 30 = 집게 벌림 바꾸기   p = 지금 손끝 위치만 보기   q = 저장하고 끝

팔 관절 5개는 토크를 끕니다(그리퍼는 벌린 채 유지). 시작·끝에 팔을 손으로 받치라는 안내가 나옵니다.
기록은 한 칸마다 바로 config/taught_squares.json 에 저장되므로 중간에 끊겨도 이어서 할 수 있습니다.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chessbot.real_adapter import RealAdapter  # noqa: E402
from chessbot.real_io import RealConfig  # noqa: E402
from chessbot.taught import BODY, HAND, ORDER, SPOTS, STORAGE, TAUGHT_FILE, is_square, load_taught, raw_to_model_q, save_taught  # noqa: E402

NAMES = list(BODY) + ["gripper"]


def connect_bus(cfg: RealConfig):
    # scripts/teach_corners.py 와 같은 연결 방식(실물에서 확인됨)
    from lerobot.motors import Motor, MotorCalibration, MotorNormMode
    try:
        from lerobot.motors import SerialMotorsBus  # lerobot 0.7.1
    except ImportError:  # 0.6.x: SerialMotorsBus는 추상 클래스라 Feetech 버스를 씀
        from lerobot.motors.feetech import FeetechMotorsBus as SerialMotorsBus
    cal = json.loads(Path(cfg.calibration).read_text())
    motors = {n: Motor(i + 1, "sts3215", MotorNormMode.RANGE_0_100 if n == "gripper" else MotorNormMode.DEGREES)
              for i, n in enumerate(NAMES)}
    bus = SerialMotorsBus(port=cfg.port, motors=motors,
                          calibration={n: MotorCalibration(**cal[n]) for n in NAMES})
    for k in range(4):
        try:
            bus.connect()
            return bus
        except ConnectionError:
            if k == 3:
                raise
            time.sleep(0.5)


def read_raw(bus, n: int = 7) -> dict:
    """관절값을 여러 번 읽어 중앙값(손 떨림·버스 잡음 줄이기)."""
    vals = []
    for _ in range(n):
        for k in range(3):
            try:
                vals.append(bus.sync_read("Present_Position", NAMES))
                break
            except Exception:
                if k == 2:
                    raise
                time.sleep(0.05)
        time.sleep(0.02)
    return {f"{m}.pos": round(float(np.median([v[m] for v in vals])), 3) for m in NAMES}


def set_gripper(bus, pct: float) -> None:
    bus.write("Goal_Position", "gripper", float(pct))
    bus.enable_torque("gripper")


def hold_all(bus) -> None:
    """지금 자세를 목표로 쓰고 토크 켬(팔이 튀지 않게)."""
    pos = bus.sync_read("Present_Position", NAMES)
    bus.sync_write("Goal_Position", pos)
    bus.enable_torque(NAMES)


def release_arm(bus) -> None:
    arm = list(BODY)
    pos = bus.sync_read("Present_Position", arm)
    bus.sync_write("Goal_Position", pos)
    bus.disable_torque(arm)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--squares", nargs="*", help="이 칸·자리들만(순서대로). 없으면 64칸 전체")
    ap.add_argument("--spots", choices=["all", "white", "orange", "hand"], default=None,
                    help="판 밖 자리 기록: all = 흰 보관 sw0~15 + 주황 보관 sb0~15 + 인계 hand")
    ap.add_argument("--redo", action="store_true", help="이미 기록한 칸도 처음부터 다시(시작 전 백업)")
    ap.add_argument("--from", dest="start", default=None, help="이 칸부터 시작(--redo 도중 끊겼을 때 이어서)")
    ap.add_argument("--grip", type=float, default=20.0, help="가르치는 동안 집게 벌림(lerobot 0~100)")
    ap.add_argument("--file", type=Path, default=TAUGHT_FILE)
    a = ap.parse_args()

    cfg = RealConfig.load()
    adapter = RealAdapter(cfg.calibration)
    try:
        from chessbot.kinematics import ArmKinematics
        from chessbot.scene import LAYOUT
        kin = ArmKinematics()
    except Exception as exc:  # 기구학 없이도 기록은 됨
        print(f"(기구학 모델을 못 읽어 손끝 위치 표시는 생략: {exc})")
        kin, LAYOUT = None, None

    data = load_taught(a.file)
    if a.spots:
        squares = {"all": SPOTS, "white": STORAGE["w"], "orange": STORAGE["b"], "hand": [HAND]}[a.spots]
    else:
        squares = [s.lower() for s in a.squares] if a.squares else list(ORDER)
    bad = [s for s in squares if s not in ORDER and s not in SPOTS]
    if bad:
        raise SystemExit(f"칸 이름이 잘못됨: {bad}")
    i = 0
    if a.redo and a.file.exists():
        import shutil
        bak = a.file.with_name(f"{a.file.stem}_before_redo_{datetime.now():%Y%m%d_%H%M%S}.json")
        shutil.copy(a.file, bak)
        print(f"기존 기록 백업: {bak}")
    if a.start:
        if a.start.lower() not in squares:
            raise SystemExit(f"--from {a.start}: 목록에 없는 칸")
        i = squares.index(a.start.lower())
    elif not a.redo and not a.squares:
        while i < len(squares) and squares[i] in data["squares"]:
            i += 1
        if i == len(squares):
            print(f"모두 기록되어 있습니다({a.file}). 다시 하려면 --redo 또는 --squares.")
            return
    print(f"기록 파일: {a.file}  (이미 {len(data['squares'])}칸)")

    def tip_info(raw: dict, sq: str) -> str:
        if kin is None:
            return ""
        q = raw_to_model_q(raw, adapter, cfg.joint_offsets_deg)
        p, rot = kin.fk(q)
        pitch = np.degrees(np.arcsin(np.clip(-rot[2, 2], -1, 1)))
        s = f"손끝 ({p[0] * 1000:.1f}, {p[1] * 1000:.1f}, {p[2] * 1000:.1f}) mm, 기울기 {pitch:.0f}도"
        if LAYOUT is not None and is_square(sq):
            c = np.array(LAYOUT.square_xy(sq))
            s += f", 배치상 칸 중심과 차이 {np.round((p[:2] - c) * 1000, 1)} mm"
        return s

    bus = connect_bus(cfg)
    try:
        input("팔을 손으로 받치고 Enter → 팔 관절 5개 토크를 끕니다 (그리퍼는 벌린 채 유지) ")
        set_gripper(bus, a.grip)
        release_arm(bus)
        print(f"토크 끔. 집게 벌림 {a.grip:.0f}.\n")
        while i < len(squares):
            sq = squares[i]
            mark = " (이미 기록 있음: Enter면 덮어씀)" if sq in data["squares"] else ""
            cmd = input(f"[{i + 1:2d}/{len(squares)}] {sq}{mark} > ").strip().lower()
            if cmd == "q":
                break
            if cmd == "s":
                i += 1
                continue
            if cmd == "b":
                i = max(0, i - 1)
                continue
            if cmd.startswith("j "):
                t = cmd.split()[1]
                if t in squares:
                    i = squares.index(t)
                else:
                    print(f"  {t} 는 이번 목록에 없습니다")
                continue
            if cmd.startswith("g "):
                try:
                    a.grip = float(cmd.split()[1])
                    set_gripper(bus, a.grip)
                    print(f"  집게 벌림 {a.grip:.0f}")
                except (ValueError, IndexError):
                    print("  예: g 25")
                continue
            if cmd == "p":
                print("  " + tip_info(read_raw(bus), sq))
                continue
            if cmd != "":
                print("  Enter / s / b / j 칸 / g 값 / p / q")
                continue
            raw = read_raw(bus)
            q = raw_to_model_q(raw, adapter, cfg.joint_offsets_deg)
            entry = {"raw": raw, "q_model_deg": np.degrees(q).round(2).tolist(),
                     "time": datetime.now().isoformat(timespec="seconds")}
            if kin is not None:
                entry["tip_mm"] = (kin.fk(q)[0] * 1000).round(1).tolist()
            data["squares"][sq] = entry
            save_taught(data, a.file)
            print(f"  저장 {sq}: 관절 {np.round([raw[f'{n}.pos'] for n in BODY], 1)}  {tip_info(raw, sq)}")
            i += 1
        n_done = sum(1 for s in squares if s in data["squares"])
        missing = [s for s in squares if s not in data["squares"]]
        print(f"\n기록 {n_done}/{len(squares)}. " + (f"남은 자리: {' '.join(missing)}" if missing else "모두 완료"))
    finally:
        try:
            input("팔을 손으로 받치고 Enter → 지금 자세에서 토크를 다시 켭니다 ")
        except (EOFError, KeyboardInterrupt):
            print()
        try:
            hold_all(bus)
            print("토크 켬(지금 자세 유지).")
        finally:
            bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
