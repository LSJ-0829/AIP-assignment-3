"""리더 암으로 팔로워를 움직이며(텔레옵) 97개 자리의 집기 자세를 차례로 기록합니다.

순서: 체스판 64칸(a1, b1, ..., h1, a2, ..., h8) → 흰 보관 sw0~sw15 → 주황 보관 sb0~sb15 → 인계 hand.

    conda activate lerobot
    cd code
    # 리더 보정이 먼저(한 번): lerobot-calibrate --teleop.type=so101_leader --teleop.port=/dev/ttyACM1 --teleop.id=leader
    python scripts/teach_teleop.py                    # 97개 처음부터(시작 전 기존 기록 백업, 한 자리씩 바로 저장)
    python scripts/teach_teleop.py --from d5          # 끊겼을 때 d5부터 이어서
    python scripts/teach_teleop.py --only sw3 hand    # 몇 자리만
    python scripts/teach_teleop.py --skip-done        # 이번 기록 파일에 이미 있는 자리는 건너뜀

각 자리: 그 자리에 폰을 두고, 리더 암으로 팔로워 집게가 폰을 '쥘 높이·위치'(벌린 집게 두 날 한가운데에 폰 몸통,
집게 끝이 판에 닿지 않게)에 오게 맞춘 뒤 Enter. 기록은 팔로워의 실제 관절값(7번 읽은 중앙값)입니다.

입력:  Enter = 기록 후 다음   s = 건너뜀   b = 이전 자리로   j d4 = d4로 이동   p = 지금 손끝 위치
       q = 저장하고 끝(팔로워는 그 자세로 멈춤)
텔레옵은 계속 돌아갑니다(50 Hz). 시작할 때는 팔로워가 리더 자세까지 3초 동안 천천히 따라갑니다.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from chessbot.real_adapter import RealAdapter  # noqa: E402
from chessbot.real_io import RealConfig  # noqa: E402
from chessbot.taught import BODY, ORDER, SPOTS, TAUGHT_FILE, is_square, load_taught, raw_to_model_q, save_taught  # noqa: E402
from teach_squares import NAMES, connect_bus  # noqa: E402

ALL97 = list(ORDER) + list(SPOTS)  # 64 + 16 + 16 + 1


class Teleop:
    """리더 → 팔로워 목표 관절값 복사(별도 스레드). 버스 읽기·쓰기는 잠금으로 순서를 지킴."""

    def __init__(self, leader, follower_bus, hz: float = 50.0, max_step_deg: float = 4.0):
        self.leader, self.bus = leader, follower_bus
        self.dt = 1.0 / hz
        self.max_step = max_step_deg  # 한 주기 최대 이동(도): 리더를 급히 움직여도 팔로워가 튀지 않게
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.goal: dict[str, float] | None = None
        self.tgt: dict[str, float] | None = None  # 마지막으로 읽은 리더 자세
        self.err: Exception | None = None
        self.th = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        with self.lock:
            self.goal = dict(self.bus.sync_read("Present_Position", NAMES))
        self.th.start()

    def _loop(self) -> None:
        nxt = time.monotonic()
        fails = 0
        while not self.stop.is_set():
            try:
                act = self.leader.get_action()
                tgt = {n: float(act[f"{n}.pos"]) for n in NAMES}
                with self.lock:
                    self.tgt = tgt
                    for n in NAMES:
                        d = tgt[n] - self.goal[n]
                        lim = self.max_step if n != "gripper" else 6.0
                        self.goal[n] += float(np.clip(d, -lim, lim))
                    self.bus.sync_write("Goal_Position", self.goal)
                fails = 0
            except Exception as exc:  # 버스 잡음 한두 번은 넘김
                fails += 1
                if fails > 20:
                    self.err = exc
                    return
            nxt += self.dt
            time.sleep(max(0.0, nxt - time.monotonic()))

    def read_follower(self, n: int = 7) -> dict:
        vals = []
        for _ in range(n):
            for k in range(3):
                try:
                    with self.lock:
                        vals.append(self.bus.sync_read("Present_Position", NAMES))
                    break
                except Exception:
                    if k == 2:
                        raise
                    time.sleep(0.03)
            time.sleep(0.03)
        return {f"{m}.pos": round(float(np.median([v[m] for v in vals])), 3) for m in NAMES}

    def close(self) -> None:
        self.stop.set()
        if self.th.is_alive():
            self.th.join(timeout=1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leader-port", default="/dev/ttyACM1")
    ap.add_argument("--leader-id", default="leader")
    ap.add_argument("--from", dest="start", default=None, help="이 자리부터")
    ap.add_argument("--only", nargs="*", default=None, help="이 자리들만(순서대로)")
    ap.add_argument("--skip-done", action="store_true", help="이번 파일에 이미 기록된 자리는 건너뜀")
    ap.add_argument("--file", type=Path, default=TAUGHT_FILE)
    ap.add_argument("--hz", type=float, default=50.0)
    a = ap.parse_args()

    names = [s.lower() for s in a.only] if a.only else list(ALL97)
    bad = [s for s in names if s not in ALL97]
    if bad:
        raise SystemExit(f"자리 이름이 잘못됨: {bad}")
    i = names.index(a.start.lower()) if a.start else 0

    cfg = RealConfig.load()
    if cfg.port == a.leader_port:
        raise SystemExit(f"리더 포트({a.leader_port})가 팔로워 포트와 같습니다. --leader-port 확인")
    adapter = RealAdapter(cfg.calibration)
    try:
        from chessbot.kinematics import ArmKinematics
        kin = ArmKinematics()
    except Exception as exc:
        print(f"(기구학 모델을 못 읽어 손끝 위치 표시는 생략: {exc})")
        kin = None

    data = load_taught(a.file)
    if a.file.exists():
        bak = a.file.with_name(f"{a.file.stem}_before_teleop_{datetime.now():%Y%m%d_%H%M%S}.json")
        shutil.copy(a.file, bak)
        print(f"기존 기록 백업: {bak}")

    from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig
    leader = SOLeader(SOLeaderTeleopConfig(port=a.leader_port, id=a.leader_id, use_degrees=True))
    leader.connect(calibrate=False)
    if not leader.is_calibrated:
        leader.disconnect()
        raise SystemExit("리더 보정이 없습니다: lerobot-calibrate --teleop.type=so101_leader "
                         f"--teleop.port={a.leader_port} --teleop.id={a.leader_id}")
    bus = connect_bus(cfg)
    bus.enable_torque(NAMES)
    tele = Teleop(leader, bus, hz=a.hz)

    def tip_str(raw: dict) -> str:
        if kin is None:
            return ""
        p = kin.fk(raw_to_model_q(raw, adapter, cfg.joint_offsets_deg))[0] * 1000
        return f"손끝 ({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}) mm"

    try:
        input("리더 암을 팔로워와 비슷한 자세로 두고 Enter → 텔레옵 시작(팔로워가 천천히 따라옴) ")
        tele.max_step, normal = 0.6, tele.max_step  # 처음엔 30도/초로 천천히, 리더 자세에 3도 안으로 닿을 때까지
        tele.start()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 15.0:
            time.sleep(0.2)
            with tele.lock:
                if tele.tgt is None:
                    continue
                gap = max(abs(tele.tgt[n] - tele.goal[n]) for n in BODY)
            if gap < 3.0:
                break
        print(f"  팔로워가 리더 자세에 맞춰짐({time.monotonic() - t0:.1f}초)")
        tele.max_step = normal
        print("텔레옵 중. 각 자리에서 Enter.\n")
        while i < len(names):
            if tele.err:
                raise RuntimeError(f"텔레옵 멈춤: {tele.err}")
            sq = names[i]
            if a.skip_done and sq in data["squares"] and data["squares"][sq].get("teleop"):
                i += 1
                continue
            group = "칸" if is_square(sq) else ("인계" if sq == "hand" else "보관")
            cmd = input(f"[{i + 1:2d}/{len(names)}] {group} {sq} > ").strip().lower()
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
                if t in names:
                    i = names.index(t)
                else:
                    print(f"  {t} 는 목록에 없습니다")
                continue
            if cmd == "p":
                print("  " + tip_str(tele.read_follower(3)))
                continue
            if cmd != "":
                print("  Enter / s / b / j 자리 / p / q")
                continue
            time.sleep(0.3)  # 손을 멈춘 뒤 팔로워가 따라와 멈출 시간
            raw = tele.read_follower()
            q = raw_to_model_q(raw, adapter, cfg.joint_offsets_deg)
            entry = {"raw": raw, "q_model_deg": np.degrees(q).round(2).tolist(),
                     "time": datetime.now().isoformat(timespec="seconds"), "teleop": True}
            if kin is not None:
                entry["tip_mm"] = (kin.fk(q)[0] * 1000).round(1).tolist()
            data["squares"][sq] = entry
            save_taught(data, a.file)
            print(f"  저장 {sq}: 관절 {np.round([raw[f'{n}.pos'] for n in BODY], 1)}  {tip_str(raw)}")
            i += 1
        done = [s for s in ALL97 if s in data["squares"] and data["squares"][s].get("teleop")]
        print(f"\n이번 텔레옵으로 기록: {len(done)}/97. 파일: {a.file}")
    except KeyboardInterrupt:
        print("\n중단(지금까지 기록은 저장됨)")
    finally:
        tele.close()
        try:
            with tele.lock:
                pos = bus.sync_read("Present_Position", NAMES)
                bus.sync_write("Goal_Position", pos)  # 지금 자세로 멈춤(토크 유지)
        except Exception:
            pass
        bus.disconnect(disable_torque=False)
        leader.disconnect()
        print("팔로워는 지금 자세로 멈춤(토크 켜짐).")


if __name__ == "__main__":
    main()
