"""특정 칸의 집기 자세만 다시 기록합니다. 기록하자마자 주변 칸과 맞는지 검사해서, 크게 벗어나면 다시 하게 합니다.

    conda activate lerobot
    cd code
    python scripts/reteach_squares.py --list        # 칸마다 '고른 격자에서 벗어난 정도'만 보기(로봇 안 씀)
    python scripts/reteach_squares.py a1 c1 d1      # 이 칸들만 다시 기록
    python scripts/reteach_squares.py               # 많이 벗어난 칸(기본 8 mm 넘음)을 골라 다시 기록
    python scripts/reteach_squares.py --limit 6     # 기준 6 mm로

각 칸: 벌린 집게 사이 한가운데에 폰 몸통, 쥘 높이로 팔을 맞추고 Enter.
입력: Enter = 기록   s = 건너뜀(이전 값 유지)   g 25 = 집게 벌림   p = 지금 손끝 위치·예상 위치와의 차이   q = 끝
기록 뒤 예상 위치와 limit 넘게 다르면 '다시 할까요?'를 묻습니다(y = 다시, Enter = 그대로 저장).
기존 값은 덮어쓰기 전에 config/taught_squares_backup.json 에 한 번 남깁니다(이 스크립트를 처음 돌릴 때).

판정 기준 주의: 팔 모델(순기구학) 오차 때문에 잘 기록해도 4~5 mm 정도는 벗어나 보입니다. 진짜 확인은
`python scripts/taught_pick.py check <칸>` 으로 집게가 칸 가운데에 내려가는지 눈으로 보는 것입니다.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from chessbot.real_adapter import RealAdapter  # noqa: E402
from chessbot.real_io import RealConfig  # noqa: E402
from chessbot.taught import BODY, ORDER, SPOTS, TAUGHT_FILE, grid_check, is_square, load_taught, raw_to_model_q, save_taught  # noqa: E402
from teach_squares import connect_bus, hold_all, read_raw, release_arm, set_gripper  # noqa: E402


def tips_of(data: dict) -> dict[str, list]:
    return {sq: v["tip_mm"] for sq, v in data["squares"].items() if "tip_mm" in v and is_square(sq)}


def print_report(data: dict, limit: float) -> list[str]:
    _, res = grid_check(tips_of(data))
    if not res:
        print("검사할 기록이 부족합니다.")
        return []
    print("고른 격자에서 벗어난 정도(mm). * = 기준 초과, · = 기록 없음")
    for r in range(8, 0, -1):
        cells = []
        for f in "abcdefgh":
            sq = f + str(r)
            cells.append("   · " if sq not in res else f"{res[sq]:4.0f}{'*' if res[sq] > limit else ' '}")
        print(f" {r} " + " ".join(cells))
    print("     " + "     ".join("abcdefgh"))
    bad = sorted((sq for sq in res if res[sq] > limit), key=lambda s: -res[s])
    print(f"기준 {limit:.0f} mm 초과: {' '.join(bad) if bad else '없음'}  (중앙값 {np.median(list(res.values())):.1f} mm)")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("squares", nargs="*", help="다시 기록할 칸. 없으면 기준을 넘는 칸 전부")
    ap.add_argument("--list", action="store_true", help="검사 결과만 보기")
    ap.add_argument("--limit", type=float, default=8.0, help="예상 위치와 이만큼(mm) 넘게 다르면 다시 기록 권유")
    ap.add_argument("--grip", type=float, default=20.0)
    ap.add_argument("--file", type=Path, default=TAUGHT_FILE)
    a = ap.parse_args()

    data = load_taught(a.file)
    bad = print_report(data, a.limit)
    if a.list:
        return
    squares = [s.lower() for s in a.squares] if a.squares else bad
    wrong = [s for s in squares if s not in ORDER and s not in SPOTS]
    if wrong:
        raise SystemExit(f"칸 이름이 잘못됨: {wrong}")
    if not squares:
        print("다시 기록할 칸이 없습니다.")
        return
    print(f"\n다시 기록할 칸: {' '.join(squares)}")

    backup = a.file.with_name(a.file.stem + "_backup.json")
    if a.file.exists() and not backup.exists():
        shutil.copy(a.file, backup)
        print(f"기존 기록 백업: {backup}")

    from chessbot.kinematics import ArmKinematics
    cfg = RealConfig.load()
    adapter = RealAdapter(cfg.calibration)
    kin = ArmKinematics()

    def tip_mm(raw: dict) -> np.ndarray:
        return kin.fk(raw_to_model_q(raw, adapter, cfg.joint_offsets_deg))[0] * 1000

    def compare(sq: str, tip: np.ndarray) -> tuple[float | None, str]:
        if not is_square(sq):
            return None, ""  # 판 밖 자리는 격자 검사 없음
        predict, _ = grid_check(tips_of(data), exclude=sq)
        if predict is None:
            return None, ""
        d = tip[:2] - predict(sq)
        return float(np.linalg.norm(d)), f"예상 위치와 {np.linalg.norm(d):.1f} mm 차이 (x {d[0]:+.1f}, y {d[1]:+.1f})"

    bus = connect_bus(cfg)
    try:
        input("팔을 손으로 받치고 Enter → 팔 관절 5개 토크를 끕니다 (그리퍼는 벌린 채 유지) ")
        set_gripper(bus, a.grip)
        release_arm(bus)
        print(f"토크 끔. 집게 벌림 {a.grip:.0f}.\n")
        i = 0
        while i < len(squares):
            sq = squares[i]
            old = data["squares"].get(sq, {}).get("tip_mm")
            note = f" (이전 손끝 {np.round(old[:2], 1)} mm)" if old else ""
            cmd = input(f"[{i + 1}/{len(squares)}] {sq}{note} > ").strip().lower()
            if cmd == "q":
                break
            if cmd == "s":
                i += 1
                continue
            if cmd.startswith("g "):
                try:
                    a.grip = float(cmd.split()[1])
                    set_gripper(bus, a.grip)
                except (ValueError, IndexError):
                    print("  예: g 25")
                continue
            if cmd == "p":
                tip = tip_mm(read_raw(bus))
                print(f"  손끝 ({tip[0]:.1f}, {tip[1]:.1f}, {tip[2]:.1f}) mm  {compare(sq, tip)[1]}")
                continue
            if cmd != "":
                print("  Enter / s / g 값 / p / q")
                continue
            raw = read_raw(bus)
            tip = tip_mm(raw)
            dist, msg = compare(sq, tip)
            print(f"  손끝 ({tip[0]:.1f}, {tip[1]:.1f}, {tip[2]:.1f}) mm  {msg}")
            if dist is not None and dist > a.limit:
                ans = input(f"  기준 {a.limit:.0f} mm보다 큽니다. 다시 맞출까요? (y = 다시 / Enter = 그대로 저장) ").strip()
                if ans.lower() == "y":
                    continue
            q = raw_to_model_q(raw, adapter, cfg.joint_offsets_deg)
            data["squares"][sq] = {"raw": raw, "q_model_deg": np.degrees(q).round(2).tolist(),
                                   "tip_mm": tip.round(1).tolist(),
                                   "time": datetime.now().isoformat(timespec="seconds"), "retaught": True}
            save_taught(data, a.file)
            print(f"  저장 {sq}: 관절 {np.round([raw[f'{n}.pos'] for n in BODY], 1)}")
            i += 1
        print()
        print_report(data, a.limit)
    finally:
        try:
            input("\n팔을 손으로 받치고 Enter → 지금 자세에서 토크를 다시 켭니다 ")
        except (EOFError, KeyboardInterrupt):
            print()
        try:
            hold_all(bus)
            print("토크 켬(지금 자세 유지).")
        finally:
            bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
