"""실물 준비·점검 (lerobot conda 환경, Windows에서 windows_camera_server.py 두 개가 떠 있어야 함).

    conda activate lerobot
    python scripts/real_setup.py camera        # 삼각대 사진을 판에 정렬 → outputs/real/camera.json, 배치 겹쳐 그린 그림
    python scripts/real_setup.py look          # 팔을 대기 자세(LOOK)로 천천히
    python scripts/real_setup.py background    # 기물을 모두 치운 뒤: 빈 작업대 사진 → outputs/real/background.png
    python scripts/real_setup.py gripper       # 그리퍼 20 → 80 → 20 (lerobot 값), 손목 사진 저장 → 방향 확인
    python scripts/real_setup.py pose a1 h8    # 칸 위 4 cm로 손끝을 천천히 옮기고 삼각대 사진에 목표점 표시
    python scripts/real_setup.py scan          # 지금 기물 인식 결과(위치·색·종류) 그림·목록
    python scripts/real_setup.py collect       # 시작 배치(종류를 아는 상태)에서 삼각대·손목 학습 자료 모으기
    python scripts/real_setup.py train         # 모은 자료로 실물 분류기 학습 → outputs/real/*.npz
    python scripts/real_setup.py release       # 토크 끔(팔을 손으로 받친 뒤)

결과는 outputs/real/에 남습니다(git에 넣지 않음).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chessbot.env import LOOK_DEG  # noqa: E402
from chessbot.perception import (CameraModel, KindClassifier, _geometry, align_to_board, detect_pieces,  # noqa: E402
                                 find_pieces, piece_patch, sites)
from chessbot.real_io import REAL_DIR, RealConfig, RealRobot, RemoteCamera  # noqa: E402
from chessbot.scene import COLORS, LAYOUT, PIECE_SPECS, start_squares  # noqa: E402

CAM_JSON = REAL_DIR / "camera.json"
BG_PNG = REAL_DIR / "background.png"
TRIPOD_DATA = REAL_DIR / "tripod_data.npz"
WRIST_DATA = REAL_DIR / "wrist_data.npz"
TRIPOD_CLF = REAL_DIR / "kind_classifier_real.npz"
WRIST_CLF = REAL_DIR / "wrist_classifier_real.npz"


def save_rgb(path: Path, rgb: np.ndarray) -> None:
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def load_rgb(path: Path) -> np.ndarray:
    import cv2
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def overlay_layout(rgb: np.ndarray, cam: CameraModel, dets=None) -> np.ndarray:
    """배치(칸 이름, 보관 칸, 인계 위치)를 사진에 겹쳐 그림. dets가 있으면 인식 결과도."""
    import cv2
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    L = LAYOUT
    for sq in L.all_squares():
        x, y = L.square_xy(sq)
        u, v = cam.project([x, y, L.board_h])
        cv2.putText(img, sq, (int(u) - 7, int(v) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 255), 1)
    for c in COLORS:
        for k in range(L.n_slots):
            x, y = L.slot_xy(c, k)
            pts = [cam.project([x + dx, y + dy, L.tile_h]) for dx, dy in
                   ((-L.tile / 2, -L.tile / 2), (L.tile / 2, -L.tile / 2), (L.tile / 2, L.tile / 2),
                    (-L.tile / 2, L.tile / 2))]
            cv2.polylines(img, [np.int32(pts)], True, (255, 200, 0) if c == "w" else (0, 140, 255), 1)
    hx, hy = L.handoff_xy
    u, v = cam.project([hx, hy, L.tile_h])
    cv2.circle(img, (int(u), int(v)), 10, (0, 255, 255), 2)
    for corner in ((L.board_x[0], L.board_y[0]), (L.board_x[0], L.board_y[1]), (L.board_x[1], L.board_y[1]),
                   (L.board_x[1], L.board_y[0])):
        u, v = cam.project([*corner, L.board_h])
        cv2.circle(img, (int(u), int(v)), 4, (255, 0, 255), -1)
    u, v = cam.project([0, 0, 0])
    cv2.drawMarker(img, (int(u), int(v)), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)  # 로봇 받침 중심(원점)
    for d in dets or []:
        u, v = cam.project([d.xy[0], d.xy[1], d.surface + 0.005])
        col = (0, 140, 255) if d.color == "b" else (255, 120, 40)
        cv2.circle(img, (int(u), int(v)), 8, col, 2)
        cv2.putText(img, d.kind, (int(u) + 7, int(v) - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def cmd_camera(a, cfg: RealConfig) -> None:
    tri = RemoteCamera(cfg.tripod_url)
    rgb = tri.grab()
    cam, err, _ = align_to_board(rgb, LAYOUT)
    cam.save(CAM_JSON)
    save_rgb(REAL_DIR / "camera_frame.png", rgb)
    save_rgb(REAL_DIR / "camera_overlay.png", overlay_layout(rgb, cam))
    print(f"정렬 오차 {err:.2f} px, 카메라 위치(m) {np.round(cam.pos, 3)}, 초점 {cam.fx:.0f} px")
    print("저장:", CAM_JSON, REAL_DIR / "camera_overlay.png")


def robot(cfg: RealConfig) -> RealRobot:
    return RealRobot(cfg)


def look_q() -> np.ndarray:
    return np.array([*np.radians(LOOK_DEG), RealRobot_closed()])


def RealRobot_closed() -> float:
    from chessbot.gripper import half_gap_to_angle
    return half_gap_to_angle(0.0)


def cmd_look(a, cfg: RealConfig) -> None:
    r = robot(cfg)
    q = r.read_q()
    print("지금 관절(도):", np.round(np.degrees(q[:5]), 1))
    r.move_slowly(look_q(), deg_per_s=a.speed)
    print("대기 자세 도착:", np.round(np.degrees(r.read_q()[:5]), 1))


def cmd_background(a, cfg: RealConfig) -> None:
    r = robot(cfg)
    r.move_slowly(look_q(), deg_per_s=a.speed)
    if not a.yes:
        input("판·보관 칸·인계 위치의 기물을 모두 치우고, 손이 화면에 없게 한 뒤 Enter...")
    time.sleep(1.0)
    tri = RemoteCamera(cfg.tripod_url)
    imgs = [tri.grab() for _ in range(3)]
    bg = np.median(np.stack(imgs), axis=0).astype(np.uint8)
    cam, err, _ = align_to_board(bg, LAYOUT)  # 빈 판이 정렬에도 가장 좋음
    cam.save(CAM_JSON)
    save_rgb(BG_PNG, bg)
    save_rgb(REAL_DIR / "camera_overlay.png", overlay_layout(bg, cam))
    print(f"빈 작업대 사진 저장 {BG_PNG}, 카메라 다시 정렬(오차 {err:.2f} px)")


def cmd_gripper(a, cfg: RealConfig) -> None:
    r = robot(cfg)
    wr = RemoteCamera(cfg.wrist_url)
    bus = r.robot.bus
    for target in (20.0, 80.0, 20.0):
        cur = float(bus.read("Present_Position", "gripper"))
        for k in range(1, 41):
            bus.write("Goal_Position", "gripper", cur + (target - cur) * k / 40)
            time.sleep(0.03)
        time.sleep(0.6)
        img = wr.grab()
        save_rgb(REAL_DIR / f"gripper_{int(target)}.png", img)
        print(f"그리퍼 {target:.0f} → 지금 {float(bus.read('Present_Position', 'gripper')):.1f}, "
              f"손목 사진 gripper_{int(target)}.png")


def cmd_pose(a, cfg: RealConfig) -> None:
    from chessbot.env import ChessConfig
    from chessbot.policy import ChessPolicy
    r = robot(cfg)
    tri = RemoteCamera(cfg.tripod_url)
    cam = CameraModel.load(CAM_JSON)
    pol = ChessPolicy(ChessConfig(task="setup"), control_dt=0.02)
    import cv2
    for sq in a.squares:
        x, y = LAYOUT.square_xy(sq)
        pos = np.array([x, y, LAYOUT.board_h + a.height])
        pose = None
        for roll in pol._rolls_for((x, y), -math.pi / 2, math.pi / 2):
            if pol._ok(pos, math.pi / 2, roll):
                pose = (pos, roll)
                break
        if pose is None:
            print(sq, "손끝을 아래로 향한 채 닿지 않음")
            continue
        q = pol.reachable(pos, math.pi / 2, pose[1])
        r.move_slowly(np.array([*q, RealRobot_closed()]), deg_per_s=a.speed)
        time.sleep(1.5)
        rgb = tri.grab()
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for z, col in ((LAYOUT.board_h, (0, 0, 255)), (pos[2], (0, 255, 0))):
            u, v = cam.project([x, y, z])
            cv2.drawMarker(img, (int(u), int(v)), col, cv2.MARKER_CROSS, 14, 2)
        cv2.imwrite(str(REAL_DIR / f"pose_{sq}.png"), img)
        print(f"{sq}: 목표 손끝 ({x:.3f}, {y:.3f}, {pos[2]:.3f}) → pose_{sq}.png (빨강 = 칸 중심, 초록 = 손끝 목표)")
    r.move_slowly(look_q(), deg_per_s=a.speed)


def _scan(cfg: RealConfig, classifier=None):
    tri = RemoteCamera(cfg.tripod_url)
    cam = CameraModel.load(CAM_JSON)
    bg = load_rgb(BG_PNG)
    rgb = tri.grab()
    from chessbot.perception import register_to_current
    cam, bg, shift = register_to_current(rgb, bg, cam, LAYOUT)
    if shift > 0.7:
        print(f"삼각대가 {shift:.1f} px 움직임: 지금 사진에 다시 정렬함")
    clf = classifier or (KindClassifier.load(TRIPOD_CLF) if TRIPOD_CLF.exists() else None)
    return rgb, bg, cam, detect_pieces(rgb, bg, cam, LAYOUT, classifier=clf)


def cmd_scan(a, cfg: RealConfig) -> None:
    rgb, bg, cam, dets = _scan(cfg)
    save_rgb(REAL_DIR / "scan.png", overlay_layout(rgb, cam, dets))
    for d in sorted(dets, key=lambda d: d.place):
        print(f"{d.place:10s} {d.color}{d.kind}  xy=({d.xy[0]:.3f}, {d.xy[1]:.3f})")
    print(f"{len(dets)}개 → {REAL_DIR / 'scan.png'}")


def start_label(sq: str) -> tuple[str, str] | None:
    for c in COLORS:
        for k in PIECE_SPECS:
            if sq in start_squares(c, k, LAYOUT):
                return c, k
    return None


def cmd_collect(a, cfg: RealConfig) -> None:
    """시작 배치에서: 판 위 기물을 인식하고, 그 칸의 시작 배치 종류를 정답으로 삼아 삼각대 특징을 모읍니다.
    --wrist면 칸마다 손을 위로 옮겨 손목 사진 특징도 모읍니다. 기물을 돌려 놓고 여러 번 실행하면 자료가 쌓입니다."""
    rgb, bg, cam, _ = _scan(cfg)
    found, mask = find_pieces(rgb, bg, cam, LAYOUT)
    g = _geometry(cam, LAYOUT)
    X, y = [], []
    for st, xy, color in found:
        if not st.place.startswith("sq:"):
            continue
        lab = start_label(st.place[3:])
        if lab is None:
            continue
        X.append(KindClassifier.features(piece_patch(rgb, mask, xy, st.surface, cam, g)))
        y.append(lab[1])
    _append(TRIPOD_DATA, X, y)
    print(f"삼각대 자료 {len(y)}개 추가")
    if a.wrist:
        from chessbot.env import ChessConfig
        from chessbot.policy import ChessPolicy
        from chessbot.wrist import wrist_features
        r = robot(cfg)
        wr = RemoteCamera(cfg.wrist_url)
        pol = ChessPolicy(ChessConfig(task="setup"), control_dt=0.02)
        Xw, yw = [], []
        for st, xy, color in found:
            lab = start_label(st.place[3:]) if st.place.startswith("sq:") else None
            if lab is None:
                continue
            pose = pol.inspect_pose(xy, st.surface)
            if pose is None:
                continue
            q = pol.reachable(pose.pos, pose.pitch, pose.roll)
            r.move_slowly(np.array([*q, RealRobot_closed()]), deg_per_s=a.speed)
            time.sleep(1.0)
            img = wr.grab()
            save_rgb(REAL_DIR / "wrist" / f"{st.place[3:]}_{lab[0]}{lab[1]}_{int(time.time())}.png", img)
            Xw.append(wrist_features(img))
            yw.append(lab[1])
        r.move_slowly(look_q(), deg_per_s=a.speed)
        _append(WRIST_DATA, Xw, yw)
        print(f"손목 자료 {len(yw)}개 추가")


def _append(path: Path, X, y) -> None:
    if not y:
        return
    X, y = np.array(X), np.array(y)
    if path.exists():
        d = np.load(path)
        X, y = np.concatenate([d["X"], X]), np.concatenate([d["y"], y])
    np.savez_compressed(path, X=X, y=y)
    print(f"  {path.name}: 모두 {len(y)}개")


def cmd_train(a, cfg: RealConfig) -> None:
    for data, out in ((TRIPOD_DATA, TRIPOD_CLF), (WRIST_DATA, WRIST_CLF)):
        if not data.exists():
            continue
        d = np.load(data)
        X, y = d["X"], d["y"]
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(y))
        n_te = max(1, len(y) // 5)
        te, tr = idx[:n_te], idx[n_te:]
        clf = KindClassifier.fit(X[tr], y[tr], ridge=a.ridge)
        acc = float((np.array(clf.predict(X[te])) == y[te]).mean())
        clf = KindClassifier.fit(X, y, ridge=a.ridge, meta={"real": True, "n": int(len(y))})
        clf.save(out)
        print(f"{out.name}: 자료 {len(y)}개, 나눠 시험한 정확도 {acc:.3f} → 저장")


def cmd_release(a, cfg: RealConfig) -> None:
    r = robot(cfg)
    if not a.yes:
        input("팔을 손으로 받치고 Enter를 누르면 토크를 끕니다...")
    r.release()
    print("토크 끔")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["camera", "look", "background", "gripper", "pose", "scan", "collect", "train",
                                    "release"])
    ap.add_argument("squares", nargs="*", default=["a1", "h1", "a8", "h8"])
    ap.add_argument("--height", type=float, default=0.04, help="pose: 판 윗면 위 손끝 높이(m)")
    ap.add_argument("--speed", type=float, default=10.0, help="천천히 움직일 때 관절 속도(도/s)")
    ap.add_argument("--wrist", action="store_true", help="collect: 손목 자료도")
    ap.add_argument("--ridge", type=float, default=30.0)
    ap.add_argument("--yes", action="store_true", help="확인 질문 없이(이미 준비됨)")
    a = ap.parse_args()
    cfg = RealConfig.load()
    cfg.apply_perception()
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    globals()[f"cmd_{a.cmd}"](a, cfg)


if __name__ == "__main__":
    main()
