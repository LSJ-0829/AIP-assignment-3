"""작동 영상 찍기: 전체 시점 + 상공 카메라(인식 결과 표시)를 나란히, 진행 자막 포함.

    python scripts/record_rollout.py --task sort --seed 0
    python scripts/record_rollout.py --task setup --seed 0 --cameras --speed 2

결과: outputs/videos/<task>_<state|camera>_seed<seed>.mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import chessbot  # noqa: E402,F401
from chessbot.env import ChessConfig  # noqa: E402
from chessbot.perception import OverheadCameraModel, detect_pieces  # noqa: E402
from chessbot.policy import PolicyParams, v1_params  # noqa: E402
from chessbot.rollout import run_episode  # noqa: E402

TITLES = {"sort": "태스크 1  게임 도중: 잡힌 말 정렬", "clear": "태스크 2  경기 종료: 판 위 기물 회수",
          "setup": "태스크 3  다음 경기: 체스판 초기 배치"}


def font(size: int):
    for f in ("/mnt/c/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/malgun.ttf",
              "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("sort", "clear", "setup"), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cameras", action="store_true")
    ap.add_argument("--v1", action="store_true")
    ap.add_argument("--setup-kinds", default="")
    ap.add_argument("--speed", type=float, default=1.0, help="배속(1 = 실시간)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    kw = {"setup_kinds": tuple(a.setup_kinds.split(","))} if a.setup_kinds else {}
    cfg = ChessConfig(task=a.task, cameras=a.cameras, **kw)
    cam = OverheadCameraModel.from_layout(cfg.layout)
    fps = 25
    every = max(1, round(a.speed / (fps * 0.02)))
    f_big, f_small = font(22), font(16)
    frames: list[np.ndarray] = []

    bg_cache: dict = {}

    def cb(env, pol, info):
        view = env.render("overview")
        rgb = env.render_tripod()
        if cfg.cameras:
            dets = pol.last_scan  # 정책이 관측 자세에서 마지막으로 본 결과(팔이 움직이는 중에는 인식하지 않음)
        else:
            dets = detect_pieces(rgb, bg_cache.setdefault("bg", env.capture_background()), cam, cfg.layout)
        oh = Image.fromarray(rgb)
        d = ImageDraw.Draw(oh)
        for det in dets:
            u, v = cam.project(np.array([det.xy[0], det.xy[1], det.surface + 0.005]))  # 받침 중심
            col = (255, 140, 0) if det.color == "b" else (40, 90, 255)
            d.ellipse([u - 9, v - 9, u + 9, v + 9], outline=col, width=2)
            d.text((u + 8, v - 18), det.kind, fill=col, font=f_small)
        canvas = Image.new("RGB", (1280, 560), (20, 20, 20))
        canvas.paste(Image.fromarray(view), (0, 80))
        canvas.paste(oh, (640, 80))
        dr = ImageDraw.Draw(canvas)
        dr.text((12, 8), TITLES[a.task] + ("  (삼각대 RGB 카메라 인식)" if a.cameras else "  (상태 기반)"), fill=(255, 255, 255),
                font=f_big)
        last = pol.log[-1] if pol.log else {}
        status = f"t={env.data.time:5.1f}s   자리 맞춘 기물 {info['n_ok']}/{info['n_target']}   " \
                 f"마지막 동작: {last.get('label', '-')} {last.get('result', '')}"
        if getattr(pol, "waiting_for", None) == "game_over":
            status = f"t={env.data.time:5.1f}s   게임 진행 중: 운영자의 '게임 끝' 입력을 기다림"
        if a.task == "sort":
            status += f"   인계 {info['n_handed']}/{info['n_total']}"
        dr.text((12, 44), status, fill=(200, 230, 200), font=f_small)
        dr.text((652, 84), "삼각대 RGB 카메라 + 마지막 인식 결과(파랑=백, 주황=흑, 글자=종류)", fill=(255, 255, 255), font=f_small)
        if info["success"]:
            dr.text((12, 520), "성공", fill=(120, 255, 120), font=f_big)
        frames.append(np.asarray(canvas))

    r = run_episode(cfg, a.seed, v1_params() if a.v1 else PolicyParams(), frame_cb=cb, frame_every=every)
    for _ in range(fps * 2):
        frames.append(frames[-1])
    out = Path(a.out) if a.out else ROOT / "outputs" / "videos" / \
        f"{a.task}_{'camera' if a.cameras else 'state'}{'_v1' if a.v1 else ''}_seed{a.seed}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, frames, fps=fps, quality=7, macro_block_size=8)
    print(f"success={r['success']} ok {r['n_ok']}/{r['n_target']} sim {r['sim_time']}s -> {out}")


if __name__ == "__main__":
    main()
