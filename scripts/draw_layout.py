"""작업대 배치 그림(위에서 본 그림, 치수 포함) → docs/layout.png

    python scripts/draw_layout.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chessbot.scene import BACK_RANK, LAYOUT, start_squares  # noqa: E402

for f in ("/mnt/c/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/malgun.ttf"):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = "Malgun Gothic"
        break
plt.rcParams["axes.unicode_minus"] = False

WHITE_C, BLACK_C, DIM_C = "#2050d0", "#e07010", "crimson"


def P(x: float, y: float) -> tuple[float, float]:
    """작업대 좌표(m) → 그림 좌표(cm). 가로 = 로봇 기준 왼쪽(+y)이 왼쪽, 세로 = x(로봇에서 멀어짐)."""
    return (-y * 100, x * 100)


def main() -> None:
    L = LAYOUT
    fig, ax = plt.subplots(figsize=(10, 10.5))

    # 삼각대 카메라 위치 및 시선 방향
    cpx, cpy, cpz = L.cam_pos
    ctx, cty, _ = L.cam_target
    ax.plot(*P(cpx, cpy), marker="^", ms=9, color="#444444")
    ax.annotate("", xy=P(ctx, cty), xytext=P(cpx, cpy),
                arrowprops=dict(arrowstyle="->", color="#666666", ls="--", lw=1.0))
    ax.text(*P(cpx - 0.025, cpy), f"삼각대 RGB 카메라 ({cpx * 100:.0f}, {cpy * 100:.0f}, z={cpz * 100:.0f} cm)\n"
            f"640x480, 세로 화각 {L.cam_fovy:.1f}°", fontsize=8, color="#444444", ha="center", va="top")

    # 체스판과 칸
    bx, by = L.board_x, L.board_y
    ax.add_patch(Rectangle(P(bx[0], by[1]), (by[1] - by[0]) * 100, (bx[1] - bx[0]) * 100, fc="#c8b9a0", ec="k"))
    for sq in L.all_squares():
        cx, cy = L.square_xy(sq)
        f, r = "abcdefgh".index(sq[0]), int(sq[1]) - 1
        ax.add_patch(Rectangle(P(cx - L.square_x / 2, cy + L.square_y / 2),
                               L.square_y * 100, L.square_x * 100,
                               fc="#5b7a6b" if (f + r) % 2 == 0 else "#dfe3dc", ec="none"))
    for f_ch in "abcdefgh":
        cx, cy = L.square_xy(f_ch + "8")
        ax.text(*P(L.grid_x0 - 0.006, cy), f_ch, ha="center", va="center", fontsize=8)
    for r_num in range(1, 9):
        cx, cy = L.square_xy("a" + str(r_num))
        ax.text(*P(cx, L.grid_y0 - 0.008), str(r_num), ha="center", va="center", fontsize=8)
    # 시작 배치(태스크 3의 목표)
    for col_code, col_hex in (("w", WHITE_C), ("b", BLACK_C)):
        for k in ("K", "Q", "R", "B", "N", "P"):
            for sq in start_squares(col_code, k, L):
                ax.text(*P(*L.square_xy(sq)), k, ha="center", va="center", fontsize=9,
                        color=col_hex, weight="bold")

    # 보관 줄
    t = L.tile / 2
    for c, col in (("w", WHITE_C), ("b", BLACK_C)):
        for k in range(L.n_slots):
            x, y = L.slot_xy(c, k)
            ax.add_patch(Rectangle(P(x - t, y + t), L.tile * 100, L.tile * 100, fc="white", ec=col))
            ax.text(*P(x, y), str(k), ha="center", va="center", fontsize=7, color=col)
    ytop = L.slot_x0 + 7 * L.slot_pitch + 0.022
    ax.text(*P(ytop, sum(L.slot_lines_y) / 2), "백(흰색) 보관 줄\n칸 0~15", ha="center", color=WHITE_C, fontsize=9)
    ax.text(*P(0.035, -sum(L.slot_lines_y) / 2), "흑(주황) 보관 줄\n칸 0~15", ha="center", va="top", color=BLACK_C,
            fontsize=9)

    # 인계 위치
    hxy = L.handoff_xy
    ax.add_patch(Rectangle(P(hxy[0] - t, hxy[1] + t), L.tile * 100, L.tile * 100, fc="#ffe08a", ec="k"))
    ax.text(*P(hxy[0] + 0.022, hxy[1]), "인계 위치", ha="center", fontsize=9)

    # 로봇
    ax.add_patch(Circle(P(0, 0), 4, fc="#f2c200", ec="k"))
    ax.text(*P(-0.055, 0), "SO-101 받침 = 원점 (0, 0)", ha="center", fontsize=9)
    ax.annotate("", xy=P(0.08, 0), xytext=P(0, 0), arrowprops=dict(arrowstyle="->"))
    ax.text(*P(0.085, -0.006), "+x (로봇 정면)", fontsize=8)
    ax.annotate("", xy=P(0, 0.08), xytext=P(0, 0), arrowprops=dict(arrowstyle="->"))
    ax.text(*P(0.008, 0.095), "+y", fontsize=8)

    def dim(a, b, txt):
        ax.annotate("", xy=P(*a), xytext=P(*b), arrowprops=dict(arrowstyle="<->", color=DIM_C, lw=0.8))
        m = P((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        ax.text(m[0], m[1], txt, color=DIM_C, fontsize=8, ha="center", va="center", backgroundcolor="white")

    dim((0, -0.215), (bx[0], -0.215), f"{bx[0] * 100:.1f} cm")
    dim((bx[0], -0.215), (bx[1], -0.215), f"판 {(bx[1] - bx[0]) * 100:.1f} cm")
    dim((bx[1] + 0.015, by[1]), (bx[1] + 0.015, by[0]),
        f"판 {(by[1] - by[0]) * 100:.1f} cm (칸 {L.square_x * 100:.1f}x{L.square_y * 100:.1f} cm)")
    dim((0.0, 0.205), (L.slot_x0, 0.205), f"{L.slot_x0 * 100:.1f} cm")
    dim((L.slot_x0, 0.205), (L.slot_x0 + 7 * L.slot_pitch, 0.205), f"{L.slot_pitch * 100:.1f} cm x 7")

    ax.set_xlim(-27, 27)
    ax.set_ylim(-8, 72)
    ax.set_aspect("equal")
    ax.set_xlabel("← 로봇 기준 왼쪽 (+y)        y (cm)        오른쪽 (-y) →")
    ax.set_ylabel("x (cm, 로봇에서 멀어지는 방향)")
    ax.set_title("작업대 배치 (위에서 본 그림, 실물 맞춤 ChessLayout)")
    plt.tight_layout()
    out = ROOT / "docs" / "layout.png"
    out.parent.mkdir(exist_ok=True)
    plt.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
