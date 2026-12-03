"""작업대 씬: 체스판, 흑·백 보관 줄, 인계 위치, 기물 32개, 상공 카메라.

좌표계는 SO101-Nexus와 같습니다. 로봇 받침이 원점, x가 로봇 정면, y가 왼쪽, z가 위(m), 작업대 윗면이 z=0.

배치(ChessLayout, 기본값은 아래 상수)
- 체스판: 바깥 22 cm(x, 로봇에서 멀어지는 방향) x 26 cm(y). 칸 2.5 cm, 8x8 = 20 cm, 판 두께 1 cm.
  판의 로봇 쪽 모서리는 로봇 받침 원점에서 12.5 cm(먼 모서리 34.5 cm).
  로봇에 가까운 쪽이 백(1·2랭크), a파일이 로봇 기준 왼쪽(+y).
- 기물: 흰색(백 진영 "w")과 주황색(흑 진영 "b").
- 보관 줄: 흑(주황)·백 각각 2줄 x 8칸(16칸, 칸 간격 2.6 cm, 받침 타일 두께 4 mm). 백은 판 왼쪽(+y), 흑은 오른쪽(-y).
  칸 번호 0..15: 0번 줄(판에 가까운 줄)의 로봇 쪽부터 0..7, 그다음 1번 줄 8..15. '줄의 앞' = 낮은 번호.
- 인계 위치: 플레이어가 잡힌 말을 한 개씩 내려놓는 타일 1개(판 오른쪽 앞, 흑 보관 줄 옆).
- 상공 카메라: 작업대 위 66 cm에서 수직 아래를 봄(이미지 위쪽 = +x, 오른쪽 = -y).

배치는 팔이 닿는 범위(chessbot.kinematics로 잰 값)에 맞췄습니다. 손끝이 아래를 향한 채로는 받침에서 약 12~28 cm,
기울이면 약 34 cm까지 닿습니다. 판의 먼 두 줄(7·8랭크)은 기울여 잡습니다.
실제 작업대를 재면 ChessLayout 값만 바꾸면 됩니다.

기물 모양은 원기둥·구·상자를 쌓은 단순 형상입니다(종류마다 높이와 머리 모양이 다름). 크기는 칸 2.5 cm 체스 세트를
가정한 값(킹 4.8 cm, 폰 2.6 cm)이라 실제 기물을 재서 PIECE_SPECS를 바꿔야 합니다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

KINDS = ("K", "Q", "R", "B", "N", "P")
KIND_NAMES = {"K": "king", "Q": "queen", "R": "rook", "B": "bishop", "N": "knight", "P": "pawn"}
COLORS = ("w", "b")

# 실제 기물은 흰색과 주황색입니다. 주황 기물이 흑 진영(7·8랭크)이고, 코드에서는 진영 기호 "b"로 씁니다.
WHITE_RGBA = "0.93 0.91 0.86 1"
BLACK_RGBA = "0.95 0.45 0.10 1"  # 주황 (흑 진영)
LIGHT_SQ = "0.78 0.80 0.76 1"
DARK_SQ = "0.36 0.48 0.42 1"


@dataclass(frozen=True)
class PieceSpec:
    """기물 하나의 치수(m). 높이는 받침 바닥에서 맨 위까지."""

    kind: str
    height: float
    base_r: float  # 받침 반지름
    body_r: float  # 몸통 반지름
    mass: float = 0.010

    @property
    def grip_r(self) -> float:
        """손가락 패드가 닿는 높이(받침 위 ~ 바닥에서 3.1 cm)에서 축으로부터 가장 먼 거리. 손가락을 이만큼 + 틈으로 벌림."""
        return GRIP_R[self.kind]


# 머리 모양의 반지름과 중심 높이(받침 바닥 기준)
HEAD_R = {"P": 0.0058, "R": 0.0072, "N": 0.0060, "B": 0.0058, "Q": 0.0068, "K": 0.0068}
HEAD_Z = {"P": 0.0200, "R": 0.0270, "N": 0.0270, "B": 0.0300, "Q": 0.0370, "K": 0.0380}

PIECE_SPECS: dict[str, PieceSpec] = {
    "P": PieceSpec("P", 0.026, 0.0085, 0.0045, 0.008),
    "R": PieceSpec("R", 0.030, 0.0090, 0.0062, 0.010),
    "N": PieceSpec("N", 0.034, 0.0090, 0.0055, 0.010),
    "B": PieceSpec("B", 0.038, 0.0090, 0.0050, 0.010),
    "Q": PieceSpec("Q", 0.043, 0.0095, 0.0055, 0.012),
    "K": PieceSpec("K", 0.048, 0.0095, 0.0058, 0.012),
}
BASE_H = 0.005  # 받침 높이
# 손가락 패드 높이 구간(바닥에서 0.7~3.1 cm)의 최대 반경(m). 나이트는 머리가 앞으로 나와 가장 큼.
GRIP_R = {"P": 0.0058, "R": 0.0072, "N": 0.0085, "B": 0.0058, "Q": 0.0058, "K": 0.0062}
# 잡는 높이: 받침 바닥에서 TCP까지. TCP는 손끝에서 1 cm 위라, 손끝이 받침 위 2 mm(바닥에서 7 mm)에 옵니다.
GRASP_Z = 0.017

# 한 색의 기물 16개 (이름, 종류). 이름은 몸체 이름 "w_P3"처럼 쓰입니다.
PIECE_SET: tuple[tuple[str, str], ...] = tuple(
    [(f"P{i + 1}", "P") for i in range(8)]
    + [("R1", "R"), ("R2", "R"), ("N1", "N"), ("N2", "N"), ("B1", "B"), ("B2", "B"), ("Q", "Q"), ("K", "K")]
)

# 시작 배치의 뒷줄 종류(1랭크 a..h 순서, 또는 판을 옆으로 쓸 때 h파일 1..8랭크 순서). 폰은 그 앞 줄.
BACK_RANK = ("R", "N", "B", "Q", "K", "B", "N", "R")


def start_squares(color: str, kind: str, layout: ChessLayout | None = None) -> list[str]:
    """색·종류의 시작 칸 목록. 배치(layout.start_on_files)에 따라
    - False(표준): 백 뒷줄 1랭크·폰 2랭크, 흑 8·7랭크, 뒷줄 종류는 a..h 파일 순서.
    - True(실물 B팀 판): 백 뒷줄 h파일·폰 g파일, 흑 뒷줄 a파일·폰 b파일, 뒷줄 종류는 1..8랭크 순서."""
    L = layout or LAYOUT
    if L.start_on_files:
        back, pawn = ("h", "g") if color == "w" else ("a", "b")
        if kind == "P":
            return [pawn + str(r) for r in range(1, 9)]
        return [back + str(i + 1) for i, k in enumerate(BACK_RANK) if k == kind]
    rank_back, rank_pawn = ("1", "2") if color == "w" else ("8", "7")
    if kind == "P":
        return [f + rank_pawn for f in "abcdefgh"]
    return ["abcdefgh"[i] + rank_back for i, k in enumerate(BACK_RANK) if k == kind]


def camera_axes(pos, target) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """카메라 위치·바라보는 점 → 영상 오른쪽(x)·위쪽(y) 방향(월드). 영상 가로줄은 작업대와 평행(기울임 없음)."""
    f = [t - p for p, t in zip(pos, target, strict=True)]
    n = math.sqrt(sum(v * v for v in f))
    f = [v / n for v in f]
    x = (f[1], -f[0], 0.0)  # f x (0,0,1)
    nx = math.hypot(x[0], x[1])
    x = (x[0] / nx, x[1] / nx, 0.0)
    y = (x[1] * f[2] - x[2] * f[1], x[2] * f[0] - x[0] * f[2], x[0] * f[1] - x[1] * f[0])  # x × f
    return x, y


@dataclass(frozen=True)
class ChessLayout:
    """작업대 배치(m). 원점 = 로봇 받침 중심, +x = 로봇 정면, +y = 로봇 왼쪽, 작업대 윗면 z = 0.

    기본값은 실물 B팀 작업대(2026-12-01): 칸 2.5 cm(x, 랭크 방향) x 2.7 cm(y, 파일 방향),
    판의 로봇 쪽 바깥 모서리가 로봇 받침 중심에서 10 cm, 로봇이 판 가운데. 판 글자: 로봇 쪽이 8랭크, 카메라 쪽이 1랭크,
    로봇 기준 오른쪽(-y)이 a파일. 백(흰색)은 g·h파일(로봇 왼쪽), 흑(주황)은 a·b파일(로봇 오른쪽)에서 시작.
    판 여백(바깥 모서리와 칸 사이)은 카메라 사진을 판에 정렬해 잰 값입니다(scripts/real_setup.py layout).
    """

    square_x: float = 0.025  # 칸 크기(x, 랭크가 바뀌는 방향)
    square_y: float = 0.027  # 칸 크기(y, 파일이 바뀌는 방향)
    # 판 윗면 바깥: 사진 정렬로 잰 값(로봇 쪽 여백 1.4 cm, 카메라 쪽 2.2 cm, 양옆 2.45 cm).
    # 판 위치: 실물에서 집게 끝을 칸 영역 네 꼭짓점에 손으로 대어 잰 값(2026-12-01, scripts/teach_corners.py).
    # 판을 로봇 쪽으로 옮기기 전·후 두 번(8점)을 함께 맞춰 관절 영점·집게 길이·판 위치를 정함(잔차 RMS 4 mm).
    # 칸 영역 로봇 쪽 모서리 x = 12.9 cm. 판이 0.9도 돌아 있음(배치에는 반영 안 함, 끝 칸에서 약 1.6 mm).
    board_x: tuple[float, float] = (0.1178, 0.3538)
    board_y: tuple[float, float] = (-0.1249, 0.1401)
    board_h: float = 0.025  # 판 두께(실측 2.5 cm)
    grid_x0: float = 0.1318  # 8x8 칸 영역의 로봇 쪽 모서리 x
    grid_y0: float = -0.1004  # 8x8 칸 영역의 -y 쪽 모서리 y (2026-12-03 네 모서리 역산)
    board_yaw: float = 0.0679  # 판 회전(rad, +3.89도, grid_center 기준)
    rank1_far: bool = False  # False: 1랭크가 로봇 쪽(가까운 쪽), 8랭크가 카메라 쪽
    file_a_negy: bool = False  # False: a파일이 +y(로봇 왼쪽), h파일이 -y(로봇 오른쪽)
    start_on_files: bool = True  # 시작 배치가 파일 방향(백 h·g파일, 흑 a·b파일). False면 표준(1·2랭크 / 8·7랭크)
    slot_pitch: float = 0.026
    slot_x0: float = 0.0652  # 보관 줄 0번 칸 중심 x (판과 함께 옮김, 실물 위치는 아직 미정)
    slot_lines_y: tuple[float, float] = (0.150, 0.178)  # 백 보관 줄 두 줄의 y (흑은 부호 반대)
    slots_per_line: int = 8
    tile: float = 0.022  # 보관·인계 타일 한 변
    tile_h: float = 0.004
    handoff_xy: tuple[float, float] = (0.2652, -0.1602)
    # 삼각대 카메라: 판 건너편(로봇 맞은편)에서 로봇 쪽을 비스듬히 내려다봄. 실물에서는 위치를 재지 않고
    # 매번 빈 판 사진을 체스판(22 x 26 cm)에 정렬해 자세를 구합니다(perception.align_to_board).
    # 아래 값은 2026-12-01 실물 삼각대를 판에 정렬해 구한 자세(시뮬레이션 카메라 = 실물과 같은 시점). 실물에서는
    # 정렬 때 '대략 이쪽에 있다'는 기준(판의 네 방향 중 어느 쪽인지 가림)으로만 씁니다.
    cam_pos: tuple[float, float, float] = (0.672, -0.097, 0.528)
    cam_target: tuple[float, float, float] = (0.141, 0.024, 0.0)  # 화면 가운데가 향하는 점
    cam_fovy: float = 36.2  # 실물 C270을 판에 정렬해 구한 초점거리(738 px)의 세로 화각
    cam_size: tuple[int, int] = (640, 480)  # (가로, 세로)
    park_x: float = -0.45  # 쓰지 않는 기물을 둘 곳(카메라 밖, 팔이 가지 않는 로봇 뒤)

    # --- 칸·보관 자리 좌표 ---
    @property
    def grid_center(self) -> tuple[float, float]:
        return (self.grid_x0 + 4 * self.square_x, self.grid_y0 + 4 * self.square_y)

    def board_to_world(self, x: float, y: float) -> tuple[float, float]:
        if self.board_yaw == 0.0:
            return x, y
        cx, cy = self.grid_center
        c, s = math.cos(self.board_yaw), math.sin(self.board_yaw)
        dx, dy = x - cx, y - cy
        return (cx + c * dx - s * dy, cy + s * dx + c * dy)

    def world_to_board(self, x: float, y: float) -> tuple[float, float]:
        if self.board_yaw == 0.0:
            return x, y
        cx, cy = self.grid_center
        c, s = math.cos(self.board_yaw), math.sin(self.board_yaw)
        dx, dy = x - cx, y - cy
        return (cx + c * dx + s * dy, cy - s * dx + c * dy)

    def _ij(self, sq: str) -> tuple[int, int]:
        """칸 이름 → (x 방향 칸 번호 0..7, y 방향 칸 번호 0..7)."""
        f = "abcdefgh".index(sq[0])
        r = int(sq[1]) - 1
        return (7 - r if self.rank1_far else r), (f if self.file_a_negy else 7 - f)

    def square_xy(self, sq: str) -> tuple[float, float]:
        i, j = self._ij(sq)
        return self.board_to_world(self.grid_x0 + self.square_x * (i + 0.5),
                                   self.grid_y0 + self.square_y * (j + 0.5))

    @property
    def grid_x1(self) -> float:
        return self.grid_x0 + 8 * self.square_x

    @property
    def grid_y1(self) -> float:
        return self.grid_y0 + 8 * self.square_y

    def all_squares(self) -> list[str]:
        return [f + str(r) for r in range(1, 9) for f in "abcdefgh"]

    def xy_to_square(self, x: float, y: float) -> str | None:
        x, y = self.world_to_board(x, y)
        i = math.floor((x - self.grid_x0) / self.square_x)
        j = math.floor((y - self.grid_y0) / self.square_y)
        if not (0 <= i < 8 and 0 <= j < 8):
            return None
        r = 7 - i if self.rank1_far else i
        f = j if self.file_a_negy else 7 - j
        return "abcdefgh"[f] + str(r + 1)

    @property
    def n_slots(self) -> int:
        return 2 * self.slots_per_line

    def slot_xy(self, color: str, k: int) -> tuple[float, float]:
        line, i = divmod(k, self.slots_per_line)
        y = self.slot_lines_y[line] * (1 if color == "w" else -1)
        return (self.slot_x0 + self.slot_pitch * i, y)

    def on_board(self, x: float, y: float, margin: float = 0.0) -> bool:
        x, y = self.world_to_board(x, y)
        return (self.board_x[0] - margin <= x <= self.board_x[1] + margin
                and self.board_y[0] - margin <= y <= self.board_y[1] + margin)

    def surface_z(self, x: float, y: float) -> float:
        """그 자리의 받침면 높이(판 위, 타일 위, 작업대)."""
        if self.on_board(x, y):
            return self.board_h
        half = self.tile / 2
        for c in COLORS:
            for k in range(self.n_slots):
                sx, sy = self.slot_xy(c, k)
                if abs(x - sx) <= half and abs(y - sy) <= half:
                    return self.tile_h
        hx, hy = self.handoff_xy
        if abs(x - hx) <= half and abs(y - hy) <= half:
            return self.tile_h
        return 0.0


LAYOUT = ChessLayout()


def piece_geoms_xml(color: str, kind: str) -> str:
    """기물 하나의 충돌·보이는 형상(몸체 좌표, 원점 = 받침 바닥 가운데)."""
    s = PIECE_SPECS[kind]
    rgba = WHITE_RGBA if color == "w" else BLACK_RGBA
    m_base, m_body, m_head = 0.5 * s.mass, 0.3 * s.mass, 0.2 * s.mass
    body_top = HEAD_Z[kind] - 0.003
    body_half = (body_top - BASE_H) / 2
    hr, hz = HEAD_R[kind], HEAD_Z[kind]
    g = []
    common = f'rgba="{rgba}" friction="0.9 0.01 0.001" condim="4" solref="0.004 1"'
    g.append(f'<geom type="cylinder" size="{s.base_r} {BASE_H / 2}" pos="0 0 {BASE_H / 2}" mass="{m_base}" {common}/>')
    g.append(f'<geom type="cylinder" size="{s.body_r} {body_half}" pos="0 0 {BASE_H + body_half}" '
             f'mass="{m_body}" {common}/>')
    if kind == "P":
        g.append(f'<geom type="sphere" size="{hr}" pos="0 0 {hz}" mass="{m_head}" {common}/>')
    elif kind == "R":
        top = s.height
        g.append(f'<geom type="cylinder" size="{hr} {(top - hz + 0.003) / 2}" pos="0 0 {(top + hz - 0.003) / 2}" '
                 f'mass="{m_head}" {common}/>')
    elif kind == "N":
        # 말 머리: 앞(+x)으로 내민 기울어진 상자
        g.append(f'<geom type="box" size="0.0045 0.0040 0.0060" pos="0.0015 0 {hz}" mass="{m_head * 0.6}" {common}/>')
        g.append(f'<geom type="box" size="0.0050 0.0035 0.0030" pos="0.0030 0 {s.height - 0.004}" euler="0 0.5 0" '
                 f'mass="{m_head * 0.4}" {common}/>')
    elif kind == "B":
        g.append(f'<geom type="ellipsoid" size="{hr} {hr} 0.0075" pos="0 0 {hz}" mass="{m_head * 0.8}" {common}/>')
        g.append(f'<geom type="sphere" size="0.0022" pos="0 0 {s.height - 0.0022}" mass="{m_head * 0.2}" {common}/>')
    elif kind == "Q":
        g.append(f'<geom type="cylinder" size="{hr} 0.0025" pos="0 0 {hz}" mass="{m_head * 0.7}" {common}/>')
        g.append(f'<geom type="sphere" size="0.0030" pos="0 0 {s.height - 0.003}" mass="{m_head * 0.3}" {common}/>')
    elif kind == "K":
        g.append(f'<geom type="cylinder" size="{hr} 0.0025" pos="0 0 {hz}" mass="{m_head * 0.6}" {common}/>')
        g.append(f'<geom type="box" size="0.0012 0.0012 0.0035" pos="0 0 {s.height - 0.0035}" '
                 f'mass="{m_head * 0.2}" {common}/>')
        g.append(f'<geom type="box" size="0.0030 0.0012 0.0011" pos="0 0 {s.height - 0.003}" '
                 f'mass="{m_head * 0.2}" {common}/>')
    return "\n        ".join(g)


def piece_names() -> list[tuple[str, str, str]]:
    """(몸체 이름, 색, 종류) 32개. 순서가 환경의 기물 번호입니다."""
    return [(f"{c}_{n}", c, k) for c in COLORS for n, k in PIECE_SET]


def build_scene_xml(robot_xml_path: str, scene_option_xml: str, layout: ChessLayout = LAYOUT) -> str:
    L = layout
    parts: list[str] = []
    # 체스판: 받침 + 칸 64개(보이기만, 충돌은 받침 윗면)
    bx, by = L.board_to_world((L.board_x[0] + L.board_x[1]) / 2, (L.board_y[0] + L.board_y[1]) / 2)
    hx = (L.board_x[1] - L.board_x[0]) / 2
    hy = (L.board_y[1] - L.board_y[0]) / 2
    parts.append(f'<geom name="board" type="box" size="{hx} {hy} {L.board_h / 2}" pos="{bx} {by} {L.board_h / 2}" '
                 f'euler="0 0 {L.board_yaw:.6f}" rgba="0.30 0.36 0.33 1" friction="0.6 0.005 0.0001"/>')
    for sq in L.all_squares():
        x, y = L.square_xy(sq)
        f, r = "abcdefgh".index(sq[0]), int(sq[1]) - 1
        rgba = DARK_SQ if (f + r) % 2 == 0 else LIGHT_SQ  # a1 = 어두운 칸
        parts.append(f'<geom type="box" size="{L.square_x / 2} {L.square_y / 2} 0.0002" pos="{x} {y} {L.board_h + 0.0002}" '
                     f'euler="0 0 {L.board_yaw:.6f}" rgba="{rgba}" contype="0" conaffinity="0"/>')
    # 보관 타일(흑·백 각 16칸)과 인계 타일
    th = L.tile_h / 2
    for c in COLORS:
        rgba = "0.80 0.80 0.78 1" if c == "w" else "0.30 0.40 0.36 1"
        for k in range(L.n_slots):
            x, y = L.slot_xy(c, k)
            parts.append(f'<geom name="slot_{c}{k}" type="box" size="{L.tile / 2} {L.tile / 2} {th}" pos="{x} {y} {th}" '
                         f'rgba="{rgba}" friction="0.6 0.005 0.0001"/>')
    hx_, hy_ = L.handoff_xy
    parts.append(f'<geom name="handoff" type="box" size="{L.tile / 2 + 0.004} {L.tile / 2 + 0.004} {th}" '
                 f'pos="{hx_} {hy_} {th}" rgba="0.55 0.45 0.30 1" friction="0.6 0.005 0.0001"/>')

    # 기물: 자유 관절. 처음에는 모두 로봇 뒤 보관 자리(park)에 두고, 환경 reset이 태스크에 맞게 옮깁니다.
    bodies = []
    for i, (name, c, k) in enumerate(piece_names()):
        px, py = L.park_x + 0.03 * (i % 8), -0.12 + 0.03 * (i // 8)
        bodies.append(f"""
    <body name="{name}" pos="{px} {py} 0.001">
      <freejoint name="{name}_free"/>
        {piece_geoms_xml(c, k)}
    </body>""")

    cx, cy, cz = L.cam_pos
    w, h = L.cam_size
    xa, ya = camera_axes(L.cam_pos, L.cam_target)
    return f"""<mujoco model="chess_workbench">
  <include file="{robot_xml_path}"/>
  {scene_option_xml}
  <visual>
    <global offwidth="1280" offheight="960"/>
    <quality shadowsize="4096"/>
    <!-- 노출: 밝은 칸·흰 기물이 255로 포화되지 않게(포화되면 흰 칸 위 흰 기물이 RGB 사진에서 사라짐) -->
    <headlight ambient="0.18 0.18 0.18" diffuse="0.22 0.22 0.22" specular="0.05 0.05 0.05"/>
  </visual>
  <asset>
    <texture name="wood" type="2d" builtin="flat" rgb1="0.62 0.50 0.38" width="64" height="64"/>
    <material name="tabletop" rgba="0.66 0.55 0.42 1"/>
  </asset>
  <worldbody>
    <light name="top" pos="0.2 0 1.2" dir="0 0 -1" diffuse="0.30 0.30 0.30" castshadow="true"/>
    <light name="side" pos="-0.4 0.5 0.9" dir="0.5 -0.5 -0.8" diffuse="0.18 0.18 0.18" castshadow="false"/>
    <geom name="table" type="plane" size="1.2 1.2 0.01" material="tabletop" friction="0.6 0.005 0.0001"/>
    <camera name="tripod" pos="{cx} {cy} {cz}" xyaxes="{' '.join(f'{v:.6f}' for v in (*xa, *ya))}"
      fovy="{L.cam_fovy}" resolution="{w} {h}"/>
    <camera name="overview" pos="-0.30 -0.42 0.48" xyaxes="0.75 -0.66 0 0.38 0.43 0.82" fovy="45"/>
    <camera name="front" pos="0.62 0.0 0.36" xyaxes="0 1 0 -0.55 0 0.84" fovy="48"/>
    {"".join("    " + p + chr(10) for p in parts)}
    {"".join(bodies)}
  </worldbody>
</mujoco>
"""
