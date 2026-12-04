"""실물 태스크 1·2·3 (sort / clear / setup): 가르친 자리 자세(chessbot.taught) + 삼각대 카메라(chessbot.board_vision).

태스크 정의(README·시뮬레이션과 같음):
  1 sort  (게임 도중): 플레이어가 잡힌 기물을 인계 자리(hand)에 하나씩 놓으면, 색을 보고 그 색 보관 줄의 다음 빈 자리에.
          성공: 인계된 기물이 모두 자기 색 보관 줄에 인계 순서대로, 판 위 경기 중 기물은 그대로.
  2 clear (경기 종료): 운영자가 '게임 끝'(Enter)을 주면 판 위 기물을 모두 색에 맞는 보관 줄 뒤쪽에.
          성공: 판이 비고, 원래 보관된 기물은 제자리, 새 기물은 그 뒤 자리에.
  3 setup (다음 경기): 판은 비고 보관 줄에 기물. 종류를 판별해 색·종류에 맞는 시작 칸에.
          성공: 옮긴 기물이 모두 색·종류에 맞는 시작 칸에.

자리 이름: 판 칸 a1~h8, 보관 sw0~sw15(흰) / sb0~sb15(주황), 인계 hand (chessbot.taught).
보관 자리 상태는 로봇이 기록합니다(outputs/real/storage_state.json). 보관 줄은 삼각대에서 앞 기물이 뒤 기물을 가려
사진만으로는 믿기 어렵기 때문입니다. 대신 놓을 때마다 그 자리(가장 앞)를 사진으로 확인합니다.
종류 판별(setup): 보관 자리에서 집어 인계 자리에 잠깐 세우고, 삼각대로 높이·폭을 재서 미리 잰 종류별 값
(config/piece_kinds.json, scripts/run_task.py calibrate)과 가장 가까운 종류로 정합니다(남은 개수 제약 포함).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from chessbot import board_vision as V
from chessbot import wrist_board as WB
from chessbot.real_io import REAL_DIR
from chessbot.taught import HAND, N_SLOTS, STORAGE, is_square
from chessbot.wrist_check import WristGripChecker

ROOT = Path(__file__).resolve().parents[1]
STATE_FILE = REAL_DIR / "storage_state.json"
KINDS_FILE = ROOT / "config" / "piece_kinds.json"
STOP = REAL_DIR / "STOP"
EMPTY_FILE = REAL_DIR / "spots_empty.png"  # 보관·인계 자리가 모두 빈 삼각대 사진(run_task.py empty)
EMPTY_CORNERS = REAL_DIR / "spots_empty_corners.npy"
# 빈 판 사진(흰 기물 받침 찾기용). 태스크 2가 판을 다 비우면 자동으로 새로 찍음(조명 변화 반영)
BOARD_EMPTY_FILE = REAL_DIR / "board_empty.png"
BOARD_EMPTY_CORNERS = REAL_DIR / "board_empty_corners.npy"
# 판 밖 자리 투영 보정(판 좌표계 m): 가르친 손끝→판 좌표 외삽이 파일 방향으로 약 1 cm 어긋남
# (2026-12-03 실측: 인계 -15 mm, sw1 -9 mm)
SPOT_BIAS = np.array([-0.011, 0.0, 0.0])
MIN_PIECE_H_MM = 15.0  # 이보다 낮게 보이면 말이 아님(가장 낮은 폰도 약 20 mm)
KINDS = ("K", "Q", "R", "B", "N", "P")
BACK_RANK = "RNBQKBNR"  # a~h 파일
# 시작 배치: 1랭크가 로봇 쪽(2026-12-03 판 방향). 흰 = 1·2랭크, 주황 = 8·7랭크
HOME_RANKS = {"w": (1, 2), "b": (8, 7)}
COUNTS = {"K": 1, "Q": 1, "R": 2, "B": 2, "N": 2, "P": 8}


def start_squares(color: str) -> dict[str, list[str]]:
    back, pawn = HOME_RANKS[color]
    out: dict[str, list[str]] = {k: [] for k in KINDS}
    for f, k in zip("abcdefgh", BACK_RANK):
        out[k].append(f"{f}{back}")
    out["P"] = [f"{f}{pawn}" for f in "abcdefgh"]
    return out


# ---------------------------------------------------------------------- 보관 자리 상태
def load_state() -> dict:
    if STATE_FILE.exists():
        d = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    else:
        d = {}
    for c in ("w", "b"):
        d.setdefault(c, [None] * N_SLOTS)
    return d


def save_state(d: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


def next_free(state: dict, color: str, fill_gaps: bool = False) -> int | None:
    """그 색 보관 줄에서 다음에 놓을 자리.
    fill_gaps=False: 마지막으로 찬 자리 다음(앞에 빈 자리가 있어도 뒤에 붙임: sort '순서대로' 판정용).
    fill_gaps=True: 0번부터 가장 앞의 빈 자리(clear: 0, 1, 2, ... 15 순서로 채움)."""
    if fill_gaps:
        return next((i for i, v in enumerate(state[color]) if v is None), None)
    filled = [i for i, v in enumerate(state[color]) if v is not None]
    k = (max(filled) + 1) if filled else 0
    return k if k < N_SLOTS else None


# ---------------------------------------------------------------------- 사진
@dataclass
class View:
    rgb: np.ndarray
    bv: V.BoardView
    pose: V.CamPose
    pieces: list[V.PieceSeen]
    fg: np.ndarray

    def on_board(self) -> dict[str, str]:
        return {p.square: p.color for p in self.pieces}


@dataclass
class TaskLog:
    task: str
    out_dir: Path
    events: list[dict] = field(default_factory=list)
    t0: float = field(default_factory=time.monotonic)

    def add(self, **kw) -> dict:
        kw["t"] = round(time.monotonic() - self.t0, 1)
        self.events.append(kw)
        print(f"[{kw['t']:6.1f}s] " + " ".join(f"{k}={v}" for k, v in kw.items() if k != "t"), flush=True)
        self.save()
        return kw

    def save(self, **extra) -> None:
        d = {"task": self.task, "time_s": round(time.monotonic() - self.t0, 1), "events": self.events, **extra}
        (self.out_dir / "log.json").write_text(json.dumps(d, ensure_ascii=False, indent=1, default=str),
                                               encoding="utf-8")


class RealTasks:
    """Runner(scripts/taught_pick.py) + 삼각대 카메라로 태스크를 수행합니다."""

    def __init__(self, run, tripod, data: dict, task: str, max_retry: int = 2, wrist=None):
        self.run, self.cam, self.data = run, tripod, data
        # 손목 카메라(있고 빈손 기준 사진이 있으면): 집은 직후 쥐었는지 확인 → 빈손이면 놓으러 가지 않고 다시 집기
        self.wrist = wrist
        self.grip_checker = WristGripChecker() if wrist is not None else None
        self.max_retry = max_retry
        self.state = load_state()
        self.out_dir = REAL_DIR / f"task_{task}_{datetime.now():%Y%m%d_%H%M%S}"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log = TaskLog(task, self.out_dir)
        self._fit_board_map()
        self.kinds = json.loads(KINDS_FILE.read_text(encoding="utf-8")) if KINDS_FILE.exists() else {}
        self.n_snap = 0
        self.empty = None
        if EMPTY_FILE.exists():
            self.empty = cv2.cvtColor(cv2.imread(str(EMPTY_FILE)), cv2.COLOR_BGR2RGB)
        self.empty_corners = np.load(EMPTY_CORNERS) if EMPTY_CORNERS.exists() else None
        self._warned_shift = False
        self.board_empty = None
        if BOARD_EMPTY_FILE.exists() and BOARD_EMPTY_CORNERS.exists():
            img = cv2.imread(str(BOARD_EMPTY_FILE))
            c = np.load(BOARD_EMPTY_CORNERS)
            self.board_empty = (cv2.cvtColor(img, cv2.COLOR_BGR2RGB), self._bv_from_corners(c))
        # 손목 카메라 판 인식(대기 자세에서 위에서 내려다봄, chessbot.wrist_board): 보정·빈 판 사진이 있으면 삼각대와 합침
        self.wrist_board = WB.WristBoard.load() if wrist is not None else None
        self.wrist_empty = None
        if self.wrist_board is not None and WB.EMPTY_FILE.exists():
            self.wrist_empty = cv2.cvtColor(cv2.imread(str(WB.EMPTY_FILE)), cv2.COLOR_BGR2RGB)
        self.last_dst: str | None = None  # move_checked가 실제로 놓은 자리(before_place로 바뀔 수 있음)
        self.strip_res = None  # 삼각대로 계산한 파란 보관 띠 칸(chessbot.strip_slots). 있으면 보관 칸은 가르친 자세 대신 이것
        self.look_locator = None  # chess_tidy --look-offset 이면 넣음
        self.look_offsets: dict[str, dict] = {}
        STOP.unlink(missing_ok=True)

    # ---- 로봇 좌표 → 판 좌표계(카메라 투영용)
    def _fit_board_map(self) -> None:
        sq = {k: v for k, v in self.data["squares"].items() if is_square(k) and "tip_mm" in v}
        A = np.array([["abcdefgh".index(k[0]), int(k[1]) - 1, 1.0] for k in sq])
        B = np.array([v["tip_mm"][:2] for v in sq.values()]) / 1000
        self.M, *_ = np.linalg.lstsq(A, B, rcond=None)  # [f, r, 1] → 로봇 xy
        self.board_tip_z = float(np.median([v["tip_mm"][2] for v in sq.values()])) / 1000

    def spot_base(self, name: str) -> np.ndarray:
        """자리의 받침 바닥 중심(판 좌표계 m). 칸이면 칸 중심, 판 밖이면 가르친 손끝 위치에서 계산."""
        if is_square(name):
            f, r = "abcdefgh".index(name[0]), int(name[1]) - 1
            return np.array([(f + 0.5) * V.SQ_U, (r + 0.5) * V.SQ_V, 0.0])
        tip = np.array(self.data["squares"][name]["tip_mm"]) / 1000
        fr = np.linalg.solve(self.M[:2].T, tip[:2] - self.M[2])
        return np.array([(fr[0] + 0.5) * V.SQ_U, (fr[1] + 0.5) * V.SQ_V, tip[2] - self.board_tip_z])

    # ---- 사진
    def snap(self, tag: str, look: bool = True, save: bool = True) -> View:
        if look:
            self.run.go_look()
        time.sleep(0.8)
        for k in range(3):
            rgb = self.cam.grab()
            bv = V.find_board(rgb)
            if bv is not None:
                break
            time.sleep(1.0)
        if save:
            self.n_snap += 1
        stem = self.out_dir / f"{self.n_snap:03d}_{tag}"
        if save:
            cv2.imwrite(str(stem) + "_raw.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if bv is None and not save:
            return None  # 기다리는 중: 손이 판을 가린 것 → 다시 봄
        if bv is None and self.board_empty is not None:
            # 말이 많으면(시작 배치 등) 판 꼭짓점이 가려 못 찾음: 삼각대는 고정이라 빈 판 사진 때 판 위치를 씀
            bv = self.board_empty[1]
            self.log.add(step="snap", warn="삼각대가 판 꼭짓점을 못 찾음 → 빈 판 사진 때 판 위치로 봄")
        if bv is None:
            raise RuntimeError(f"판을 찾지 못함({stem}_raw.png): 사람이나 팔이 판을 가리는지 확인")
        emp = V.warp_to(self.board_empty[0], self.board_empty[1], bv) if self.board_empty else None
        pieces, fg = V.detect(rgb, bv, empty_board=emp)
        pieces = self._merge_wrist(pieces, bv, stem if save else None)
        view = View(rgb, bv, V.camera_pose(bv), pieces, fg)
        if not save:
            return view
        if self.empty_corners is not None and not self._warned_shift:
            shift = float(np.mean(np.linalg.norm(bv.corners - self.empty_corners, axis=-1)))
            if shift > 2.0:
                self._warned_shift = True
                self.log.add(step="snap", warn=f"삼각대/판이 빈 자리 사진 때보다 {shift:.1f} px 움직임: run_task.py empty 다시")
        cv2.imwrite(str(stem) + ".png", cv2.cvtColor(self._draw(view), cv2.COLOR_RGB2BGR))
        return view

    def _merge_wrist(self, pieces: list, bv: V.BoardView, stem) -> list:
        """손목 카메라로 본 칸을 삼각대 결과에 합침(합집합). 두 카메라가 다 본 칸은 손목 색을 씀(위에서 가까이 봄).
        2026-12-04 시험 배치 9개: 삼각대 3/9(한 줄로 선 말 가림, 밝은 칸 위 흰 말), 손목 9/9 헛검출 0."""
        if self.wrist_board is None or self.wrist_empty is None or self.run.where is not None:
            return pieces  # 손목 보정이 없거나 팔이 대기 자세가 아님
        try:
            w = self.wrist.grab()
        except OSError as exc:
            self.log.add(step="snap", warn=f"손목 카메라 오류: {exc}")
            return pieces
        wp, wfg = WB.detect(w, self.wrist_board, self.wrist_empty)
        if self.look_locator is not None:
            # 방법 A: 덩어리마다 받침 위치 → 그 칸(칸 가운데서 벗어난 말도 잡힘), 집을 때 벗어난 만큼 옮김
            found = self.look_locator.find_pieces(w)
            self.look_offsets = {sq: o for sq, o in found.items() if o["ok"]}
            # 칸 가운데 방식으로만 잡힌 칸이 받침으로 찾은 말의 바로 바깥쪽 이웃이면 그 말의 기울어 보인 머리 → 뺌
            dropped = {p.square: h for p in wp if p.square not in found
                       and (h := self.look_locator.leaning_head_of(p.square, found))}
            if dropped and stem is not None:
                self.log.add(step="snap", note="기울어 보인 머리로 보고 뺌", dropped=dropped)
            wp = [p for p in wp if p.square not in dropped]
            have = {p.square for p in wp}  # 두 방식이 다 잡은 칸은 칸 가운데 방식 색(주황 판정이 더 안정)
            for sq, o in found.items():
                if sq not in have:
                    wp.append(WB.WristPiece(sq, o["color"], np.asarray(o["uv"], float), o["area"], 0.0))
        tri = {p.square: p.color for p in pieces}
        wr = {p.square: p.color for p in wp}
        if stem is not None:
            cv2.imwrite(str(stem) + "_wrist.png", cv2.cvtColor(WB.draw(WB.last_aligned, self.wrist_board, wp, wfg), cv2.COLOR_RGB2BGR))
            self.log.add(step="snap", tripod=tri, wrist=wr)
        out = []
        for p in pieces:
            if p.square in wr:
                p.color = wr[p.square]
            out.append(p)
        for q in wp:
            if q.square not in tri:
                out.append(V.PieceSeen(square=q.square, color=q.color, uv=q.uv, foot_xy=bv.to_img(q.uv)[0],
                                       area=0, off_center=0.0))
        return sorted(out, key=lambda p: (p.square[1], p.square[0]))

    def _draw(self, view: View) -> np.ndarray:
        img = V.draw(view.rgb, view.bv, view.pieces, view.fg)
        for name in [HAND, *STORAGE["w"], *STORAGE["b"]]:
            if name in self.data["squares"]:
                x, y = view.pose.project(self.spot_base(name))[0]
                cv2.circle(img, (int(x), int(y)), 2, (0, 255, 255), -1)
        return img

    def see(self, view: View, name: str) -> V.SpotSeen:
        """자리에 기물이 있는지(칸은 판 인식, 판 밖은 원기둥 띠 검사)."""
        if is_square(name):
            p = next((p for p in view.pieces if p.square == name), None)
            return V.SpotSeen(p is not None, p.color if p else None, 0.0, 0.0, 1.0 if p else 0.0)
        s = self.search_spot(view, self.spot_base(name) + SPOT_BIAS)
        if s.present and s.height_mm < MIN_PIECE_H_MM:  # 낮은 얼룩·그림자·조명 변화(2026-12-03 빈 인계 자리 9 mm 오검출)
            return V.SpotSeen(False, None, s.height_mm, s.width_mm, s.fill)
        return s

    def search_spot(self, view: View, base: np.ndarray, reach: float = 0.008, step: float = 0.002) -> V.SpotSeen:
        """판 밖 자리: 로봇 좌표→판 좌표 외삽 오차(약 1 cm)가 있어 주변 ±reach 안에서 가장 잘 채워진 곳을 봅니다.
        reach는 보관 자리 간격(26 mm)의 1/3 아래로 두어 옆 자리 기물을 잡지 않게 합니다."""
        best = None
        offs = np.arange(-reach, reach + 1e-9, step)
        for dx in offs:
            for dy in offs:
                s = V.inspect_spot(view.rgb, view.pose, base + [dx, dy, 0.0], empty=self.empty)
                if best is None or s.fill > best.fill:
                    best = s
        return best

    @staticmethod
    def _bv_from_corners(C: np.ndarray) -> V.BoardView:
        uv = np.array([[u, v] for v in range(1, 8) for u in range(1, 8)], float)
        xy = np.array([C[v - 1, u - 1] for v in range(1, 8) for u in range(1, 8)], float)
        H, _ = cv2.findHomography(uv, xy)
        return V.BoardView(H=H, Hinv=np.linalg.inv(H), corners=C)

    def save_board_empty(self, view: View) -> None:
        """판 위에 기물이 없을 때의 사진을 빈 판 기준으로 저장."""
        cv2.imwrite(str(BOARD_EMPTY_FILE), cv2.cvtColor(view.rgb, cv2.COLOR_RGB2BGR))
        np.save(BOARD_EMPTY_CORNERS, view.bv.corners)
        self.board_empty = (view.rgb, view.bv)
        self.log.add(step="board_empty", saved=str(BOARD_EMPTY_FILE))

    def save_empty(self) -> View:
        """보관·인계 자리를 모두 비운 상태의 기준 사진을 저장."""
        v = self.snap("empty")
        cv2.imwrite(str(EMPTY_FILE), cv2.cvtColor(v.rgb, cv2.COLOR_RGB2BGR))
        np.save(EMPTY_CORNERS, v.bv.corners)
        self.empty, self.empty_corners = v.rgb, v.bv.corners
        return v

    # ---- 손목 카메라로 쥐었는지
    def wrist_held(self, tag: str):
        """집어 든 직후 손목 사진으로 쥐었는지. 손목 카메라·기준 사진이 없으면 None(확인 안 함)."""
        if self.grip_checker is None or not self.grip_checker.ready:
            return None
        time.sleep(0.4)  # 팔이 멈춘 뒤 프레임
        try:
            rgb = self.wrist.grab()
        except OSError as exc:
            self.log.add(step="wrist", warn=f"손목 카메라 오류: {exc}")
            return None
        res = self.grip_checker.check(rgb)
        self.n_snap += 1
        cv2.imwrite(str(self.out_dir / f"{self.n_snap:03d}_wrist_{tag}.png"),
                    cv2.cvtColor(self.grip_checker.draw(rgb, res), cv2.COLOR_RGB2BGR))
        return res

    # ---- 확인하며 옮기기
    def move_checked(self, src: str, dst: str, label: str, before_place=None) -> bool:
        """src → dst. 집은 직후 손목 카메라로 쥐었는지 확인(빈손이면 놓으러 가지 않고 다시 집기),
        놓은 뒤 삼각대 사진으로 dst에 기물이 있는지 확인, 없고 src에 남아 있으면 다시 집기."""
        self.last_dst = None
        for attempt in range(1 + self.max_retry):
            if src in self.look_offsets:
                self.run.preset[src] = tuple(self.look_offsets[src]["dxy"])
            if self._strip(src):
                self.pick_storage(src)
            else:
                self.run.pick(src)
            g = self.wrist_held(f"{label}_{src}_try{attempt}")
            if g is not None:
                self.log.add(step=label, src=src, attempt=attempt, wrist_held=g.held, wrist_score=round(g.score, 3))
                if not g.held:
                    # 빈손: 출발 자리에 말이 남아 있는지 삼각대로 보고, 있으면 다시 집기
                    v = self.snap(f"{label}_{src}_miss{attempt}")
                    if not self.see(v, src).present:
                        self.log.add(step=label, error="손목: 빈손, 출발 자리에도 말이 안 보임(밀었거나 인식 오류)")
                        return False
                    continue
            if before_place is not None:  # 놓기 직전에 자리를 바꿀 수 있음(보관 자리가 실제로 차 있으면 다음 자리)
                nd = before_place(dst)
                if nd is None:
                    self.log.add(step=label, error="놓을 자리가 없음(줄이 가득 참) → 원래 자리에 되돌림")
                    self.run.place(src)
                    self.last_dst = None
                    return False
                dst = nd
            self.last_dst = dst
            if self._strip(dst):
                # 보관 칸: 놓은 뒤 들어 올린 자리에서 손목으로 확인(삼각대는 보관 줄을 잘 못 봄)
                seen = self.place_storage(dst)
                self.log.add(step=label, src=src, dst=dst, attempt=attempt, ok=bool(seen) or seen is None,
                             dst_seen=seen, grip=round(self.run.last_grip, 1))
                if seen or seen is None:
                    return True
                v = self.snap(f"{label}_{dst}_miss{attempt}")
                if not self.see(v, src).present:
                    self.log.add(step=label, error="보관 칸에 안 보이고 출발 자리에도 없음(떨어뜨림?)")
                    return False
                continue
            self.run.place(dst)
            v = self.snap(f"{label}_{dst}_try{attempt}")
            at_dst, at_src = self.see(v, dst), self.see(v, src)
            ok = at_dst.present and not at_src.present
            self.log.add(step=label, src=src, dst=dst, attempt=attempt, ok=ok, dst_seen=at_dst.present,
                         src_left=at_src.present, grip=round(self.run.last_grip, 1),
                         offset_mm=[round(v * 1000, 1) for v in getattr(self.run, "last_offset", (0.0, 0.0))])
            if ok:
                return True
            if at_dst.present:  # 놓긴 했는데 원래 자리도 뭔가 보임(가림 등): 성공으로 보고 넘어감
                return True
            if not at_src.present:
                self.log.add(step=label, error="기물이 출발 자리에도 목표 자리에도 보이지 않음(떨어뜨림?)")
                return False
        return False

    # ---------------------------------------------------------------- 파란 보관 띠(계산 칸)
    def compute_storage(self, view: View) -> bool:
        """삼각대 사진으로 보관 칸 좌표 계산(chessbot.strip_slots). 손목 카메라·맞춤 보정이 있어야 씀."""
        from chessbot import strip_slots as S
        if self.wrist is None or getattr(self.run, "servo", None) is None:
            return False
        taught_px = {s: view.pose.project(self.spot_base(s) + SPOT_BIAS)[0] for s in STORAGE["w"] + STORAGE["b"]
                     if s in self.data["squares"]}
        res = S.compute_slots(view.rgb, view.bv, self.M, taught_px, spot_bias=SPOT_BIAS)
        if "w" not in res:
            self.log.add(step="storage", warn="파란 보관 띠 두 개를 못 찾음 → 가르친 보관 자세로")
            return False
        self.strip_res = res
        # 팔이 닿지 않는 칸(IK 수직 경로 오차 5 mm 넘음, 2026-12-04 sb0)은 X(차 있음 취급)로 두어 건너뜀
        unreach = []
        for c in ("w", "b"):
            for k, name in enumerate(STORAGE[c]):
                base, dxy, target = S.slot_target(name, res, self.data)
                zoff = S.storage_z(self.run.pl, target, name) - float(self.run.pl.tip(base)[0][2])
                _, worst = self.run.pl.vertical_path(base, 0.0, self.run.lift_of(base), step=0.004, dxy=dxy,
                                                     grasp_dz=zoff)
                if worst > 0.005 and self.state[c][k] is None:
                    self.state[c][k] = "X"
                    unreach.append(name)
        save_state(self.state)
        self.log.add(step="storage", note="파란 띠 칸 좌표 계산", unreachable=unreach)
        return True

    def _strip(self, name: str) -> bool:
        return self.strip_res is not None and name[:2] in ("sw", "sb")

    def _goto_slot(self, name: str) -> str:
        from chessbot import strip_slots as S
        base, _, _ = S.set_slot(self.run, name, self.strip_res, self.data)
        return base

    def _reset_offsets(self) -> None:
        self.run.dxy, self.run.zoff = (0.0, 0.0), 0.0

    def _strip_occupied(self, name: str, base: str) -> bool | None:
        """지금 손이 base 칸 위(들기 높이)에 있을 때 그 칸에 말이 있는지(파란 띠 손목 분석)."""
        from chessbot import strip_servo as SS
        occ, how = SS.occupied(self.run, base, None, self.wrist, self.run.servo, tag=name)
        self.log.add(step="slot_check", spot=name, occupied=occ, how=how)
        return occ

    def pick_storage(self, name: str) -> float:
        """보관 칸 말 집기: 계산 칸 위 → 손목으로 말 가운데에 맞춤 → 집기."""
        from chessbot import strip_servo as SS
        base = self._goto_slot(name)
        self.run.go_hover(base)
        self.run.grip(getattr(self.run.a, "open_offboard", self.run.a.open), 0.4)
        aligned = SS.align(self.run, base, self.wrist, self.run.servo, "pick", tag=name,
                           log=lambda m: self.log.add(step="align", msg=m.strip()))
        self.run.preset[base] = aligned
        self.run.skip_servo_once = True  # 띠 맞춤을 이미 함
        g = self.run.pick(base)
        self._reset_offsets()
        return g

    def place_storage(self, name: str) -> bool | None:
        """보관 칸에 놓기(계산 칸·높이) → 들어 올린 자리에서 손목으로 놓였는지."""
        base = self._goto_slot(name)
        self.run.place(base)
        seen = self._strip_occupied(name, base)
        self._reset_offsets()
        return seen

    def confirm_slot_strip(self, color: str, dst: str, fill_gaps: bool) -> str | None:
        """말을 든 채 계산 칸 위에 와서 손목으로 비었는지 보고, 차 있으면 기록을 고치고 다음 칸으로."""
        spot = dst
        while True:
            base = self._goto_slot(spot)
            self.run.go_hover(base)
            occ = self._strip_occupied(spot, base)
            if not occ:
                return spot
            k = STORAGE[color].index(spot)
            self.state[color][k] = "?"
            save_state(self.state)
            nk = next_free(self.state, color, fill_gaps=fill_gaps)
            if nk is None:
                self._reset_offsets()
                return None
            spot = STORAGE[color][nk]

    def slot_seen_occupied(self, spot: str) -> bool | None:
        """손목 카메라로 보관 자리가 차 있는지(chessbot.hover_servo.occupied). 손목·보정 없으면 None(기록을 믿음)."""
        servo = getattr(self.run, "servo", None)
        if servo is None or self.wrist is None:
            return None
        occ, frac = servo.occupied(self.run, spot, self.wrist)
        self.log.add(step="slot_check", spot=spot, occupied=occ, frac=round(frac, 3))
        return occ

    def confirm_slot(self, color: str, dst: str, fill_gaps: bool) -> str | None:
        """말을 든 채 dst(보관 자리) 위에 와서 손목으로 비었는지 보고, 차 있으면 기록을 고치고 다음 빈 자리로.
        비었거나 판단 못 하면 그 자리, 줄이 다 차면 None. (놓으러 가는 길에 보므로 따로 확인하러 가지 않음)"""
        spot = dst
        while True:
            servo = getattr(self.run, "servo", None)
            if servo is None or self.wrist is None:
                return spot
            occ, frac = servo.occupied(self.run, spot, self.wrist, open_grip=False)
            self.log.add(step="slot_check", spot=spot, occupied=occ, frac=round(frac, 3), holding=True)
            if not occ:
                return spot
            k = STORAGE[color].index(spot)
            self.state[color][k] = "?"
            save_state(self.state)
            nk = next_free(self.state, color, fill_gaps=fill_gaps)
            if nk is None:
                return None
            spot = STORAGE[color][nk]

    def pick_free_slot(self, color: str, fill_gaps: bool) -> int | None:
        """기록상 다음 빈 자리부터, 손목으로 보고 실제로 차 있으면 기록을 고치고 다음 자리로(2026-12-04: 기록과 실제가 달랐음)."""
        while True:
            k = next_free(self.state, color, fill_gaps=fill_gaps)
            if k is None:
                return None
            occ = self.slot_seen_occupied(STORAGE[color][k])
            if not occ:  # 비었거나 판단 못 함(기록을 믿음)
                return k
            self.state[color][k] = "?"
            save_state(self.state)
            self.log.add(step="slot_check", note=f"{STORAGE[color][k]}가 실제로 차 있어 다음 자리로")

    def scan_storage(self, colors=("w", "b")) -> dict:
        """보관 줄 전체를 손목으로 훑어 기록을 실제대로(판단 못 한 자리는 기록 그대로)."""
        for c in colors:
            for k, spot in enumerate(STORAGE[c]):
                if not self.run.pl.has(spot):
                    continue
                occ = self.slot_seen_occupied(spot)
                if occ is not None:
                    self.state[c][k] = "?" if occ else None
        save_state(self.state)
        return self.state

    def stop_requested(self) -> bool:
        return STOP.exists()

    # ================================================================== 태스크 1: sort
    def task_sort(self, count: int, wait_s: float = 120.0) -> dict:
        v0 = self.snap("start")
        self.compute_storage(v0)
        board0 = v0.on_board()
        order: dict[str, list[str]] = {"w": [], "b": []}
        results = []
        for i in range(count):
            if self.stop_requested():
                break
            print(f"\n[sort {i + 1}/{count}] 인계 자리(hand)에 기물을 놓아 주세요...", flush=True)
            t_wait = time.monotonic()
            seen = None
            first = True
            while time.monotonic() - t_wait < wait_s and not self.stop_requested():
                v = self.snap("wait", look=first, save=False)
                first = False
                s = self.see(v, HAND) if v is not None else None
                if s is not None and s.present:
                    time.sleep(1.5)  # 손이 빠질 때까지
                    v = self.snap("handed", look=False)
                    s = self.see(v, HAND)
                    if s.present:
                        seen = s
                        break
                time.sleep(0.5)
            if seen is None:
                self.log.add(step="sort", error="인계 기물을 기다리다 시간 초과")
                break
            k = next_free(self.state, seen.color)
            if k is None:
                self.log.add(step="sort", error=f"{seen.color} 보관 줄이 가득 참")
                break
            col = seen.color
            chk = self.confirm_slot_strip if self.strip_res is not None else self.confirm_slot
            ok = self.move_checked(HAND, STORAGE[col][k], f"sort{i + 1}",
                                   before_place=lambda d, col=col, chk=chk: chk(col, d, fill_gaps=False))
            if self.last_dst is not None:
                k = STORAGE[col].index(self.last_dst)
            dst = STORAGE[col][k]
            if ok:
                self.state[seen.color][k] = "?"
                save_state(self.state)
                order[seen.color].append(dst)
            results.append({"i": i + 1, "color": seen.color, "dst": dst, "ok": ok,
                            "height_mm": round(seen.height_mm, 1)})
        v1 = self.snap("end")
        # 잡힌 기물은 판에서 빠지므로, 판에 남은 기물이 원래 자리·색 그대로인지만 봄(새로 생기거나 옮겨진 기물 없음)
        after = v1.on_board()
        board_same = all(board0.get(sq) == c for sq, c in after.items())
        ok_all = bool(results) and all(r["ok"] for r in results) and board_same
        summary = {"task": "sort", "success": ok_all, "handed": len(results),
                   "placed_ok": sum(r["ok"] for r in results), "board_unchanged": board_same,
                   "board_before": board0, "board_after": v1.on_board(), "results": results}
        self.log.save(summary=summary)
        return summary

    # ================================================================== 태스크 2: clear
    def task_clear(self, wait_enter: bool = True, from_zero: bool = False, max_rounds: int = 6) -> dict:
        """from_zero: 보관 줄을 사람이 비웠다고 보고 기록을 지운 뒤 색마다 0번부터 15번까지 차례로 놓음."""
        if wait_enter:
            input("\n'게임 끝' 입력: Enter를 누르면 판 정리를 시작합니다 ")
        if from_zero:
            self.state = {"w": [None] * N_SLOTS, "b": [None] * N_SLOTS}
            save_state(self.state)
            self.log.add(step="clear", note="보관 줄 기록 비움: 0번부터 놓음")
        v0 = self.snap("start")
        self.compute_storage(v0)
        before = {c: list(self.state[c]) for c in ("w", "b")}
        pieces = v0.on_board()
        results = []
        failed: set[str] = set()  # 옮기다 실패한 칸: 다음 번 사진에서 또 보여도 다시 하지 않음(같은 실패 반복 방지)
        full = False
        # 한 줄로 선 말은 삼각대에서 겹쳐 하나로 보임(2026-12-03 a1~a4 흰 말 4개 → a1 하나).
        # 그래서 보인 말을 다 치운 뒤 다시 찍고, 새로 보이는 말이 없을 때까지 되풀이
        v = v0
        for rnd in range(max_rounds):
            seen = {sq: c for sq, c in v.on_board().items() if sq not in failed}
            self.log.add(step="clear", round=rnd, board=seen)
            if not seen:
                break
            # 로봇에서 가까운 줄(랭크 작은 쪽)부터: 팔이 다른 기물 위로 덜 지나감
            todo = sorted(seen.items(), key=lambda kv: (int(kv[0][1]), kv[0][0]))
            for sq, color in todo:
                if self.stop_requested():
                    break
                k = next_free(self.state, color, fill_gaps=True)
                if k is None:
                    self.log.add(step="clear", error=f"{color} 보관 줄이 가득 참")
                    full = True
                    break
                chk = self.confirm_slot_strip if self.strip_res is not None else self.confirm_slot
                ok = self.move_checked(sq, STORAGE[color][k], f"clear_{sq}",
                                       before_place=lambda d, col=color, chk=chk: chk(col, d, fill_gaps=True))
                if self.last_dst is not None:
                    k = STORAGE[color].index(self.last_dst)
                dst = STORAGE[color][k]
                if ok:
                    self.state[color][k] = "?"
                    save_state(self.state)
                else:
                    failed.add(sq)
                results.append({"src": sq, "color": color, "dst": dst, "ok": ok, "round": rnd})
            if full or self.stop_requested():
                break
            v = self.snap(f"round{rnd + 1}")
        v1 = self.snap("end")
        left = v1.on_board()
        # 빈 판 사진은 자동으로 찍지 않음: 인식이 못 본 말(밝은 칸 위 흰 폰)이 남아 있어도 '빈 판'으로 저장돼
        # 그 말이 이후 계속 안 보이게 됨(2026-12-03 e2 흰 폰). 판이 빈 것을 사람이 확인하고 chess_tidy 'e'로 찍음.
        kept = all(self.state[c][i] == before[c][i] for c in ("w", "b") for i in range(N_SLOTS) if before[c][i])
        ok_all = not left and all(r["ok"] for r in results) and kept
        summary = {"task": "clear", "success": ok_all, "pieces": len(results), "moved_ok": sum(r["ok"] for r in results),
                   "board_left": left, "storage_kept": kept, "results": results}
        self.log.save(summary=summary)
        return summary

    # ================================================================== 태스크 3: setup
    def measure_hand(self, n: int = 3) -> tuple[V.SpotSeen, list[V.SpotSeen]]:
        ss = []
        for j in range(n):
            v = self.snap(f"measure{j}", look=(j == 0))
            ss.append(self.see(v, HAND))
        ok = [s for s in ss if s.present]
        if not ok:
            return ss[-1], ss
        h = float(np.median([s.height_mm for s in ok]))
        w = float(np.median([s.width_mm for s in ok]))
        col = max(("w", "b"), key=lambda c: sum(s.color == c for s in ok))
        return V.SpotSeen(True, col, h, w, float(np.median([s.fill for s in ok]))), ss

    def classify(self, color: str, h: float, w: float, remaining: dict[str, int]) -> tuple[str | None, list]:
        """종류별 보정값과의 거리(높이 위주). 남은 개수가 0인 종류는 뺌."""
        table = self.kinds.get(color) or self.kinds.get("any") or {}
        cands = []
        for k, ref in table.items():
            if remaining.get(k, 0) <= 0:
                continue
            dh = (h - ref["h"]) / max(1.5, ref.get("h_sd", 1.5))
            dw = (w - ref["w"]) / max(1.5, ref.get("w_sd", 1.5))
            cands.append((float(np.hypot(dh, 0.5 * dw)), k))
        cands.sort()
        if not cands or cands[0][0] > 4.0:  # 보정한 어느 종류와도 멀면(보정 안 한 종류) 억지로 고르지 않음
            return None, cands
        return cands[0][1], cands

    kind_mode = "vlm"  # "vlm" = 사진을 Claude에 보여 주고 종류를 물음(chessbot.vlm_kind), "height" = 키·굵기 보정값과 비교

    def classify_vlm(self, color: str, remaining: dict[str, int], slot: str) -> tuple[V.SpotSeen, str | None]:
        """인계 자리 말을 삼각대로 찍어 잘라 Claude에 종류를 물음. 남은 개수가 0인 종류가 나오면 남은 종류를 알려 주고
        한 번 더 물음(2026-12-04: 키·굵기로는 흰 말 높이가 배경 때문에 잘 안 재지고 나이트·비숍 구분이 어려움)."""
        from chessbot import vlm_kind as VK
        v = self.snap(f"vlm_{slot}")
        s = self.see(v, HAND)
        crop = VK.crop_around(v.rgb, v.pose, self.spot_base(HAND) + SPOT_BIAS)
        cv2.imwrite(str(self.out_dir / f"{self.n_snap:03d}_vlm_{slot}_crop.png"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        left = [k for k in KINDS if remaining.get(k, 0) > 0]
        label = ["side view from a fixed camera ~60 cm away (upscaled crop, blurry)"]
        t0 = time.monotonic()
        try:
            g = VK.classify([crop], label)
            if g.kind is not None and g.kind not in left and left:
                g2 = VK.classify([crop], label, extra=(
                    "Note: all pieces of type " + ", ".join(k for k in KINDS if k not in left)
                    + " are already placed, so this piece should be one of: " + ", ".join(left) + "."))
                self.log.add(step="setup_vlm", slot=slot, first=g.kind, retry=g2.kind)
                g = g2
        except Exception as exc:  # 인터넷·인증 오류 등: 이 말은 판별 실패로
            self.log.add(step="setup_vlm", slot=slot, error=str(exc)[:200])
            return s, None
        # 확신 낮음 = 말이 잘 안 보임(2026-12-04 빈 인계 자리에 P low로 답함) → 판별 실패로 보고 원래 자리로
        kind = g.kind if (g.kind in left and g.confidence != "low") else None
        self.log.add(step="setup_vlm", slot=slot, kind=g.kind, color=g.color, confidence=g.confidence,
                     reason=g.reason[:160], secs=round(time.monotonic() - t0, 1), used=kind)
        if g.color and g.color != color:
            self.log.add(step="setup", warn=f"{slot}: 기록 색 {color}, VLM이 본 색 {g.color}")
        return s, kind

    def task_setup(self, colors=("w", "b"), max_pieces: int | None = None) -> dict:
        if self.kind_mode == "height" and not self.kinds:
            raise SystemExit(f"종류 보정값이 없습니다({KINDS_FILE}): python scripts/run_task.py calibrate <종류> --color <w|b>")
        v0 = self.snap("start")
        self.compute_storage(v0)
        if v0.on_board():
            self.log.add(step="setup", warn=f"판 위에 기물이 있음: {v0.on_board()}")
        targets = {c: start_squares(c) for c in colors}
        remaining = {c: {k: len(v) for k, v in targets[c].items()} for c in colors}
        occupied_sq = set(v0.on_board())
        results = []
        n = 0
        for c in colors:
            # 보관 줄 바깥쪽(카메라 쪽, 큰 번호)부터: 앞 기물을 먼저 치움
            for k in reversed(range(N_SLOTS)):
                if self.state[c][k] is None:
                    continue
                if self.stop_requested() or (max_pieces and n >= max_pieces):
                    break
                n += 1
                slot = STORAGE[c][k]
                if not self.move_checked(slot, HAND, f"setup_inspect_{slot}"):
                    results.append({"slot": slot, "ok": False, "why": "인계 자리로 못 옮김"})
                    continue
                self.state[c][k] = None
                save_state(self.state)
                if self.kind_mode == "vlm":
                    m, kind = self.classify_vlm(c, remaining[c], slot)
                else:
                    m, raw = self.measure_hand()
                    kind, cands = self.classify(m.color or c, m.height_mm, m.width_mm, remaining[c])
                    self.log.add(step="setup_measure", slot=slot, color=m.color, h=round(m.height_mm, 1),
                                 w=round(m.width_mm, 1), kind=kind, cands=[(round(d, 2), k_) for d, k_ in cands[:3]])
                if m.color and m.color != c:
                    self.log.add(step="setup", warn=f"{slot}의 색이 기록({c})과 다르게 보임({m.color}): 기록 색으로 진행")
                dst = None if kind is None else next((s_ for s_ in targets[c][kind] if s_ not in occupied_sq), None)
                if kind is None or dst is None:
                    # 판별 실패이거나 그 종류의 시작 칸이 다 찼으면(판 위에 말이 남음) 원래 자리로 되돌림
                    self.move_checked(HAND, slot, f"setup_back_{slot}")
                    self.state[c][k] = "?"
                    save_state(self.state)
                    results.append({"slot": slot, "ok": False, "why": "종류 판별 실패/자리 없음"})
                    continue
                ok = self.move_checked(HAND, dst, f"setup_{kind}")
                if ok:
                    occupied_sq.add(dst)
                    remaining[c][kind] -= 1
                results.append({"slot": slot, "color": c, "kind": kind, "dst": dst, "ok": ok,
                                "h": round(m.height_mm, 1), "w": round(m.width_mm, 1)})
        v1 = self.snap("end")
        final = v1.on_board()
        placed = [r for r in results if r.get("ok")]
        color_ok = all(final.get(r["dst"]) == r["color"] for r in placed)
        ok_all = bool(results) and all(r.get("ok") for r in results) and color_ok
        summary = {"task": "setup", "success": ok_all, "pieces": len(results), "placed_ok": len(placed),
                   "colors_on_targets_ok": color_ok, "board_after": final, "results": results,
                   "note": "종류 정답 여부는 사람이 사진으로 확인(로봇은 VLM 또는 측정 높이로 판별)"}
        self.log.save(summary=summary)
        return summary
