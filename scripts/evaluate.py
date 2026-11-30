"""여러 seed로 태스크를 돌려 성공률을 잽니다(seed마다 프로세스 하나, 병렬).

    python scripts/evaluate.py --task sort --seeds 0-19
    python scripts/evaluate.py --task setup --seeds 0-9 --cameras        # 카메라 기반 인식
    python scripts/evaluate.py --task clear --seeds 0-19 --v1            # 초안 계획(v1) 정책
    python scripts/evaluate.py --task setup --seeds 0-4 --setup-kinds K,Q,R,N,B,P   # 일부 기물만(빠른 확인)

결과: outputs/eval_<task>_<state|camera>_<v1|v2>_<seeds>.json (에피소드별 결과 + 요약)
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_seeds(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _one(args) -> dict:
    task, seed, cameras, v1, kinds, max_time = args
    import chessbot  # noqa: F401  (환경 등록)
    from chessbot.env import ChessConfig
    from chessbot.policy import PolicyParams, v1_params
    from chessbot.rollout import run_episode

    kw = {"setup_kinds": tuple(kinds.split(","))} if kinds else {}
    cfg = ChessConfig(task=task, cameras=cameras, **kw)
    r = run_episode(cfg, seed, v1_params() if v1 else PolicyParams(), max_time=max_time)
    r["info"] = {k: v for k, v in r["info"].items() if not isinstance(v, (bytes,))}
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("sort", "clear", "setup"), required=True)
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--cameras", action="store_true", help="상공 카메라 인식으로 실행(기본은 상태 기반)")
    ap.add_argument("--v1", action="store_true", help="초안 계획 정책(v1)")
    ap.add_argument("--setup-kinds", default="", help="setup에서 한 색당 배치할 종류(쉼표). 비우면 16개 전부")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max-time", type=float, default=900.0, help="에피소드 최대 시뮬레이션 시간(s)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    seeds = parse_seeds(a.seeds)
    jobs = [(a.task, s, a.cameras, a.v1, a.setup_kinds, a.max_time) for s in seeds]
    with ProcessPoolExecutor(min(a.workers, len(jobs))) as ex:
        results = list(ex.map(_one, jobs))
    from chessbot.rollout import summarize
    summ = summarize(results)
    for r in results:
        fails = [x for x in r["log"] if x.get("result") != "ok"]
        print(f"seed {r['seed']:3d} success={r['success']!s:5} ok {r['n_ok']}/{r['n_target']} fallen {r['n_fallen']} "
              f"dropped {r['n_dropped']} sim {r['sim_time']}s wall {r['wall_time']}s  non-ok actions {fails[:4]}")
    print("SUMMARY", json.dumps(summ))
    tag = f"{a.task}_{'camera' if a.cameras else 'state'}_{'v1' if a.v1 else 'v2'}_{a.seeds}"
    if a.setup_kinds:
        tag += "_" + a.setup_kinds.replace(",", "")
    out = Path(a.out) if a.out else ROOT / "outputs" / f"eval_{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(a), "summary": summ, "episodes": results}, indent=1, default=str,
                              ensure_ascii=False))
    print("saved", out)


if __name__ == "__main__":
    main()
