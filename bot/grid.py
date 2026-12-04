#!/usr/bin/env python3
"""Grid search over iron valuation x copied tactics, scored in the simulator.

Unlike tune.py (one parameter at a time), this tries every combination, so
interactions such as "high iron value + decay" are covered. Split the grid
across machines with --part/--parts and merge the JSON lines afterwards.

    python3 grid.py --part 0 --parts 2 --out grid_0.jsonl   # first half
    python3 grid.py --part 1 --parts 2 --out grid_1.jsonl   # second half
    python3 grid.py --show grid_0.jsonl grid_1.jsonl        # merged ranking
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
IRON_VALUES = (1.2, 2.0, 3.0, 4.0)
IRON_DECAYS = (0.0, 0.003, 0.006, 0.012)
TACTICS = {
    "off": {"BUY_IRON_UNTIL": 0, "TARGET_WORKERS": 0, "build.center": 0.0, "MAX_BASES": 4},
    "on": {"BUY_IRON_UNTIL": 150, "TARGET_WORKERS": 5, "build.center": 2.0, "MAX_BASES": 5},
}


def configs() -> list[dict]:
    return [
        {"name": f"value={v} decay={d} tactics={t}", "IRON_VALUE": v, "IRON_DECAY": d, **TACTICS[t]}
        for v, d, t in itertools.product(IRON_VALUES, IRON_DECAYS, TACTICS)
    ]


def show(paths: list[str]) -> None:
    rows = [json.loads(line) for p in paths for line in open(p) if line.strip()]
    rows.sort(key=lambda r: -r["gold"])
    print(f"{'config':44s}{'gold':>8s}{'place':>7s}")
    for r in rows:
        print(f"{r['name']:44s}{r['gold']:>8.1f}{r['place']:>7.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--opponents", default="mixed")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--out", default="grid.jsonl")
    parser.add_argument("--show", nargs="+", metavar="JSONL", help="print the merged ranking and exit")
    args = parser.parse_args()
    if args.show:
        show(args.show)
        return

    sys.path.insert(0, HERE)
    import tune

    base = tune.parameters()
    mine = configs()[args.part::args.parts]
    seeds = list(range(1, args.seeds + 1))
    print(f"{len(mine)} configs x {len(seeds)} games vs {args.opponents} on {args.workers} workers", flush=True)
    with ProcessPoolExecutor(args.workers) as pool, open(args.out, "a") as out:
        for cfg in mine:
            start = time.time()
            params = {**base, **{k: v for k, v in cfg.items() if k != "name"}}
            results = list(pool.map(tune.run_game_full, [(s, params, 16, args.opponents) for s in seeds]))
            row = {
                "name": cfg["name"],
                "gold": sum(g for g, _ in results) / len(results),
                "place": sum(p for _, p in results) / len(results),
                "golds": [g for g, _ in results],
            }
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"{cfg['name']:44s} gold {row['gold']:6.1f}  place {row['place']:.2f}  "
                  f"({time.time() - start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
