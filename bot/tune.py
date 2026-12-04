#!/usr/bin/env python3
"""Automatic tuner for the weights and rules in strategy.py.

Coordinate descent: parameters are tuned one at a time, keeping the others
fixed. For each parameter it runs an exponential (galloping) search:

    try v + s, v + 2s, v + 4s, ...   while the average gold keeps improving
    otherwise try v - s, v - 2s, ... in the other direction
    then bisect between the best value and its neighbours a few times

s starts at half the current value (or 0.05 for weights at zero, 1 for
integers), so the search finds the right scale whatever it is. A change is
only kept when it beats the current best by --min-gain kg, to avoid chasing
noise. Each score is the average banked gold over the same training seeds;
at the end, defaults and tuned values are compared on separate validation
seeds so you can see whether the gain generalises.

Results go to tuned_params.json, which strategy.py loads automatically
(set LPC_NO_TUNED=1 to ignore it).

    python3 tune.py                          # tune everything, 2 passes
    python3 tune.py --only mine. --passes 1  # just the mine weights
    python3 tune.py --fresh                  # start from strategy.py's defaults
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT = os.path.join(HERE, "tuned_params.json")

# Tunable rules in strategy.py and their minimum values. Game constants
# (BASE_COST, OBSTACLE_COST) are deliberately left out.
RULES = {
    "MAX_WORKERS": 1,
    "MAX_BASES": 1,
    "BASE_MIN_RETURN": 1,
    "IRON_VALUE": 0.0,
    "IRON_DECAY": 0.0,
    "IRON_VALUE_MIN": 0.0,
    "TRADE_IRON_VALUE": 0.0,
    "ENDGAME_MARGIN": 0,
    "MIN_EXPLORE_TURNS": 0,
    "EXPLORE_REGION": 1,
    "EXPLORE_OPTIONS": 1,
    "MIN_SHARE": 1,
    "BUY_IRON_UNTIL": 0,
    "TARGET_WORKERS": 0,
    "MAX_GOLD_TRADES": 0,
    "BUY_IRON_FOR_BASES": 0,
    "BASE_MIN_RETURN_CENTER": 0,
    "IRON_MINING_SCALE": 0.0,
}
ZERO_WEIGHT_STEP = 0.05
# First step for parameters whose useful scale is far from ZERO_WEIGHT_STEP.
FIRST_STEP = {
    "IRON_DECAY": 0.002,   # per turn: 0.002 halves iron's worth by turn 500
}


def parameters() -> dict[str, float]:
    """Current value of every tunable parameter, as `task.feature` or RULE names."""
    import strategy

    params: dict[str, float] = {}
    for task, weights in strategy.WEIGHTS.items():
        for feature in sorted(set(weights) | {"bias"}):
            params[f"{task}.{feature}"] = float(weights.get(feature, 0.0))
    for name in RULES:
        params[name] = getattr(strategy, name)
    return params


def apply(params: dict[str, float]) -> None:
    import strategy

    for name, value in params.items():
        if "." in name:
            task, feature = name.split(".", 1)
            strategy.WEIGHTS[task][feature] = value
        else:
            setattr(strategy, name, value)


def run_game_full(job: tuple) -> tuple[int, int]:
    """Like run_game, but returns (gold, place)."""
    import sim
    import strategy

    seed, params, teams, opponents = job
    apply(params)
    gold, place, _ = sim.play(seed, teams, opponents, False, strategy)
    return gold, place


def run_game(job: tuple) -> int:
    """Play one simulated match in a worker process and return our banked gold."""
    import sim
    import strategy

    seed, params, teams, opponents = job
    apply(params)
    gold, _, _ = sim.play(seed, teams, opponents, False, strategy)
    return gold


class Evaluator:
    """Average gold of a parameter set over fixed seeds, run in parallel and cached."""

    def __init__(self, pool: ProcessPoolExecutor, seeds: list[int], teams: int, opponents: str) -> None:
        self.pool = pool
        self.seeds = seeds
        self.teams = teams
        self.opponents = opponents
        self.cache: dict[tuple, float] = {}
        self.runs = 0

    def score(self, params: dict[str, float]) -> float:
        key = tuple(sorted(params.items()))
        if key not in self.cache:
            jobs = [(seed, params, self.teams, self.opponents) for seed in self.seeds]
            golds = list(self.pool.map(run_game, jobs))
            self.cache[key] = sum(golds) / len(golds)
            self.runs += 1
        return self.cache[key]


class Tuner:
    def __init__(self, ev: Evaluator, params: dict[str, float], min_gain: float, refine: int,
                 max_runs: int) -> None:
        self.ev = ev
        self.params = dict(params)
        self.best = ev.score(self.params)
        self.min_gain = min_gain
        self.refine = refine
        self.max_runs = max_runs
        self.started = time.time()

    def out_of_budget(self) -> bool:
        return self.max_runs > 0 and self.ev.runs >= self.max_runs

    def clamp(self, name: str, value: float) -> float:
        if isinstance(self.params[name], int):
            value = int(round(value))
        if name in RULES:
            value = max(RULES[name], value)
        return value

    def score(self, name: str, value: float, ref: float) -> float:
        """Score `name = value`; `ref` is the best score so far in this search."""
        s = self.ev.score({**self.params, name: value})
        mark = "  better" if s > ref + self.min_gain else ""
        print(f"    {name} = {fmt(value)}: {s:.1f} ({s - self.best:+.1f}){mark}", flush=True)
        return s

    def tune(self, name: str) -> bool:
        """Exponential search on one parameter. Returns True if it changed."""
        v0 = self.params[name]
        if isinstance(v0, int):
            step = 1
        else:
            step = FIRST_STEP.get(name) or (abs(v0) / 2 if v0 else ZERO_WEIGHT_STEP)
        print(f"  {name} (now {fmt(v0)}, best {self.best:.1f})", flush=True)

        for direction in (1, -1):
            best_v, best_s = v0, self.best
            behind = v0          # best value before the last improvement
            failed = None        # first value past the best that did not improve
            s_step = step
            while not self.out_of_budget():
                v = self.clamp(name, best_v + direction * s_step)
                if v == best_v:
                    break        # hit the lower bound
                s = self.score(name, v, best_s)
                if s > best_s + self.min_gain:
                    behind, best_v, best_s = best_v, v, s
                    s_step *= 2
                else:
                    failed = v
                    break
            if best_v != v0:
                lo, hi = sorted((behind, failed if failed is not None else best_v))
                best_v, best_s = self.bisect(name, lo, best_v, hi, best_s)
                self.params[name] = best_v
                self.best = best_s
                return True
        return False

    def bisect(self, name: str, lo: float, best_v: float, hi: float, best_s: float) -> tuple[float, float]:
        """Narrow in on the best value between its untried neighbours."""
        for _ in range(self.refine):
            moved = False
            for mid in ((lo + best_v) / 2, (best_v + hi) / 2):
                mid = self.clamp(name, mid)
                if mid in (lo, best_v, hi) or self.out_of_budget():
                    continue
                s = self.score(name, mid, best_s)
                if s > best_s + self.min_gain:
                    if mid < best_v:
                        hi = best_v
                    else:
                        lo = best_v
                    best_v, best_s = mid, s
                    moved = True
                    break
                if mid < best_v:
                    lo = mid
                else:
                    hi = mid
            if not moved and lo == hi:
                break
        return best_v, best_s


def fmt(value: float) -> str:
    return str(value) if isinstance(value, int) else f"{value:.4g}"


def save(params: dict[str, float]) -> None:
    with open(OUTPUT, "w") as f:
        json.dump(params, f, indent=2, sort_keys=True)
        f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=24, help="training games per evaluation")
    parser.add_argument("--validation-seeds", type=int, default=24, help="held-out games for the final check")
    parser.add_argument("--teams", type=int, default=16)
    parser.add_argument("--opponents", choices=("novice", "self", "prospector", "mixed"), default="novice")
    parser.add_argument("--passes", type=int, default=2, help="sweeps over all parameters")
    parser.add_argument("--min-gain", type=float, default=3.0, help="kg of average gold a change must add")
    parser.add_argument("--refine", type=int, default=2, help="bisection rounds after the exponential search")
    parser.add_argument("--only", default="", help="only tune parameters starting with one of these comma-separated prefixes")
    parser.add_argument("--max-runs", type=int, default=0, help="stop after this many evaluations (0 = no limit)")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--fresh", action="store_true", help="ignore tuned_params.json and start from defaults")
    args = parser.parse_args()

    if args.fresh:
        os.environ["LPC_NO_TUNED"] = "1"   # inherited by the worker processes
    sys.path.insert(0, HERE)
    baseline = parameters()
    prefixes = args.only.split(",")
    names = [n for n in baseline if any(n.startswith(p) for p in prefixes)]
    if not names:
        raise SystemExit(f"no parameter starts with {args.only!r}")

    train = list(range(1, args.seeds + 1))
    validation = list(range(1001, 1001 + args.validation_seeds))
    with ProcessPoolExecutor(args.workers) as pool:
        ev = Evaluator(pool, train, args.teams, args.opponents)
        tuner = Tuner(ev, baseline, args.min_gain, args.refine, args.max_runs)
        print(f"Tuning {len(names)} parameters on {len(train)} seeds; starting score {tuner.best:.1f}", flush=True)

        for n in range(1, args.passes + 1):
            print(f"Pass {n}", flush=True)
            changed = False
            for name in names:
                if tuner.out_of_budget():
                    break
                if tuner.tune(name):
                    changed = True
                    save(tuner.params)
                    print(f"  -> {name} = {fmt(tuner.params[name])}, best {tuner.best:.1f}", flush=True)
            if not changed or tuner.out_of_budget():
                break

        val = Evaluator(pool, validation, args.teams, args.opponents)
        before, after = val.score(baseline), val.score(tuner.params)

    minutes = (time.time() - tuner.started) / 60
    print(f"\nDone: {ev.runs} evaluations in {minutes:.1f} min")
    print(f"Training seeds:   {ev.score(baseline):.1f} -> {tuner.best:.1f}")
    print(f"Validation seeds: {before:.1f} -> {after:.1f}")
    changes = [n for n in baseline if baseline[n] != tuner.params[n]]
    for name in changes:
        print(f"  {name}: {fmt(baseline[name])} -> {fmt(tuner.params[name])}")
    if changes:
        save(tuner.params)
        print(f"Saved to {OUTPUT}")
        if after < before:
            print("Warning: worse on validation seeds, so the gain may be overfitting. "
                  "Delete tuned_params.json to go back to the defaults.")
    else:
        print("No parameter changed.")


if __name__ == "__main__":
    main()
