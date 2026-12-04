#!/usr/bin/env python3
"""Genetic algorithm over strategy.py's weights and rules, by self-play in the simulator.

Each generation, 16 agents (parameter sets) play the same simulated 16-team
matches against each other, with seats shuffled per match. Agents are ranked
by average placement (ties: average gold) over --matches games. The top 2
survive unchanged and the other 14 slots are refilled with mutants of them
(7 each). The best agent of every generation is saved to its own file, which
can be used directly as tuned_params.json.

Generation 0 is the current strategy (strategy.py + tuned_params.json) plus
15 mutants of it. Mutation nudges every parameter a little: decimals are
multiplied by exp(N(0, sigma)), whole numbers move by about sigma x their
size, zero-valued weights occasionally become small non-zero values, and
0/1 switches occasionally flip.

    python3 ga.py --generations 30 --out ga_runs/run1
    python3 ga.py --out ga_runs/run1 --resume      # continue after an interruption
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
STRATEGY_PATH = os.path.join(HERE, "strategy.py")
sys.path.insert(0, HERE)

import tune  # noqa: E402

POPULATION = 16
SURVIVORS = 2
FROZEN = {"deposit.urgent"}          # safety valve for the endgame, not a preference
FLAGS = {"BUY_IRON_FOR_BASES"}       # 0/1 switches
FLAG_FLIP = 0.1
ZERO_RATE = 0.2                      # chance a zero-valued decimal starts moving
INT_NUDGE = 0.3                      # chance a whole number moves at least one step


def mutate(params: dict, rng: random.Random, sigma: float) -> dict:
    child = dict(params)
    for name, value in params.items():
        if name in FROZEN:
            continue
        if name in FLAGS:
            if rng.random() < FLAG_FLIP:
                child[name] = 1 - int(value)
            continue
        if isinstance(value, int):
            delta = round(rng.gauss(0, max(1.0, abs(value) * sigma)))
            if delta == 0 and rng.random() < INT_NUDGE:
                delta = rng.choice((-1, 1))
            value = value + delta
        elif value == 0:
            if rng.random() < ZERO_RATE:
                value = rng.gauss(0, tune.FIRST_STEP.get(name, tune.ZERO_WEIGHT_STEP))
        else:
            value = value * math.exp(rng.gauss(0, sigma))
        if name in tune.RULES:
            value = max(tune.RULES[name], value)
        child[name] = value
    return child


def agent_module(index: int, params: dict):
    """A private copy of strategy.py with `params` applied, so agents don't share globals."""
    name = f"ga_agent_{index}"
    spec = importlib.util.spec_from_file_location(name, STRATEGY_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    for key, value in params.items():
        if "." in key:
            task, feature = key.split(".", 1)
            module.WEIGHTS.setdefault(task, {})[feature] = value
        else:
            setattr(module, key, value)
    return module


def run_match(job: tuple) -> list[int]:
    """Play one simulated match; seat i is played by seated[i]. Returns gold per seat."""
    import sim

    seed, seated = job
    modules = [agent_module(i, params) for i, params in enumerate(seated)]
    return sim.play_teams(seed, [m.calculate_actions for m in modules])


def evaluate(pool, population: list[dict], seeds: list[int], rng: random.Random) -> list[dict]:
    seatings = []
    for _ in seeds:
        order = list(range(len(population)))
        rng.shuffle(order)
        seatings.append(order)
    jobs = [(seed, [population[i] for i in order]) for seed, order in zip(seeds, seatings)]
    places = [[] for _ in population]
    golds = [[] for _ in population]
    for order, result in zip(seatings, pool.map(run_match, jobs)):
        for seat, agent in enumerate(order):
            golds[agent].append(result[seat])
            places[agent].append(1 + sum(1 for g in result if g > result[seat]))
    return [
        {"agent": i, "place": sum(places[i]) / len(seeds), "gold": sum(golds[i]) / len(seeds),
         "places": places[i], "golds": golds[i]}
        for i in range(len(population))
    ]


def diff(a: dict, b: dict) -> str:
    changed = [f"{k} {fmt(b[k])}->{fmt(a[k])}" for k in sorted(a) if k in b and a[k] != b[k]]
    return ", ".join(changed[:8]) + (f" (+{len(changed) - 8} more)" if len(changed) > 8 else "")


def fmt(v) -> str:
    return str(v) if isinstance(v, int) else f"{v:.3g}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--matches", type=int, default=3, help="simulated 16-team matches per generation")
    parser.add_argument("--sigma", type=float, default=0.15, help="mutation size (relative)")
    parser.add_argument("--seed", type=int, default=1, help="random seed for mutations and maps")
    parser.add_argument("--out", default=os.path.join(HERE, "ga_runs", "run1"))
    parser.add_argument("--resume", action="store_true", help="continue from --out/population.json")
    parser.add_argument("--workers", type=int, default=0, help="processes (default: one per match)")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    state_path = os.path.join(args.out, "population.json")
    start = tune.parameters()
    if args.resume and os.path.exists(state_path):
        with open(state_path) as f:
            saved = json.load(f)
        first_gen, population = saved["next_generation"], saved["population"]
        print(f"Resuming at generation {first_gen}", flush=True)
    else:
        rng0 = random.Random(args.seed)
        population = [start] + [mutate(start, rng0, args.sigma) for _ in range(POPULATION - 1)]
        first_gen = 0

    with ProcessPoolExecutor(args.workers or args.matches) as pool:
        for gen in range(first_gen, first_gen + args.generations):
            began = time.time()
            rng = random.Random(args.seed * 100003 + gen)
            seeds = [args.seed * 1000000 + gen * 100 + m for m in range(args.matches)]
            results = evaluate(pool, population, seeds, rng)
            results.sort(key=lambda r: (r["place"], -r["gold"]))
            best = [population[r["agent"]] for r in results[:SURVIVORS]]

            with open(os.path.join(args.out, f"gen_{gen:03d}.json"), "w") as f:
                json.dump(best[0], f, indent=2, sort_keys=True)
                f.write("\n")
            with open(os.path.join(args.out, "log.jsonl"), "a") as f:
                f.write(json.dumps({"generation": gen, "seeds": seeds, "ranking": results}) + "\n")

            top = results[0]
            print(f"gen {gen:3d}: best place {top['place']:.2f}, gold {top['gold']:.0f} "
                  f"(2nd: place {results[1]['place']:.2f}, gold {results[1]['gold']:.0f}; "
                  f"population avg gold {sum(r['gold'] for r in results) / len(results):.0f}) "
                  f"[{time.time() - began:.0f}s]", flush=True)
            print(f"         best vs start: {diff(best[0], start) or 'identical'}", flush=True)

            population = best + [mutate(best[k % SURVIVORS], rng, args.sigma)
                                 for k in range(POPULATION - SURVIVORS)]
            with open(state_path, "w") as f:
                json.dump({"next_generation": gen + 1, "population": population}, f)


if __name__ == "__main__":
    main()
