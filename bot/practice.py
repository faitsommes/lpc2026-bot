#!/usr/bin/env python3
"""Evaluate bot versions in real practice matches on lpc.sh (official engine, real bots).

For every seed and version it creates a practice match against site bots, plays
it with that version, then records our gold and placement. Each version is a
folder holding strategy.py (and optionally tuned_params.json), loaded under its
own module name so several versions can be compared in one run.

    API_KEY=... python3 practice.py --version v1=../versions/v1_tuned --version new=. \\
        --seeds 101 102 103 --out practice.jsonl
    python3 practice.py --show practice.jsonl
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from bot_client import BotClient  # noqa: E402


def load_version(name: str, folder: str):
    path = os.path.join(os.path.abspath(folder), "strategy.py")
    module_name = f"strategy_{name}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def play(client: BotClient, module, seed: str, bots: list[str], log_path: str) -> dict:
    created = client.request("/api/team/practice-matches", method="POST", body={
        "rulesVersion": "lpc2026", "seed": seed, "botTypes": bots, "botCount": len(bots),
    })
    match_id = created["matchId"]
    start = time.time()
    with open(log_path, "w") as log, contextlib.redirect_stdout(log):
        BotClient(client.api_key, client.api_base_url).connect_and_run_bot(module.calculate_actions)
    state = client.get_state(match_id)
    view = state.get("view") or {}
    me = client.validate_api_key()["teamId"]
    scores = view.get("scores") or {}
    gold = scores.get(me, 0)
    return {
        "matchId": match_id,
        "gold": gold,
        "place": 1 + sum(1 for s in scores.values() if s > gold),
        "best_rival": max((s for t, s in scores.items() if t != me), default=0),
        "workers": sum(1 for u in view.get("units", []) if u["teamId"] == me),
        "bases": sum(1 for b in view.get("bases", []) if b["teamId"] == me),
        "minutes": round((time.time() - start) / 60, 1),
    }


def show(path: str) -> None:
    rows = [json.loads(line) for line in open(path) if line.strip()]
    by_version: dict[str, list[dict]] = {}
    for r in rows:
        by_version.setdefault(r["version"], []).append(r)
        print(f"{r['version']:>8s} seed {r['seed']:>5s}: {r['gold']:4d} kg, place {r['place']:2d}, "
              f"best rival {r['best_rival']:4d}, {r['workers']} workers, {r['bases']} bases ({r['minutes']} min)")
    print()
    for version, rs in by_version.items():
        n = len(rs)
        print(f"{version:>8s}: average {sum(r['gold'] for r in rs) / n:.1f} kg, "
              f"average place {sum(r['place'] for r in rs) / n:.2f} over {n} matches")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="append", default=[], metavar="NAME=FOLDER")
    parser.add_argument("--seeds", nargs="+", default=["101", "102", "103"])
    parser.add_argument("--bots", type=int, default=15, help="number of site bots")
    parser.add_argument("--bot-type", default="prospector", help="greed (Novice), wander (Beginner), prospector (Intermediate)")
    parser.add_argument("--out", default="practice.jsonl")
    parser.add_argument("--show", metavar="JSONL")
    args = parser.parse_args()
    if args.show:
        show(args.show)
        return

    versions = [(n, load_version(n, f)) for n, f in (v.split("=", 1) for v in args.version)]
    client = BotClient(os.environ.get("API_KEY", ""), os.environ.get("LUCID_API_BASE_URL", "https://lpc.sh"))
    log_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "practice_logs")
    os.makedirs(log_dir, exist_ok=True)
    for seed in args.seeds:
        for name, module in versions:
            log_path = os.path.join(log_dir, f"{name}_{seed}.log")
            row = {"version": name, "seed": seed,
                   **play(client, module, seed, [args.bot_type] * args.bots, log_path)}
            with open(args.out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{name:>8s} seed {seed}: {row['gold']} kg, place {row['place']}, best rival {row['best_rival']}, "
                  f"{row['workers']} workers, {row['bases']} bases ({row['minutes']} min)", flush=True)


if __name__ == "__main__":
    main()
