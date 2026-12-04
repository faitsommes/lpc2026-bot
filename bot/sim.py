#!/usr/bin/env python3
"""Approximate local LPC 2026 simulator for testing strategies offline.

It follows the published rules closely enough to compare strategies, but it is
not the official engine: terrain is random noise instead of formations, mining
ties are broken randomly instead of by streak, and respawn spacing is ignored.

    python3 sim.py                     # our bot vs 15 novice bots, seed 1
    python3 sim.py --games 5           # average over seeds 1..5
    python3 sim.py --opponents self    # self-play (slower)
    python3 sim.py --games 5 --set mine.distance=-0.1 --set MAX_WORKERS=8
    python3 sim.py --bot strategy_v1   # run another strategy module as our team
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import random
import sys
import time

import strategy

SIZE = 50
CENTER = 16
MAX_TURNS = 480
VISION = 3
CAPACITY = 8
OBSTACLE_COST = 3
BASE_COST = 6
CENTER_SPAWN = 0.35
MOVES = {
    "north": (0, -1), "north-east": (1, -1), "east": (1, 0), "south-east": (1, 1),
    "south": (0, 1), "south-west": (-1, 1), "west": (-1, 0), "north-west": (-1, -1),
}
VISION_OFFSETS = [
    (dx, dy) for dx in range(-VISION, VISION + 1) for dy in range(-VISION, VISION + 1)
    if abs(dx) + abs(dy) <= VISION
]


def in_center(x: int, y: int) -> bool:
    lo = (SIZE - CENTER) // 2
    return lo <= x < lo + CENTER and lo <= y < lo + CENTER


class Game:
    def __init__(self, seed: int, teams: list[str]) -> None:
        self.rng = random.Random(seed)
        self.teams = teams
        self.turn = 0
        self.terrain = [
            "mountain" if r < 0.2 else "crater" if r < 0.3 else "empty"
            for r in (self.rng.random() for _ in range(SIZE * SIZE))
        ]
        self.ore: dict[tuple[int, int], list] = {}
        self.bases: list[dict] = []
        self.units: dict[str, dict] = {}
        self.bank = {t: {"gold": 0, "iron": 15} for t in teams}
        self.recruited = {t: 0 for t in teams}
        self.order = list(teams)
        self.rng.shuffle(self.order)
        self.pending: list[str] = []

        for team in teams:
            x, y = self.base_spot()
            self.terrain[y * SIZE + x] = "empty"
            self.bases.append({"baseId": f"{team}-b0", "teamId": team, "position": {"x": x, "y": y}})
            wx, wy = x + 1, y
            self.terrain[wy * SIZE + wx] = "empty"
            self.units[f"{team}-u0"] = self.new_unit(f"{team}-u0", team, wx, wy)
            self.place("gold", near=(x, y))
        gold_total = 3 * len(teams)
        center_gold = round(CENTER_SPAWN * gold_total)
        for _ in range(center_gold):
            self.place("gold", zone="center")
        for _ in range(gold_total - center_gold - len(teams)):
            self.place("gold", zone="outside")
        for _ in range(2 * len(teams)):
            self.place("iron", zone="outside")

    @staticmethod
    def new_unit(uid: str, team: str, x: int, y: int) -> dict:
        return {"unitId": uid, "teamId": team, "x": x, "y": y, "gold": 0, "iron": 0, "ready": 0}

    def base_spot(self) -> tuple[int, int]:
        for min_gap in (14, 10, 6, 0):
            for _ in range(500):
                x, y = self.rng.randrange(3, SIZE - 3), self.rng.randrange(3, SIZE - 3)
                if in_center(x, y):
                    continue
                if all(abs(b["position"]["x"] - x) + abs(b["position"]["y"] - y) >= min_gap
                       for b in self.bases):
                    return x, y
        raise RuntimeError("no room for a base")

    def free(self, x: int, y: int) -> bool:
        return (0 <= x < SIZE and 0 <= y < SIZE and self.terrain[y * SIZE + x] == "empty"
                and (x, y) not in self.ore and self.base_at(x, y) is None
                and not any(u["x"] == x and u["y"] == y for u in self.units.values()))

    def place(self, resource: str, zone: str = "outside", near=None) -> bool:
        if near is not None:
            spots = [(near[0] + dx, near[1] + dy) for dx in range(-4, 5) for dy in range(-4, 5)
                     if 2 <= abs(dx) + abs(dy) <= 4]
        else:
            spots = [(x, y) for x in range(SIZE) for y in range(SIZE)
                     if in_center(x, y) == (zone == "center")]
        spots = [p for p in spots if self.free(*p)]
        if not spots:
            return False
        x, y = self.rng.choice(spots)
        if resource == "iron":
            amount = self.rng.randint(2, 4)
        elif in_center(x, y):
            amount = self.rng.randint(12, 18)
        else:
            amount = self.rng.randint(6, 9)
        self.ore[(x, y)] = [resource, amount]
        return True

    def respawn(self, resource: str) -> bool:
        zones = ["center", "outside"] if resource == "gold" and self.rng.random() < CENTER_SPAWN else ["outside", "center"]
        if resource == "iron":
            zones = ["outside", "center"]
        return any(self.place(resource, zone) for zone in zones)

    def base_at(self, x: int, y: int):
        for b in self.bases:
            if b["position"]["x"] == x and b["position"]["y"] == y:
                return b
        return None

    def claimers(self, x: int, y: int) -> set[str]:
        return {b["teamId"] for b in self.bases
                if abs(b["position"]["x"] - x) + abs(b["position"]["y"] - y) <= 2}

    def view(self, team: str) -> dict:
        eyes = [(u["x"], u["y"]) for u in self.units.values() if u["teamId"] == team]
        eyes += [(b["position"]["x"], b["position"]["y"]) for b in self.bases if b["teamId"] == team]
        visible = set()
        for x, y in eyes:
            for dx, dy in VISION_OFFSETS:
                visible.add((x + dx, y + dy))
            if self.terrain[y * SIZE + x] != "empty":
                visible.update((x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
        cells = []
        for i, kind in enumerate(self.terrain):
            p = (i % SIZE, i // SIZE)
            if p not in visible:
                cells.append({"type": "hidden"})
            elif p in self.ore:
                cells.append({"type": self.ore[p][0], "amount": self.ore[p][1]})
            else:
                cells.append({"type": kind})
        units = []
        for u in self.units.values():
            if (u["x"], u["y"]) not in visible:
                continue
            entry = {"unitId": u["unitId"], "teamId": u["teamId"],
                     "position": {"x": u["x"], "y": u["y"]},
                     "inventoryCapacity": CAPACITY, "readyOnTurn": u["ready"]}
            if u["teamId"] == team:
                entry["inventory"] = {"gold": u["gold"], "iron": u["iron"]}
            units.append(entry)
        return {
            "turn": self.turn,
            "highGoldArea": {"width": CENTER, "height": CENTER, "min": 12, "max": 18,
                             "spawnPercent": int(CENTER_SPAWN * 100)},
            "map": {"width": SIZE, "height": SIZE, "cells": cells},
            "units": units,
            "bases": [b for b in self.bases
                      if (b["position"]["x"], b["position"]["y"]) in visible],
            "scores": {t: self.bank[t]["gold"] for t in self.teams},
            "teamResources": {team: dict(self.bank[team])},
            "warnings": [], "info": [], "effects": [],
        }

    def step(self, actions_by_team: dict[str, dict]) -> None:
        self.pending = [r for r in self.pending if not self.respawn(r)]

        acts: dict[str, dict] = {}
        for team, actions in actions_by_team.items():
            for uid, action in actions.items():
                u = self.units.get(uid)
                if u is None or u["teamId"] != team:
                    raise ValueError(f"{team} sent an action for unknown unit {uid}")
                validate(action)
                if self.turn >= u["ready"]:
                    acts[uid] = action

        for uid, a in acts.items():
            if a["type"] != "move":
                continue
            u = self.units[uid]
            dx, dy = MOVES[a["direction"]]
            x, y = u["x"] + dx, u["y"] + dy
            if not (0 <= x < SIZE and 0 <= y < SIZE):
                continue
            base = self.base_at(x, y)
            if base is not None and base["teamId"] != u["teamId"]:
                continue
            u["x"], u["y"] = x, y
            if self.terrain[y * SIZE + x] != "empty":
                u["ready"] = self.turn + OBSTACLE_COST

        for team in self.order:
            for uid in sorted(uid for uid, a in acts.items() if self.units[uid]["teamId"] == team):
                a, u = acts[uid], self.units[uid]
                if a["type"] == "spawn":
                    cost = strategy.spawn_cost(self.recruited[team])
                    if self.bank[team]["iron"] >= cost:
                        self.bank[team]["iron"] -= cost
                        self.recruited[team] += 1
                        nid = f"{team}-u{self.recruited[team]}"
                        self.units[nid] = self.new_unit(nid, team, u["x"], u["y"])
                elif a["type"] == "build-base":
                    x, y = u["x"], u["y"]
                    alone = sum(1 for o in self.units.values() if (o["x"], o["y"]) == (x, y)) == 1
                    enemy_near = any(b["teamId"] != team for b in self.bases
                                     if abs(b["position"]["x"] - x) + abs(b["position"]["y"] - y) <= 2)
                    if (self.bank[team]["iron"] >= BASE_COST and alone and not enemy_near
                            and self.terrain[y * SIZE + x] == "empty" and (x, y) not in self.ore
                            and self.base_at(x, y) is None):
                        self.bank[team]["iron"] -= BASE_COST
                        self.bases.append({"baseId": f"{team}-b{len(self.bases)}", "teamId": team,
                                           "position": {"x": x, "y": y}})

        miners: dict[tuple[int, int], list[dict]] = {}
        for uid, a in acts.items():
            u = self.units[uid]
            p = (u["x"], u["y"])
            if a["type"] != "mine" or p not in self.ore or u["gold"] + u["iron"] >= CAPACITY:
                continue
            claim = self.claimers(*p)
            if claim and u["teamId"] not in claim:
                continue
            miners.setdefault(p, []).append(u)
        for p, group in miners.items():
            self.rng.shuffle(group)
            for u in group:
                deposit = self.ore[p]
                if deposit[1] <= 0:
                    break
                deposit[1] -= 1
                u[deposit[0]] += 1
            if self.ore[p][1] <= 0:
                self.pending.append(self.ore.pop(p)[0])

        for uid, a in acts.items():
            u = self.units[uid]
            if a["type"] == "trade":
                src = a["from"]
                dst = "gold" if src == "iron" else "iron"
                if u[src] >= 3:
                    u[src] -= 3
                    u[dst] += 1
            elif a["type"] == "deposit":
                base = self.base_at(u["x"], u["y"])
                if base is not None and base["teamId"] == u["teamId"]:
                    for r in ("gold", "iron"):
                        self.bank[u["teamId"]][r] += u[r]
                        u[r] = 0

        self.order.append(self.order.pop(0))
        self.turn += 1


def validate(action: dict) -> None:
    kind = action.get("type")
    if kind == "move" and action.get("direction") in MOVES:
        return
    if kind == "trade" and action.get("from") in ("gold", "iron"):
        return
    if kind in ("mine", "deposit", "pass", "spawn", "build-base"):
        return
    raise ValueError(f"invalid action {action}")


def novice(state: dict, identity: dict) -> dict:
    """Mirror of the 'Novice' practice bot: nearest visible gold, full load, back home."""
    view, team = state["view"], identity["teamId"]
    width = view["map"]["width"]
    cells = view["map"]["cells"]
    mine_bases = [(b["position"]["x"], b["position"]["y"]) for b in view["bases"] if b["teamId"] == team]
    enemy = {(b["position"]["x"], b["position"]["y"]) for b in view["bases"] if b["teamId"] != team}
    gold = [(i % width, i // width) for i, c in enumerate(cells) if c["type"] == "gold" and c["amount"] > 0]
    gold = [g for g in gold if not any(abs(e[0] - g[0]) + abs(e[1] - g[1]) <= 2 for e in enemy)]
    actions = {}
    for u in view["units"]:
        if u["teamId"] != team:
            continue
        p = (u["position"]["x"], u["position"]["y"])
        inv = u["inventory"]
        cargo = inv["gold"] + inv["iron"]
        if p in mine_bases and cargo:
            actions[u["unitId"]] = {"type": "deposit"}
            continue
        if cargo >= CAPACITY and mine_bases:
            target = min(mine_bases, key=lambda b: max(abs(b[0] - p[0]), abs(b[1] - p[1])))
        elif cells[p[1] * width + p[0]]["type"] == "gold":
            actions[u["unitId"]] = {"type": "mine"}
            continue
        elif gold:
            target = min(gold, key=lambda g: max(abs(g[0] - p[0]), abs(g[1] - p[1])))
        else:
            rng = random.Random(f"{u['unitId']}-{view['turn'] // 8}")
            dx, dy = rng.choice(list(MOVES.values()))
            target = (p[0] + 5 * dx, p[1] + 5 * dy)
        options = [(name, (p[0] + dx, p[1] + dy)) for name, (dx, dy) in MOVES.items()
                   if 0 <= p[0] + dx < width and 0 <= p[1] + dy < width and (p[0] + dx, p[1] + dy) not in enemy]
        name, _ = min(options, key=lambda o: max(abs(o[1][0] - target[0]), abs(o[1][1] - target[1])))
        actions[u["unitId"]] = {"type": "move", "direction": name}
    return actions


_prospector = None


def prospector():
    """A separate copy of strategy.py capped like the site's Intermediate ("prospector") bots:
    up to 3 workers and 2 bases, without the copied tactics."""
    global _prospector
    if _prospector is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "strategy.py")
        spec = importlib.util.spec_from_file_location("prospector_bot", path)
        _prospector = importlib.util.module_from_spec(spec)
        sys.modules["prospector_bot"] = _prospector  # dataclasses look the module up here
        spec.loader.exec_module(_prospector)
        _prospector.MAX_WORKERS = 3
        _prospector.MAX_BASES = 2
        _prospector.BUY_IRON_UNTIL = 0
        _prospector.TARGET_WORKERS = 0
        _prospector.WEIGHTS["build"]["center"] = 0.0
    return _prospector


def opponent(kind: str, index: int, bot):
    if kind == "self":
        return bot.calculate_actions
    if kind == "prospector" or (kind == "mixed" and index % 2 == 1):
        return prospector().calculate_actions
    return novice


def play(seed: int, teams: int, opponents: str, verbose: bool, bot=strategy) -> tuple[int, int, float]:
    names = [f"team-{i:02d}" for i in range(teams)]
    game = Game(seed, names)
    bots = {name: bot.calculate_actions if i == 0 else opponent(opponents, i, bot)
            for i, name in enumerate(names)}
    bot._memories.clear()
    if opponents in ("prospector", "mixed"):
        prospector()._memories.clear()
    think = 0.0
    for turn in range(MAX_TURNS):
        actions = {}
        for name in names:
            state = {"match": {"matchId": f"sim-{seed}", "turn": turn, "maxTurns": MAX_TURNS,
                               "status": "active", "teams": []},
                     "view": game.view(name), "serverTimeMs": 0}
            start = time.perf_counter()
            actions[name] = bots[name](state, {"teamId": name, "displayName": name})
            if name == names[0]:
                think = max(think, time.perf_counter() - start)
        game.step(actions)
        if verbose and turn % 60 == 59:
            us = game.bank[names[0]]
            workers = sum(1 for u in game.units.values() if u["teamId"] == names[0])
            bases = sum(1 for b in game.bases if b["teamId"] == names[0])
            print(f"  turn {turn + 1}: gold {us['gold']}, iron {us['iron']}, workers {workers}, bases {bases}")
    scores = sorted(((game.bank[n]["gold"], n) for n in names), reverse=True)
    ours = game.bank[names[0]]["gold"]
    rank = 1 + sum(1 for s, _ in scores if s > ours)
    return ours, rank, think


def play_teams(seed: int, policies: list) -> list[int]:
    """Play one game where team i is controlled by policies[i]; return every team's banked gold."""
    names = [f"team-{i:02d}" for i in range(len(policies))]
    game = Game(seed, names)
    for turn in range(MAX_TURNS):
        actions = {}
        for name, policy in zip(names, policies):
            state = {"match": {"matchId": f"sim-{seed}", "turn": turn, "maxTurns": MAX_TURNS,
                               "status": "active", "teams": []},
                     "view": game.view(name), "serverTimeMs": 0}
            actions[name] = policy(state, {"teamId": name, "displayName": name})
        game.step(actions)
    return [game.bank[n]["gold"] for n in names]


def apply_override(bot, override: str) -> None:
    name, _, raw = override.partition("=")
    if "." in name:
        task, feature = name.split(".", 1)
        if task not in bot.WEIGHTS:
            raise SystemExit(f"unknown task {task!r}; tasks are {', '.join(bot.WEIGHTS)}")
        bot.WEIGHTS[task][feature] = float(raw)
    elif hasattr(bot, name):
        setattr(bot, name, type(getattr(bot, name))(float(raw)))
    else:
        raise SystemExit(f"unknown setting {name!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--teams", type=int, default=16)
    parser.add_argument("--opponents", choices=("novice", "self", "prospector", "mixed"), default="novice",
                        help="mixed = half Intermediate-like, half novice")
    parser.add_argument("--bot", default="strategy", help="strategy module for our team")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="override a weight (mine.distance=-0.1) or rule (MAX_WORKERS=8)")
    parser.add_argument("--quiet", action="store_true", help="only print the final results")
    args = parser.parse_args()
    bot = importlib.import_module(args.bot)
    for override in args.set:
        apply_override(bot, override)

    results = []
    for seed in range(args.seed, args.seed + args.games):
        if not args.quiet:
            print(f"seed {seed}:")
        score, rank, think = play(seed, args.teams, args.opponents, not args.quiet, bot)
        print(f"  our gold {score}, place {rank}/{args.teams}, slowest turn {think * 1000:.0f} ms")
        results.append((score, rank))
    if len(results) > 1:
        print(f"average gold {sum(s for s, _ in results) / len(results):.1f}, "
              f"average place {sum(r for _, r in results) / len(results):.1f}")


if __name__ == "__main__":
    main()
