#!/usr/bin/env python3
"""Download a finished LPC match with full visibility and summarise every team's strategy.

    API_KEY=... python3 replay.py download MATCH_ID [OUT.json]
    python3 replay.py analyze OUT.json [--team NAME]

The history endpoint is the one the website's replay viewer uses
(/api/team/matches/{id}/history?visibility=full). It returns every turn's
full view plus every team's submitted actions.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from urllib.parse import quote

CHECKPOINTS = (60, 120, 180, 240, 300, 360, 420, 480)


def download(match_id: str, out: str) -> None:
    from bot_client import BotClient

    client = BotClient(os.environ.get("API_KEY", ""), os.environ.get("LUCID_API_BASE_URL", "https://lpc.sh"))
    history = client.request(
        f"/api/team/matches/{quote(match_id, safe='')}/history?encoding=map-delta-v1&visibility=full"
    )
    with open(out, "w") as f:
        json.dump(history, f)
    print(f"saved {out} ({os.path.getsize(out) // 1024} KB)")


class Team:
    def __init__(self, team_id: str, name: str, bot: str) -> None:
        self.id = team_id
        self.name = name
        self.bot = bot
        self.timeline: dict[int, tuple[int, int, int, int]] = {}
        self.spawn_turns: list[int] = []
        self.base_turns: list[int] = []
        self.actions: dict[str, int] = {}
        self.mined = {"gold": 0, "iron": 0}
        self.center_gold = 0
        self.mine_distances: list[int] = []
        self.deposits: list[int] = []
        self.trades = {"iron": 0, "gold": 0}
        self.unit_turns = 0
        self.idle_turns = 0


def analyze(path: str, only: str | None) -> None:
    with open(path) as f:
        history = json.load(f)
    match = history["match"]
    turns = history["turns"]
    width = turns[0]["view"]["map"]["width"]
    height = turns[0]["view"]["map"]["height"]
    area = turns[0]["view"]["highGoldArea"]
    cx0, cy0 = (width - area["width"]) // 2, (height - area["height"]) // 2

    def in_center(x: int, y: int) -> bool:
        return cx0 <= x < cx0 + area["width"] and cy0 <= y < cy0 + area["height"]

    teams = {t["id"]: Team(t["id"], t["displayName"], t["botType"] or "human") for t in match["teams"]}

    for entry in history["actionHistory"]:
        for a in entry["actions"]:
            team = teams.get(a["teamId"])
            if team is None:
                continue
            kind = a["action"]["type"]
            if kind == "trade":
                kind = f"trade {a['action']['from']}->"
            team.actions[kind] = team.actions.get(kind, 0) + 1

    prev_units: dict[str, dict] = {}
    known_bases: set[str] = set()
    for record in turns:
        view = record["view"]
        turn = view["turn"]
        units = {u["unitId"]: u for u in view["units"]}
        bases_by_team: dict[str, list[tuple[int, int]]] = {}
        for b in view["bases"]:
            bases_by_team.setdefault(b["teamId"], []).append((b["position"]["x"], b["position"]["y"]))
            if b["baseId"] not in known_bases:
                known_bases.add(b["baseId"])
                if turn > 0 and b["teamId"] in teams:
                    teams[b["teamId"]].base_turns.append(turn)
        acted = {a["entityId"] for a in history["actionHistory"][turn]["actions"]} if turn < len(history["actionHistory"]) else set()

        for uid, u in units.items():
            team = teams.get(u["teamId"])
            if team is None:
                continue
            if uid not in prev_units and turn > 0:
                team.spawn_turns.append(turn)
            if turn < match["maxTurns"]:
                team.unit_turns += 1
                if uid not in acted:
                    team.idle_turns += 1
            old = prev_units.get(uid)
            if old is None or "inventory" not in u or "inventory" not in old:
                continue
            dg = u["inventory"]["gold"] - old["inventory"]["gold"]
            di = u["inventory"]["iron"] - old["inventory"]["iron"]
            x, y = u["position"]["x"], u["position"]["y"]
            homes = bases_by_team.get(u["teamId"], [])
            if dg > 0 and di >= 0:
                team.mined["gold"] += dg
                team.center_gold += dg if in_center(x, y) else 0
                if homes:
                    team.mine_distances.append(min(max(abs(x - bx), abs(y - by)) for bx, by in homes))
            if di > 0 and dg >= 0:
                team.mined["iron"] += di
            carried = old["inventory"]["gold"] + old["inventory"]["iron"]
            if carried and u["inventory"]["gold"] + u["inventory"]["iron"] == 0:
                team.deposits.append(carried)

        if turn in CHECKPOINTS:
            for team in teams.values():
                res = view["teamResources"].get(team.id, {"gold": 0, "iron": 0})
                workers = sum(1 for u in units.values() if u["teamId"] == team.id)
                team.timeline[turn] = (res["gold"], res["iron"], workers, len(bases_by_team.get(team.id, [])))
        prev_units = units

    ranked = sorted(teams.values(), key=lambda t: -t.timeline.get(match["maxTurns"], (0,))[0])
    if only:
        ranked = [t for t in ranked if only.lower() in t.name.lower()]

    print(f"Match {match['matchId']} ({match['mode']}, {match['turnAdvanceMode']}), {len(teams)} teams\n")
    print("Banked gold / workers / bases over time")
    print(f"{'team':28s}" + "".join(f"{c:>12d}" for c in CHECKPOINTS))
    for t in ranked:
        cells = "".join(f"{g:>5d}/{w}w/{b}b" for c in CHECKPOINTS for g, _, w, b in [t.timeline.get(c, (0, 0, 0, 0))])
        print(f"{t.name[:28]:28s}{cells}")

    print("\nPer-team strategy summary")
    header = (f"{'team':28s}{'gold':>6s}{'spawned at':>22s}{'bases at':>22s}{'gold mined':>11s}"
              f"{'iron mined':>11s}{'center%':>8s}{'mine dist':>10s}{'kg/trip':>8s}{'idle%':>6s}")
    print(header)
    for t in ranked:
        final = t.timeline.get(match["maxTurns"], (0, 0, 0, 0))
        center = 100 * t.center_gold / t.mined["gold"] if t.mined["gold"] else 0
        dist = sum(t.mine_distances) / len(t.mine_distances) if t.mine_distances else 0
        trip = sum(t.deposits) / len(t.deposits) if t.deposits else 0
        idle = 100 * t.idle_turns / t.unit_turns if t.unit_turns else 0
        print(f"{t.name[:28]:28s}{final[0]:>6d}{str(t.spawn_turns[:6])[:21]:>22s}{str(t.base_turns[:6])[:21]:>22s}"
              f"{t.mined['gold']:>11d}{t.mined['iron']:>11d}{center:>7.0f}%{dist:>10.1f}{trip:>8.1f}{idle:>5.0f}%")

    print("\nAction counts")
    kinds = sorted({k for t in ranked for k in t.actions})
    print(f"{'team':28s}" + "".join(f"{k:>14s}" for k in kinds))
    for t in ranked:
        print(f"{t.name[:28]:28s}" + "".join(f"{t.actions.get(k, 0):>14d}" for k in kinds))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("download")
    d.add_argument("match_id")
    d.add_argument("out", nargs="?")
    a = sub.add_parser("analyze")
    a.add_argument("path")
    a.add_argument("--team", help="only show teams whose name contains this")
    args = parser.parse_args()
    if args.command == "download":
        download(args.match_id, args.out or f"{args.match_id}.json")
    else:
        analyze(args.path, args.team)


if __name__ == "__main__":
    sys.exit(main())
