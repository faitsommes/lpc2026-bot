"""LPC 2026 strategy as a scored state machine.

Each worker is always in one state (a task): MINE a deposit, DEPOSIT at a
base, EXPLORE unseen tiles, BUILD a base, SPAWN a worker, or IDLE. A task with
a target has two phases: moving toward the target, then acting on it.

Every turn, each ready worker lists the tasks it could do. Each task gets a
score that is a linear combination of features:

    score = sum(WEIGHTS[task][feature] * feature_value)

so behaviour is tuned by editing WEIGHTS (or `sim.py --set mine.distance=-0.1`).
Hard rules (cannot mine enemy-claimed ore, no trip that ends after the match,
valid base sites, affordable construction) filter tasks before scoring.

Workers then take their best task, but tasks that share a target are limited:
a deposit only holds so many kg, and an explore region, the base build, and the
spawn take one worker. When too many workers want the same target, the
closest one wins and the others fall back to their next-best task.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from heapq import heappop, heappush
from typing import Optional

try:
    from bot_client import Action, ActionsByEntity, BotState, Identity, MarsView, Unit, mars_view
except ImportError:
    # The official client is only needed to play on the server; the simulator works without it.
    Action = ActionsByEntity = BotState = Identity = MarsView = Unit = dict

    def mars_view(state):
        view = state.get("view")
        return view if view is not None and "units" in view else None

# Score weights per task and feature. Every task also has "bias" (always 1)
# and "current" (1 if it is the same task and target as last turn).
WEIGHTS: dict[str, dict[str, float]] = {
    "mine": {
        "rate": 10.0,          # kg per turn of the whole trip: go, mine, return, deposit
        "value": 0.0,          # kg this trip mines, times the resource's value
        "distance": 0.0,       # turns to reach the deposit
        "return": 0.0,         # turns from the deposit back to the nearest base
        "enemy_closer": -1.0,  # 1 if a visible enemy worker is closer to the deposit
        "center": 0.0,         # 1 if it is gold inside the rich centre
        "current": 0.5,
    },
    "deposit": {
        "rate": 10.0,          # carried value per turn of walking home
        "urgent": 1000.0,      # 1 if the match ends soon after we could get home
        "current": 0.5,
    },
    "explore": {
        "bias": -0.2,
        "distance": -0.01,     # turns to reach the unseen tile
        "center": -0.005,      # tiles between the unseen tile and the map centre
        "current": 0.1,
    },
    "build": {
        "gold": 1.0,           # gold deposits the new base would claim
        "saved": 0.4,          # turns per trip saved versus the current nearest base
        "distance": -0.2,      # turns to reach the site
        "center": 2.0,         # 1 if the site is inside the rich centre
        "current": 0.5,
    },
    "spawn": {
        "bias": 20.0,
        "on_base": 2.0,        # 1 if the worker stands on one of our bases
        "mining": -2.0,        # 1 if the worker is mid-way through mining a deposit
    },
    "idle": {
        "bias": -1.0,
    },
}

# Hard rules.
MAX_WORKERS = 6
MAX_BASES = 3
BASE_COST = 6
BASE_MIN_RETURN = 5       # only build a base by gold at least this many turns from home
BASE_MIN_RETURN_CENTER = 0  # same, for gold in the rich centre (0 = use BASE_MIN_RETURN)
IRON_MINING_SCALE = 1.0   # scales iron's worth when choosing to mine it (below 1: buy iron instead)
# Worth of 1 kg of iron (gold = 1) while we still need iron to build:
#   IRON_VALUE / (1 + IRON_DECAY * turn), but never below IRON_VALUE_MIN.
# IRON_DECAY = 0 keeps iron at a fixed IRON_VALUE (the first tuned bot); larger
# values make early iron worth more than late iron, since it buys workers with
# more turns left to pay back.
IRON_VALUE = 1.2
IRON_DECAY = 0.0
IRON_VALUE_MIN = 0.5
TRADE_IRON_VALUE = 1 / 3  # worth of carried iron we no longer need (it trades 3:1 for gold)
# Tactics copied from the top human teams in a replay; 0 turns each one off.
# Defaults copy the winner of a real match (Sojourner): 12 trades, all before turn 90.
BUY_IRON_UNTIL = 90       # before this turn, trade carried gold for iron (3:1) when iron is short
MAX_GOLD_TRADES = 12      # at most this many gold-for-iron trades per match
BUY_IRON_FOR_BASES = 0    # 1 also buys iron for bases; 0 only for the next worker
TARGET_WORKERS = 5        # below this many workers, save iron for the next worker before any base
ENDGAME_MARGIN = 2        # spare turns kept when racing home before the match ends
MIN_EXPLORE_TURNS = 30    # stop exploring when fewer turns than this remain
EXPLORE_REGION = 5        # explore targets are spread one worker per REGION x REGION square
EXPLORE_OPTIONS = 3       # explore regions each worker considers
MIN_SHARE = 3             # a worker only joins a shared deposit if it gets at least this many kg
OBSTACLE_COST = 3

DEBUG = bool(os.environ.get("LPC_DEBUG"))
INF = float("inf")
STEPS = (
    (0, -1, "north"), (1, -1, "north-east"), (1, 0, "east"), (1, 1, "south-east"),
    (0, 1, "south"), (-1, 1, "south-west"), (-1, 0, "west"), (-1, -1, "north-west"),
)
DIRECTION = {(dx, dy): name for dx, dy, name in STEPS}
PASS: Action = {"type": "pass"}


def spawn_cost(recruited: int) -> int:
    """Iron price of the next worker after `recruited` recruits (5, 6, 11, 17, ...)."""
    a, b = 5, 6
    for _ in range(recruited):
        a, b = b, a + b
    return a


class Memory:
    """What one team has seen of the map during one match. Cells are row-major indices."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.terrain: list[Optional[str]] = [None] * (width * height)
        self.ore: dict[int, tuple[str, int]] = {}
        self.bases: dict[int, str] = {}
        self.tasks: dict[str, tuple[str, int]] = {}
        self.gold_trades = 0
        self.turn = -1
        self.neighbors: list[list[int]] = []
        for i in range(width * height):
            x, y = i % width, i // width
            self.neighbors.append([
                (y + dy) * width + x + dx
                for dx, dy, _ in STEPS
                if 0 <= x + dx < width and 0 <= y + dy < height
            ])

    def update(self, view: MarsView) -> None:
        self.turn = view["turn"]
        for i, cell in enumerate(view["map"]["cells"]):
            kind = cell["type"]
            if kind in ("hidden", "unit"):
                continue
            self.terrain[i] = kind
            amount = cell.get("amount", 0)
            if kind in ("gold", "iron") and amount > 0:
                self.ore[i] = (kind, amount)
            else:
                self.ore.pop(i, None)
        for base in view["bases"]:
            self.bases[self.index(base["position"])] = base["teamId"]

    def index(self, point) -> int:
        return point["y"] * self.width + point["x"]

    def xy(self, i: int) -> tuple[int, int]:
        return i % self.width, i // self.width

    def manhattan(self, a: int, b: int) -> int:
        ax, ay = self.xy(a)
        bx, by = self.xy(b)
        return abs(ax - bx) + abs(ay - by)

    def chebyshev(self, a: int, b: int) -> int:
        ax, ay = self.xy(a)
        bx, by = self.xy(b)
        return max(abs(ax - bx), abs(ay - by))

    def entry_costs(self, team: str) -> list[int]:
        """Turns spent entering each cell; 0 means it cannot be entered. Unknown cells cost 1."""
        costs = [
            0 if kind == "void" else OBSTACLE_COST if kind in ("mountain", "crater") else 1
            for kind in self.terrain
        ]
        for i, owner in self.bases.items():
            if owner != team:
                costs[i] = 0
        return costs

    def from_cell(self, start: int, costs: list[int]) -> tuple[list[float], list[int]]:
        """Turns to reach every cell from `start`, and each cell's previous cell on that route."""
        dist = [INF] * len(costs)
        prev = [-1] * len(costs)
        dist[start] = 0
        heap = [(0, start)]
        while heap:
            d, i = heappop(heap)
            if d > dist[i]:
                continue
            for j in self.neighbors[i]:
                c = costs[j]
                if c and d + c < dist[j]:
                    dist[j] = d + c
                    prev[j] = i
                    heappush(heap, (d + c, j))
        return dist, prev

    def to_cells(self, targets: list[int], costs: list[int]) -> list[float]:
        """Turns from every cell to the nearest of `targets`."""
        dist = [INF] * len(costs)
        heap = []
        for t in targets:
            dist[t] = 0
            heap.append((0, t))
        while heap:
            d, j = heappop(heap)
            if d > dist[j]:
                continue
            step = d + costs[j]
            for i in self.neighbors[j]:
                if costs[i] and step < dist[i]:
                    dist[i] = step
                    heappush(heap, (step, i))
        return dist


@dataclass
class Task:
    """One state a worker could be in. `target` is -1 for "any of our bases"."""

    kind: str
    target: int
    distance: float
    features: dict[str, float]
    score: float = 0.0
    key: Optional[tuple] = None   # tasks with the same key compete for `capacity`
    capacity: int = 1
    need: int = 1                 # how much of `capacity` this worker would use
    extra: dict = field(default_factory=dict)


class Planner:
    """Chooses one turn of actions for one team."""

    def __init__(self, mem: Memory, view: MarsView, team: str, max_turns: int) -> None:
        self.mem = mem
        self.view = view
        self.team = team
        self.turn = view["turn"]
        self.turns_left = max_turns - self.turn
        self.workers = sorted(
            (u for u in view["units"] if u["teamId"] == team), key=lambda u: u["unitId"]
        )
        self.enemies = [mem.index(u["position"]) for u in view["units"] if u["teamId"] != team]
        self.my_bases = [i for i, owner in mem.bases.items() if owner == team]
        self.costs = mem.entry_costs(team)
        self.home = mem.to_cells(self.my_bases, self.costs) if self.my_bases else [INF] * len(self.costs)
        self.units_at: dict[int, int] = {}
        for u in view["units"]:
            i = mem.index(u["position"])
            self.units_at[i] = self.units_at.get(i, 0) + 1
        area = view.get("highGoldArea") or {"width": 16, "height": 16}
        self.center_box = ((mem.width - area["width"]) // 2, (mem.height - area["height"]) // 2,
                           area["width"], area["height"])
        self.claims: dict[int, bool] = {}
        self.routes: dict[str, tuple[int, list[float], list[int]]] = {}
        self.actions: ActionsByEntity = {}
        self.plan_economy(view["teamResources"].get(team, {}).get("iron", 0))

    def plan_economy(self, bank_iron: int) -> None:
        """Decide what we may build this turn and how much more iron we want."""
        self.spawn_cost = spawn_cost(max(0, len(self.workers) - 1))
        want_spawn = len(self.workers) < MAX_WORKERS and self.turns_left > 2 * self.spawn_cost + 40
        want_base = len(self.my_bases) < MAX_BASES and self.turns_left > 100
        carried_iron = sum(self.inventory(u)["iron"] for u in self.workers)
        self.iron_needed = (
            (self.spawn_cost if want_spawn else 0) + (BASE_COST if want_base else 0)
            - bank_iron - carried_iron
        )
        # Iron that gold may be traded for: the next worker, plus a base if BUY_IRON_FOR_BASES.
        self.buy_iron_needed = (
            (self.spawn_cost if want_spawn else 0) + (BASE_COST if want_base and BUY_IRON_FOR_BASES else 0)
            - bank_iron - carried_iron
        )
        self.base_sites = self.find_base_sites() if want_base and bank_iron >= BASE_COST else []
        save_for_worker = want_spawn and len(self.workers) < TARGET_WORKERS
        if self.spawn_cost <= BASE_COST or not self.base_sites or save_for_worker:
            self.spawn_ok = want_spawn and bank_iron >= self.spawn_cost
            reserved = self.spawn_cost if self.spawn_ok or save_for_worker else 0
            self.base_ok = bank_iron - reserved >= BASE_COST
        else:
            self.base_ok = True
            self.spawn_ok = want_spawn and bank_iron - BASE_COST >= self.spawn_cost
        self.base_ok = self.base_ok and bool(self.base_sites)

    # Helpers.

    @staticmethod
    def inventory(u: Unit) -> dict[str, int]:
        return u.get("inventory") or {"gold": 0, "iron": 0}

    def space(self, u: Unit) -> int:
        inv = self.inventory(u)
        return u["inventoryCapacity"] - inv["gold"] - inv["iron"]

    def value(self, resource: str) -> float:
        if resource == "gold":
            return 1.0
        if self.iron_needed <= 0:
            return 0.0
        return max(IRON_VALUE_MIN, IRON_VALUE / (1 + IRON_DECAY * self.turn))

    def cargo_value(self, u: Unit) -> float:
        inv = self.inventory(u)
        return inv["gold"] + inv["iron"] * max(self.value("iron"), TRADE_IRON_VALUE)

    def in_center(self, cell: int) -> bool:
        x, y = self.mem.xy(cell)
        x0, y0, w, h = self.center_box
        return x0 <= x < x0 + w and y0 <= y < y0 + h

    def can_mine(self, cell: int) -> bool:
        if cell not in self.claims:
            claimers = {o for b, o in self.mem.bases.items() if self.mem.manhattan(b, cell) <= 2}
            self.claims[cell] = not claimers or self.team in claimers
        return self.claims[cell]

    def move(self, start: int, step: int) -> Action:
        sx, sy = self.mem.xy(start)
        tx, ty = self.mem.xy(step)
        return {"type": "move", "direction": DIRECTION[(tx - sx, ty - sy)]}

    def step_toward(self, start: int, target: int, prev: list[int]) -> Action:
        step = target
        while prev[step] != start:
            step = prev[step]
            if step == -1:
                return PASS
        return self.move(start, step)

    def go_home(self, pos: int) -> Action:
        if self.home[pos] == INF:
            return PASS
        best = min(
            (j for j in self.mem.neighbors[pos] if self.costs[j]),
            key=lambda j: self.costs[j] + self.home[j],
        )
        return self.move(pos, best)

    def task(self, u: Unit, kind: str, target: int, distance: float,
             features: dict[str, float], **kwargs) -> Task:
        features["bias"] = 1.0
        features["current"] = 1.0 if self.mem.tasks.get(u["unitId"]) == (kind, target) else 0.0
        weights = WEIGHTS[kind]
        score = sum(weights.get(name, 0.0) * value for name, value in features.items())
        return Task(kind, target, distance, features, score, **kwargs)

    # Planning.

    def plan(self) -> ActionsByEntity:
        ready = []
        for u in self.workers:
            if self.turn < u["readyOnTurn"]:
                self.actions[u["unitId"]] = PASS
            else:
                ready.append(u)
        options = {u["unitId"]: self.options(u) for u in ready}
        chosen = self.resolve(ready, options)
        for u in ready:
            uid = u["unitId"]
            task = chosen[uid]
            self.mem.tasks[uid] = (task.kind, task.target)
            self.actions[uid] = self.act(u, task)
            if DEBUG:
                phase = "acting" if task.distance == 0 else f"moving ({task.distance:g} turns)"
                target = "base" if task.target < 0 else self.mem.xy(task.target)
                print(f"turn {self.turn} {uid}: {task.kind.upper()} {target} {phase}, "
                      f"score {task.score:.2f} -> {self.actions[uid]}")
        return self.actions

    def options(self, u: Unit) -> list[Task]:
        pos = self.mem.index(u["position"])
        dist, prev = self.mem.from_cell(pos, self.costs)
        self.routes[u["unitId"]] = (pos, dist, prev)
        tasks = (self.mine_options(u, pos, dist) + self.deposit_options(u, pos)
                 + self.explore_options(u, dist) + self.build_options(u, dist)
                 + self.spawn_options(u, pos))
        tasks.append(self.task(u, "idle", pos, 0, {}))
        tasks.sort(key=lambda t: -t.score)
        return tasks

    def mine_options(self, u: Unit, pos: int, dist: list[float]) -> list[Task]:
        space = self.space(u)
        if space <= 0:
            return []
        tasks = []
        for cell, (resource, amount) in self.mem.ore.items():
            value = self.value(resource) * (IRON_MINING_SCALE if resource == "iron" else 1.0)
            d_to, d_back = dist[cell], self.home[cell]
            if value <= 0 or d_to == INF or d_back == INF or not self.can_mine(cell):
                continue
            gain = min(amount, space, self.turns_left - ENDGAME_MARGIN - d_to - d_back - 1)
            if resource == "iron":
                gain = min(gain, self.iron_needed)
            if gain <= 0:
                continue
            enemy_closer = any(self.mem.chebyshev(e, cell) < d_to for e in self.enemies)
            tasks.append(self.task(u, "mine", cell, d_to, {
                "rate": (self.cargo_value(u) + value * gain) / (d_to + gain + d_back + 1),
                "value": value * gain,
                "distance": d_to,
                "return": d_back,
                "enemy_closer": float(enemy_closer),
                "center": float(resource == "gold" and self.in_center(cell)),
            }, key=("ore", cell), capacity=amount, need=gain))
        return tasks

    def deposit_options(self, u: Unit, pos: int) -> list[Task]:
        inv = self.inventory(u)
        if inv["gold"] + inv["iron"] == 0 or self.home[pos] == INF:
            return []
        d = self.home[pos]
        return [self.task(u, "deposit", -1, d, {
            "rate": self.cargo_value(u) / (d + 1),
            "urgent": float(d + 1 + ENDGAME_MARGIN >= self.turns_left),
        })]

    def explore_options(self, u: Unit, dist: list[float]) -> list[Task]:
        if self.turns_left <= MIN_EXPLORE_TURNS:
            return []
        mem = self.mem
        weights = WEIGHTS["explore"]
        cx, cy = mem.width // 2, mem.height // 2
        best: dict[tuple, tuple[float, int]] = {}
        for i, kind in enumerate(mem.terrain):
            if kind is not None or dist[i] == INF:
                continue
            x, y = mem.xy(i)
            center = max(abs(x - cx), abs(y - cy))
            score = weights.get("distance", 0.0) * dist[i] + weights.get("center", 0.0) * center
            region = ("explore", x // EXPLORE_REGION, y // EXPLORE_REGION)
            if region not in best or score > best[region][0]:
                best[region] = (score, i)
        top = sorted(best.items(), key=lambda item: -item[1][0])[:EXPLORE_OPTIONS]
        current = mem.tasks.get(u["unitId"])
        if current and current[0] == "explore" and mem.terrain[current[1]] is None and dist[current[1]] < INF:
            cell = current[1]
            x, y = mem.xy(cell)
            region = ("explore", x // EXPLORE_REGION, y // EXPLORE_REGION)
            top = [(region, (0.0, cell))] + [item for item in top if item[0] != region]
        tasks = []
        for region, (_, cell) in top:
            x, y = mem.xy(cell)
            tasks.append(self.task(u, "explore", cell, dist[cell], {
                "distance": dist[cell],
                "center": max(abs(x - cx), abs(y - cy)),
            }, key=region))
        return tasks

    def build_options(self, u: Unit, dist: list[float]) -> list[Task]:
        if not self.base_ok:
            return []
        return [
            self.task(u, "build", site, dist[site], {
                "gold": gold, "saved": saved, "distance": dist[site],
                "center": float(self.in_center(site)),
            }, key=("build",))
            for site, gold, saved in self.base_sites
            if dist[site] < INF
        ]

    def spawn_options(self, u: Unit, pos: int) -> list[Task]:
        if not self.spawn_ok:
            return []
        mining = pos in self.mem.ore and self.mem.tasks.get(u["unitId"]) == ("mine", pos)
        return [self.task(u, "spawn", pos, 0, {
            "on_base": float(self.mem.bases.get(pos) == self.team),
            "mining": float(mining),
        }, key=("spawn",))]

    def find_base_sites(self) -> list[tuple[int, int, float]]:
        """(site, gold claimed, turns saved per trip) next to gold far from our bases."""
        mem = self.mem
        enemy_bases = [b for b, owner in mem.bases.items() if owner != self.team]
        gold_cells = [c for c, (r, _) in mem.ore.items() if r == "gold"]
        sites: dict[int, tuple[int, int, float]] = {}
        for cell in gold_cells:
            min_return = BASE_MIN_RETURN_CENTER if BASE_MIN_RETURN_CENTER and self.in_center(cell) else BASE_MIN_RETURN
            if self.home[cell] < min_return or self.home[cell] == INF or not self.can_mine(cell):
                continue
            for site in mem.neighbors[cell]:
                if site in sites or mem.terrain[site] != "empty" or site in mem.bases or site in mem.ore:
                    continue
                if any(mem.manhattan(site, b) <= 2 for b in enemy_bases):
                    continue
                gold = sum(1 for g in gold_cells if mem.manhattan(g, site) <= 2)
                sites[site] = (site, gold, self.home[cell] - 1)
        return list(sites.values())

    def resolve(self, ready: list[Unit], options: dict[str, list[Task]]) -> dict[str, Task]:
        """Give each worker its best task; on a shared target the closest workers win.

        Workers propose tasks in score order. Each shared target holds the
        closest proposers that fit its capacity and rejects the rest, who then
        propose their next option (deferred acceptance, so it always settles).
        """
        next_option = {u["unitId"]: 0 for u in ready}
        held: dict[tuple, list[tuple[str, Task]]] = {}
        chosen: dict[str, Task] = {}
        free = [u["unitId"] for u in ready]
        while free:
            uid = free.pop()
            task = options[uid][next_option[uid]]
            next_option[uid] += 1
            chosen[uid] = task
            if task.key is None:
                continue
            group = held.setdefault(task.key, [])
            group.append((uid, task))
            group.sort(key=lambda entry: (entry[1].distance, -entry[1].score, entry[0]))
            remaining = task.capacity
            kept = []
            for other, t in group:
                share = min(t.need, remaining)
                if share >= min(t.need, MIN_SHARE):
                    kept.append((other, t))
                    remaining -= share
                else:
                    del chosen[other]
                    free.append(other)
            held[task.key] = kept
        return chosen

    def act(self, u: Unit, task: Task) -> Action:
        pos, _, prev = self.routes[u["unitId"]]
        if task.kind == "deposit":
            if self.mem.bases.get(pos) != self.team:
                return self.go_home(pos)
            if (self.inventory(u)["gold"] >= 3 and self.buy_iron_needed > 0
                    and self.turn < BUY_IRON_UNTIL and self.mem.gold_trades < MAX_GOLD_TRADES):
                self.iron_needed -= 1
                self.buy_iron_needed -= 1
                self.mem.gold_trades += 1
                return {"type": "trade", "from": "gold"}
            if self.inventory(u)["iron"] >= 3 and -self.iron_needed >= 3:
                self.iron_needed += 3
                return {"type": "trade", "from": "iron"}
            return {"type": "deposit"}
        if task.kind == "spawn":
            return {"type": "spawn"}
        if task.kind == "idle":
            return PASS
        if pos != task.target:
            return self.step_toward(pos, task.target, prev)
        if task.kind == "mine":
            return {"type": "mine"}
        if task.kind == "build" and self.units_at.get(pos, 0) == 1:
            return {"type": "build-base"}
        return PASS


PARAMS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tuned_params.json")


def load_params(path: str = PARAMS_FILE) -> bool:
    """Override WEIGHTS and rules with tune.py's results, unless LPC_NO_TUNED is set."""
    if os.environ.get("LPC_NO_TUNED") or not os.path.exists(path):
        return False
    with open(path) as f:
        params = json.load(f)
    for name, value in params.items():
        if "." in name:
            task, feature = name.split(".", 1)
            WEIGHTS.setdefault(task, {})[feature] = float(value)
        elif name in globals():
            globals()[name] = type(globals()[name])(value)
    return True


TUNED = load_params()
_memories: dict[tuple[str, str], Memory] = {}


def calculate_actions(state: BotState, identity: Identity) -> ActionsByEntity:
    view = mars_view(state)
    if view is None:
        return {}
    team = identity["teamId"]
    key = (state["match"]["matchId"], team)
    mem = _memories.get(key)
    if mem is None or view["turn"] < mem.turn:
        grid = view["map"]
        mem = _memories[key] = Memory(grid["width"], grid["height"])
    mem.update(view)
    return Planner(mem, view, team, state["match"]["maxTurns"]).plan()
