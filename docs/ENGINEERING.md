# Engineering notes

How the bot is built, how we tuned it, how we checked it against the real game, and what
we would do differently.

## 1. Bot architecture

The bot runs one **perceive → plan → decide → resolve conflicts → act** cycle per turn,
in about 6–9 ms. The limit was 1 second per turn.

### Perception and memory
- Vision is limited to 3 tiles, so the bot keeps a **persistent map model**: terrain, ore
  deposits with their remaining amounts, and both our bases and rival bases.
- Tiles it has never seen are treated as walkable (optimistic planning) and corrected once
  they come into view.

### Pathfinding
- **8-direction Dijkstra** with a per-tile entry cost: 1 for plain ground, 3 for mountains
  and craters, and blocked for enemy bases.
- One Dijkstra **from each worker** gives its distance to every target.
- One **reverse, multi-source Dijkstra from all our bases** gives the "distance home" from
  any tile. It is computed once per turn and shared by all workers.

### Decision: a scored finite-state machine
- **States:** mine, deposit, explore, build a base, spawn a worker, and idle. Each state
  has a moving phase and an acting phase.
- Each turn, every worker lists its feasible options and scores each one as
  `score = Σ wᵢ · fᵢ`. Example features:
  - kg per turn over the whole trip (go, mine, return, deposit);
  - distance;
  - whether a rival worker is closer to the target;
  - whether the target is in the rich centre;
  - continuity with last turn's state, to stop workers switching targets every turn.
- **Hard rules are kept separate from preferences.** Infeasible actions are filtered out
  rather than scored: mining ore claimed only by rivals, trips that end after turn 480,
  invalid base sites, and construction we cannot pay for. This means an optimizer
  changing weights can never break the game's rules.

### Conflict resolution: deferred acceptance
- Every shared resource has a **capacity**: the kg left in a deposit, one worker per
  exploration region, one base build and one spawn per turn.
- Workers propose their options in score order. Each resource **keeps the closest
  proposers** up to its capacity and rejects the rest, who move on to their next option.
- This is a variant of Gale–Shapley, so it always settles on a stable assignment.

### Economy
- Rules for when to spawn workers (Fibonacci iron cost), when to build bases, how much iron
  is worth as the match goes on, and how many times and until which turn to trade gold for
  iron.
- Every one of these is a **parameter**, so it can be optimized.

## 2. Simulation and optimization

### Simulator ([`bot/sim.py`](../bot/sim.py))
- An approximate reimplementation of the engine from the published rules: movement and
  obstacle cooldowns, mining, territory claims, deposit respawns, vision, and the in-turn
  resolution order.
- **Deterministic seeds**, so versions can be compared on exactly the same games (paired
  comparisons).
- **Two kinds of opponents:**
  - replicas of the server's "Novice" bot;
  - a copy of our own bot capped like the server's "Intermediate" bot (3 workers, 2 bases),
    to make the simulator more demanding.

### Optimization in three stages
1. **Coordinate descent with exponential search** ([`bot/tune.py`](../bot/tune.py)), one
   parameter at a time:
   - steps of v±s, v±2s, v±4s…, followed by bisection;
   - a change is kept only if it gains at least a set number of kg, so the search does not
     chase noise;
   - scored on separate **training and validation seeds**, to catch overfitting.
2. **Grid search** ([`bot/grid.py`](../bot/grid.py)), to capture parameter interactions
   that one-at-a-time search misses (for example, iron value × its decay over time).
3. **Genetic algorithm with self-play** ([`bot/ga.py`](../bot/ga.py)):
   - a population of 16 agents plays **16-team matches against each other**, with seats
     shuffled each match;
   - agents are ranked by average placement; the top 2 survive and 7 mutants are bred from
     each (log-normal mutation for decimals, discrete steps for integers);
   - **4 independent runs** with different seeds, 7 generations each; the champion was
     chosen by a separate evaluation on fresh games.

### Compute
- Evaluations run in parallel with `ProcessPoolExecutor` on a laptop (15 cores).
- Also on **Google Colab** machines with 24 vCPUs, driven from the terminal with Google's
  Colab CLI: upload code, start background jobs, download results, and shut the machine
  down to save compute units.

## 3. Validation against the real game

- **Finding the site's endpoints:** the competition website's client code showed how it
  created practice matches, downloaded a finished match's full-visibility history, and
  aborted matches. We used the same requests from our own scripts.
- **A real-server test bench** ([`bot/practice.py`](../bot/practice.py)): it played
  practice matches against the server's Intermediate bots **on the same seed for every
  version**, giving fair comparisons on the official engine.
- **Replay analysis** ([`bot/replay.py`](../bot/replay.py)): it rebuilds each match turn by
  turn and computes per-team metrics:
  - workers and bases over time;
  - average distance from where gold was mined to the nearest base;
  - share of gold mined in the centre;
  - how workers spent their turns (mining, moving, depositing).

  We used it to copy what the winners did and to find concrete bugs in our bot, such as a
  rule that stopped it building bases close to gold even when it had iron to spare.

## 4. Running it during the tournament

- **An always-on process** ([`bot/run_forever.sh`](../bot/run_forever.sh)) joined every
  assigned match on its own and **restarted automatically** if the server dropped it. The
  server was slow and unstable and disconnected us twice.
- **Latency diagnosis:** we measured that late turns came from the server (0.4–2.5 s
  responses), not from the bot (6 ms per turn).
- **Resource isolation:** background experiments ran at low CPU priority (`nice`) so they
  never took CPU from the live bot. Our last matches had 0 late turns.

## 5. What we would do differently

1. **A much faster simulator** (C++, Rust, or at least PyPy).
   - A game against Intermediate-like opponents took about 20 s, and a 16-agent self-play
     game about 60–75 s.
   - That limited us to 3 games per generation and 7 generations, and with so few games
     much of the selection was luck.
   - Most of the time went into building each team's view and running Dijkstra; both can
     be made much faster.
2. **Calibrate the simulator against real data.** Several times the simulator rewarded the
   opposite of what worked in real matches (more workers, central bases). We would use
   replays to fit the simulator to reality: contention for the centre, deposit respawns,
   and opponents that behave like human teams.
3. **Handle noise statistically:** more games per evaluation, significance tests, and
   common random numbers across every comparison.
4. **Optimize behaviour, not just gold.** In the final, the top-4 profile delayed our first
   extra workers to turns 14–15 instead of 1–3. A metric such as "workers by turn 20" would
   have caught it.
5. **Collect replays from day one.** Analysing the top teams improved the bot more than
   anything else, and we found that out late.
