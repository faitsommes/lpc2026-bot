# LPC 2026 bot — Team Chaches (Utah State University)

A Python bot for the Lucid Programming Competition 2026 (LPC 2026), a team programming
competition run by Lucid Software. Each team writes a bot for a 16-team, 480-turn
resource-strategy game: mine gold and iron, build workers and bases, and finish with the
most gold in the bank.

We competed as a team of three: Daniel Corbalan Carbonell, Alejandro Marin Palazon and Kevin Silver.

**Result: Utah State University winners and 7th of 16 overall** in the tournament final.

## Results

Tournament (ranked matches, 16 teams each):

| Match | Bot version | Place | Gold |
|---|---|---|---|
| Tournament 1, round 1 | GA champion | 3rd | 399 kg |
| Tournament 1, round 2 | GA champion | 6th | 372 kg |
| Tournament 2, round 1 | GA champion | 7th | 342 kg |
| **Final** | Top-4 profile | **7th** | **386 kg** |

Practice matches on the official server before the tournament:

| Opponents | Bot version | Place | Gold |
|---|---|---|---|
| 7 human teams + 8 Intermediate bots | v1 | 3rd of 16 | 356 kg |
| 8 human teams + 7 Intermediate bots | v2 | **1st of 16** | 359 kg |
| 15 human teams | GA champion | 2nd of 16 | 316 kg |
| 15 Intermediate bots (two maps) | GA champion | 1st, 1st | 680 kg, 648 kg |

## The game in brief

Each turn every worker moves (8 directions), mines 1 kg, deposits at a base, trades
3 kg of one resource for 1 kg of the other, spawns a worker (Fibonacci iron cost) or builds
a base (6 kg iron). Vision is limited to 3 tiles, a base claims ore within 2 tiles, and a
16×16 centre holds richer gold. The competition site is no longer online, so this summary
covers the rules the bot relies on.

## How the bot works ([`bot/strategy.py`](bot/strategy.py))

A short overview; [docs/ENGINEERING.md](docs/ENGINEERING.md) covers the architecture,
tuning, validation and lessons in detail.

- **Map memory and pathfinding.** The bot remembers every tile it has seen and plans
  routes with Dijkstra, counting the extra turns that mountains and craters cost.
- **A scored state machine.** Each worker is always in one state: mine, deposit, explore,
  build a base, spawn a worker, or idle. Each state has a moving phase and an acting phase.
  Every turn each worker scores its options as a linear combination of features,
  `score = Σ weight × feature`, for example kg-per-turn of a trip, distance, a rival being
  closer, or a site being in the rich centre. All weights live in one table, so behaviour
  is tuned by changing numbers.
- **Closest worker wins.** When several workers want the same target (a deposit with
  limited ore, an exploration region, the single base build or spawn per turn), the closest
  ones keep it and the rest fall back to their next option. This is a deferred-acceptance
  matching, so it always settles.
- **Economy rules.** Hard rules decide what the team may afford: when to spawn, when to
  build a base, buying iron with gold early (capped), and returning home before the match
  ends.

## Tooling

| File | What it does |
|---|---|
| [`bot/sim.py`](bot/sim.py) | Local approximation of the game, with Novice-like and Intermediate-like opponents, to test strategies in seconds |
| [`bot/tune.py`](bot/tune.py) | Coordinate descent with exponential search, one parameter at a time, checked on held-out games |
| [`bot/grid.py`](bot/grid.py) | Grid search over parameter combinations, split across machines |
| [`bot/ga.py`](bot/ga.py) | Genetic algorithm: 16 agents play each other, the top 2 survive and the other 14 are their mutants (run locally and on Google Colab) |
| [`bot/practice.py`](bot/practice.py) | Plays bot versions in practice matches on the official server, on the same maps, to compare them fairly |
| [`bot/replay.py`](bot/replay.py) | Downloads a finished match's full replay and summarises every team's strategy |
| [`bot/run_forever.sh`](bot/run_forever.sh) | Keeps the bot connected during the tournament and restarts it after each match or a dropped connection |

## What we learned

- **Measure on the real game.** The simulator once suggested extra workers didn't pay off.
  Practice matches on the official engine showed the opposite.
- **Study the winners.** Replays of the top teams showed what mattered most: bases close to
  the rich central gold, built early, often paid for by trading gold for iron.
- **Robustness matters.** The server was slow and sometimes unreachable, so the bot
  restarts itself, and background experiments ran at low CPU priority during live matches.
- **Big changes have side effects.** In the final, prioritising early bases delayed the
  first extra workers. Measuring behaviour, not only score, would have caught it.

## Running it

Requires Python 3.9+ and no extra packages. The simulator and all the tuning tools run
locally:

```bash
cd bot && python3 sim.py --games 5 --opponents mixed
```

`tuned_params.json` holds the final version's parameters and is loaded automatically
(set `LPC_NO_TUNED=1` to use the defaults in `strategy.py`).

Playing on the competition server (`main.py`, `run_forever.sh`, `practice.py`,
`replay.py download`) needed the server and `bot_client.py` from Lucid's official Python
starter. Neither is available any more, and the client was Lucid's file, so it is not
included here.

## Credits

- Team Chaches, Utah State University: Daniel Corbalan Carbonell, Alejandro Marin Palazon and Kevin
  Silver.
- The game, its server and the starter client are by Lucid Software.

## License

MIT, see [LICENSE](LICENSE). The game and Lucid's starter client are not covered by it.
