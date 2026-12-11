# Training an agent

Everything about the learning part of the project. Commands are run from the repository root; `make` lists them all.

## How the agent learns

The agent plays 64 games at the same time. For every new piece, a small neural network looks at each board and picks **where the piece
goes**. The game replies with what happened, and we turn that into a number, the **reward**: positive for good things (clearing lines,
filling gaps), negative for bad ones (leaving holes, building towers, dying). The network is then adjusted so that placements leading
to more reward become more likely. The method is called DQN (deep Q-learning); `train.py` explains the loop step by step.

**What the agent sees:** the locked blocks, which piece is falling, the next piece, and how fast gravity is (the `speed`).

**What it can do, once per piece:** pick one of 40 placements, `rotation * 10 + column` (the column of the piece's leftmost cell). The game plays it out
as a player would: turns, then sidesteps one column per frame, then a hard drop, so gravity keeps pulling the piece down meanwhile. A placement the
piece cannot reach before it lands (or that is blocked) is *illegal*. The network still outputs 40 numbers, but illegal placements are masked
out before choosing and before looking ahead (`legal_only` in `features.py`). Early in a game gravity is slow and almost everything is reachable;
the mask starts to matter once the speed has risen (after roughly 55 lines gravity is about 3 frames per row). A rotation that repeats an earlier shape
(three of the four rotations of the O, two of the I, S and Z) is not offered, so a piece has at most 34 placements. Tucking a piece under an overhang is not a placement.
The speed is part of what the network sees, so it can learn that time is short.

(Runs made before 2026-12-10 played frame by frame with 7 actions; they stay in `runs/` and in `EXPERIMENTS.md`. Their numbers are per frame and cannot be compared with
per-piece numbers; `make runs` and `make report` label which is which. The dashboard and `make eval` only work for placement runs.)

## The reward in plain words

| Term | What earns or costs reward |
|---|---|
| `lines` | Clearing lines: 10 / 30 / 50 / 80 points for 1 / 2 / 3 / 4 lines at once. The main goal. |
| `density` | Placing a piece in rows that are already nearly full. |
| `coverage` | Filling up the bottom row. |
| `tower` | Penalty for a jagged surface; tall narrow stacks are very jagged. |
| `pits` | Reward for filling an open gap in the surface, penalty for digging a new one. |
| `holes` | Penalty for burying an empty cell under a block (it can't be filled until the rows above clear). |
| `clean` | Small bonus for a piece that creates no hole and no extra jaggedness. |
| `death` | Penalty when the game ends. |

Every step is one piece, so there is no time penalty (the agent cannot stall) and no ghost shaping (those belonged to the frame-by-frame agent).
Rewards are not tuned for placements yet; they are the old values.

All sizes are settings you can change (below). Each term is logged separately, so the charts show what drives the agent.

## Everyday tasks

| I want to... | Run |
|---|---|
| train | `make train NAME=myrun STEPS=200000` (one step = one piece on each of 64 boards) |
| change a setting | `make train ARGS="--gamma 0.995 --death 5"` (all settings: `python -m training.train --help`; the learning rate now defaults to 3e-4, see `EXPERIMENTS.md`) |
| watch training live | `make plot` (second terminal), open the `training.html` it prints |

**Reading the dashboard** (one interactive page, top to bottom: charts fill the window, hover shows exact values, drag zooms, double-click resets, a click on a chart or a board shows that test's games. It is plain HTML + uPlot, vendored in `training/web/`, so it works offline. `make plot` only writes a small `data.js` from the run's files and the browser re-reads it every 15 s: nothing is drawn in Python, so it does not slow training):
the headline gives the best model, the latest test and a verdict (LEARNING / PLATEAU / GETTING WORSE, from a straight-line fit to the last 6 greedy
tests, flagged when the slope is more than 2 standard errors); *THE MODEL* (red) is the greedy test (no random actions, the same test `make eval` runs):
lines and score per game and lines per 1000 pieces, with ±1 standard error, the gold star = best model, grey = training log, thin lines = earlier placement runs;
*WHAT THE MODEL DOES*: which rotations and columns it picks, its speed (frames per placement: turns + sidesteps + the drop) and holes / height / bumpiness at game over;
*THE MODEL'S BOARDS*: how its games end, holes in red; *WHILE TRAINING* (grey, exploring, so optimistic): reward, reward by term, Q-value, loss.

Every training run gets its own folder, `runs/<time>[-name]/`, and `runs/latest` points at the newest:

```
model.keras        the trained network
training_log.csv   one row of statistics per 2000 iterations (what the charts show)
config.json        every setting used, plus the git commit, so a result can always be reproduced
evals.jsonl        one line per `make eval` of this model
best.keras         the model that survives longest: while training, the best greedy test so far; at the end, the winner of the final re-test (rank.json). What `make eval` and `make watch` use
model_ema.keras    the smoothed copy of the weights (exponential moving average, `--ema-decay`); checkpoints_ema/ has it at each test. Only measured, never used for training
rank.json          the final re-test: the top checkpoints and the final model on fresh boards, pieces per game with standard errors, ties (`make rank` redoes it)
greedy_eval.jsonl  the live model tested without random actions every --eval-every steps (the plot's red dots)
checkpoints/       the model at each of those steps: test any with `make eval ARGS="--model runs/<run>/checkpoints/step_00100000.keras"`
```

**Which model is "the model"?** Not the last one: a DQN agent's skill swings from checkpoint to checkpoint, and the training log
(exploring, weights moving) looks better than any single snapshot. So training tests the live model greedily every `--eval-every`
steps and keeps the one with the most lines cleared as `best.keras`. Trust the greedy tests (the red dots in the plot), not the training log.
`make eval ARGS="--model final"` tests the last model instead.

**Reading `make eval`:** `--steps` is how many pieces each of the 64 boards gets. `lines` per `pieces` (the dashboard's *lines per 1000 pieces*) is the number to compare:
a good agent may never lose, so games that did not end are not counted in `lines_per_game` / `pieces_per_game`. `frames_per_placement_*` is how many frames the
turns, sidesteps and drop of a placement took: the time the agent needs, which matters once gravity is fast.

## Reading the code

Start at `__init__.py` in this folder: it lists the files in the order to read them (`config`, `features`, `rewards`, `model`, `train`).
Each file starts with a plain-language explanation of what it does.

## Troubleshooting

- **Lines cleared stays near zero for a long time:** the line reward is rare compared to the other terms. Lower `--holes` and `--tower`, or raise `--line-reward`.

## Glossary

- **Reward:** the number the agent tries to maximise; defined in `rewards.py`.
- **Q-value:** the network's guess of how much total reward an action will bring from now on.
- **epsilon (`eps`):** the chance of a random action instead of the best one. High early (explore), low late (use what it learned).
- **gamma:** how much future reward counts compared to immediate reward (close to 1 = far-sighted).
- **Lock:** the moment a piece lands and becomes part of the board. **Placement:** where the agent puts a piece (rotation and column); **legal** if the piece can get there before gravity lands it.
- **Hole:** an empty cell with a block somewhere above it. **Pit:** an open gap in the surface, a column lower than both neighbours.
- **Run:** one training session and its folder in `runs/`.
