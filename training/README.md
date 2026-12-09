# Training an agent

Everything about the learning part of the project. Commands are run from the repository root; `make` lists them all.

## How the agent learns

The agent plays 64 games at the same time. In every frame, a small neural network looks at each board and picks an action
(left, right, rotate, drop, ...). The game replies with what happened, and we turn that into a number, the **reward**: positive
for good things (clearing lines, filling gaps), negative for bad ones (leaving holes, building towers, waiting, dying).
The network is then adjusted so that actions leading to more reward become more likely. After many thousands of frames it plays
noticeably better. The method is called DQN (deep Q-learning); `train.py` explains the loop step by step.

**What the agent sees:** the locked blocks, the falling piece, the *ghost* (the outline of where the piece would land if you dropped
it now, exactly what a human player sees), and the next piece.

**What it can do, every frame, like a human with a keyboard:** nothing, left, right, rotate clockwise, rotate counter-clockwise,
soft drop (one row down), hard drop (straight to the bottom).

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
| `time` | Small penalty for every frame, so the agent doesn't stall and wait for gravity. |
| `death` | Penalty when the game ends. |
| `shape` | Ghost shaping: the same judgement applied to the *ghost* every frame, so moving and rotating get feedback before the piece lands. It cannot be farmed (left then right nets zero). |

All sizes are settings you can change (below). Each term is logged separately, so the charts show what drives the agent.

## Everyday tasks

| I want to... | Run |
|---|---|
| train | `make train NAME=myrun STEPS=500000` |
| change a setting | `make train ARGS="--gamma 0.995 --time 0.02"` (all settings: `python -m training.train --help`; the learning rate now defaults to 3e-4, see `EXPERIMENTS.md`) |
| watch training live | `make plot` (second terminal), open the `training.html` it prints |

**Reading the dashboard** (one interactive page, top to bottom: charts fill the window, hover shows exact values, drag zooms, double-click resets, a click on a chart or a board shows that test's games. It is plain HTML + uPlot, vendored in `training/web/`, so it works offline. `make plot` only writes a small `data.js` from the run's files and the browser re-reads it every 15 s: nothing is drawn in Python, so it does not slow training):
the headline gives the best model, the latest test and a verdict (LEARNING / PLATEAU / GETTING WORSE, from a straight-line fit to the last 6 greedy
tests, flagged when the slope is more than 2 standard errors); *THE MODEL* (red) is the greedy test (no random actions, the same test `make eval` runs):
lines and score per game and lines per 1000 frames, with ±1 standard error, the gold star = best model, grey = training log, thin lines = earlier runs;
*WHAT THE MODEL DOES*: its action mix, speed (frames per piece) and holes / height / bumpiness at game over; *THE MODEL'S BOARDS*: how its games end,
holes in red; *WHILE TRAINING* (grey, exploring, so optimistic): reward, reward by term, Q-value, loss. Runs that did not record the details
(made before this) show the training log in those panels, labelled as such.

Every training run gets its own folder, `runs/<time>[-name]/`, and `runs/latest` points at the newest:

```
model.keras        the trained network
training_log.csv   one row of statistics per 2000 iterations (what the charts show)
config.json        every setting used, plus the git commit, so a result can always be reproduced
evals.jsonl        one line per `make eval` of this model
best.keras         the model with the best greedy test during training: what `make eval` and `make watch` use
greedy_eval.jsonl  the live model tested without random actions every --eval-every steps (the plot's red dots)
checkpoints/       the model at each of those steps: test any with `make eval ARGS="--model runs/<run>/checkpoints/step_00100000.keras"`
```

**Which model is "the model"?** Not the last one: a DQN agent's skill swings from checkpoint to checkpoint, and the training log
(exploring, weights moving) looks better than any single snapshot. So training tests the live model greedily every `--eval-every`
steps and keeps the one with the most lines cleared as `best.keras`. Trust the greedy tests (the red dots in the plot), not the training log.
`make eval ARGS="--model final"` tests the last model instead.

**Reading `make eval`:** `frames_per_piece_*` is how long a piece takes from appearing to landing. A healthy agent is well under
100; if it is hundreds, the agent is stalling (waiting for gravity). `lines_per_game` and `pieces_per_game` show how well it plays.

## Reading the code

Start at `__init__.py` in this folder: it lists the files in the order to read them (`config`, `features`, `rewards`, `model`, `train`).
Each file starts with a plain-language explanation of what it does.

## Troubleshooting

- **The agent just waits and moves sideways (`noop`/`left`/`right` dominate, long `frames_per_piece`):** raise `--time`, or lower `--holes`.
- **Lines cleared stays near zero for a long time:** the line reward is rare compared to the other terms. Lower `--holes` and `--tower`, or raise `--line-reward`.

## Glossary

- **Reward:** the number the agent tries to maximise; defined in `rewards.py`.
- **Q-value:** the network's guess of how much total reward an action will bring from now on.
- **epsilon (`eps`):** the chance of a random action instead of the best one. High early (explore), low late (use what it learned).
- **gamma:** how much future reward counts compared to immediate reward (close to 1 = far-sighted).
- **Lock:** the moment a piece lands and becomes part of the board. **Ghost:** where it would land if dropped now.
- **Hole:** an empty cell with a block somewhere above it. **Pit:** an open gap in the surface, a column lower than both neighbours.
- **Run:** one training session and its folder in `runs/`.
