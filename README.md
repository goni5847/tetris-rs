# tetris-rs

A fast Tetris game (10 wide, 20 high) written in Rust, plus a Python program that teaches an AI agent to play it by trial and error.

## Quick start

```
make sync                             # once: set up Python and build the Rust game
make play                             # play it yourself in the terminal (arrows move, space drops, q quits)
make train NAME=first                 # train an agent; results go to runs/<time>-first/
make plot                             # in a second terminal: interactive live dashboard, open the training.html it prints
make eval                             # test the trained agent
make watch AGENT=training.agent:act   # watch it play (the trained agent picks where each piece goes; you see the frames it takes)
```

`make` on its own lists every command. `make test` runs all tests.

## What is where

```
training/        the learning: an agent that tries moves, gets rewards and improves   (Python)  -> training/README.md
python/tetris/   the `tetris` Python package: control many games at once              (Python)
crates/          the game itself: rules, pieces, scoring, terminal player             (Rust)
runs/            results of every training run (git-ignored)
tests/           checks for the game and for the rewards
examples/        bench.py: how many game steps per second the game runs
```

Each layer only uses the one below it, so you can also write your own agent on top of the game (next section).

## Using the game from Python

```python
import numpy as np, tetris

env = tetris.VecTetris(256, seed=0)        # 256 games, one call per frame
obs = env.reset()                           # dict of numpy arrays
while True:
    actions = np.random.randint(0, 7, 256)  # your agent goes here
    obs, info = env.step(actions)
```

Actions (per frame, like a human's keys): 0 noop, 1 left, 2 right, 3 rotate cw, 4 rotate ccw, 5 soft drop, 6 hard drop.

`obs`: `board` (n,20,10) locked cells 0..7, `piece` (n,20,10) falling piece, `current` and `next` piece kind 0..6 (I O T S Z J L),
`speed` rows per frame. `info`: `lines`, `score_delta`, `locked`, `done`, `episode_score`, `episode_lines`, `episode_pieces`, `frames`.
Finished games restart by themselves: `done` marks the frame the old game ended, `obs` already shows the new one.
`tetris.Tetris(seed)` is one game with plain numbers instead of arrays, plus `.render()`.
The reward is yours to build from `lines`, `score_delta`, `locked` and `done`.

**One piece at a time.** Instead of single frames, an agent can choose where each piece goes:

```python
mask = env.placements()                     # (n, 40) bool: which placements the piece can still reach
obs, info = env.step_place(choices)         # choices: placement = rotation * 10 + leftmost column; ValueError if one is illegal
```

A placement is carried out as a player would: turn, slide sideways one column per frame, hard drop. Every frame is a real game frame, so gravity
pulls the piece down meanwhile: when it is fast (many cleared lines) the piece may land before it reaches a far column, and that placement is
not legal. `info["frames"]` says how many frames the placement took. Rotation states that look the same (O has one shape, I, S and Z two) are
offered once; tucking a piece under an overhang is not offered. `env.episode_boards()` returns the final board of each slot's last finished game, and
`tetris.Tetris` has `placements()` and `plan(placement)` (the frame actions that do it).

## Rules
Standard piece shapes and rotation states, 7-bag, next-piece preview, no hold. Wall kicks are simplified (sideways by 1 or 2, or up
by 1), not the official tables. Gravity starts at 30 frames per row and gets 4% faster with every cleared line, up to one row per
frame. Points: 100/300/500/800 for 1/2/3/4 lines. The level (a label) rises every 10 lines.
