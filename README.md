# tetris-rs

A small deterministic Tetris (10 wide, 20 high) in Rust, for training agents from Python.

```
crates/
  tetris-core/   the game: rules (game.rs), pieces (piece.rs), seeded 7-bag (rng.rs), a batch of games (vec.rs). No UI.
  tetris-tui/    the terminal player (binary `play`)
  tetris-py/     PyO3 bindings, built by maturin as the native module tetris._tetris
python/tetris/   the Python package: __init__.py, type stubs, watch.py (viewer), demo_agent.py
examples/        bench.py
tests/           test_python.py
```

- Setup: `make venv` (once), then `make develop` builds the Rust extension and installs the package in editable mode.
- Play it: `make play` (arrows or a/d move, s soft drop, x/up rotate cw, z rotate ccw, space hard drop, p pause, r restart, q quit). The `▒▒` outline is the ghost: where the piece will land.
- Watch an agent: `.venv/bin/python -m tetris.watch --agent my_agent:act`, where `my_agent.py` has `act(obs) -> action`; try `--agent tetris.demo_agent:act`. Run it in a second terminal while training.
- Tests: `make test` (Rust tests and the Python smoke tests). Speed: `make bench N=256`.

## Python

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
`speed` rows per frame. `info`: `lines`, `score_delta`, `locked`, `done`, `episode_score`, `episode_lines`, `episode_pieces`.
Finished games restart by themselves: `done` marks the frame the old game ended, `obs` already shows the new one.
`tetris.Tetris(seed)` is one game with plain numbers instead of arrays, plus `.render()`.
The reward is yours to build from `lines`, `score_delta`, `locked` and `done`.

## Rules
Standard piece shapes and rotation states, 7-bag, next-piece preview, no hold. Wall kicks are simplified (sideways by 1 or 2, or up
by 1), not the official tables. Gravity starts at 30 frames per row and gets 4% faster with every cleared line, up to one row per
frame. Points: 100/300/500/800 for 1/2/3/4 lines. The level (a label) rises every 10 lines.
