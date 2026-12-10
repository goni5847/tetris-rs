"""Fast deterministic Tetris (10x20) for training agents. The game is Rust (`tetris._tetris`); see README.md.

    env = tetris.VecTetris(256, seed=0)
    obs = env.reset()
    obs, info = env.step(actions)          # actions: integer array of length 256, values 0..6

Or one piece at a time: `env.placements()` says where each piece can go, `env.step_place(p)` puts it there (p = rotation * 10 + column).
"""

from ._tetris import (
    HARD_DROP,
    HEIGHT,
    LEFT,
    NOOP,
    NUM_ACTIONS,
    NUM_PLACEMENTS,
    PIECE_NAMES,
    RIGHT,
    ROTATE_CCW,
    ROTATE_CW,
    SOFT_DROP,
    WIDTH,
    Tetris,
    VecTetris,
)

__all__ = [
    "HARD_DROP",
    "HEIGHT",
    "LEFT",
    "NOOP",
    "NUM_ACTIONS",
    "NUM_PLACEMENTS",
    "PIECE_NAMES",
    "RIGHT",
    "ROTATE_CCW",
    "ROTATE_CW",
    "SOFT_DROP",
    "WIDTH",
    "Tetris",
    "VecTetris",
]
