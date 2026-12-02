"""Fast deterministic Tetris (10x20) for training agents. The game is Rust (`tetris._tetris`); see README.md.

    env = tetris.VecTetris(256, seed=0)
    obs = env.reset()
    obs, info = env.step(actions)          # actions: integer array of length 256, values 0..6
"""

from ._tetris import (
    HARD_DROP,
    HEIGHT,
    LEFT,
    NOOP,
    NUM_ACTIONS,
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
    "PIECE_NAMES",
    "RIGHT",
    "ROTATE_CCW",
    "ROTATE_CW",
    "SOFT_DROP",
    "WIDTH",
    "Tetris",
    "VecTetris",
]
