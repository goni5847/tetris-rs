"""A trivial agent to try the viewer with: moves toward a random column and drops. Not a learner."""
import numpy as np
import tetris

_rng = np.random.default_rng(1)
target = 4


def act(obs):
    global target
    cols = np.flatnonzero(obs["piece"].any(axis=0))
    if not len(cols):
        return tetris.NOOP
    left = cols[0]
    if left < target:
        return tetris.RIGHT
    if left > target:
        return tetris.LEFT
    target = int(_rng.integers(0, 7))
    return tetris.HARD_DROP
