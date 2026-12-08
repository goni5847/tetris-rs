"""What the network sees, and statistics of a board. Numpy only."""
import numpy as np
import tetris

H, W = tetris.HEIGHT, tetris.WIDTH
N_KINDS = len(tetris.PIECE_NAMES)
INPUT_DIM = H * W * 3 + N_KINDS  # locked cells, falling piece, ghost (landing spot), one-hot next piece
ACTION_NAMES = ["noop", "left", "right", "rot_cw", "rot_ccw", "soft", "hard"]  # in the order of tetris.NOOP .. tetris.HARD_DROP
_EYE = np.eye(N_KINDS, dtype=np.float32)


def encode(obs):
    """Observation dict -> (n, INPUT_DIM) float32: locked cells, falling piece, ghost, one-hot next piece."""
    n = len(obs["next"])
    planes = [(obs[k] > 0).reshape(n, -1) for k in ("board", "piece", "ghost")]
    return np.concatenate([*planes, _EYE[obs["next"]]], axis=1)  # bool planes + float32 one-hot -> float32


def surface(filled):
    """(n, 4) float32 for boolean boards (n, 20, 10): buried holes, total column height, bumpiness, total pit depth.

    hole  : empty cell with a block somewhere above it
    bumpiness : sum of height differences between neighbouring columns
    pit   : an open gap, a column lower than both neighbours (a wall counts as a tall neighbour); depth = how much lower
    """
    n = len(filled)
    top = np.where(filled.any(axis=1), filled.argmax(axis=1), H)  # (n, 10) first filled row per column
    heights = H - top
    above = np.cumsum(filled, axis=1) > 0
    holes = (above & ~filled).sum(axis=(1, 2))
    bumpy = np.abs(np.diff(heights, axis=1)).sum(axis=1)
    padded = np.concatenate([np.full((n, 1), H), heights, np.full((n, 1), H)], axis=1)
    pits = np.clip(np.minimum(padded[:, :-2], padded[:, 2:]) - heights, 0, None).sum(axis=1)
    return np.stack([holes, heights.sum(axis=1), bumpy, pits], axis=1).astype(np.float32)
