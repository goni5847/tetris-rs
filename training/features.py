"""What the network sees, and statistics of a board. Numpy only."""
import numpy as np
import tetris

H, W = tetris.HEIGHT, tetris.WIDTH
N_KINDS = len(tetris.PIECE_NAMES)
INPUT_DIM = H * W + 2 * N_KINDS + 1  # locked cells, one-hot falling piece, one-hot next piece, gravity speed
_EYE = np.eye(N_KINDS, dtype=np.float32)


def encode(obs):
    """Observation dict -> (n, INPUT_DIM) float32: locked cells, one-hot falling piece, one-hot next piece, speed (rows per frame, 0.03..1).

    The falling piece is not drawn: the agent picks where it goes, so only which piece it is matters."""
    n = len(obs["next"])
    board = (obs["board"] > 0).reshape(n, -1)
    return np.concatenate([board, _EYE[obs["current"]], _EYE[obs["next"]], obs["speed"][:, None]], axis=1).astype(np.float32)


def legal_only(q, mask):
    """Q-values with -inf wherever the placement is not legal, so no argmax or max ever picks it."""
    return np.where(mask, q, -np.inf)


def random_legal(mask, rng):
    """One uniformly random legal placement per row of `mask` (n, 40)."""
    return np.argmax(legal_only(rng.random(mask.shape), mask), axis=1)


def placement_share(counts):
    """Counts per placement (40,) -> (percent per rotation (4,), percent per leftmost column (10,)); placement = rotation * 10 + column."""
    share = 100 * np.asarray(counts, float).reshape(4, W) / max(np.sum(counts), 1)
    return share.sum(axis=1), share.sum(axis=0)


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
