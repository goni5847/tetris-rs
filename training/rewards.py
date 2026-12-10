"""What counts as playing well. The reward of one placement is the sum of the terms below; each is logged separately
(columns r_<term> in the training log), so you can see what is driving the agent. Numpy only.

One step of the agent is one piece: it is put somewhere, locks, and these terms judge the board it leaves:

  lines     big points for clearing 1, 2, 3 or 4 lines at once (config: line_reward)
  density   the piece landed in rows that were already nearly full. 0 = empty row, 1 = one gap from complete
  coverage  how much fuller the bottom row became
  tower     penalty for a jagged surface (a tall narrow stack is very jagged)
  pits      reward for filling an open gap in the surface, penalty for digging a new one.
            Not paid if the same piece also buried a hole, otherwise roofing over a pit would pay more than the hole costs
  holes     penalty for burying an empty cell under a block (it can't be filled until the rows above clear)
  clean     small bonus for a piece that made no new hole and no extra jaggedness
  death     penalty when the game ends

There is no time penalty: the agent does not pick frames, only placements, so it cannot stall. (Gravity still limits which
placements are reachable; see `tetris.VecTetris.placements`.)

Terms that need the board's holes, height, bumpiness or pits use `features.surface`.
"""
import numpy as np

from .features import surface

TERMS = ["lines", "density", "coverage", "tower", "pits", "holes", "clean", "death"]  # = reward_terms' keys, in order


def masked(mask, x):
    return np.where(mask, x, 0.0).astype(np.float32)


def row_fill(board, cells):
    """(n,) mean fill fraction (of boolean `board`) of the rows that `cells` touches."""
    rows = cells.any(axis=2)
    return (board.mean(axis=2) * rows).sum(axis=1) / np.maximum(rows.sum(axis=1), 1)


def pit_credit(d_holes, d_pits, weight):
    """Reward for the change in pit depth; a piece that creates a hole cannot be paid for 'filling' a pit by roofing it."""
    return -weight * np.where(d_holes > 0, np.maximum(d_pits, 0), d_pits)


def surface_terms(d, ok, cfg):
    """Terms from d = surface(board after) - surface(board before): change in holes, height, bumpiness, pit depth."""
    clean = ok & (d[:, 0] <= 0) & (d[:, 2] <= 0)
    return {
        "tower": masked(ok, -cfg.tower * d[:, 2]),
        "pits": masked(ok, pit_credit(d[:, 0], d[:, 3], cfg.pits)),
        "holes": masked(ok, -cfg.holes * d[:, 0]),
        "clean": masked(clean, cfg.clean),
    }


def reward_terms(prev_board, obs, info, cfg, surf_prev):
    """Reward split into named terms, plus what to carry to the next step: (terms, surf).

    `prev_board` and `surf_prev` (its surface) belong to the board before the placement; the returned `surf` is the
    surface of the board after it, so each board's surface is computed once and is the next step's "before".
    """
    filled = obs["board"] > 0
    surf = surface(filled)
    ok = ~info["done"]  # every step locks a piece; the board after a game over is already a new game, so it is not judged
    lines = info["lines"]
    dens = np.where(lines > 0, 1.0, row_fill(prev_board > 0, filled & ~(prev_board > 0)))  # a clearing piece completed its row
    cover = filled[:, -1].mean(axis=1) - (prev_board[:, -1] > 0).mean(axis=1)
    terms = {
        "lines": np.asarray(cfg.line_reward, np.float32)[np.minimum(lines, 4)],
        "density": cfg.density * masked(ok, dens),
        "coverage": cfg.coverage * masked(ok & (lines == 0), cover),
        **surface_terms(surf - surf_prev, ok, cfg),
        "death": masked(info["done"], -cfg.death),
    }
    return terms, surf
