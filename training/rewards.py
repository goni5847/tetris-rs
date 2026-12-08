"""What counts as playing well. The reward of one move is the sum of the terms below; each is logged separately
(columns r_<term> in the training log), so you can see what is driving the agent. Numpy only.

A "piece locks" when it lands and becomes part of the board. Most terms are paid at that moment:

  lines     big points for clearing 1, 2, 3 or 4 lines at once (config: line_reward)
  density   the piece landed in rows that were already nearly full. 0 = empty row, 1 = one gap from complete
  coverage  how much fuller the bottom row became
  tower     penalty for a jagged surface (a tall narrow stack is very jagged)
  pits      reward for filling an open gap in the surface, penalty for digging a new one.
            Not paid if the same piece also buried a hole, otherwise roofing over a pit would pay more than the hole costs
  holes     penalty for burying an empty cell under a block (it can't be filled until the rows above clear)
  clean     small bonus for a piece that made no new hole and no extra jaggedness

Two terms are paid on every frame:

  time      small penalty per frame, so waiting for gravity (up to ~630 frames per piece) is expensive
  death     penalty when the game ends

And one extra term helps the agent learn faster:

  shape     "ghost shaping". The game shows a ghost: where the piece would land if dropped now. Every frame we judge
            that landing spot with the same rules as above (density, holes, tower, pits), and pay the agent for moves
            that make the landing spot better and charge it for moves that make it worse. So steering and rotating get
            feedback right away, not only when the piece finally locks. It cannot be farmed: moving left and then right
            ends where it started and nets zero. (Technically this is "potential-based reward shaping", which is
            guaranteed not to change which behaviour is best, it only speeds up learning.)

Terms that need the board's holes, height, bumpiness or pits use `features.surface`.
"""
import numpy as np

from .features import surface

TERMS = ["lines", "density", "coverage", "tower", "pits", "holes", "clean", "time", "death", "shape"]  # = reward_terms' keys, in order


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


def ghost_potential(obs, cfg, filled=None, surf=None):
    """(n,) how good it would be to hard-drop the falling piece right now: the lock-time terms evaluated on the ghost.

    Phi = density * (fill of the rows it would land in) - holes * (new holes) - tower * (extra bumpiness) + pit credit
    `filled` / `surf` (the locked board and its surface) can be passed in when the caller already has them.
    """
    board = obs["board"] > 0 if filled is None else filled
    ghost = obs["ghost"] > 0
    d = surface(board | ghost) - (surface(board) if surf is None else surf)
    dens = row_fill(board, ghost)
    return (cfg.density * dens - cfg.holes * d[:, 0] - cfg.tower * d[:, 2] + pit_credit(d[:, 0], d[:, 3], cfg.pits)).astype(np.float32)


def shaping_reward(phi_prev, obs, info, cfg, phi_next=None):
    """Potential-based shaping F = gamma * Phi(next) - Phi(prev) (Phi of a finished game is 0). Returns (F, Phi(next)).

    Because it only ever adds a difference of potentials, it cannot be farmed (moving left then right nets 0) and it
    leaves the best policy unchanged; it just tells the agent sooner whether a move made the landing spot better or worse.
    """
    if phi_next is None:
        phi_next = ghost_potential(obs, cfg)
    f = cfg.shaping * (cfg.gamma * phi_next * ~info["done"] - phi_prev)
    return f.astype(np.float32), phi_next


def reward_terms(prev_board, obs, info, cfg, phi_prev, surf_prev):
    """Reward split into named terms, plus what to carry to the next step: (terms, phi, surf).

    phi_prev / surf_prev are the shaping potential and board surface of the previous step's observation, so each
    board's surface is computed once and reused as the next step's "before".
    """
    filled = obs["board"] > 0
    surf = surface(filled)
    ok = info["locked"] & ~info["done"]
    lines = info["lines"]
    dens = np.where(lines > 0, 1.0, row_fill(prev_board > 0, filled & ~(prev_board > 0)))  # a clearing piece completed its row
    cover = filled[:, -1].mean(axis=1) - (prev_board[:, -1] > 0).mean(axis=1)
    phi = ghost_potential(obs, cfg, filled, surf)
    terms = {
        "lines": np.asarray(cfg.line_reward, np.float32)[np.minimum(lines, 4)],
        "density": cfg.density * masked(ok, dens),
        "coverage": cfg.coverage * masked(ok & (lines == 0), cover),
        **surface_terms(surf - surf_prev, ok, cfg),
        "time": np.full(len(ok), -cfg.time, np.float32),
        "death": masked(info["done"], -cfg.death),
        "shape": shaping_reward(phi_prev, obs, info, cfg, phi)[0],
    }
    return terms, phi, surf
