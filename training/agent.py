"""Greedy agent from a saved run, for `python -m tetris.watch --agent training.agent:act`.

tetris.watch cannot pass arguments to the agent, so the run comes from the environment: TETRIS_RUN=<folder name> (default latest),
and TETRIS_MODEL = best (default), final, or the path of a .keras file.
"""
import os

import numpy as np

from . import runs
from .features import encode, legal_only
from .model import load

_model = None


def act(obs, mask):
    """The best legal placement (rotation * 10 + column) for a single game's observation."""
    global _model
    if _model is None:
        _model = load(runs.resolve(os.environ.get("TETRIS_RUN")), os.environ.get("TETRIS_MODEL", "best"))
    single = {k: np.asarray(v)[None] for k, v in obs.items()}
    return int(np.argmax(legal_only(np.asarray(_model(encode(single), training=False))[0], mask)))


act.placement = True  # tetris.watch calls it once per piece as act(obs, mask) and plays out the frames of the placement
