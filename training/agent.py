"""Greedy agent from a saved run, for `python -m tetris.watch --agent training.agent:act`.

tetris.watch cannot pass arguments to the agent, so the run comes from the environment: TETRIS_RUN=<folder name> (default latest),
and TETRIS_MODEL = best (default), final, or the path of a .keras file.
"""
import os

import numpy as np

from . import runs
from .features import encode
from .model import load

_model = None


def act(obs):
    global _model
    if _model is None:
        _model = load(runs.resolve(os.environ.get("TETRIS_RUN")), os.environ.get("TETRIS_MODEL", "best"))
    single = {k: np.asarray(v)[None] for k, v in obs.items()}
    return int(np.argmax(np.asarray(_model(encode(single), training=False))[0]))
