import keras
import tetris

from . import runs
from .features import INPUT_DIM


def build_model():
    return keras.Sequential([
        keras.layers.Input((INPUT_DIM,)),
        keras.layers.Dense(256, activation="relu"),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dense(tetris.NUM_PLACEMENTS),  # one Q-value per placement (rotation * 10 + column); illegal ones are masked outside
    ])


def load(run_dir, which="best"):
    """The saved model of a run folder (already resolved, see runs.resolve): the best one by default, `which="final"` for the last."""
    return keras.saving.load_model(runs.model_file(run_dir, which))
