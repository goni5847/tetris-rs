import keras
import tetris

from . import runs
from .features import INPUT_DIM


def build_model():
    return keras.Sequential([
        keras.layers.Input((INPUT_DIM,)),
        keras.layers.Dense(256, activation="relu"),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dense(tetris.NUM_ACTIONS),  # one Q-value per action
    ])


def load(run_dir):
    """The saved model of a run folder (already resolved, see runs.resolve)."""
    return keras.saving.load_model(runs.path(run_dir, runs.MODEL))
