"""Every setting of a training run, in one place, with its default. Change one from the command line:

    python -m training.train --gamma 0.995 --death 5        (list all of them: python -m training.train --help)
    make train ARGS="--gamma 0.995 --death 5"

The settings are saved with each run (runs/<run>/config.json), so you can always see what a model was trained with.
"""
import argparse
from dataclasses import dataclass, field, fields


def setting(default, help):
    return field(default=default, metadata={"help": help})


@dataclass
class Config:
    # ---- the run
    name: str = setting("", "label added to the run folder name, e.g. 'placing' gives runs/<time>-placing")
    steps: int = setting(200_000, "training iterations; each one puts one piece on every board (n_envs pieces)")
    seed: int = setting(0, "random seed (same seed, same run)")
    n_envs: int = setting(64, "how many games are played at the same time")
    # ---- how the network learns
    gamma: float = setting(0.99, "how much future reward counts per piece, 0..1 (higher = farther-sighted but less stable)")
    lr: float = setting(3e-4, "learning rate: how big each correction to the network is (1e-3 made the model swing a lot between checkpoints; see training/EXPERIMENTS.md)")
    batch: int = setting(256, "memories studied per learning step")
    buffer_size: int = setting(200_000, "how many memories are kept (the oldest are overwritten)")
    learn_start: int = setting(5_000, "memories to collect before learning begins")
    target_every: int = setting(500, "iterations between refreshes of the slowly updated target network")
    log_every: int = setting(2_000, "iterations between rows of the training log")
    eval_every: int = setting(50_000, "iterations between greedy tests of the live model (each also saves a checkpoint, and the best-scoring one becomes best.keras); 0 = only at the end")
    eval_steps: int = setting(12_000, "pieces each board gets in those greedy tests (64 boards, no random actions); must be long enough that good models do not survive the whole test (see first_death_pieces)")
    eval_games: int = setting(2_000, "a greedy test keeps playing past eval_steps until this many games have ended, so the noise stays the same however well the model survives (0 = fixed length only)")
    eval_max_steps: int = setting(150_000, "upper limit for a greedy test that waits for eval_games, in pieces per board (a model that survives longer than this is cut off)")
    double_dqn: bool = setting(True, "use Double DQN: less over-optimistic value estimates")
    eps_min: float = setting(0.01, "lowest chance of a random action; it falls from 1 to this over the first part of training")
    eps_decay: float = setting(0.5, "fraction of training over which the random-action chance falls from 1 to eps_min")
    ema_decay: float = setting(0.9995, "keep a smoothed copy of the weights (exponential moving average, per step) and test it next to the live model at every greedy test; it never affects training (0 = off)")
    rank_top: int = setting(4, "at the end of the run, re-test the best this-many checkpoints (by their training tests) plus the final model on fresh boards and keep the longest-surviving as best.keras (0 = skip; `make rank` does it later)")
    rank_games: int = setting(5_000, "games each candidate plays at least in that re-test (more = a more reliable winner, longer)")
    # ---- the reward (what each term means: training/rewards.py)
    line_reward: tuple = setting((0, 10, 30, 50, 80), "points for clearing 0, 1, 2, 3 or 4 lines with one piece")
    density: float = setting(1.0, "reward for landing in rows that are already nearly full")
    coverage: float = setting(1.0, "reward for filling up the bottom row")
    tower: float = setting(0.1, "penalty for a jagged surface (towers)")
    pits: float = setting(0.3, "reward for filling an open gap in the surface (penalty for digging one)")
    holes: float = setting(0.15, "penalty for burying an empty cell under a block")
    clean: float = setting(0.2, "bonus for a piece that makes no hole and no extra jaggedness")
    death: float = setting(1.0, "penalty when the game ends")


def add_flags(parser):
    """One `--flag` per setting (underscores become dashes); booleans get --x / --no-x.

    Dispatches on the field type object, so this module must not use `from __future__ import annotations`."""
    for f in fields(Config):
        flag, help = "--" + f.name.replace("_", "-"), f.metadata["help"] + " [default: %(default)s]"
        if f.type is bool:
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default, help=help)
        elif f.type is tuple:
            parser.add_argument(flag, type=float, nargs=len(f.default), default=f.default, metavar="X", help=help)
        else:
            parser.add_argument(flag, type=f.type, default=f.default, help=help)
    return parser


def from_args(args):
    return Config(**{f.name: getattr(args, f.name) for f in fields(Config)})
