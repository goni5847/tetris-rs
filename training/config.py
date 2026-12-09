"""Every setting of a training run, in one place, with its default. Change one from the command line:

    python -m training.train --gamma 0.995 --time 0.02        (list all of them: python -m training.train --help)
    make train ARGS="--gamma 0.995 --time 0.02"

The settings are saved with each run (runs/<run>/config.json), so you can always see what a model was trained with.
"""
import argparse
from dataclasses import dataclass, field, fields


def setting(default, help):
    return field(default=default, metadata={"help": help})


@dataclass
class Config:
    # ---- the run
    name: str = setting("", "label added to the run folder name, e.g. 'ghost' gives runs/<time>-ghost")
    steps: int = setting(200_000, "training iterations; each one moves all the boards one frame")
    seed: int = setting(0, "random seed (same seed, same run)")
    n_envs: int = setting(64, "how many games are played at the same time")
    # ---- how the network learns
    gamma: float = setting(0.99, "how much future reward counts, 0..1 (higher = farther-sighted but less stable)")
    lr: float = setting(3e-4, "learning rate: how big each correction to the network is (1e-3 made the model swing a lot between checkpoints; see training/EXPERIMENTS.md)")
    batch: int = setting(256, "memories studied per learning step")
    buffer_size: int = setting(200_000, "how many memories are kept (the oldest are overwritten)")
    learn_start: int = setting(5_000, "memories to collect before learning begins")
    target_every: int = setting(500, "iterations between refreshes of the slowly updated target network")
    log_every: int = setting(2_000, "iterations between rows of the training log")
    eval_every: int = setting(50_000, "iterations between greedy tests of the live model (each also saves a checkpoint, and the best-scoring one becomes best.keras); 0 = only at the end")
    eval_steps: int = setting(6_000, "frames each of those greedy tests plays (64 boards, no random actions); more frames = a fairer choice of the best model")
    double_dqn: bool = setting(True, "use Double DQN: less over-optimistic value estimates")
    eps_min: float = setting(0.01, "lowest chance of a random action; it falls from 1 to this over the first part of training")
    eps_decay: float = setting(0.5, "fraction of training over which the random-action chance falls from 1 to eps_min")
    # ---- the reward (what each term means: training/rewards.py)
    line_reward: tuple = setting((0, 10, 30, 50, 80), "points for clearing 0, 1, 2, 3 or 4 lines with one piece")
    density: float = setting(1.0, "reward for landing in rows that are already nearly full")
    coverage: float = setting(1.0, "reward for filling up the bottom row")
    tower: float = setting(0.1, "penalty for a jagged surface (towers)")
    pits: float = setting(0.3, "reward for filling an open gap in the surface (penalty for digging one)")
    holes: float = setting(0.15, "penalty for burying an empty cell under a block")
    clean: float = setting(0.2, "bonus for a piece that makes no hole and no extra jaggedness")
    time: float = setting(0.03, "penalty per frame, so stalling is expensive")
    death: float = setting(1.0, "penalty when the game ends")
    shaping: float = setting(1.0, "weight of the ghost-piece shaping (0 turns it off)")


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
