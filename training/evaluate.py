"""Play a trained model greedily (epsilon 0, like `make watch`) and record how it does. This is the model's test.

    python -m training.evaluate [run] [--steps 3000] [--seed 123] [--eps 0.0] [--model best|final|file.keras]

`--eps` is the chance of a random action instead of the best one (default 0 = purely greedy). Training logs are collected
at eps 0.01, so `--eps 0.01` shows how much of a model's training-log result depends on those random actions.

`run` is a folder name under runs/ or a path; default is the latest run. Each call appends one line to the run's evals.jsonl,
so the numbers stay with the model that produced them. The fixed seed makes runs comparable with each other.
"""
import argparse
import json
import os
import time

import numpy as np
import tetris

from . import runs
from .features import ACTION_NAMES, encode, surface
from .model import load


KEEP_BOARDS = 3  # game-over boards kept per test, for the dashboard


def evaluate(model, steps, seed, envs=64, eps=0.0):
    env = tetris.VecTetris(envs, seed=seed)
    rng = np.random.default_rng(seed)  # separate from the game's own randomness, so eps=0 gives the same games as before
    obs = env.reset()
    acts = np.zeros(tetris.NUM_ACTIONS)
    since = np.zeros(envs, int)
    gaps = []  # frames between consecutive locks, per board
    locks = deaths = lines = 0
    game_scores, game_lines = [], []
    end_stats, end_boards = [], []  # at each game over: (holes, height, bumpiness) of the board; and the last few boards themselves
    for _ in range(steps):
        a = np.argmax(np.asarray(model(encode(obs), training=False)), axis=1)
        if eps > 0:
            a = np.where(rng.random(envs) < eps, rng.integers(0, tetris.NUM_ACTIONS, envs), a)
        prev = obs
        obs, info = env.step(a.astype(np.uint8))
        acts += np.bincount(a, minlength=tetris.NUM_ACTIONS)
        since += 1
        locked = info["locked"]
        gaps += since[locked].tolist()
        since[locked] = 0
        locks += int(locked.sum())
        deaths += int(info["done"].sum())
        lines += int(info["lines"].sum())
        game_scores += info["episode_score"][info["done"]].tolist()
        game_lines += info["episode_lines"][info["done"]].tolist()
        if info["done"].any():  # `prev` is the board the last action was applied to; `obs` already shows the new game
            over = np.flatnonzero(info["done"])
            end_stats += surface(prev["board"][over] > 0)[:, :3].tolist()
            end_boards += [{"board": prev["board"][i].tolist(), "score": int(info["episode_score"][i]), "lines": int(info["episode_lines"][i]),
                            "piece": [[int(y), int(x), int(prev["piece"][i][y, x])] for y, x in np.argwhere(prev["piece"][i] > 0)]}
                           for i in over[-KEEP_BOARDS:]]
            end_boards = end_boards[-KEEP_BOARDS:]
    gaps = np.array(gaps) if gaps else np.zeros(1)
    games = max(deaths, 1)
    r = lambda x: round(float(x), 2)
    sem = lambda v: r(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None  # standard error of the mean over finished games
    return {
        "steps": steps, "envs": envs, "frames": steps * envs, "seed": seed, "eps": eps, "pieces_locked": locks, "games_ended": deaths, "lines": lines,
        "lines_per_game": r(lines / games) if deaths else None, "pieces_per_game": r(locks / games) if deaths else None,  # None: no game ended, too few steps
        "score_mean": r(np.mean(game_scores)) if game_scores else None, "score_sem": sem(game_scores), "lines_sem": sem(game_lines),
        "frames_per_piece_mean": r(gaps.mean()), "frames_per_piece_median": r(np.median(gaps)),
        "frames_per_piece_p90": r(np.percentile(gaps, 90)), "slow_pieces_pct": r((gaps > 300).mean() * 100),
        "actions_pct": {n: r(100 * c / acts.sum()) for n, c in zip(ACTION_NAMES, acts)},
        **dict(zip(("end_holes", "end_height", "end_bumpiness"), [r(v) for v in np.mean(end_stats, axis=0)] if end_stats else [None] * 3)),
        "end_boards": end_boards,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", help="run folder name or path (default: latest)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--eps", type=float, default=0.0, help="chance of a random action [default: %(default)s]")
    ap.add_argument("--model", default="best", help="best (default), final, or the path of a .keras file such as a checkpoint")
    args = ap.parse_args()
    run_dir = runs.resolve(args.run)
    result = {"model": args.model, **evaluate(load(run_dir, args.model), args.steps, args.seed, eps=args.eps)}
    result["when"] = time.strftime("%Y-%m-%d %H:%M:%S")
    result.pop("end_boards")  # for the dashboard, not for the list of tests
    with open(runs.path(run_dir, runs.EVALS), "a") as f:
        f.write(json.dumps(result) + "\n")
    print(f"run {os.path.basename(run_dir)}")
    for key, v in result.items():
        print(f"  {key}: {v}")


if __name__ == "__main__":
    main()
