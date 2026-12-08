"""Play a trained model greedily (epsilon 0, like `make watch`) and record how it does. This is the model's test.

    python -m training.evaluate [run] [--steps 3000] [--seed 123]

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
from .features import ACTION_NAMES, encode
from .model import load


def evaluate(model, steps, seed, envs=64):
    env = tetris.VecTetris(envs, seed=seed)
    obs = env.reset()
    acts = np.zeros(tetris.NUM_ACTIONS)
    since = np.zeros(envs, int)
    gaps = []  # frames between consecutive locks, per board
    locks = deaths = lines = 0
    game_scores = []
    for _ in range(steps):
        a = np.argmax(np.asarray(model(encode(obs), training=False)), axis=1)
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
    gaps = np.array(gaps) if gaps else np.zeros(1)
    games = max(deaths, 1)
    r = lambda x: round(float(x), 2)
    return {
        "steps": steps, "envs": envs, "seed": seed, "pieces_locked": locks, "games_ended": deaths, "lines": lines,
        "lines_per_game": r(lines / games) if deaths else None, "pieces_per_game": r(locks / games) if deaths else None,  # None: no game ended, too few steps
        "score_mean": r(np.mean(game_scores)) if game_scores else None,
        "frames_per_piece_mean": r(gaps.mean()), "frames_per_piece_median": r(np.median(gaps)),
        "frames_per_piece_p90": r(np.percentile(gaps, 90)), "slow_pieces_pct": r((gaps > 300).mean() * 100),
        "actions_pct": {n: r(100 * c / acts.sum()) for n, c in zip(ACTION_NAMES, acts)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", help="run folder name or path (default: latest)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()
    run_dir = runs.resolve(args.run)
    result = evaluate(load(run_dir), args.steps, args.seed)
    result["when"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(runs.path(run_dir, runs.EVALS), "a") as f:
        f.write(json.dumps(result) + "\n")
    print(f"run {os.path.basename(run_dir)}")
    for key, v in result.items():
        print(f"  {key}: {v}")


if __name__ == "__main__":
    main()
