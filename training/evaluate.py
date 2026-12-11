"""Play a trained model greedily (epsilon 0, like `make watch`) and record how it does. This is the model's test.
Every step puts one piece on every board; `--steps` is how many pieces each of the 64 boards gets (at least; see `--min-games`).

    python -m training.evaluate [run] [--steps 3000] [--min-games 0] [--max-steps N] [--seed 123] [--eps 0.0] [--model best|final|file.keras]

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
from .features import encode, legal_only, placement_share, random_legal, surface
from .model import load


KEEP_BOARDS = 3  # game-over boards kept per test, for the dashboard
MAX_FRAMES = 255  # a placement takes a handful of frames; longer ones are counted as this many


def median_of(counts):
    """Median of the values 0..len(counts)-1 where value k occurs counts[k] times (what np.median gives on the expanded list)."""
    cum, n = np.cumsum(counts), counts.sum()
    return (np.searchsorted(cum, (n - 1) // 2 + 1) + np.searchsorted(cum, n // 2 + 1)) / 2


def evaluate(model, steps, seed, envs=64, eps=0.0, min_games=0, max_steps=None):
    """Play `steps` pieces on every board; if fewer than `min_games` games have ended by then, keep playing until they have (at most `max_steps`).

    A fixed length gives fewer finished games the better the model gets, and so a noisier test; `min_games` keeps the noise constant."""
    max_steps = max(steps, max_steps or 0)
    env = tetris.VecTetris(envs, seed=seed)
    rng = np.random.default_rng(seed)  # separate from the game's own randomness, so eps=0 gives the same games as before
    obs = env.reset()
    mask = env.placements()
    picks = np.zeros(tetris.NUM_PLACEMENTS)
    frame_counts = np.zeros(MAX_FRAMES + 1, np.int64)  # how many placements took k frames (turns + sideways moves + the drop): a histogram, not a list that grows with the test
    deaths = lines = 0
    first_death = np.full(envs, -1)  # pieces a board survived before its first game over; -1 until it dies, then (at the end) the test length if it never did
    game_scores, game_lines = [], []
    end_stats, end_boards = [], []  # at each game over: (holes, height, bumpiness) of the board; and the last few boards themselves
    t = 0
    while t < steps or (deaths < min_games and t < max_steps):
        q = legal_only(np.asarray(model(encode(obs), training=False)), mask)
        a = np.argmax(q, axis=1)
        if eps > 0:
            a = np.where(rng.random(envs) < eps, random_legal(mask, rng), a)
        obs, info = env.step_place(a.astype(np.uint8))
        mask = env.placements()
        picks += np.bincount(a, minlength=tetris.NUM_PLACEMENTS)
        frame_counts += np.bincount(np.minimum(info["frames"], MAX_FRAMES), minlength=MAX_FRAMES + 1)
        deaths += int(info["done"].sum())
        t += 1
        first_death[info["done"] & (first_death < 0)] = t
        lines += int(info["lines"].sum())
        game_scores += info["episode_score"][info["done"]].tolist()
        game_lines += info["episode_lines"][info["done"]].tolist()
        if info["done"].any():
            over = np.flatnonzero(info["done"])
            final = env.episode_boards()[over]
            end_stats += surface(final > 0)[:, :3].tolist()
            end_boards += [{"board": final[k].tolist(), "score": int(info["episode_score"][i]), "lines": int(info["episode_lines"][i])}
                           for k, i in list(enumerate(over))[-KEEP_BOARDS:]]  # only the last few are kept, so only those are converted
            end_boards = end_boards[-KEEP_BOARDS:]
    steps = t  # what was actually played: `steps`, or more when waiting for `min_games`
    survived = first_death < 0
    first_death[survived] = steps
    pieces = steps * envs
    r = lambda x: round(float(x), 2)
    sem = lambda v: r(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None  # standard error of the mean over finished games
    rotation_pct, column_pct = placement_share(picks)
    return {
        "steps": steps, "envs": envs, "pieces": pieces, "seed": seed, "eps": eps, "games_ended": deaths, "lines": lines,
        # None: no game ended, the test was too short (or capped by max_steps): see boards_survived and first_death_pieces.
        "lines_per_game": r(lines / deaths) if deaths else None, "pieces_per_game": r(pieces / deaths) if deaths else None,
        "score_mean": r(np.mean(game_scores)) if game_scores else None, "score_sem": sem(game_scores), "lines_sem": sem(game_lines),
        # Games that outlast the test are cut off, so the per-game numbers above only count the unlucky ones and understate a strong model.
        # These two do not: the mean is a lower bound (a surviving board counts as `steps`), and it stops growing only when the test is too short.
        "first_death_pieces": r(first_death.mean()), "boards_survived": int(survived.sum()),
        "frames_per_placement_mean": r(frame_counts @ np.arange(MAX_FRAMES + 1) / frame_counts.sum()), "frames_per_placement_median": r(median_of(frame_counts)),
        "rotation_pct": [r(v) for v in rotation_pct], "column_pct": [r(v) for v in column_pct],
        **dict(zip(("end_holes", "end_height", "end_bumpiness"), [r(v) for v in np.mean(end_stats, axis=0)] if end_stats else [None] * 3)),
        "end_boards": end_boards,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", help="run folder name or path (default: latest)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--min-games", type=int, default=0, help="keep playing past --steps until this many games have ended [default: %(default)s]")
    ap.add_argument("--max-steps", type=int, default=None, help="upper limit for --min-games [default: --steps]")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--eps", type=float, default=0.0, help="chance of a random action [default: %(default)s]")
    ap.add_argument("--model", default="best", help="best (default), final, or the path of a .keras file such as a checkpoint")
    args = ap.parse_args()
    run_dir = runs.resolve(args.run)
    if not runs.is_placement(runs.read_json(runs.path(run_dir, runs.CONFIG))):
        raise SystemExit("this run was trained with per-frame actions (before placements); its model cannot be tested with this code")
    result = {"model": args.model, **evaluate(load(run_dir, args.model), args.steps, args.seed, eps=args.eps, min_games=args.min_games, max_steps=args.max_steps)}
    result["when"] = time.strftime("%Y-%m-%d %H:%M:%S")
    result.pop("end_boards")  # for the dashboard, not for the list of tests
    with open(runs.path(run_dir, runs.EVALS), "a") as f:
        f.write(json.dumps(result) + "\n")
    print(f"run {os.path.basename(run_dir)}")
    for key, v in result.items():
        print(f"  {key}: {v}")


if __name__ == "__main__":
    main()
