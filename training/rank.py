"""Choose a run's best model by re-testing its strongest candidates on boards training never used.

    python -m training.rank [run] [--top 4] [--games 5000]        (make rank RUN=<folder>)

During training the best model is "the highest of ~20 noisy tests", and a maximum of noisy numbers is biased upwards: the winner is
often good *and* lucky, and every test uses the same seed, so it can also suit those particular pieces. Here the candidates are
the `--top` checkpoints by their training tests plus the final model (and, when the run kept smoothed weights, their best checkpoint and final model); each plays the same fresh boards (RANK_SEED, which no
training or `make eval` test uses) until at least `--games` games have ended. The one that survives longest becomes best.keras.

Survival is pieces per game = pieces played / games ended. Its standard error is that divided by the square root of the number of games
(game over is a rare event of roughly constant chance per piece, so the count of games is what limits the precision). Candidates
whose difference to the winner is under 2 standard errors of that difference are marked `tied`: the test cannot tell them apart.

Writes <run>/rank.json, copies the winner to best.keras and updates `best` in config.json. Old checkpoints are not deleted.
"""
import argparse
import math
import os
import shutil
import time

from . import runs
from .evaluate import evaluate
from .model import load

RANK_SEED = 4242  # not SELECT_SEED (777, training's tests) and not `make eval`'s 123
RANK = "rank.json"


def survival(g):
    """Pieces per finished game of a test record (infinite if no game ended: it outlived the test)."""
    return g["pieces"] / g["games_ended"] if g["games_ended"] else math.inf


def sem(g):
    return survival(g) / math.sqrt(g["games_ended"]) if g["games_ended"] else 0.0


def mark_ties(rows):
    """For rows with `ppg` and `ppg_sem`: which are indistinguishable from the best (difference under 2 standard errors of the difference)?
    The best one itself is not 'tied'; it is the winner."""
    top = max(range(len(rows)), key=lambda i: rows[i]["ppg"])
    return [i != top and rows[top]["ppg"] - r["ppg"] < 2 * math.hypot(r["ppg_sem"], rows[top]["ppg_sem"]) for i, r in enumerate(rows)]


def candidates(run_dir, cfg, top):
    """[(kind, step, model file, survival in its training test)]. kind is "live" (the network as trained) or "ema" (the smoothed weights).
    Live: the `top` best checkpoints by their training test, and the final model. Smoothed: its best checkpoint and its final model."""
    tests = runs.read_jsonl(runs.path(run_dir, runs.GREEDY))
    final = {g["step"]: g for g in tests}.get(cfg["steps"])
    found = []

    def best_of(kind, folder, series, count):
        ranked = sorted((g for g in series if g["step"] != cfg["steps"]), key=survival, reverse=True)
        for g in ranked:
            file = runs.path(run_dir, f"{folder}/step_{g['step']:08d}.keras")
            if os.path.exists(file):
                found.append((kind, g["step"], file, survival(g)))
            if sum(1 for c in found if c[0] == kind) == count:
                break

    best_of("live", runs.CHECKPOINTS, tests, top)
    found.append(("live", cfg["steps"], runs.path(run_dir, runs.MODEL), survival(final) if final else None))
    if os.path.exists(runs.path(run_dir, runs.MODEL_EMA)):
        best_of("ema", runs.CHECKPOINTS_EMA, [dict(g["ema"], step=g["step"]) for g in tests if g.get("ema")], 1)
        found.append(("ema", cfg["steps"], runs.path(run_dir, runs.MODEL_EMA), survival(final["ema"]) if final and final.get("ema") else None))
    return found


def rank(run_dir, top=4, games=5000, max_steps=150_000, say=print):
    cfg = runs.read_json(runs.path(run_dir, runs.CONFIG))
    rows, results = [], {}
    for kind, step, file, trained in candidates(run_dir, cfg, top):
        t0 = time.time()
        r = evaluate(load(run_dir, file), 1000, RANK_SEED, min_games=games, max_steps=max_steps)
        results[kind, step] = r
        rows.append({"kind": kind, "step": step, "file": os.path.relpath(file, run_dir), "ppg": survival(r), "ppg_sem": sem(r), "games": r["games_ended"],
                     "lines_per_game": r["lines_per_game"], "score_mean": r["score_mean"], "training_ppg": trained,
                     "boards_survived": r["boards_survived"], "pieces": r["pieces"]})
        say(f"  {kind:4} step {step:>9,}: {rows[-1]['ppg']:8.1f} ± {rows[-1]['ppg_sem']:5.1f} pieces/game over {r['games_ended']:,} games"
            f"   (training test: {trained or float('nan'):.1f})   {time.time() - t0:.0f}s")
    tied = mark_ties(rows)
    winner = max(range(len(rows)), key=lambda i: rows[i]["ppg"])
    for i, row in enumerate(rows):
        row["tied"], row["chosen"] = tied[i], i == winner
    chosen = rows[winner]
    shutil.copyfile(runs.path(run_dir, chosen["file"]), runs.path(run_dir, runs.BEST))
    out = {"seed": RANK_SEED, "min_games": games, "chosen_step": chosen["step"], "chosen_kind": chosen["kind"], "candidates": rows,
           "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    runs.write_json(runs.path(run_dir, RANK), out)
    best = {k: v for k, v in results[chosen["kind"], chosen["step"]].items() if k != "end_boards"}
    cfg["best"] = {"step": chosen["step"], "kind": chosen["kind"], "ranked": True, "seed": RANK_SEED, **best}
    runs.write_json(runs.path(run_dir, runs.CONFIG), cfg)
    name = lambda r: f"{r['kind']} step {r['step']:,}"
    ties = [name(r) for r in rows if r["tied"]]
    say(f"best.keras = {name(chosen)}" + (f"; the test cannot tell it from {', '.join(ties)} (within 2 standard errors)" if ties else "; clearly ahead of the others"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", nargs="?", help="run folder name or path (default: latest)")
    ap.add_argument("--top", type=int, default=4, help="checkpoints to re-test, besides the final model [default: %(default)s]")
    ap.add_argument("--games", type=int, default=5000, help="games each candidate plays at least [default: %(default)s]")
    ap.add_argument("--max-steps", type=int, default=150_000, help="pieces per board at most [default: %(default)s]")
    args = ap.parse_args()
    run_dir = runs.resolve(args.run)
    if not runs.is_placement(runs.read_json(runs.path(run_dir, runs.CONFIG))):
        raise SystemExit("this run was trained with per-frame actions; ranking is for placement runs")
    print(f"run {os.path.basename(run_dir)}: re-testing on seed {RANK_SEED}, at least {args.games} games each")
    rank(run_dir, args.top, args.games, args.max_steps)


if __name__ == "__main__":
    main()
