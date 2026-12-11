"""Results table of all runs, for the paper. Everything comes from each run's own files, so nothing is copied by hand.

    python -m training.report                        # markdown table of every run (numbers from the tests done during training)
    python -m training.report RUN [RUN ...]          # only these runs (folder names)
    python -m training.report --retest               # re-test each run's best and final model on fresh seeds (needs keras; cached)
    python -m training.report --csv results.csv      # also write the table as CSV
    make report ARGS="--retest --csv results.csv"

Columns:
  changes       settings that differ from the current defaults in config.py (bookkeeping settings are left out)
  best / final  the model kept as best.keras / the model at the last step, tested greedily (no random actions)
  lines/1k      lines cleared per 1000 pieces (per 1000 frames for the older per-frame runs, see `per`): needs no finished
                games, so it is the most reliable score
  worst drop    largest fall of lines/1k between two consecutive greedy tests in the second half of training: how unstable
                the run was (a steadily improving run has a small one; 0 = it never got worse)

Without --retest the numbers are the tests training itself ran (the selection seed, the same test that picked best.keras, so the best
model's score is slightly optimistic). With --retest both models are played on fresh seeds (default 1 2 3), which is the fair
comparison. Results are cached in <run>/retest.json, so repeating a report costs nothing.
"""
import argparse
import csv
import json
import os
import sys
from dataclasses import fields

from . import runs
from .config import Config

IGNORED = {"name", "log_every", "eval_every", "eval_steps", "eval_games", "eval_max_steps", "rank_top", "rank_games", "ema_decay"}  # bookkeeping: they do not change what the model learns
COLUMNS = ["run", "changes", "steps", "per", "best step", "best lines/1k", "best lines/game", "best pieces/game", "best score",
           "final lines/1k", "final lines/game", "final pieces/game", "final score", "worst drop"]


def changes(cfg):
    """'lr=0.001 death=30' for every setting of the run that differs from today's defaults."""
    out = []
    for f in fields(Config):
        if f.name in IGNORED or f.name == "steps" or f.name not in cfg:
            continue
        value, default = cfg[f.name], f.default
        if isinstance(default, tuple):
            value = tuple(value)
        if value != default:
            out.append(f"{f.name}={value}")
    return " ".join(out) or "defaults"


def summary(g, cfg):
    """(lines per 1000 pieces, lines per game, pieces per game, score) of one greedy test record; None where unknown."""
    s = runs.greedy_stats(g, cfg)
    return s["rate"], s["lpg"], s["ppg"], s["score"]


def worst_drop(run_dir, cfg):
    """Largest fall of lines/1k between consecutive greedy tests, among those of the second half of training (None if fewer than 2)."""
    rates = [summary(g, cfg)[0] for g in runs.read_jsonl(runs.path(run_dir, runs.GREEDY)) if g["step"] >= cfg.get("steps", 0) / 2]
    rates = [r for r in rates if r is not None]  # records without a line count (the earliest instrumented run) have no rate
    return max(max(a - b for a, b in zip(rates, rates[1:])), 0.0) if len(rates) >= 2 else None


def retest(run_dir, which, seeds, steps):
    """Greedy test of a run's best/final model on fresh seeds, pooled over the seeds; cached in the run folder.
    Per-frame runs cannot be re-tested any more (their network has a different output): None unless a cached result exists."""
    cache = runs.path(run_dir, "retest.json")
    key = f"{which}|{','.join(map(str, seeds))}|{steps}"
    done = runs.read_json(cache) if os.path.exists(cache) else {}
    if key not in done:
        if not runs.is_placement(runs.read_json(runs.path(run_dir, runs.CONFIG))):
            return None
        from .evaluate import evaluate  # needs keras, so only imported when asked for
        from .model import load
        model = load(run_dir, which)
        res = [evaluate(model, steps, s) for s in seeds]
        games = sum(r["games_ended"] for r in res)
        done[key] = {"lines": sum(r["lines"] for r in res), "pieces": sum(r["pieces"] for r in res), "games_ended": games,
                     "lines_per_game": sum(r["lines"] for r in res) / max(games, 1),
                     "pieces_per_game": sum((r["pieces_per_game"] or 0) * r["games_ended"] for r in res) / max(games, 1),
                     "score_mean": sum((r["score_mean"] or 0) * r["games_ended"] for r in res) / max(games, 1)}
        runs.write_json(cache, done)
    return done[key]


def row(run_dir, args):
    cfg = runs.read_json(runs.path(run_dir, runs.CONFIG))
    has_best = os.path.exists(runs.path(run_dir, runs.BEST))
    if args.retest:
        best = retest(run_dir, "best", args.seeds, args.steps) if has_best else None
        final = retest(run_dir, "final", args.seeds, args.steps)
    else:
        best, final = cfg.get("best") or None, (cfg.get("final_greedy") or {}).get("in_memory")
    (b, f), swing = (summary(best, cfg), summary(final, cfg)), worst_drop(run_dir, cfg)
    return {"run": os.path.basename(run_dir), "changes": changes(cfg), "steps": cfg.get("steps"), "per": runs.unit(cfg),
            "best step": (cfg.get("best") or {}).get("step"),
            "best lines/1k": b[0], "best lines/game": b[1], "best pieces/game": b[2], "best score": b[3],
            "final lines/1k": f[0], "final lines/game": f[1], "final pieces/game": f[2], "final score": f[3], "worst drop": swing}


def fmt(v, digits=2):
    if v is None:
        return "-"
    return f"{v:,.{digits}f}" if isinstance(v, float) else str(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="run folder names (default: all)")
    ap.add_argument("--retest", action="store_true", help="re-test best and final models on fresh seeds (needs keras)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3], help="seeds of the re-test [default: %(default)s]")
    ap.add_argument("--steps", type=int, default=5000, help="pieces per board and seed in the re-test [default: %(default)s]")
    ap.add_argument("--csv", help="also write the table to this CSV file")
    args = ap.parse_args()

    names = args.runs or sorted(d for d in os.listdir(runs.ROOT) if os.path.isdir(os.path.join(runs.ROOT, d)) and d != "latest")
    rows = [row(runs.resolve(n), args) for n in names if os.path.exists(runs.path(runs.resolve(n), runs.CONFIG))]
    if not rows:
        sys.exit("no runs found: `make train`")

    where = (f"fresh seeds {args.seeds}, {args.steps} pieces per board each, 64 boards" if args.retest
             else f"the greedy tests training ran itself (seed {runs.SELECT_SEED}; the best model was picked on this test)")
    print(f"Greedy results (no random actions); numbers from {where}.\n")
    print("| " + " | ".join(COLUMNS) + " |")
    print("|" + "---|" * len(COLUMNS))
    for r in rows:
        print("| " + " | ".join(fmt(r[c], 0 if c in ("steps", "best step") else 2) for c in COLUMNS) + " |")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
