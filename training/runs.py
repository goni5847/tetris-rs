"""Versioned training runs: every run lives in runs/<timestamp>[-name]/ and `runs/latest` points at the newest.

    runs/20261208-153000-timepenalty/
        config.json            reward constants, hyper-parameters, git commit, final training stats
        training_log.csv       one row per logging window (training/plot.py reads this)
        training_log_boards.jsonl
        model.keras            the model at the last step of training
        best.keras             the model that scored best in the greedy tests during training: the one eval/watch use
        evals.jsonl            one line per evaluate.py call on this model (the "tests")
        greedy_eval.jsonl      greedy (no random actions) test of the live model every `eval_every` steps of training
        checkpoints/           the model at those same steps, so any point of training can be tested later

    python -m training.runs        # list runs with their key numbers
"""
import json
import os
import subprocess
import time

# file names inside a run folder: the one place that knows the layout
CONFIG, MODEL, LOG, BOARDS, EVALS = "config.json", "model.keras", "training_log.csv", "training_log_boards.jsonl", "evals.jsonl"
GREEDY, CHECKPOINTS, BEST = "greedy_eval.jsonl", "checkpoints", "best.keras"

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs")  # <repo>/runs


def create(name=""):
    """Make a fresh run directory and point runs/latest at it."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(ROOT, stamp + (f"-{name}" if name else ""))
    os.makedirs(path)
    link = os.path.join(ROOT, "latest")
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(os.path.basename(path), link)  # relative, so the folder can be moved
    return path


def resolve(run=None):
    """Run directory from a name, a path, or None (= latest)."""
    if not run:
        run = "latest"
    for cand in (run, os.path.join(ROOT, run)):
        if os.path.isdir(cand):
            return os.path.realpath(cand)
    raise SystemExit(f"no such run: {run!r} (see `make runs`)")


def git_state():
    """Commit and whether the working tree had uncommitted changes (the reward code usually does)."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=os.path.dirname(ROOT), capture_output=True, text=True).stdout.strip()
    try:
        return {"commit": git("rev-parse", "--short", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except OSError:
        return {"commit": None, "dirty": None}


def path(run_dir, name):
    return os.path.join(run_dir, name)


def model_file(run_dir, which="best"):
    """Which saved network to use: 'best' (greedy-test winner; older runs have none, so their final model), 'final', or a file path."""
    if which in (None, "best"):
        best = path(run_dir, BEST)
        return best if os.path.exists(best) else path(run_dir, MODEL)
    return path(run_dir, MODEL) if which == "final" else which


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def read_jsonl(file):
    """All records of a .jsonl file ([] if it does not exist)."""
    try:
        with open(file) as f:
            return [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        return []


def last_eval(run_dir):
    """The newest purely greedy `make eval` of the best model (eps 0, not a checkpoint or the final model; older records lack these fields)."""
    records = [r for r in read_jsonl(path(run_dir, EVALS)) if not r.get("eps") and r.get("model", "best") == "best"]
    return records[-1] if records else None


def list_runs():
    """One line per run: its main settings, the best model's greedy test from training, and the last `make eval` of it."""
    if not os.path.isdir(ROOT):
        print("no runs yet: `make train`")
        return
    latest = os.path.realpath(os.path.join(ROOT, "latest"))
    names = sorted(d for d in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, d)) and d != "latest")
    print(f"{'run':36} {'steps':>8} {'lr':>7} {'tgt':>5} {'death':>5} {'holes':>5} | {'best at':>8} {'lines/1k fr':>11} {'lines/game':>10} {'pieces/game':>11} | {'eval lines/game':>15}")
    for n in names:
        p = os.path.join(ROOT, n)
        try:
            c = read_json(path(p, CONFIG))
        except FileNotFoundError:
            c = {}
        b = c.get("best") or {}
        e = last_eval(p) or {}
        mark = "*" if os.path.realpath(p) == latest else " "
        rate = f"{1000 * b['lines'] / b['frames']:.2f}" if b.get("frames") else "-"
        shown = lambda v: "-" if v is None else v  # None: no game finished during that test
        best = {"at": f"{b['step'] // 1000}k" if b.get("step") else "-", "rate": rate, "lpg": shown(b.get("lines_per_game")),
                "ppg": shown(b.get("pieces_per_game")), "ev": shown(e.get("lines_per_game"))}
        print(f"{mark}{n:35} {c.get('steps', '?'):>8} {c.get('lr', '?'):>7} {c.get('target_every', '?'):>5} {c.get('death', '?'):>5} {c.get('holes', '?'):>5} | "
              f"{best['at']:>8} {best['rate']:>11} {best['lpg']:>10} {best['ppg']:>11} | {best['ev']:>15}")
    print("* = latest.  best = greedy test during training of the model kept as best.keras (seed 777); '-' = run made before that existed.")
    print("Full tables for the paper: make report")


if __name__ == "__main__":
    list_runs()
