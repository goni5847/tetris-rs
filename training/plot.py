"""Plot a run's training_log.csv written by training/train.py (default: the latest run under runs/).

    python -m training.plot [run] --follow   # live: keeps <run>/training.png up to date;
                                       # open <run>/training.html in a browser (reloads itself)
    python -m training.plot [run] --save out.png   # one-off image
"""
import argparse
import os
import time

import matplotlib

matplotlib.use("Agg")  # image files only: no GUI toolkit needed
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import ListedColormap
import numpy as np

from . import runs
from .features import ACTION_NAMES as ACTIONS


BG, PANEL, GRID, TEXT, MUTED = "#ffffff", "#ffffff", "#e4e7ec", "#1d2430", "#667085"
# One colour per series, readable on white; the same colour means the same thing in every chart.
COLORS = ["#2f7de1", "#f08c1a", "#1f9d63", "#e5484d", "#7c5cd6", "#c79a0b", "#6b7686", "#0f8b8d", "#b0488f", "#8a5a2b"]

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "font.size": 10, "lines.linewidth": 2.2, "legend.frameon": False,
    "font.family": "sans-serif",
})


def load(path):
    with open(path) as f:
        header = f.readline().strip().split(",")
        rows = [line.strip().split(",") for line in f if line.strip()]
    data = np.array(rows, dtype=float).reshape(len(rows), len(header))
    return {h: data[:, i] for i, h in enumerate(header)}


SMOOTH = 5  # logging windows in the moving average (2000 steps each)
# Tetris piece colours (I O T S Z J L) for the board snapshots; index 0 is an empty cell.
BOARD_CMAP = ListedColormap(["#f2f4f7", "#2fb5d6", "#f2c230", "#9b5de5", "#3ab56b", "#e5484d", "#3b6fe0", "#f08c1a"])


def smooth(y, w=SMOOTH):
    """Trailing moving average (same length as y; early points average what exists)."""
    c = np.cumsum(np.insert(y, 0, 0.0))
    i = np.arange(1, len(y) + 1)
    lo = np.maximum(0, i - w)
    return (c[i] - c[lo]) / (i - lo)


def line(ax, x, y, color, label, w=SMOOTH, **kw):
    """Faint raw values with a solid smoothed line on top."""
    ax.plot(x, y, color=color, alpha=0.22, lw=1.2)
    ax.plot(x, smooth(y, w), color=color, label=label, **kw)


def entropy(d):
    """Normalised entropy of the actions taken: 0 = always the same action, 1 = all seven equally often."""
    p = np.stack([d["a_" + a] for a in ACTIONS], axis=1) / 100.0
    p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-9)
    return -(p * np.log(np.where(p > 0, p, 1))).sum(axis=1) / np.log(len(ACTIONS))


def legend(ax, **kw):
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=kw.pop("ncol", 4), fontsize=8.5,
              labelcolor=MUTED, handlelength=1.2, columnspacing=1.2, **kw)


def greedy_series(records, cfg):
    """Greedy-test records -> (steps, lines per 1000 frames, score_mean) as arrays. Records from runs made before
    the test stored `lines` / `frames` get them rebuilt from lines per game x games ended and the configured test length."""
    xs, rate, score = [], [], []
    for r in records:
        frames = r.get("frames") or cfg.get("eval_steps", 3000) * cfg.get("n_envs", 64)
        lines = r["lines"] if "lines" in r else (r.get("lines_per_game") or 0) * r.get("games_ended", 0)
        xs.append(r["step"])
        rate.append(1000 * lines / frames)
        score.append(np.nan if r.get("score_mean") is None else r["score_mean"])
    return np.array(xs, float), np.array(rate, float), np.array(score, float)


def draw(fig, d, boards=(), greedy=(), cfg=None):
    """`greedy`: records of greedy_eval.jsonl (the live model tested without random actions); `cfg`: the run's config.json."""
    cfg = cfg or {}
    fig.clear()
    gs = fig.add_gridspec(5, 3, left=0.05, right=0.985, top=0.94, bottom=0.05, wspace=0.22, hspace=0.95)
    ax_ = lambda r, c: fig.add_subplot(gs[r, c])
    x = d["step"]
    last = {k: v[-1] for k, v in d.items()}
    terms = [k[2:] for k in d if k.startswith("r_")]  # reward terms of this run, from its own log header
    total = sum(d["r_" + k] for k in terms)
    have = lambda *keys: all(k in d for k in keys)

    fig.suptitle(
        f"step {int(last['step']):,}   ·   ε {last['eps']:.2f}   ·   {int(last['games']):,} games   ·   "
        f"score median {last['score_median']:.0f}   ·   {last['pieces_per_game']:.1f} pieces/game   ·   "
        f"holes {last['holes']:.1f}   ·   reward {smooth(total)[-1]:+.1f}/1000 steps",
        x=0.03, ha="left", fontsize=13, fontweight="bold", y=0.985)

    ax = ax_(0, 0)
    ax.set_title("Score, last 100 games")
    line(ax, x, d["score_mean"], COLORS[0], "mean")
    ax.plot(x, d["score_median"], color=COLORS[1], label="median")
    legend(ax, ncol=2)

    ax = ax_(0, 1)
    ax.set_title("Total reward per 1000 steps")
    line(ax, x, total, COLORS[2], "sum of all terms")
    ax.axhline(0, color=MUTED, lw=1)
    ax.text(0.99, 0.04, f"now {smooth(total)[-1]:+.1f}", transform=ax.transAxes, ha="right", color=COLORS[2], fontsize=10,
            fontweight="bold")

    ax = ax_(0, 2)
    ax.set_title("Reward per 1000 steps, by term")
    for k, c in zip(terms, COLORS):
        ax.plot(x, smooth(d["r_" + k]), color=c, label=k, lw=1.8)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_yscale("symlog", linthresh=5)  # linear near 0 so small terms stay visible, log for the big early spike
    ax.set_yticks([-300, -100, -30, -10, -3, 0, 3, 10, 30])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.text(0.99, 0.03, "symlog scale", transform=ax.transAxes, ha="right", color=MUTED, fontsize=8)
    legend(ax, ncol=4)

    ax = ax_(1, 0)
    ax.set_title("What it does (% of actions)")
    ax.stackplot(x, [d["a_" + a] for a in ACTIONS], labels=ACTIONS, colors=COLORS, alpha=0.9, lw=0)
    ax.set_ylim(0, 100)
    legend(ax, ncol=4)

    ax = ax_(1, 1)
    ax.set_title("Action diversity (entropy)")
    h = entropy(d)
    line(ax, x, h, COLORS[4], "entropy")
    ax.set_ylim(0, 1.02)
    ax.text(0.99, 0.04, "1 = all actions equally, 0 = one action only", transform=ax.transAxes, ha="right",
            color=MUTED, fontsize=8)

    ax = ax_(1, 2)
    ax.set_title("Board quality")
    for k, c in zip(("holes", "height", "bumpiness"), COLORS[2:]):
        line(ax, x, d[k], c, k)
    legend(ax, ncol=3)

    ax = ax_(2, 0)
    ax.set_title("Pieces per game")
    line(ax, x, d["pieces_per_game"], COLORS[4], "pieces per game")

    ax = ax_(2, 1)
    ax.set_title("Lines cleared per window")
    ax.bar(x, d["lines_cleared"], width=(x[1] - x[0]) * 0.7 if len(x) > 1 else 1, color=COLORS[2], alpha=0.35)
    ax.plot(x, smooth(d["lines_cleared"]), color=COLORS[2])

    ax = ax_(2, 2)
    ax.set_title("Mean max Q-value")
    if have("q_mean"):
        line(ax, x, d["q_mean"], COLORS[0], "Q")
        ax.axhline(0, color=MUTED, lw=1)
        ax.text(0.99, 0.04, "runaway growth = unstable", transform=ax.transAxes, ha="right", color=MUTED, fontsize=8)

    ax = ax_(3, 0)
    ax.set_title("Loss and TD error")
    if have("loss", "td_error"):
        line(ax, x, d["loss"], COLORS[3], "loss")
        line(ax, x, d["td_error"], COLORS[1], "TD error")
        ax.legend(loc="upper right", fontsize=8.5, labelcolor=MUTED, handlelength=1.2)
    ax.set_xlabel("training step")

    # The real learning curve: the live model tested greedily (no random actions) next to what the training log says.
    log_rate = d["lines_cleared"] / ((x[1] - x[0]) * cfg.get("n_envs", 64) / 1000) if len(x) > 1 else d["lines_cleared"] * 0
    gx, g_rate, g_score = greedy_series(greedy, cfg)
    best = cfg.get("best") or {}

    ax = ax_(3, 1)
    ax.set_title("Lines per 1000 frames: log vs greedy test")
    line(ax, x, log_rate, COLORS[2], "training log (exploring, weights moving)")
    if len(gx):
        ax.plot(gx, g_rate, color=COLORS[3], marker="o", ms=5, lw=1.6, label="greedy test of the model")
        if best.get("step") in gx:
            i = int(np.flatnonzero(gx == best["step"])[0])
            ax.plot(gx[i], g_rate[i], marker="*", ms=16, color=COLORS[5], ls="", label=f"best model (step {int(gx[i]):,})")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", fontsize=8, labelcolor=MUTED, handlelength=1.2)
    ax.set_xlabel("training step")

    ax = ax_(3, 2)
    ax.set_title("Score per finished game: log vs greedy test")
    line(ax, x, d["score_mean"], COLORS[2], "training log (last 100 games)")
    if len(gx):
        ax.plot(gx, g_score, color=COLORS[3], marker="o", ms=5, lw=1.6, label="greedy test of the model")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", fontsize=8, labelcolor=MUTED, handlelength=1.2)
    ax.set_xlabel("training step")

    # Board snapshots: the last board before a game over, spread evenly over the run (oldest left).
    cells = gs[4, :].subgridspec(1, 12, wspace=0.12)
    if len(boards) > 12:
        boards = [boards[i] for i in np.linspace(0, len(boards) - 1, 12).round().astype(int)]
    for j in range(12):
        ax = fig.add_subplot(cells[j])
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if j < len(boards):
            b = boards[j]
            ax.imshow(np.array(b["board"]), cmap=BOARD_CMAP, vmin=0, vmax=7, aspect="equal")
            ax.set_title(f"{b['step'] / 1000:g}k", fontsize=9, color=MUTED, pad=4)
        if j == 0:
            ax.annotate("Last board before game over, over time", xy=(0, 1.22), xycoords="axes fraction",
                        fontsize=12, fontweight="bold", color=TEXT, annotation_clip=False)

    for ax in fig.axes:
        if ax.get_xlim()[1] > 1000:
            ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:g}k" if v else "0")
            ax.set_xlim(x.min(), x.max() if len(x) > 1 else x.min() + 1)
            ax.tick_params(length=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", help="run folder name or path under runs/ (default: latest)")
    ap.add_argument("--follow", action="store_true", help="keep training.png in the run folder up to date while training runs")
    ap.add_argument("--save", help="write one PNG and exit")
    args = ap.parse_args()
    run_dir = runs.resolve(args.run)
    log, boards = runs.path(run_dir, runs.LOG), runs.path(run_dir, runs.BOARDS)
    png, html = runs.path(run_dir, "training.png"), runs.path(run_dir, "training.html")
    fig = plt.figure(figsize=(16, 15))
    greedy_file = runs.path(run_dir, runs.GREEDY)
    config = lambda: runs.read_json(runs.path(run_dir, runs.CONFIG)) if os.path.exists(runs.path(run_dir, runs.CONFIG)) else {}

    if not args.follow:
        draw(fig, load(log), runs.read_jsonl(boards), runs.read_jsonl(greedy_file), config())
        out = args.save or png
        fig.savefig(out, dpi=110)
        print("wrote", out)
        return

    with open(html, "w") as f:
        f.write('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="5"><title>Training</title>'
                f'<body style="margin:0;background:{BG};display:flex;justify-content:center">'
                '<img src="training.png" style="max-width:100%;max-height:100vh;object-fit:contain">')
    print(f"open  file://{html}  in a browser (reloads every 5 s). Ctrl-C to stop.", flush=True)
    seen = None
    try:
        while True:
            if os.path.exists(log) and os.path.getsize(log) > 0:
                stamp = (os.stat(log).st_mtime_ns, os.path.getsize(greedy_file) if os.path.exists(greedy_file) else 0)
                if stamp != seen:  # redraw only when training wrote a new row
                    seen = stamp
                    d = load(log)
                    if len(d["step"]):
                        draw(fig, d, runs.read_jsonl(boards), runs.read_jsonl(greedy_file), config())
                        fig.savefig(png + ".tmp.png", dpi=100)
                        os.replace(png + ".tmp.png", png)  # atomic: the browser never sees a half-written image
            time.sleep(5)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
