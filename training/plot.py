"""The dashboard of a run: one interactive page, read top to bottom.

    python -m training.plot [run]            # write the page once
    python -m training.plot [run] --follow   # live: rewrite the data when training writes new results

Open <run>/training.html in a browser. The page is plain HTML + JavaScript (uPlot, vendored in training/web/, no internet needed):
the charts fill the window, show exact values when you hover, zoom when you drag over them (double-click resets) and a click on a
chart selects that greedy test and shows its game-over boards. This script only turns the run's files into <run>/data.js (small,
a few hundred points); the browser re-reads it every 15 s. Nothing is drawn in Python, so it costs training nothing.

  1. the headline: the best model, the latest test, and whether the run is LEARNING / on a PLATEAU / getting worse
  2. THE MODEL: the greedy tests (no random actions) of lines, score and speed, next to the training log and earlier runs
  3. WHAT THE MODEL DOES: which rotations and columns it picks, how many frames a placement takes, and the state of its boards at game over
  4. THE MODEL'S BOARDS: how its games end, holes marked in red
  5. WHILE TRAINING: reward, Q-value and loss (exploring, weights changing)
"""
import argparse
import json
import os
import re
import time

import numpy as np
import tetris

from . import report, runs

GREEN, AMBER, RED, MUTED = "#1f9d63", "#f08c1a", "#e5484d", "#667085"  # verdict colours
SMOOTH = 5  # logging windows in the moving average
MIN_REDRAW = 10  # seconds between rewrites of data.js in follow mode
WEB = os.path.join(os.path.dirname(__file__), "web")
DATA = "data.js"


def load(path):
    with open(path) as f:
        header = f.readline().strip().split(",")
        rows = [line.strip().split(",") for line in f if line.strip()]
    data = np.array(rows, dtype=float).reshape(len(rows), len(header))
    return {h: data[:, i] for i, h in enumerate(header)}


def smooth(y, w=SMOOTH):
    """Trailing moving average (same length as y; early points average what exists)."""
    c = np.cumsum(np.insert(y, 0, 0.0))
    i = np.arange(1, len(y) + 1)
    lo = np.maximum(0, i - w)
    return (c[i] - c[lo]) / (i - lo)



def greedy_series(records, cfg):
    """Greedy-test records (greedy_eval.jsonl) -> dict of arrays, nan where a record lacks the value:
    step, rate (lines per 1000 pieces), lpg (lines per game), ppg (pieces per game), score and their `*_sem` errors (see runs.greedy_stats);
    fpl_median / fpl_mean (frames per placement), end_holes / end_height / end_bumpiness (mean over games, at game over);
    rot: (4, n) and col: (10, n), percent of placements per rotation state / leftmost column."""
    rows = [{"step": r["step"], **runs.greedy_stats(r, cfg)} for r in records]
    g = {k: np.array([row[k] for row in rows], float) for k in ("step", "rate", "rate_sem", "lpg", "lpg_sem", "ppg", "ppg_sem", "score", "score_sem")}
    smoothed = [runs.greedy_stats(r.get("ema"), cfg) for r in records]  # the smoothed weights' own test, nan where the run has none
    for k in ("rate", "rate_sem", "lpg", "lpg_sem", "ppg", "ppg_sem", "score", "score_sem"):
        g["ema_" + k] = np.array([row[k] for row in smoothed], float)
    for key, field in (("fpl_median", "frames_per_placement_median"), ("fpl_mean", "frames_per_placement_mean"),
                       ("end_holes", "end_holes"), ("end_height", "end_height"), ("end_bumpiness", "end_bumpiness")):
        g[key] = np.array([np.nan if r.get(field) is None else r[field] for r in records], float)
    for key, field, size in (("rot", "rotation_pct", 4), ("col", "column_pct", tetris.WIDTH)):
        g[key] = np.array([r.get(field) or [np.nan] * size for r in records], float).reshape(len(records), size).T
    return g


def log_per_game(d, cfg, window):
    """Lines per finished game in the training log: lines cleared / games ended in each window of `window` pieces (nan if unknown)."""
    death = cfg.get("death")
    if not death or "r_death" not in d:
        return np.full(len(d["step"]), np.nan)
    games = -d["r_death"] / death * window / 1000  # r_death is per 1000 pieces
    return np.where(games > 0, d["lines_cleared"] / np.maximum(games, 1e-9), np.nan)


def tied_with_best(g, best):
    """Which greedy tests cannot be told apart from the best one (pieces per game closer than 2 standard errors of the difference)?
    -> bool array; the best itself is False. All False if there is no best or its error is unknown."""
    tied = np.zeros(len(g["step"]), bool)
    if best is None or np.isnan(g["ppg_sem"][best]):
        return tied
    ok = ~np.isnan(g["ppg"]) & ~np.isnan(g["ppg_sem"])
    tied[ok & runs.indistinguishable(g["ppg"], g["ppg_sem"], g["ppg"][best], g["ppg_sem"][best])] = True
    tied[best] = False
    return tied


def learning_status(steps, values, last=6):
    """Is the run still improving? A heuristic on the last `last` greedy tests: fit a straight line to the metric (pieces per game).
    Returns (label, slope per 100k steps or None, colour): LEARNING if the slope is clearly up (more than 2 standard errors),
    GETTING WORSE if clearly down, PLATEAU otherwise, TOO EARLY with fewer than 4 tests."""
    ok = ~np.isnan(values)
    x, y = steps[ok][-last:], values[ok][-last:]
    if len(x) < 4:
        return "TOO EARLY", None, MUTED
    dx = x - x.mean()
    slope = (dx * (y - y.mean())).sum() / (dx ** 2).sum()
    se = np.sqrt(((y - y.mean() - slope * dx) ** 2).sum() / (len(x) - 2) / (dx ** 2).sum())
    label, color = ("LEARNING", GREEN) if slope > 2 * se else ("GETTING WORSE", RED) if slope < -2 * se else ("PLATEAU", AMBER)
    return label, slope * 1e5, color


def duration(seconds):
    m = int(round(seconds / 60))
    return f"{m // 60}h {m % 60:02d}m" if m >= 60 else f"{m}m"


def progress_text(cfg, step, now=None):
    """'step 120,000 of 300,000 (40%) · running 21m, about 31m left' (or 'finished, took 52m')."""
    total = cfg.get("steps") or step
    parts = [f"step {step:,} of {total:,} ({100 * step / total:.0f}%)"]
    when = lambda s: time.mktime(time.strptime(s, "%Y-%m-%d %H:%M:%S"))
    if cfg.get("started") and cfg.get("finished"):
        parts.append(f"finished, took {duration(when(cfg['finished']) - when(cfg['started']))}")
    elif cfg.get("started") and step > 0:
        elapsed = (now or time.time()) - when(cfg["started"])
        parts.append(f"running {duration(elapsed)}, about {duration(elapsed * (total - step) / step)} left")
    return "  ·  ".join(parts)


def short_name(run_name):
    return re.sub(r"^\d{8}-\d{6}-?", "", run_name) or run_name


def previous_runs(run_dir, limit=3):
    """The `limit` other placement runs with the best greedy results, as [(name, greedy_series)], to draw behind this run
    (per-frame runs count per frame, so they are not comparable and are left out)."""
    found = []
    for name in sorted(os.listdir(runs.ROOT)) if os.path.isdir(runs.ROOT) else []:
        other = os.path.join(runs.ROOT, name)
        if name == "latest" or os.path.realpath(other) == os.path.realpath(run_dir) or not os.path.isdir(other):
            continue
        records = runs.read_jsonl(runs.path(other, runs.GREEDY))
        other_cfg = runs.read_json(runs.path(other, runs.CONFIG)) if os.path.exists(runs.path(other, runs.CONFIG)) else {}
        if len(records) >= 2 and runs.is_placement(other_cfg):
            g = greedy_series(records, other_cfg)
            if not np.all(np.isnan(g["ppg"])):
                found.append((np.nanmax(g["ppg"]), short_name(name), g))
    return [(name, g) for _, name, g in sorted(found, key=lambda t: -t[0])[:limit]]



# ---------------------------------------------------------------- the page's data

def clean(v):
    """numpy / nan -> plain JSON values (nan becomes null, floats are rounded: the page needs 4 digits, not 17)."""
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else round(float(v), 4)
    if isinstance(v, np.integer):
        return int(v)
    return v


def pick_boards(records, best_step, count=8):
    """One game-over board per greedy test (its last game): evenly spread over the run, always with the latest and the best."""
    have = [r for r in records if r.get("end_boards")]
    if len(have) > count:
        keep = {int(i) for i in np.linspace(0, len(have) - 1, count - 2).round()} | {len(have) - 1}
        keep |= {i for i, r in enumerate(have) if r["step"] == best_step}
        have = [r for i, r in enumerate(have) if i in keep]
    return [{"step": r["step"], **r["end_boards"][-1]} for r in have][-count:]


def headline(g, best, best_step, last, cfg, now, rank=None):
    """The text lines at the top of the page: best model, latest test, learning verdict, progress."""
    num = lambda v, f: "-" if v is None or np.isnan(v) else format(v, f)
    stats = lambda i: (f"{num(g['ppg'][i], '.0f')} ± {num(g['ppg_sem'][i], '.0f')} pieces/game  ·  {num(g['lpg'][i], '.1f')} lines/game"
                       f"  ·  score {num(g['score'][i], '.0f')}")
    head = {"best": None, "latest": None, "status": None}
    if best is not None:
        latest = len(g["step"]) - 1
        delta = "  (the best one)" if latest == best else (f"  ({g['ppg'][latest] - g['ppg'][best]:+.0f} pieces/game vs best)" if not np.isnan(g["ppg"][latest]) else "")
        if rank:  # the final re-test on fresh boards decided
            top = [c for c in rank["candidates"] if c["chosen"]][0]
            same = [f"{c['step'] // 1000}k{' (ema)' if c.get('kind') == 'ema' else ''}" for c in rank["candidates"] if c["tied"]]
            smooth = " smoothed weights," if top.get("kind") == "ema" else ""  # rank.json files from before the smoothed weights have no kind: all live
            head["best"] = (f"BEST MODEL (step {int(best_step):,},{smooth} re-tested on {top['games']:,} fresh games):  {top['ppg']:.0f} ± {top['ppg_sem']:.0f} pieces/game  ·  "
                            f"{num(top['lines_per_game'], '.1f')} lines/game" + (f"  ·  tied with {', '.join(same)}: the test cannot separate them" if same else "  ·  clearly ahead of the other candidates"))
        else:
            tied = int(tied_with_best(g, best).sum())
            head["best"] = f"{'BEST MODEL' if cfg.get('finished') else 'BEST SO FAR'} (step {int(best_step):,}):  {stats(best)}" + (f"  ·  {tied} other test{'s' * (tied != 1)} within noise of it" if tied else "")
        head["latest"] = f"latest test (step {int(g['step'][latest]):,}):  {stats(latest)}{delta}"
        label, slope, color = learning_status(g["step"], g["ppg"])
        verdict = {"LEARNING": "still improving", "PLATEAU": "no clear trend", "GETTING WORSE": "going down", "TOO EARLY": "fewer than 4 tests"}[label]
        trend = f"  {slope:+.0f} pieces/game per 100k steps, last {min(6, int(np.sum(~np.isnan(g['ppg']))))} tests" if slope is not None else ""
        ago = latest - best
        when = f"best test was {ago} test{'s' * (ago != 1)} ago" if ago else "latest test is the best"
        head["status"] = {"text": f"{label}: {verdict}{trend}  ·  {when}", "color": color}
    else:
        head["best"] = f"no greedy test yet: step {int(last['step']):,}, {last['pieces_per_game']:.1f} pieces/game in the training log"
        head["latest"] = "the first test comes after --eval-every steps; until then the curves are the training log (exploring, weights moving)"
    changes = report.changes(cfg) if cfg else "defaults"
    info = [progress_text(cfg, int(last["step"]), now), f"ε {last['eps']:.2f}", "" if changes == "defaults" else f"changed: {changes}",
            f"commit {cfg.get('commit')}{' + edits' if cfg.get('dirty') else ''}" if cfg.get("commit") else ""]
    head["info"] = "  ·  ".join(p for p in info if p)
    return head


def dashboard_data(d, boards=(), greedy=(), cfg=None, others=(), now=None, rank=None):
    """Everything the page draws, as plain data. `d`: training log; `boards`: game-over boards of training (fallback);
    `greedy`: records of greedy_eval.jsonl; `cfg`: config.json; `others`: [(name, greedy_series)] of earlier runs; `rank`: rank.json (the final re-test)."""
    cfg = cfg or {}
    x = d["step"]
    g = greedy_series(greedy, cfg)
    have = len(g["step"]) > 0
    best_step = (cfg.get("best") or {}).get("step")
    if best_step is None and have and not np.all(np.isnan(g["ppg"])):  # run still going: the best test so far (the longest survival)
        best_step = g["step"][int(np.nanargmax(g["ppg"]))]
    hit = np.flatnonzero(g["step"] == best_step)
    best = int(hit[0]) if len(hit) else None
    best_kind = (cfg.get("best") or {}).get("kind", "live")  # "ema" when the re-test chose the smoothed weights
    window = (x[1] - x[0]) * cfg.get("n_envs", 64) if len(x) > 1 else np.nan  # pieces per logging window
    sm = lambda v: smooth(np.asarray(v, float))
    terms = [k[2:] for k in d if k.startswith("r_")]  # reward terms of this run, from its own log header
    total = sum(d["r_" + k] for k in terms)
    items = pick_boards(greedy, best_step)
    kind = "greedy"
    if not items and len(boards):  # no greedy test yet: the training log's boards
        picks = np.linspace(0, len(boards) - 1, min(8, len(boards))).round().astype(int)
        items, kind = [{"step": boards[i]["step"], "board": boards[i]["board"], "score": boards[i].get("score")} for i in picks], "training"
    return clean({
        "generated": time.strftime("%H:%M:%S", time.localtime(now)) if now else time.strftime("%H:%M:%S"),
        "head": headline(g, best, best_step, {k: v[-1] for k, v in d.items()}, cfg, now, rank),
        "rank": rank, "best_kind": best_kind, "has_ema": bool(np.any(~np.isnan(g["ema_ppg"]))),
        "tied": tied_with_best(g, best if best_kind == "live" else None),  # ties are read off the live curve, so they only exist when it holds the best
        "best_step": best_step,
        "explore_end": cfg["steps"] * cfg.get("eps_decay", 0.5) * (1 - cfg.get("eps_min", 0.01)) if cfg.get("steps") else None,
        "g": {k: g[k] for k in ("step", "ppg", "ppg_sem", "lpg", "lpg_sem", "score", "score_sem", "rate", "rate_sem",
                                "ema_ppg", "ema_ppg_sem", "ema_lpg", "ema_lpg_sem", "ema_score", "ema_score_sem", "ema_rate", "ema_rate_sem", "fpl_median", "fpl_mean", "rot", "col",
                                "end_holes", "end_height", "end_bumpiness")},
        "log": {"step": x, "ppg": sm(d["pieces_per_game"]), "lpg": sm(log_per_game(d, cfg, window)), "score": sm(d["score_mean"]), "rate": sm(d["lines_cleared"] / (window / 1000)),
                "holes": sm(d["holes"]), "height": sm(d["height"]), "bumpiness": sm(d["bumpiness"]),
                "terms": {k: sm(d["r_" + k]) for k in terms}, "total": sm(total),
                "q": sm(d["q_mean"]) if "q_mean" in d else None, "loss": sm(d["loss"]) if "loss" in d else None,
                "td": sm(d["td_error"]) if "td_error" in d else None},
        "others": [{"name": n, **{k: og[k][og["step"] <= x.max()] for k in ("step", "ppg", "lpg", "score", "rate")}} for n, og in others],  # not longer than this run
        "boards": {"kind": kind, "items": items,
                   "tests": {r["step"]: r["end_boards"] for r in greedy if r.get("end_boards")}},
    })


def page_html():
    """The page, with uPlot and our script inlined: one file that needs nothing but data.js next to it."""
    read = lambda name: open(os.path.join(WEB, name)).read()
    return (read("dashboard.html").replace("/*UPLOT_CSS*/", read("uPlot.min.css")).replace("/*DASHBOARD_CSS*/", read("dashboard.css"))
            .replace("/*UPLOT_JS*/", read("uPlot.iife.min.js")).replace("/*DASHBOARD_JS*/", read("dashboard.js")))


def write_data(run_dir, now=None):
    """Turn the run's files into <run>/data.js (atomically: the page never reads half a file)."""
    cfg_file, rank_file = runs.path(run_dir, runs.CONFIG), runs.path(run_dir, runs.RANK)
    data = dashboard_data(load(runs.path(run_dir, runs.LOG)), runs.read_jsonl(runs.path(run_dir, runs.BOARDS)),
                          runs.read_jsonl(runs.path(run_dir, runs.GREEDY)), runs.read_json(cfg_file) if os.path.exists(cfg_file) else {},
                          previous_runs(run_dir), now, runs.read_json(rank_file) if os.path.exists(rank_file) else None)
    out = runs.path(run_dir, DATA)
    with open(out + ".tmp", "w") as f:
        f.write("window.TETRIS_DATA = " + json.dumps(data) + ";\n")
    os.replace(out + ".tmp", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", help="run folder name or path under runs/ (default: latest)")
    ap.add_argument("--follow", action="store_true", help="keep data.js up to date while training runs")
    args = ap.parse_args()
    run_dir = runs.resolve(args.run)
    if not runs.is_placement(runs.read_json(runs.path(run_dir, runs.CONFIG))):
        raise SystemExit("this dashboard is for runs trained with placements; older per-frame runs have the earlier dashboard (git 94c2663)")
    log = runs.path(run_dir, runs.LOG)
    html = runs.path(run_dir, "training.html")
    with open(html, "w") as f:
        f.write(page_html())
    print(f"open  file://{html}  in a browser" + (" (it re-reads the data every 15 s). Ctrl-C to stop." if args.follow else ""), flush=True)
    if not args.follow:
        write_data(run_dir)
        return
    seen = None
    size = lambda name: os.path.getsize(runs.path(run_dir, name)) if os.path.exists(runs.path(run_dir, name)) else 0
    try:
        while True:
            stamp = (os.stat(log).st_mtime_ns if os.path.exists(log) else 0, size(runs.GREEDY))
            if stamp != seen and stamp[0]:
                try:
                    if len(load(log)["step"]):
                        write_data(run_dir)
                    seen = stamp
                except (ValueError, OSError):
                    pass  # caught the log in the middle of a write: try again on the next round
            time.sleep(MIN_REDRAW)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
