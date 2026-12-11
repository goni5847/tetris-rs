"""Tests for the training loop itself (needs keras + jax; a tiny run of a few seconds in a temporary folder, never in runs/).

They guard the thing a plot can hide: the model that trained, the model.keras that was saved, and `evaluate.py` must all be
the same player. Run: make test-python   (or: uv run --no-sync --with keras --with jax python tests/test_training_loop.py)
"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import training  # noqa: E402,F401  (sets KERAS_BACKEND before keras is imported)
from training import runs  # noqa: E402
from training.config import Config  # noqa: E402
from training.evaluate import evaluate  # noqa: E402
from training.model import build_model, load  # noqa: E402
from training.train import GREEDY_KEYS, SELECT_SEED, survival, train  # noqa: E402


def tiny_run(**settings):
    """Train ~300 steps with 4 boards into a temporary runs/ folder; returns (run_dir, config)."""
    base = dict(name="test", steps=300, n_envs=4, batch=32, buffer_size=500, learn_start=100, target_every=50,
                log_every=100, eval_every=150, eval_steps=60, eval_games=0, rank_top=0)
    cfg = Config(**{**base, **settings})
    runs.ROOT = tempfile.mkdtemp()  # train() and runs.create() write under runs.ROOT
    return train(cfg), cfg


def test_training_writes_everything_and_the_saved_model_is_the_trained_one():
    run_dir, cfg = tiny_run()
    for name in (runs.CONFIG, runs.MODEL, runs.LOG, runs.GREEDY):
        assert os.path.exists(runs.path(run_dir, name)), name
    checkpoints = sorted(os.listdir(runs.path(run_dir, runs.CHECKPOINTS)))
    assert checkpoints == ["step_00000150.keras"], checkpoints  # eval_every=150 inside 300 steps (step 0 and 300 are not tests)
    greedy = runs.read_jsonl(runs.path(run_dir, runs.GREEDY))
    assert [g["step"] for g in greedy] == [150, 300]  # the final test closes the curve
    assert set(GREEDY_KEYS) <= set(greedy[0])
    assert runs.is_placement(runs.read_json(runs.path(run_dir, runs.CONFIG)))

    # The model in memory at the end and the file saved from it play identically (same boards, same seed).
    final = runs.read_json(runs.path(run_dir, runs.CONFIG))["final_greedy"]
    assert final["in_memory"] == final["reloaded"], final
    assert "end_boards" not in final  # boards live in greedy_eval.jsonl, not config.json


def test_evaluate_and_training_use_the_same_test():
    """Running evaluate() on the saved model gives exactly the numbers train.py recorded for it (same test, same seed)."""
    run_dir, cfg = tiny_run()
    recorded = runs.read_json(runs.path(run_dir, runs.CONFIG))["final_greedy"]["reloaded"]
    result = evaluate(load(run_dir, "final"), cfg.eval_steps, SELECT_SEED)
    assert {k: result[k] for k in GREEDY_KEYS if k != "end_boards"} == recorded


def test_ema_is_a_side_copy_of_the_weights_and_is_tested_next_to_the_live_model():
    import numpy as np
    from training.train import ema_update
    avg = [np.zeros(3, np.float32), np.ones(2, np.float32)]
    ema_update(avg, [np.full(3, 10, np.float32), np.zeros(2, np.float32)], 0.9)
    assert np.allclose(avg[0], 1.0) and np.allclose(avg[1], 0.9)  # 0.9 * old + 0.1 * live
    run_dir, cfg = tiny_run()
    greedy = runs.read_jsonl(runs.path(run_dir, runs.GREEDY))
    assert all("ema" in g and "first_death_pieces" in g["ema"] and "end_boards" not in g["ema"] for g in greedy)  # at 150 and at the end
    assert os.listdir(runs.path(run_dir, runs.CHECKPOINTS_EMA)) == ["step_00000150.keras"] and os.path.exists(runs.path(run_dir, runs.MODEL_EMA))
    live, smoothed = load(run_dir, "final").get_weights(), load(run_dir, runs.path(run_dir, runs.MODEL_EMA)).get_weights()
    assert any(not np.allclose(a, b) for a, b in zip(live, smoothed))  # a different network than the live one
    # switching it off leaves no trace and training works as before
    off_dir, _ = tiny_run(ema_decay=0)
    assert not os.path.exists(runs.path(off_dir, runs.MODEL_EMA)) and all("ema" not in g for g in runs.read_jsonl(runs.path(off_dir, runs.GREEDY)))
    # and the live model is the very same either way: the smoothed copy is only measured, never fed back
    final = lambda d: runs.read_json(runs.path(d, runs.CONFIG))["final_greedy"]["in_memory"]
    assert final(run_dir) == final(off_dir)
    from training.plot import dashboard_data, load as load_log
    data = dashboard_data(load_log(runs.path(run_dir, runs.LOG)), [], greedy, runs.read_json(runs.path(run_dir, runs.CONFIG)))
    assert len(data["g"]["ema_ppg"]) == len(greedy) and None not in data["g"]["ema_ppg"]
    # a rank.json written before the smoothed weights existed (no `kind` anywhere) still draws
    old = {"seed": 1, "min_games": 5, "chosen_step": 150, "candidates": [
        {"step": 150, "ppg": 90.0, "ppg_sem": 5.0, "games": 5, "lines_per_game": 0.1, "score_mean": 1.0, "training_ppg": 80.0, "tied": False, "chosen": True},
        {"step": 300, "ppg": 85.0, "ppg_sem": 5.0, "games": 5, "lines_per_game": None, "score_mean": 1.0, "training_ppg": None, "tied": True, "chosen": False}]}
    data = dashboard_data(load_log(runs.path(run_dir, runs.LOG)), [], greedy, {**runs.read_json(runs.path(run_dir, runs.CONFIG)), "best": {"step": 150}}, rank=old)
    assert "tied with" in data["head"]["best"] and "re-tested on 5 fresh games" in data["head"]["best"] and data["best_kind"] == "live"


def test_rank_marks_ties_by_two_standard_errors():
    from training.rank import mark_ties
    rows = [{"ppg": 100, "ppg_sem": 5}, {"ppg": 108, "ppg_sem": 5}, {"ppg": 150, "ppg_sem": 5}, {"ppg": 140, "ppg_sem": 5}]
    assert mark_ties(rows) == [False, False, False, True]  # 150 wins; 140 is 10 behind (< 2 * 7.1), 108 is 42 behind
    assert mark_ties([{"ppg": 1, "ppg_sem": 0}]) == [False]


def test_rank_picks_the_winner_on_fresh_boards_and_writes_it_down():
    from training.rank import RANK_SEED, rank
    from training.runs import RANK, survival, survival_sem as sem
    run_dir, cfg = tiny_run(rank_top=2, rank_games=30)  # the run ranks itself at the end
    out = runs.read_json(runs.path(run_dir, RANK))
    assert [(c["kind"], c["step"]) for c in out["candidates"]] == [("live", 150), ("live", cfg.steps), ("ema", 150), ("ema", cfg.steps)]
    assert out["seed"] == RANK_SEED and RANK_SEED != SELECT_SEED  # checkpoint 150, then the final model
    assert all(c["games"] >= 30 for c in out["candidates"])
    win = max(out["candidates"], key=lambda c: c["ppg"])
    assert out["chosen_step"] == win["step"] and out["chosen_kind"] == win["kind"] and [c["chosen"] for c in out["candidates"]].count(True) == 1
    best = runs.read_json(runs.path(run_dir, runs.CONFIG))["best"]
    assert best["step"] == win["step"] and best["kind"] == win["kind"] and best["ranked"] and best["seed"] == RANK_SEED
    # best.keras is the winner's file, byte for byte, and replaying its test gives the recorded numbers
    assert open(runs.path(run_dir, runs.BEST), "rb").read() == open(runs.path(run_dir, win["file"]), "rb").read()
    replay = evaluate(load(run_dir), 1000, RANK_SEED, min_games=30, max_steps=60_000)
    assert survival(replay) == win["ppg"] and abs(sem(replay) - win["ppg_sem"]) < 1e-9
    # ranking again (as `make rank` does) gives the same answer
    assert rank(run_dir, 2, 30, say=lambda *a: None)["chosen_step"] == out["chosen_step"]


def test_evaluate_waits_for_min_games():
    """With min_games the test plays on past `steps` until enough games have ended, up to max_steps; without it nothing changes."""
    model = build_model()
    short = evaluate(model, 20, 123, eps=1.0)
    long = evaluate(model, 20, 123, eps=1.0, min_games=short["games_ended"] + 50, max_steps=2000)
    assert long["steps"] > 20 and long["games_ended"] >= short["games_ended"] + 50
    assert evaluate(model, 20, 123, eps=1.0, min_games=10**9, max_steps=30)["steps"] == 30  # the cap holds
    assert evaluate(model, 20, 123, eps=1.0, min_games=1)["steps"] == 20  # already satisfied: same test as before


def test_evaluate_is_deterministic_and_eps_zero_is_pure_greedy():
    model = build_model()
    a = evaluate(model, 80, 123)
    assert a == evaluate(model, 80, 123, eps=0.0)  # default is eps 0
    assert a["eps"] == 0.0
    b = evaluate(model, 80, 123, eps=1.0)  # every placement random (among the legal ones): a different player, and it says so
    assert b["eps"] == 1.0 and b["column_pct"] != a["column_pct"]
    assert all(v > 0 for v in b["column_pct"]) and abs(sum(b["column_pct"]) - 100) < 0.2 and abs(sum(b["rotation_pct"]) - 100) < 0.2


def test_checkpoint_is_a_loadable_model_that_differs_from_the_final_one():
    import keras
    run_dir, _ = tiny_run()
    mid = keras.saving.load_model(runs.path(run_dir, f"{runs.CHECKPOINTS}/step_00000150.keras"))
    x = np.random.default_rng(0).random((8, mid.input_shape[1])).astype(np.float32)
    # learning went on for another 150 steps, so the final weights are not the checkpoint's
    assert not np.allclose(np.asarray(mid(x, training=False)), np.asarray(load(run_dir, "final")(x, training=False)))


def test_eval_every_zero_only_tests_at_the_end():
    run_dir, cfg = tiny_run(eval_every=0, steps=200)
    assert [g["step"] for g in runs.read_jsonl(runs.path(run_dir, runs.GREEDY))] == [cfg.steps]  # only the final test
    assert not os.path.exists(runs.path(run_dir, runs.CHECKPOINTS))
    assert "final_greedy" in runs.read_json(runs.path(run_dir, runs.CONFIG))


def test_best_model_is_the_best_greedy_test_and_is_what_load_returns():
    run_dir, cfg = tiny_run()
    config = runs.read_json(runs.path(run_dir, runs.CONFIG))
    greedy = runs.read_jsonl(runs.path(run_dir, runs.GREEDY))
    tests = {g["step"]: survival(g) for g in greedy}
    tests[cfg.steps] = survival(config["final_greedy"]["in_memory"])  # the last model competes too
    best = config["best"]
    assert os.path.exists(runs.path(run_dir, runs.BEST))
    assert survival(best) == max(tests.values()) and tests[best["step"]] == survival(best)  # best = longest-surviving test
    # best.keras really is the model that was tested: replaying its test gives the same numbers
    assert evaluate(load(run_dir), cfg.eval_steps, SELECT_SEED)["lines"] == best["lines"]  # (the same test, so the same lines)
    assert runs.model_file(run_dir) == runs.path(run_dir, runs.BEST)
    assert runs.model_file(run_dir, "final") == runs.path(run_dir, runs.MODEL)
    assert runs.model_file(run_dir, "/x/y.keras") == "/x/y.keras"


def test_old_runs_without_best_fall_back_to_the_final_model():
    d = tempfile.mkdtemp()
    assert runs.model_file(d) == runs.path(d, runs.MODEL)


def test_greedy_series_reads_placement_and_older_records():
    from training.plot import greedy_series
    new = {"step": 10, "lines": 30, "pieces": 6000, "lines_per_game": 2.0, "lines_sem": 0.2, "score_mean": 50.0, "score_sem": 5.0,
           "rotation_pct": [40, 30, 20, 10], "column_pct": [10] * 10, "frames_per_placement_median": 3.0}
    old = {"step": 20, "lines": 60, "frames": 6000, "lines_per_game": 1.5, "score_mean": None}  # a per-frame run: no sem, no details
    g = greedy_series([new, old], {})
    assert list(g["step"]) == [10, 20]
    assert np.isclose(g["rate"][0], 5.0) and np.isclose(g["rate"][1], 10.0)
    assert np.isclose(g["rate_sem"][0], 5.0 * 0.2 / 2.0)  # same relative error as lines per game
    assert np.isclose(g["rate_sem"][1], 1000 * np.sqrt(60) / 6000)  # no per-game error stored: counting error
    assert g["score"][0] == 50.0 and np.isnan(g["score"][1]) and np.isnan(g["lpg_sem"][1]) and g["score_sem"][0] == 5.0
    assert g["rot"].shape == (4, 2) and g["col"].shape == (10, 2)
    assert list(g["rot"][:, 0]) == [40, 30, 20, 10] and np.isnan(g["rot"][:, 1]).all() and g["fpl_median"][0] == 3.0


def test_evaluate_reports_standard_errors():
    r = evaluate(build_model(), 800, 123, eps=1.0)  # random actions end many games quickly, so there is something to average
    assert r["games_ended"] > 1 and r["score_sem"] is not None and r["lines_sem"] is not None
    assert r["score_sem"] >= 0 and r["lines_sem"] >= 0


def test_dashboard_data_with_and_without_greedy_tests():
    import json as _json
    from training import plot
    run_dir, _ = tiny_run()
    d = plot.load(runs.path(run_dir, runs.LOG))
    cfg = runs.read_json(runs.path(run_dir, runs.CONFIG))
    for greedy in (runs.read_jsonl(runs.path(run_dir, runs.GREEDY)), []):
        data = plot.dashboard_data(d, [], greedy, cfg)
        _json.dumps(data, allow_nan=False)  # the page parses it as JavaScript: nan / inf must have become null
        assert len(data["g"]["rot"]) == 4 and len(data["g"]["col"]) == 10
        assert len(data["g"]["step"]) == len(greedy) and len(data["log"]["step"]) == len(d["step"])


def test_report_row_and_the_retest_cache():
    import argparse
    from training import report
    run_dir, cfg = tiny_run()
    plain = report.row(run_dir, argparse.Namespace(retest=False))
    assert plain["run"] == os.path.basename(run_dir) and plain["best lines/1k"] is not None and plain["final lines/1k"] is not None
    assert plain["per"] == "pieces"
    args = argparse.Namespace(retest=True, seeds=[1, 2], steps=40)
    first = report.row(run_dir, args)
    cached = runs.read_json(runs.path(run_dir, "retest.json"))
    assert set(cached) == {"best|1,2|40", "final|1,2|40"}
    assert report.row(run_dir, args) == first  # second call reads the cache and gives the same table row
    assert first["final lines/1k"] == 1000 * cached["final|1,2|40"]["lines"] / cached["final|1,2|40"]["pieces"]


def test_a_per_frame_run_is_not_retested():
    from training import report
    d = tempfile.mkdtemp()
    runs.write_json(runs.path(d, runs.CONFIG), {"steps": 10})  # no "mode": made before placements
    assert not runs.is_placement(runs.read_json(runs.path(d, runs.CONFIG))) and report.retest(d, "final", [1], 10) is None


def test_runs_listing_shows_the_best_models_test():
    import contextlib
    import io
    run_dir, _ = tiny_run()
    best = runs.read_json(runs.path(run_dir, runs.CONFIG))["best"]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        runs.list_runs()
    text = out.getvalue()
    assert os.path.basename(run_dir) in text and f"{best['step'] // 1000}k" in text


def test_last_eval_ignores_noisy_evals():
    d = tempfile.mkdtemp()
    with open(runs.path(d, runs.EVALS), "w") as f:
        for rec in ({"lines_per_game": 1.0}, {"lines_per_game": 1.5, "eps": 0.0}, {"lines_per_game": 0.2, "eps": 0.3}):
            f.write(json.dumps(rec) + "\n")
    assert runs.last_eval(d)["lines_per_game"] == 1.5
    with open(runs.path(d, runs.EVALS), "a") as f:  # a test of a checkpoint or of the final model is not "the model's" eval either
        f.write(json.dumps({"lines_per_game": 9.9, "eps": 0.0, "model": "final"}) + "\n")
    assert runs.last_eval(d)["lines_per_game"] == 1.5


def long_enough_test():
    """A test long enough for games to end (random actions: a fresh network just stalls)."""
    return evaluate(build_model(), 600, SELECT_SEED, eps=1.0)


def test_evaluate_reports_how_games_end():
    r = long_enough_test()
    assert r["games_ended"] > 0 and r["end_holes"] is not None and r["end_height"] > 0
    assert 1 <= len(r["end_boards"]) <= 3
    b = r["end_boards"][-1]
    assert np.array(b["board"]).shape == (20, 10) and "score" in b and (np.array(b["board"]) > 0).sum() > 0


def test_learning_status():
    from training.plot import learning_status
    steps = np.arange(1, 9) * 25000.0
    assert learning_status(steps, np.array([.1, .3, .5, .7, .9, 1.1, 1.3, 1.5]))[0] == "LEARNING"
    assert learning_status(steps, np.array([1.5, 1.3, 1.1, .9, .7, .5, .3, .1]))[0] == "GETTING WORSE"
    assert learning_status(steps, np.array([1, 1.4, .8, 1.3, .9, 1.2, 1.0, 1.1]))[0] == "PLATEAU"
    assert learning_status(steps[:3], np.array([1., 2., 3.]))[0] == "TOO EARLY"


def test_progress_text():
    from training.plot import progress_text
    cfg = {"steps": 1000, "started": "2026-01-01 10:00:00"}
    now = __import__("time").mktime(__import__("time").strptime("2026-01-01 10:10:00", "%Y-%m-%d %H:%M:%S"))
    t = progress_text(cfg, 250, now)
    assert "250 of 1,000 (25%)" in t and "running 10m" in t and "30m left" in t
    assert "finished, took 20m" in progress_text({**cfg, "finished": "2026-01-01 10:20:00"}, 1000)


def test_dashboard_data_carries_the_game_over_details_and_the_page_is_written():
    import json as _json
    from training import plot
    run_dir, cfg = tiny_run()
    r = long_enough_test()  # a test in which games end, so there are boards and statistics
    with open(runs.path(run_dir, runs.GREEDY), "w") as f:
        f.write(_json.dumps({"step": 150, "eps": 0.0, **{k: r[k] for k in GREEDY_KEYS}}) + "\n")
    config = runs.read_json(runs.path(run_dir, runs.CONFIG))
    config["best"]["step"] = 150  # the run's own best may be another step; the page marks the best one among the tests it has
    runs.write_json(runs.path(run_dir, runs.CONFIG), config)
    plot.write_data(run_dir)
    text = open(runs.path(run_dir, plot.DATA)).read()
    assert text.startswith("window.TETRIS_DATA = ")
    data = _json.loads(text[len("window.TETRIS_DATA = "):].rstrip().rstrip(";"))
    assert data["boards"]["kind"] == "greedy" and data["boards"]["items"]
    assert set(data["boards"]["tests"]) == {"150"} and len(data["g"]["rot"]) == 4 and data["head"]["best"].startswith("BEST MODEL")
    page = plot.page_html()
    assert "uPlot" in page and "TETRIS_DATA" in page and "/*UPLOT_JS*/" not in page  # everything inlined, nothing needs the internet


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
