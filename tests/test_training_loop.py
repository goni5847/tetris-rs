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
from training.train import GREEDY_KEYS, SELECT_SEED, train  # noqa: E402


def tiny_run(**settings):
    """Train ~300 steps with 4 boards into a temporary runs/ folder; returns (run_dir, config)."""
    base = dict(name="test", steps=300, n_envs=4, batch=32, buffer_size=500, learn_start=100, target_every=50,
                log_every=100, eval_every=150, eval_steps=60)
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
    assert [g["step"] for g in greedy] == [150] and set(GREEDY_KEYS) <= set(greedy[0])

    # The model in memory at the end and the file saved from it play identically (same boards, same seed).
    final = runs.read_json(runs.path(run_dir, runs.CONFIG))["final_greedy"]
    assert final["in_memory"] == final["reloaded"], final


def test_evaluate_and_training_use_the_same_test():
    """Running evaluate() on the saved model gives exactly the numbers train.py recorded for it (same test, same seed)."""
    run_dir, cfg = tiny_run()
    recorded = runs.read_json(runs.path(run_dir, runs.CONFIG))["final_greedy"]["reloaded"]
    result = evaluate(load(run_dir, "final"), cfg.eval_steps, SELECT_SEED)
    assert {k: result[k] for k in GREEDY_KEYS} == recorded


def test_evaluate_is_deterministic_and_eps_zero_is_pure_greedy():
    model = build_model()
    a = evaluate(model, 80, 123)
    assert a == evaluate(model, 80, 123, eps=0.0)  # default is eps 0
    assert a["eps"] == 0.0
    b = evaluate(model, 80, 123, eps=1.0)  # every action random: a different player, and it says so
    assert b["eps"] == 1.0 and b["actions_pct"] != a["actions_pct"]
    # with eps 1 the actions are uniform: no action is far from 100/7 % over 80 frames x 64 boards
    assert all(abs(v - 100 / 7) < 3 for v in b["actions_pct"].values()), b["actions_pct"]


def test_checkpoint_is_a_loadable_model_that_differs_from_the_final_one():
    import keras
    run_dir, _ = tiny_run()
    mid = keras.saving.load_model(runs.path(run_dir, f"{runs.CHECKPOINTS}/step_00000150.keras"))
    x = np.random.default_rng(0).random((8, mid.input_shape[1])).astype(np.float32)
    # learning went on for another 150 steps, so the final weights are not the checkpoint's
    assert not np.allclose(np.asarray(mid(x, training=False)), np.asarray(load(run_dir, "final")(x, training=False)))


def test_eval_every_zero_only_tests_at_the_end():
    run_dir, _ = tiny_run(eval_every=0, steps=200)
    assert runs.read_jsonl(runs.path(run_dir, runs.GREEDY)) == []
    assert not os.path.exists(runs.path(run_dir, runs.CHECKPOINTS))
    assert "final_greedy" in runs.read_json(runs.path(run_dir, runs.CONFIG))


def test_best_model_is_the_best_greedy_test_and_is_what_load_returns():
    run_dir, cfg = tiny_run()
    config = runs.read_json(runs.path(run_dir, runs.CONFIG))
    greedy = runs.read_jsonl(runs.path(run_dir, runs.GREEDY))
    tests = {g["step"]: g["lines"] for g in greedy}
    tests[cfg.steps] = config["final_greedy"]["in_memory"]["lines"]  # the last model competes too
    best = config["best"]
    assert os.path.exists(runs.path(run_dir, runs.BEST))
    assert best["lines"] == max(tests.values()) and tests[best["step"]] == best["lines"]
    # best.keras really is the model that was tested: replaying its test gives the same numbers
    assert evaluate(load(run_dir), cfg.eval_steps, SELECT_SEED)["lines"] == best["lines"]
    assert runs.model_file(run_dir) == runs.path(run_dir, runs.BEST)
    assert runs.model_file(run_dir, "final") == runs.path(run_dir, runs.MODEL)
    assert runs.model_file(run_dir, "/x/y.keras") == "/x/y.keras"


def test_old_runs_without_best_fall_back_to_the_final_model():
    d = tempfile.mkdtemp()
    assert runs.model_file(d) == runs.path(d, runs.MODEL)


def test_greedy_series_reads_old_and_new_records():
    from training.plot import greedy_series
    new = {"step": 10, "lines": 30, "frames": 6000, "lines_per_game": 2.0, "lines_sem": 0.2, "score_mean": 50.0, "score_sem": 5.0}
    old = {"step": 20, "lines_per_game": 1.5, "games_ended": 40, "score_mean": None}  # before `lines`, `frames` and `*_sem` were stored
    g = greedy_series([new, old], {"eval_steps": 3000, "n_envs": 64})
    assert list(g["step"]) == [10, 20]
    assert np.isclose(g["rate"][0], 5.0) and np.isclose(g["rate"][1], 1000 * 60 / (3000 * 64))
    assert np.isclose(g["rate_sem"][0], 5.0 * 0.2 / 2.0)  # same relative error as lines per game
    assert np.isclose(g["rate_sem"][1], 1000 * np.sqrt(60) / (3000 * 64))  # no per-game error stored: counting error
    assert g["score"][0] == 50.0 and np.isnan(g["score"][1]) and np.isnan(g["lpg_sem"][1]) and g["score_sem"][0] == 5.0


def test_evaluate_reports_standard_errors():
    r = evaluate(build_model(), 800, 123, eps=1.0)  # random actions end many games quickly, so there is something to average
    assert r["games_ended"] > 1 and r["score_sem"] is not None and r["lines_sem"] is not None
    assert r["score_sem"] >= 0 and r["lines_sem"] >= 0


def test_plot_draws_with_and_without_greedy_tests():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from training import plot
    run_dir, _ = tiny_run()
    d = plot.load(runs.path(run_dir, runs.LOG))
    cfg = runs.read_json(runs.path(run_dir, runs.CONFIG))
    fig = plt.figure(figsize=(16, 15))
    for greedy in (runs.read_jsonl(runs.path(run_dir, runs.GREEDY)), []):
        plot.draw(fig, d, [], greedy, cfg)
        fig.savefig(os.path.join(tempfile.mkdtemp(), "t.png"), dpi=40)
    plt.close(fig)


def test_report_row_and_the_retest_cache():
    import argparse
    from training import report
    run_dir, cfg = tiny_run()
    plain = report.row(run_dir, argparse.Namespace(retest=False))
    assert plain["run"] == os.path.basename(run_dir) and plain["best lines/1k fr"] is not None and plain["final lines/1k fr"] is not None
    args = argparse.Namespace(retest=True, seeds=[1, 2], steps=40)
    first = report.row(run_dir, args)
    cached = runs.read_json(runs.path(run_dir, "retest.json"))
    assert set(cached) == {"best|1,2|40", "final|1,2|40"}
    assert report.row(run_dir, args) == first  # second call reads the cache and gives the same table row
    assert first["final lines/1k fr"] == 1000 * cached["final|1,2|40"]["lines"] / cached["final|1,2|40"]["frames"]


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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
