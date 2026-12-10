"""Tests for the reward and feature code in training/ (numpy only, no keras). Run: python tests/test_training.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tetris  # noqa: E402
from training import runs  # noqa: E402
from training.config import Config  # noqa: E402
from training.features import H, W, INPUT_DIM, encode, legal_only, placement_share, random_legal, surface  # noqa: E402
from training.rewards import TERMS, reward_terms, surface_terms  # noqa: E402


def board(*cells):
    b = np.zeros((1, H, W), bool)
    for r, c in cells:
        b[0, r, c] = True
    return b


def test_encode_is_board_current_next_and_speed():
    obs = tetris.VecTetris(4, seed=1).reset()
    x = encode(obs)
    assert x.shape == (4, INPUT_DIM) == (4, H * W + 7 + 7 + 1) and x.dtype == np.float32
    assert np.array_equal(x[:, :H * W], (obs["board"] > 0).reshape(4, -1).astype(np.float32))
    assert (x[np.arange(4), H * W + obs["current"]] == 1).all() and (x[:, H * W:H * W + 7].sum(axis=1) == 1).all()
    assert (x[np.arange(4), H * W + 7 + obs["next"]] == 1).all() and (x[:, H * W + 7:H * W + 14].sum(axis=1) == 1).all()
    assert np.array_equal(x[:, -1], obs["speed"])


def test_placement_share_and_random_legal():
    counts = np.zeros(40)
    counts[[0, 1, 10, 39]] = [1, 1, 1, 1]  # rotation 0 col 0 and 1, rotation 1 col 0, rotation 3 col 9
    rot, col = placement_share(counts)
    assert list(rot) == [50, 25, 0, 25] and col[0] == 50 and col[1] == 25 and col[9] == 25 and np.isclose(col.sum(), 100)
    mask = np.zeros((100, 40), bool)
    mask[:, [3, 7]] = True
    picks = random_legal(mask, np.random.default_rng(0))
    assert set(picks) == {3, 7}


def test_legal_only_hides_illegal_placements_from_argmax_and_max():
    q = np.array([[5.0, 1.0, 3.0]])
    mask = np.array([[False, True, True]])
    assert legal_only(q, mask).argmax() == 2 and legal_only(q, mask).max() == 3.0
    assert legal_only(q, np.ones_like(mask)).argmax() == 0


def test_surface_counts_holes_pits_bumpiness():
    # columns 3 and 5 one high, column 4 empty between them: an open pit of depth 1, no buried hole
    holes, height, bumpy, pits = surface(board((H - 1, 3), (H - 1, 5)))[0]
    assert (holes, height, bumpy, pits) == (0, 2, 4, 1)
    # a roof over that gap turns it into a buried hole and removes the pit
    holes, height, bumpy, pits = surface(board((H - 1, 3), (H - 1, 5), (H - 2, 3), (H - 2, 4), (H - 2, 5)))[0]
    assert (holes, pits) == (1, 0)


def test_roofing_a_pit_is_never_a_net_gain_at_lock_time():
    cfg = Config()
    prev = np.zeros((1, H, W), np.uint8)
    prev[0, H - 1, [3, 5]] = 1
    new = prev.copy()
    new[0, H - 2, 3:6] = 1  # roof over the pit
    t = surface_terms(surface(new > 0) - surface(prev > 0), np.array([True]), cfg)
    assert t["holes"][0] < 0 and t["pits"][0] <= 0 and t["clean"][0] == 0
    assert t["holes"][0] + t["pits"][0] + t["tower"][0] < 0


def test_reward_terms_cover_every_term():
    cfg = Config()
    env = tetris.VecTetris(4, seed=2)
    obs = env.reset()
    surf, prev = surface(obs["board"] > 0), obs["board"]
    obs, info = env.step_place(np.array([np.flatnonzero(m)[0] for m in env.placements()], np.uint8))
    terms, surf2 = reward_terms(prev, obs, info, cfg, surf)
    assert list(terms) == TERMS == ["lines", "density", "coverage", "tower", "pits", "holes", "clean", "death"]
    assert all(v.shape == (4,) for v in terms.values())
    assert np.array_equal(surf2, surface(obs["board"] > 0)), "the new surface is what the next step starts from"


def test_dying_costs_the_death_penalty_and_nothing_else_is_judged():
    cfg = Config(death=7.0)
    env = tetris.VecTetris(2, seed=0)
    obs = env.reset()
    surf, rng = surface(obs["board"] > 0), np.random.default_rng(0)
    for _ in range(2000):
        prev = obs["board"]
        obs, info = env.step_place(random_legal(env.placements(), rng).astype(np.uint8))
        terms, surf = reward_terms(prev, obs, info, cfg, surf)
        if info["done"].any():
            i = int(np.flatnonzero(info["done"])[0])
            assert terms["death"][i] == -7.0 and all(terms[k][i] == 0 for k in TERMS if k not in ("death", "lines"))
            return
    raise AssertionError("no game ended")


def _fake_run(steps=200, tests=(), **config):
    import json
    import tempfile
    from dataclasses import asdict
    from training import runs
    d = tempfile.mkdtemp()
    runs.write_json(runs.path(d, runs.CONFIG), {**asdict(Config()), "steps": steps, **config})
    with open(runs.path(d, runs.GREEDY), "w") as f:
        for step, lines in tests:
            f.write(json.dumps({"step": step, "lines": lines, "pieces": 1000, "lines_per_game": 1.0, "score_mean": 50.0}) + "\n")
    return d


def test_report_changes_lists_only_what_differs_from_the_defaults():
    from training import report
    from training.config import Config as C
    base = {"line_reward": list(C().line_reward)}  # a JSON file stores the tuple as a list
    assert report.changes({**base}) == "defaults"
    assert report.changes({**base, "lr": 0.001, "death": 30.0, "name": "x", "eval_every": 1}) == "lr=0.001 death=30.0"
    assert report.changes({"line_reward": [0, 20, 50, 80, 120]}) == "line_reward=(0, 20, 50, 80, 120)"


def test_report_worst_drop_measures_instability_not_progress():
    from training import report
    cfg = {"steps": 200, "eval_steps": 10, "n_envs": 64}
    steady = _fake_run(tests=[(100, 10), (150, 20), (200, 30)])
    swinging = _fake_run(tests=[(50, 40), (100, 10), (150, 30), (200, 20)])  # step 50 is in the first half: ignored
    assert report.worst_drop(steady, cfg) == 0.0
    assert report.worst_drop(swinging, cfg) == 10.0  # 30 -> 20 per 1000 pieces (the 40 -> 10 fall is in the first half)
    assert report.worst_drop(_fake_run(tests=[(200, 5)]), cfg) is None
    no_lines = _fake_run(tests=[(100, 10), (200, 5)])
    with open(runs.path(no_lines, runs.GREEDY), "a") as f:
        f.write('{"step": 150, "lines_per_game": 1.0}\n')  # an old record without a line count is skipped, not a crash
    assert report.worst_drop(no_lines, cfg) == 5.0


def test_report_summary_reads_placement_and_older_per_frame_records():
    from training import report
    assert report.summary(None, {}) == (None,) * 4
    new = {"lines": 30, "pieces": 6000, "lines_per_game": 2.0, "pieces_per_game": 40.0, "score_mean": 150.0}
    assert report.summary(new, {}) == (5.0, 2.0, 40.0, 150.0)
    per_frame = {"lines": 30, "frames": 6000, "lines_per_game": 2.0, "pieces_per_game": 40.0, "score_mean": 150.0}  # runs before placements
    assert report.summary(per_frame, {}) == (5.0, 2.0, 40.0, 150.0)
    assert runs.unit({"mode": "placement"}) == "pieces" and runs.unit({}) == "frames"
    assert report.summary({"lines_per_game": 1.5}, {}) == (None,) * 4, "a record without a line count cannot give a rate"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
