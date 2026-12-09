"""Tests for the reward and feature code in training/ (numpy only, no keras). Run: python tests/test_training.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tetris  # noqa: E402
from training.config import Config  # noqa: E402
from training.features import H, W, INPUT_DIM, encode, surface  # noqa: E402
from training.rewards import TERMS, ghost_potential, reward_terms, shaping_reward, surface_terms  # noqa: E402


def board(*cells):
    b = np.zeros((1, H, W), bool)
    for r, c in cells:
        b[0, r, c] = True
    return b


def test_encode_includes_the_ghost():
    obs = tetris.VecTetris(4, seed=1).reset()
    x = encode(obs)
    assert x.shape == (4, INPUT_DIM)
    ghost_plane = x[:, 2 * H * W:3 * H * W]
    assert np.array_equal(ghost_plane, (obs["ghost"] > 0).reshape(4, -1).astype(np.float32))


def test_surface_counts_holes_pits_bumpiness():
    # columns 3 and 5 one high, column 4 empty between them: an open pit of depth 1, no buried hole
    holes, height, bumpy, pits = surface(board((H - 1, 3), (H - 1, 5)))[0]
    assert (holes, height, bumpy, pits) == (0, 2, 4, 1)
    # a roof over that gap turns it into a buried hole and removes the pit
    holes, height, bumpy, pits = surface(board((H - 1, 3), (H - 1, 5), (H - 2, 3), (H - 2, 4), (H - 2, 5)))[0]
    assert (holes, pits) == (1, 0)


def test_ghost_filling_a_pit_scores_higher_than_roofing_it():
    cfg = Config()
    gap = np.zeros((1, H, W), np.uint8)
    gap[0, H - 1, [3, 5]] = 1  # columns 3 and 5 one high, column 4 an open pit
    fill = np.zeros_like(gap)
    fill[0, H - 1, 4] = 1  # drops into the pit
    roof = np.zeros_like(gap)
    roof[0, H - 2, 3:6] = 1  # spans the pit and buries a hole
    good = ghost_potential({"board": gap, "ghost": fill}, cfg)[0]
    bad = ghost_potential({"board": gap, "ghost": roof}, cfg)[0]
    assert good > 0 > bad


def test_roofing_a_pit_is_never_a_net_gain_at_lock_time():
    cfg = Config()
    prev = np.zeros((1, H, W), np.uint8)
    prev[0, H - 1, [3, 5]] = 1
    new = prev.copy()
    new[0, H - 2, 3:6] = 1  # roof over the pit
    t = surface_terms(surface(new > 0) - surface(prev > 0), np.array([True]), cfg)
    assert t["holes"][0] < 0 and t["pits"][0] <= 0 and t["clean"][0] == 0
    assert t["holes"][0] + t["pits"][0] + t["tower"][0] < 0


def test_shaping_cannot_be_farmed():
    """Potential-based: going from state A to B and back to A nets about 0 (exactly 0 when gamma = 1)."""
    cfg = Config(gamma=1.0)
    env = tetris.VecTetris(4, seed=5)
    a = env.reset()
    info = {"done": np.zeros(4, bool)}
    b, _ = env.step(np.full(4, tetris.LEFT, np.uint8))
    phi_a = ghost_potential(a, cfg)
    f1, phi_b = shaping_reward(phi_a, b, info, cfg)
    a2, _ = env.step(np.full(4, tetris.RIGHT, np.uint8))
    f2, phi_a2 = shaping_reward(phi_b, a2, info, cfg)
    assert np.allclose(f1 + f2, phi_a2 - phi_a, atol=1e-5)
    assert np.allclose(phi_a2, phi_a, atol=1e-5), "same position gives the same potential"
    assert np.allclose(f1 + f2, 0, atol=1e-5)


def test_reward_terms_cover_every_term():
    cfg = Config()
    env = tetris.VecTetris(4, seed=2)
    obs = env.reset()
    phi, surf = ghost_potential(obs, cfg), surface(obs["board"] > 0)
    prev = obs["board"]
    obs, info = env.step(np.full(4, tetris.HARD_DROP, np.uint8))
    terms, _, _ = reward_terms(prev, obs, info, cfg, phi, surf)
    assert list(terms) == TERMS
    assert all(v.shape == (4,) for v in terms.values())
    assert np.allclose(terms["time"], -cfg.time)


def _fake_run(steps=200, tests=(), **config):
    import json
    import tempfile
    from dataclasses import asdict
    from training import runs
    d = tempfile.mkdtemp()
    runs.write_json(runs.path(d, runs.CONFIG), {**asdict(Config()), "steps": steps, **config})
    with open(runs.path(d, runs.GREEDY), "w") as f:
        for step, lines in tests:
            f.write(json.dumps({"step": step, "lines": lines, "frames": 1000, "lines_per_game": 1.0, "score_mean": 50.0}) + "\n")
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
    assert report.worst_drop(swinging, cfg) == 10.0  # 30 -> 20 per 1000 frames (the 40 -> 10 fall is in the first half)
    assert report.worst_drop(_fake_run(tests=[(200, 5)]), cfg) is None


def test_report_summary_reads_records_with_and_without_lines_and_frames():
    from training import report
    assert report.summary(None, {}) == (None,) * 4
    new = {"lines": 30, "frames": 6000, "lines_per_game": 2.0, "pieces_per_game": 40.0, "score_mean": 150.0}
    assert report.summary(new, {}) == (5.0, 2.0, 40.0, 150.0)
    old = {"lines_per_game": 1.5, "games_ended": 40, "pieces_per_game": 30.0, "score_mean": 80.0}  # before lines/frames were stored
    rate = report.summary(old, {"eval_steps": 3000, "n_envs": 64})[0]
    assert abs(rate - 1000 * 60 / (3000 * 64)) < 1e-9


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
