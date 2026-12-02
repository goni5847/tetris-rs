"""Smoke tests for the Python module. Run: .venv/bin/python tests/test_python.py"""
import numpy as np
import tetris


def test_shapes_and_dtypes():
    env = tetris.VecTetris(8, seed=1)
    obs = env.reset()
    assert obs["board"].shape == (8, tetris.HEIGHT, tetris.WIDTH) and obs["board"].dtype == np.uint8
    assert obs["piece"].shape == (8, tetris.HEIGHT, tetris.WIDTH)
    assert obs["current"].shape == (8,) and obs["next"].shape == (8,)
    assert obs["speed"].dtype == np.float32
    assert (obs["piece"] > 0).any(axis=(1, 2)).all(), "every piece visible at spawn"
    obs, info = env.step(np.zeros(8, dtype=np.int64))
    for k in ("lines", "score_delta", "locked", "done", "episode_score", "episode_lines", "episode_pieces"):
        assert info[k].shape == (8,), k
    assert info["done"].dtype == np.bool_


def _play(n, seed, steps, threads=1):
    """Random actions from a fixed generator; returns the final observation."""
    env = tetris.VecTetris(n, seed=seed, threads=threads)
    rng = np.random.default_rng(0)
    for _ in range(steps):
        obs, _ = env.step(rng.integers(0, tetris.NUM_ACTIONS, n))
    return obs


def test_reproducible_and_seeded():
    def play(seed):
        obs = _play(16, seed, 500)
        return obs["board"].copy(), obs["current"].copy()

    a, b, c = play(3), play(3), play(4)
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all()
    assert not (a[0] == c[0]).all()


def test_autoreset_and_episode_stats():
    env = tetris.VecTetris(4, seed=0)
    ended = 0
    for _ in range(400):
        obs, info = env.step(np.full(4, tetris.HARD_DROP))
        for i in np.flatnonzero(info["done"]):
            ended += 1
            assert info["episode_pieces"][i] > 1
            assert obs["board"][i].sum() == 0, "the new game starts empty"
    assert ended > 4


def test_threads_match():
    assert (_play(256, 9, 300, threads=1)["board"] == _play(256, 9, 300, threads=4)["board"]).all()


def test_bad_actions_are_errors():
    env = tetris.VecTetris(3)
    for bad in (np.array([0, 1]), np.array([0, 1, 9])):
        try:
            env.step(bad)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_single_game():
    g = tetris.Tetris(seed=5)
    obs = g.reset()
    assert obs["board"].shape == (tetris.HEIGHT, tetris.WIDTH) and isinstance(obs["current"], int)
    obs, info = g.step(tetris.HARD_DROP)
    assert info["locked"] is True and obs["board"].sum() > 0
    assert "score" in g.render()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
