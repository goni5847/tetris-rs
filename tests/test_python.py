"""Smoke tests for the Python module. Run: .venv/bin/python tests/test_python.py"""
import numpy as np
import tetris


def test_shapes_and_dtypes():
    env = tetris.VecTetris(8, seed=1)
    obs = env.reset()
    assert set(obs) == {"board", "piece", "current", "next", "speed"}
    assert obs["board"].shape == (8, tetris.HEIGHT, tetris.WIDTH) and obs["board"].dtype == np.uint8
    assert obs["piece"].shape == (8, tetris.HEIGHT, tetris.WIDTH)
    assert obs["current"].shape == (8,) and obs["next"].shape == (8,)
    assert obs["speed"].dtype == np.float32
    assert (obs["piece"] > 0).any(axis=(1, 2)).all(), "every piece visible at spawn"
    obs, info = env.step(np.zeros(8, dtype=np.int64))
    for k in ("lines", "score_delta", "locked", "done", "episode_score", "episode_lines", "episode_pieces", "frames"):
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


def _random_legal(mask, rng):
    return np.argmax(np.where(mask, rng.random(mask.shape), -1), axis=1).astype(np.uint8)


def test_placements_mask_shape_and_content():
    env = tetris.VecTetris(8, seed=3)
    env.reset()
    m = env.placements()
    assert m.shape == (8, tetris.NUM_PLACEMENTS) == (8, 40) and m.dtype == np.bool_
    assert m.any(axis=1).all()
    assert (m.sum(axis=1) <= 34).all(), "at most 4+4+4+... distinct rotations x columns"


def test_step_place_locks_a_piece_every_step_and_reports_frames():
    env = tetris.VecTetris(16, seed=4)
    obs = env.reset()
    for _ in range(100):
        m = env.placements()
        a = _random_legal(m, np.random.default_rng(0))
        obs, info = env.step_place(a)
        assert info["locked"].all() and (info["frames"] >= 1).all()
    assert info["frames"].max() > 1, "turning and sliding takes frames"


def test_step_place_equals_the_planned_frames_played_one_by_one():
    a, b = tetris.Tetris(seed=9), tetris.VecTetris(1, seed=9)
    # the single game inside Tetris(seed=9) and VecTetris(1, seed=9) are the same game
    a.reset(); b.reset()
    rng = np.random.default_rng(1)
    for _ in range(60):
        m = a.placements()
        assert (m == b.placements()[0]).all()
        p = int(np.flatnonzero(m)[rng.integers(0, m.sum())])
        frames = list(a.plan(p))
        assert frames[-1] == tetris.HARD_DROP
        for f in frames:
            obs_a, info_a = a.step(f)
        obs_b, info_b = b.step_place(np.array([p], np.uint8))
        assert (obs_a["board"] == obs_b["board"][0]).all() and obs_a["current"] == obs_b["current"][0]
        assert info_b["frames"][0] == len(frames)
        if info_a["done"]:
            assert info_b["done"][0]


def test_illegal_placement_is_an_error_naming_the_game():
    env = tetris.VecTetris(3, seed=1)
    env.reset()
    for bad in (np.array([0, 40, 0]), np.array([0, 0])):
        try:
            env.step_place(bad)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")
    m = env.placements()
    pick = np.array([np.flatnonzero(r)[0] for r in m], np.uint8)
    pick[1] = np.flatnonzero(~m[1])[0]  # an illegal one for game 1
    try:
        env.step_place(pick)
    except ValueError as e:
        assert "game 1" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_episode_boards_hold_the_final_board_of_a_finished_game():
    env = tetris.VecTetris(4, seed=2)
    env.reset()
    rng = np.random.default_rng(5)
    for _ in range(400):
        obs, info = env.step_place(_random_legal(env.placements(), rng))
        if info["done"].any():
            i = int(np.flatnonzero(info["done"])[0])
            boards = env.episode_boards()
            assert boards.shape == (4, tetris.HEIGHT, tetris.WIDTH) and (boards[i] > 0).sum() > 0
            assert obs["board"][i].sum() == 0, "obs already shows the new game"
            return
    raise AssertionError("no game ended")


def test_gravity_limits_placements():
    """Same pieces, same stacking in the middle: with gravity of a row per frame the piece lands before it can reach the edges."""
    slow, fast = tetris.Tetris(seed=1, gravity_frames=30), tetris.Tetris(seed=1, gravity_frames=1)
    slow.reset(), fast.reset()
    assert (slow.placements() == fast.placements()).all(), "an empty board leaves time for everything"
    fewer = 0
    for _ in range(60):
        straight = [p for p in np.flatnonzero(slow.placements()) if len(slow.plan(p)) == 1][0]  # no turn, no sidestep: just drop
        assert fast.placements()[straight]
        for g in (slow, fast):
            _, info = g.step(g.plan(straight)[0])
        fewer += int(fast.placements().sum() < slow.placements().sum())
        assert (fast.placements() <= slow.placements()).all(), "fast gravity never allows more"
        if info["done"]:
            break
    assert fewer > 0, "a tall stack takes time away"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
