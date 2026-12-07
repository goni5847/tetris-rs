"""A small DQN learner in Keras 3, trained on the batched environment.

    uv run --no-sync --with keras --with jax python examples/keras_dqn.py     # trains, saves examples/dqn.keras
    make watch AGENT=examples.keras_dqn:act                                    # watch the saved model play

Any Keras 3 backend works (jax, torch, tensorflow); set KERAS_BACKEND to choose.
This is deliberately minimal: no target-network tricks beyond a periodic copy, no prioritised replay.
"""
import json
import os
import sys

os.environ.setdefault("KERAS_BACKEND", "jax")

import keras
import numpy as np
import tetris

# Reward = sum of these terms (each is logged separately during training so you can see what drives the agent).
#   lines   : points for clearing 1/2/3/4 lines with one piece (bigger clears are worth more than the same lines singly)
#   piece   : small bonus every time a piece locks, so placing pieces beats stalling
#   drop    : extra bonus for a hard drop that adds no new hole (faster play, but only when the placement is clean)
#   holes   : penalty per new hole (empty cell with a block above it), reward when holes disappear
#   height  : penalty per row of added total column height (reward when lines clear and the stack shrinks)
#   bumpy   : penalty for a jagged surface (sum of height differences between neighbouring columns)
#   death   : penalty when the game ends
# holes/height/bumpy are applied as the *change* since the previous locked piece, so they cannot be farmed by waiting.
LINE_REWARD = np.array([0, 1, 3, 5, 8], np.float32)
PIECE_REWARD, DROP_REWARD, HOLE_PENALTY, HEIGHT_PENALTY, BUMPY_PENALTY, DEATH_PENALTY = 0.1, 0.2, 0.5, 0.02, 0.02, 2.0
TERMS = ["lines", "piece", "drop", "holes", "height", "bumpy", "death"]
ACTION_NAMES = ["noop", "left", "right", "rot_cw", "rot_ccw", "soft", "hard"]

HERE = os.path.dirname(os.path.abspath(__file__))
# Output files; override with KERAS_DQN_MODEL / KERAS_DQN_LOG to keep a previous run (plot_training.py has --csv).
PATH = os.environ.get("KERAS_DQN_MODEL", os.path.join(HERE, "dqn.keras"))
LOG_PATH = os.environ.get("KERAS_DQN_LOG", os.path.join(HERE, "training_log.csv"))  # one row per logging window
BOARDS_PATH = LOG_PATH.replace(".csv", "_boards.jsonl")  # one final board (before game over) per window, for the dashboard
N_ENVS = 64


def encode(obs):
    """Observation dict -> (n, 20*10*2 + 7) float32: locked cells, falling piece, one-hot next piece."""
    board = (obs["board"] > 0).reshape(len(obs["next"]), -1)
    piece = (obs["piece"] > 0).reshape(len(obs["next"]), -1)
    nxt = np.eye(7, dtype=np.float32)[obs["next"]]
    return np.concatenate([board, piece, nxt], axis=1).astype(np.float32)


def board_features(obs):
    """(n, 3) float32: holes, total column height, bumpiness of the locked board."""
    filled = obs["board"] > 0
    top = np.where(filled.any(axis=1), filled.argmax(axis=1), tetris.HEIGHT)  # (n, 10) first filled row per column
    heights = tetris.HEIGHT - top
    above = np.cumsum(filled, axis=1) > 0
    holes = (above & ~filled).sum(axis=(1, 2))
    bumpy = np.abs(np.diff(heights, axis=1)).sum(axis=1)
    return np.stack([holes, heights.sum(axis=1), bumpy], axis=1).astype(np.float32)


def reward_terms(prev_feats, obs, info, actions):
    """Per-env reward split into named terms. Returns (dict of (n,) arrays, new features)."""
    n = len(info["done"])
    feats = board_features(obs)
    locked = info["locked"] & ~info["done"]
    delta = np.where(locked[:, None], feats - prev_feats, 0.0)
    terms = {
        "lines": LINE_REWARD[np.minimum(info["lines"], 4)],
        "piece": np.where(info["locked"], PIECE_REWARD, 0.0).astype(np.float32),
        "drop": np.where(locked & (actions == tetris.HARD_DROP) & (delta[:, 0] <= 0), DROP_REWARD, 0.0).astype(np.float32),
        "holes": -HOLE_PENALTY * delta[:, 0],
        "height": -HEIGHT_PENALTY * delta[:, 1],
        "bumpy": -BUMPY_PENALTY * delta[:, 2],
        "death": np.where(info["done"], -DEATH_PENALTY, 0.0).astype(np.float32),
    }
    new_prev = np.where(locked[:, None], feats, np.where(info["done"][:, None], 0.0, prev_feats))
    return terms, new_prev


def build_model():
    return keras.Sequential([
        keras.layers.Input((tetris.HEIGHT * tetris.WIDTH * 2 + 7,)),
        keras.layers.Dense(256, activation="relu"),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dense(tetris.NUM_ACTIONS),  # one Q-value per action
    ])


def train(steps=200_000, gamma=0.99, batch=256, buffer_size=200_000, lr=1e-3):
    open(LOG_PATH, "w").close()
    open(BOARDS_PATH, "w").close()
    env = tetris.VecTetris(N_ENVS, seed=0)
    obs = env.reset()
    state = encode(obs)
    model, target = build_model(), build_model()
    target.set_weights(model.get_weights())
    model.compile(optimizer=keras.optimizers.Adam(lr), loss="huber")

    dim = state.shape[1]
    S = np.zeros((buffer_size, dim), np.float32)
    S2 = np.zeros((buffer_size, dim), np.float32)
    A = np.zeros(buffer_size, np.int64)
    R = np.zeros(buffer_size, np.float32)
    D = np.zeros(buffer_size, np.float32)
    pos = size = 0
    rng = np.random.default_rng(0)
    scores, game_lines = [], []
    feats = board_features(obs)
    window = {k: 0.0 for k in TERMS}  # reward summed over the logging window, per term
    win_actions = np.zeros(tetris.NUM_ACTIONS)
    win_stats = dict(steps=0, locks=0, lines=0, deaths=0)
    learn = dict(q=0.0, q_n=0, loss=0.0, td=0.0, n=0)  # network health, averaged per window
    last_death = None  # (board with piece, score) of the most recent game over in this window

    for t in range(steps):
        eps = max(0.05, 1 - t / (steps * 0.5))  # explore a lot early, then mostly exploit
        q = np.asarray(model(state, training=False))
        learn["q"] += float(q.max(axis=1).mean())
        learn["q_n"] += 1
        greedy = np.argmax(q, axis=1)
        random = rng.integers(0, tetris.NUM_ACTIONS, N_ENVS)
        actions = np.where(rng.random(N_ENVS) < eps, random, greedy)

        before = np.where(obs["piece"] > 0, obs["piece"], obs["board"])  # boards the actions are applied to
        obs, info = env.step(actions.astype(np.uint8))
        if info["done"].any():
            i = int(np.flatnonzero(info["done"])[-1])
            last_death = (before[i], int(info["episode_score"][i]))
        nxt = encode(obs)
        terms, feats = reward_terms(feats, obs, info, actions)
        reward = sum(terms.values()).astype(np.float32)
        for k in TERMS:
            window[k] += float(terms[k].sum())
        win_actions += np.bincount(actions, minlength=tetris.NUM_ACTIONS)
        win_stats["steps"] += N_ENVS
        win_stats["locks"] += int(info["locked"].sum())
        win_stats["lines"] += int(info["lines"].sum())
        win_stats["deaths"] += int(info["done"].sum())
        for i in range(N_ENVS):
            S[pos], S2[pos], A[pos], R[pos], D[pos] = state[i], nxt[i], actions[i], reward[i], info["done"][i]
            pos = (pos + 1) % buffer_size
            size = min(size + 1, buffer_size)
        state = nxt
        scores += list(info["episode_score"][info["done"]])
        game_lines += list(info["episode_lines"][info["done"]])

        if size >= 5000:
            idx = rng.integers(0, size, batch)
            best_next = np.max(np.asarray(target(S2[idx], training=False)), axis=1)
            y = np.asarray(model(S[idx], training=False)).copy()
            new_q = R[idx] + gamma * (1 - D[idx]) * best_next
            learn["td"] += float(np.abs(new_q - y[np.arange(batch), A[idx]]).mean())  # how wrong the network was
            y[np.arange(batch), A[idx]] = new_q
            learn["loss"] += float(model.train_on_batch(S[idx], y))
            learn["n"] += 1
        if t % 500 == 0:
            target.set_weights(model.get_weights())
        if t % 2000 == 0 and t:
            row = log(t, eps, window, win_actions, win_stats, scores, game_lines, feats, learn)
            if last_death is not None:
                with open(BOARDS_PATH, "a") as f:
                    f.write(json.dumps({"step": t, "score": last_death[1], "board": last_death[0].tolist()}) + "\n")
            learn = dict(q=0.0, q_n=0, loss=0.0, td=0.0, n=0)
            last_death = None
            with open(LOG_PATH, "a") as f:
                if f.tell() == 0:
                    f.write(",".join(row) + "\n")
                f.write(",".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row.values()) + "\n")
            window = {k: 0.0 for k in TERMS}
            win_actions[:] = 0
            win_stats = dict(steps=0, locks=0, lines=0, deaths=0)

    model.save(PATH)
    print("saved", PATH)


def log(t, eps, window, win_actions, st, scores, game_lines, feats, learn):
    """One block per window: where the reward came from, what the agent did, and how its games ended."""
    steps = max(st["steps"], 1)
    total = sum(window.values())
    recent, recent_l = scores[-100:], game_lines[-100:]
    row = {"step": t, "eps": eps, "games": len(scores), "pieces_per_game": st["locks"] / max(st["deaths"], 1),
           "lines_cleared": st["lines"], "score_median": np.median(recent) if recent else 0,
           "score_mean": np.mean(recent) if recent else 0, "lines_median": np.median(recent_l) if recent_l else 0,
           "holes": feats[:, 0].mean(), "height": feats[:, 1].mean(), "bumpiness": feats[:, 2].mean()}
    row.update(q_mean=learn["q"] / max(learn["q_n"], 1), loss=learn["loss"] / max(learn["n"], 1),
               td_error=learn["td"] / max(learn["n"], 1))
    row.update({f"r_{k}": window[k] / steps * 1000 for k in TERMS})
    row.update({f"a_{n}": 100 * c / max(win_actions.sum(), 1) for n, c in zip(ACTION_NAMES, win_actions)})
    print(f"\nstep {t}  eps {eps:.2f}  games finished {len(scores)}")
    print("  reward per 1000 env-steps:  " + "  ".join(f"{k} {window[k] / steps * 1000:+7.1f}" for k in TERMS)
          + f"  | total {total / steps * 1000:+7.1f}")
    print("  actions %:  " + "  ".join(f"{n} {100 * c / max(win_actions.sum(), 1):4.1f}" for n, c in zip(ACTION_NAMES, win_actions)))
    print(f"  this window: {st['locks']} pieces locked, {st['lines']} lines cleared, {st['deaths']} games ended"
          f"  ({st['locks'] / max(st['deaths'], 1):.1f} pieces/game)")
    if recent:
        print(f"  last {len(recent)} games: score median {np.median(recent):.0f} mean {np.mean(recent):.1f} max {max(recent)}"
              f" | lines median {np.median(recent_l):.0f}")
    print(f"  network: mean max-Q {row['q_mean']:.2f}  loss {row['loss']:.4f}  TD error {row['td_error']:.3f}")
    print(f"  boards now (mean): holes {feats[:, 0].mean():.1f}  height {feats[:, 1].mean():.1f}  bumpiness {feats[:, 2].mean():.1f}",
          flush=True)
    return row


_model = None


def act(obs):
    """For `python -m tetris.watch --agent examples.keras_dqn:act`: greedy action from the saved model."""
    global _model
    if _model is None:
        _model = keras.saving.load_model(PATH)
    single = {k: np.asarray(v)[None] for k, v in obs.items()}
    return int(np.argmax(np.asarray(_model(encode(single), training=False))[0]))


if __name__ == "__main__":
    train(int(sys.argv[1]) if len(sys.argv) > 1 else 200_000)
