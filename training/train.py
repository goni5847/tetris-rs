"""The training loop: the agent plays 64 games at once and slowly learns which placements earn the most reward.

    python -m training.train [--steps N] [--name LABEL] [--gamma G] ...     (all flags: --help)
    make train NAME=label STEPS=200000 ARGS="--gamma 0.995"

How it learns (DQN, "deep Q-learning"), in plain words:
  * The network looks at a board and the piece to place, and gives every placement (a rotation and a column: 40 of them,
    of which only the ones the piece can still reach before gravity lands it are legal) a score: its guess of how much
    total reward that placement will bring from now on. That guess is called the "Q-value". Illegal placements are masked.
  * Each iteration, all 64 boards place one piece (the best-scored legal placement, or a random legal one now and then to explore).
  * Every placement is stored as a memory: (what it saw, what it did, the reward, what it saw next, what was legal next).
  * Then the network studies a random batch of memories and corrects its guesses towards
    "reward now + discounted guess of what comes next" (the discount is `gamma`).
  * A second, slowly updated copy of the network (the "target") makes those corrections steadier.

Each call makes a folder runs/<timestamp>[-name]/ with the model, the training log and all settings; see runs.py.
"""
import argparse
import json
import os
import time
from dataclasses import asdict

import keras
import numpy as np
import tetris

from . import config
from . import runs
from .runs import SELECT_SEED  # noqa: F401  (re-exported: tests import it from here)
from .features import INPUT_DIM, encode, legal_only, placement_share, random_legal, surface
from .evaluate import evaluate
from .rank import rank
from .model import build_model, load
from .rewards import TERMS, reward_terms


def new_window():
    """Accumulators reset after every log row: reward per term, placements chosen, counts, and network health."""
    return ({k: 0.0 for k in TERMS}, np.zeros(tetris.NUM_PLACEMENTS), dict(pieces=0, lines=0, deaths=0),
            dict(q=0.0, q_n=0, loss=0.0, td=0.0, n=0))


def append_row(path, row):
    with open(path, "a") as f:
        if f.tell() == 0:
            f.write(",".join(row) + "\n")
        f.write(",".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row.values()) + "\n")


GREEDY_KEYS = ("lines", "pieces", "lines_per_game", "lines_sem", "pieces_per_game", "score_mean", "score_sem", "games_ended",
               "frames_per_placement_median", "frames_per_placement_mean", "rotation_pct", "column_pct",
               "end_holes", "end_height", "end_bumpiness", "first_death_pieces", "boards_survived", "end_boards")


EMA_EVERY = 10  # the smoothed weights are updated every this many steps (cheap: the network is small, but copying it every step is not needed)


def ema_update(avg, weights, decay):
    """Move the smoothed weights `avg` (a list of arrays, changed in place) a little towards the live `weights`:
    avg = decay * avg + (1 - decay) * weights. Training never reads them back, so this cannot change how the network learns."""
    for a, w in zip(avg, weights):
        a *= decay
        a += (1 - decay) * w


def ema_check(ema, ema_model, cfg):
    """Greedy test of the smoothed weights (without boards), or None before they exist."""
    if ema is None:
        return None
    ema_model.set_weights(ema)
    return compact(greedy_check(ema_model, cfg))


def compact(g):
    """A greedy test without its boards: for the printout and config.json, where boards are noise. greedy_eval.jsonl keeps them."""
    return {k: v for k, v in g.items() if k != "end_boards"}


def greedy_check(model, cfg):
    """Play the live model greedily (no random actions) on a separate set of boards: the honest measure of how good it is.

    The training log is collected while exploring and while the weights keep changing, so it can look better than the
    model you get at the end; this is the same test `make eval` runs, so the two always agree."""
    r = evaluate(model, cfg.eval_steps, seed=SELECT_SEED, min_games=cfg.eval_games, max_steps=cfg.eval_max_steps)
    return {k: r[k] for k in GREEDY_KEYS}


def survival(g):
    """Pieces per finished game; a test with no game over beats any that had one. Mean of the boards' first-death piece counts breaks ties."""
    return (g["pieces"] / g["games_ended"] if g["games_ended"] else float("inf"), g["first_death_pieces"])


def keep_best(model, g, step, best, run_dir):
    """Keep the model that survives longest in its greedy test as best.keras. Lines cleared no longer separates strong models:
    they clear a line every ~2.5 pieces (the maximum is 2.5), so the total is capped by the test's length; living longer is what still improves."""
    if not best or survival(g) > survival(best):
        best.clear()
        best.update(step=step, **compact(g))
        model.save(runs.path(run_dir, runs.BEST))
        print(f"  new best model: step {step}, {g['pieces'] / max(g['games_ended'], 1):.0f} pieces per game, {g['lines']} lines in {g['pieces']} pieces", flush=True)


def train(cfg):
    run_dir = runs.create(cfg.name)
    model_path = runs.path(run_dir, runs.MODEL)
    log_path = runs.path(run_dir, runs.LOG)  # one row per logging window; created by the first append_row
    boards_path = runs.path(run_dir, runs.BOARDS)  # one final board per window, for the dashboard
    meta = {**asdict(cfg), "mode": "placement", "started": time.strftime("%Y-%m-%d %H:%M:%S"), **runs.git_state(), "terms": TERMS, "obs_dim": INPUT_DIM}
    runs.write_json(runs.path(run_dir, runs.CONFIG), meta)
    print("run folder", run_dir, flush=True)

    env = tetris.VecTetris(cfg.n_envs, seed=cfg.seed)
    obs = env.reset()
    state, mask = encode(obs), env.placements()  # what the agent sees, and which placements it may pick
    keras.utils.set_random_seed(cfg.seed)  # the network's starting weights follow --seed too (before, only the games did)
    model, target = build_model(), build_model()
    ema, ema_model = None, build_model()  # smoothed weights: start at the live ones when learning starts
    target.set_weights(model.get_weights())
    model.compile(optimizer=keras.optimizers.Adam(cfg.lr), loss="huber")

    n = cfg.n_envs
    S = np.zeros((cfg.buffer_size, INPUT_DIM), np.float32)
    S2 = np.zeros((cfg.buffer_size, INPUT_DIM), np.float32)
    M2 = np.zeros((cfg.buffer_size, tetris.NUM_PLACEMENTS), bool)  # legal placements in S2: the target may only look at those
    A = np.zeros(cfg.buffer_size, np.int64)
    R = np.zeros(cfg.buffer_size, np.float32)
    D = np.zeros(cfg.buffer_size, np.float32)
    pos = size = 0
    rng = np.random.default_rng(cfg.seed)
    scores, game_lines = [], []
    surf = surface(obs["board"] > 0)  # statistics of the current board; becomes the "before" of the next step
    window, win_actions, win_stats, learn = new_window()
    last_death = None  # (final board, score) of the most recent game over in this window
    row = None  # last logged window, saved into config.json at the end
    best = {}  # greedy test of the best model so far (saved as best.keras)

    for t in range(cfg.steps):
        # 1. Choose a placement for every board. `eps` is the chance of a random one: high at first (explore), low later.
        eps = max(cfg.eps_min, 1 - t / (cfg.steps * cfg.eps_decay))
        q = legal_only(np.asarray(model(state, training=False)), mask)
        learn["q"] += float(q.max(axis=1).mean())
        learn["q_n"] += 1
        greedy = np.argmax(q, axis=1)
        actions = np.where(rng.random(n) < eps, random_legal(mask, rng), greedy)

        # 2. Place the pieces: every board gets one more piece.
        prev_obs = obs
        obs, info = env.step_place(actions.astype(np.uint8))
        if info["done"].any():
            i = int(np.flatnonzero(info["done"])[-1])
            last_death = (env.episode_boards()[i], int(info["episode_score"][i]))
        # 3. Score what happened (see rewards.py), one number per board.
        nxt, mask = encode(obs), env.placements()
        terms, surf = reward_terms(prev_obs["board"], obs, info, cfg, surf)
        reward = sum(terms.values()).astype(np.float32)
        for k in TERMS:
            window[k] += float(terms[k].sum())
        win_actions += np.bincount(actions, minlength=tetris.NUM_PLACEMENTS)
        win_stats["pieces"] += n
        win_stats["lines"] += int(info["lines"].sum())
        win_stats["deaths"] += int(info["done"].sum())
        # 4. Remember: store (saw, did, reward, saw next, legal next, game over?) in the memory buffer, overwriting the oldest.
        idx_w = (pos + np.arange(n)) % cfg.buffer_size
        S[idx_w], S2[idx_w], M2[idx_w], A[idx_w], R[idx_w], D[idx_w] = state, nxt, mask, actions, reward, info["done"]
        pos = (pos + n) % cfg.buffer_size
        size = min(size + n, cfg.buffer_size)
        state = nxt
        scores += list(info["episode_score"][info["done"]])
        game_lines += list(info["episode_lines"][info["done"]])

        # 5. Learn from a random batch of memories (once there are enough of them).
        if size >= cfg.learn_start:
            idx = rng.integers(0, size, cfg.batch)
            s, s2, m2 = S[idx], S2[idx], M2[idx]
            q_target = legal_only(np.asarray(target(s2, training=False)), m2)
            if cfg.double_dqn:  # online net picks the placement, target net values it
                pick = np.argmax(legal_only(np.asarray(model(s2, training=False)), m2), axis=1)
                best_next = q_target[np.arange(cfg.batch), pick]
            else:
                best_next = q_target.max(axis=1)
            y = np.asarray(model(s, training=False)).copy()
            new_q = R[idx] + cfg.gamma * (1 - D[idx]) * best_next
            learn["td"] += float(np.abs(new_q - y[np.arange(cfg.batch), A[idx]]).mean())  # how wrong the network was
            y[np.arange(cfg.batch), A[idx]] = new_q
            learn["loss"] += float(model.train_on_batch(s, y))
            learn["n"] += 1
            if cfg.ema_decay and t % EMA_EVERY == 0:
                if ema is None:
                    ema = [w.copy() for w in model.get_weights()]
                else:
                    ema_update(ema, model.get_weights(), cfg.ema_decay ** EMA_EVERY)
        # 6. Housekeeping: refresh the target network now and then, and write a log row every `log_every` iterations.
        if t % cfg.target_every == 0:
            target.set_weights(model.get_weights())
        if cfg.eval_every and t and t % cfg.eval_every == 0:
            g = greedy_check(model, cfg)
            os.makedirs(runs.path(run_dir, runs.CHECKPOINTS), exist_ok=True)
            model.save(runs.path(run_dir, f"{runs.CHECKPOINTS}/step_{t:08d}.keras"))
            g_ema = ema_check(ema, ema_model, cfg)
            if g_ema:
                os.makedirs(runs.path(run_dir, runs.CHECKPOINTS_EMA), exist_ok=True)
                ema_model.save(runs.path(run_dir, f"{runs.CHECKPOINTS_EMA}/step_{t:08d}.keras"))
            with open(runs.path(run_dir, runs.GREEDY), "a") as f:
                f.write(json.dumps({"step": t, "eps": eps, **g, **({"ema": g_ema} if g_ema else {})}) + "\n")
            print(f"\n  GREEDY TEST at step {t}: " + "  ".join(f"{k} {v}" for k, v in compact(g).items() if k != "actions_pct"), flush=True)
            if g_ema:
                print(f"  smoothed weights (ema): {g_ema['pieces_per_game']} pieces/game vs live {g['pieces_per_game']}, {g_ema['lines']} lines vs {g['lines']}", flush=True)
            keep_best(model, g, t, best, run_dir)
        if t % cfg.log_every == 0 and t:
            row = log(t, eps, window, win_actions, win_stats, scores, game_lines, surf, learn)
            append_row(log_path, row)
            if last_death is not None:
                with open(boards_path, "a") as f:
                    f.write(json.dumps({"step": t, "score": last_death[1], "board": last_death[0].tolist()}) + "\n")
            last_death = None
            window, win_actions, win_stats, learn = new_window()

    model.save(model_path)
    # The model in memory, and the file we just wrote, must play the same: record both next to the training stats.
    in_memory, from_disk = greedy_check(model, cfg), greedy_check(load(run_dir, "final"), cfg)
    keep_best(model, in_memory, cfg.steps, best, run_dir)  # the last model competes too; best.keras always exists
    final_ema = ema_check(ema, ema_model, cfg)
    if final_ema:
        ema_model.save(runs.path(run_dir, runs.MODEL_EMA))
    with open(runs.path(run_dir, runs.GREEDY), "a") as f:  # the last model is a point on the greedy curve too
        f.write(json.dumps({"step": cfg.steps, "eps": eps, **in_memory, **({"ema": final_ema} if final_ema else {})}) + "\n")
    print("final greedy test, model in memory:", compact(in_memory), "\nfinal greedy test, model.keras reloaded:", compact(from_disk), flush=True)
    print("best model (best.keras):", best, flush=True)
    meta.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), final=row, final_greedy={"in_memory": compact(in_memory), "reloaded": compact(from_disk), **({"ema": final_ema} if final_ema else {})}, best=best)
    runs.write_json(runs.path(run_dir, runs.CONFIG), meta)
    print("saved", model_path)
    if cfg.rank_top:  # the best of many noisy tests is biased: pick the winner among the strongest candidates on fresh boards
        print("\nre-testing the best checkpoints on fresh boards:", flush=True)
        rank(run_dir, cfg.rank_top, cfg.rank_games, cfg.eval_max_steps)
    return run_dir


def log(t, eps, window, win_actions, st, scores, game_lines, surf, learn):
    """One block per window: where the reward came from, what the agent did, and how its games ended."""
    steps = max(st["pieces"], 1)
    total = sum(window.values())
    recent, recent_l = scores[-100:], game_lines[-100:]
    row = {"step": t, "eps": eps, "games": len(scores), "pieces_per_game": st["pieces"] / max(st["deaths"], 1),
           "lines_cleared": st["lines"], "score_median": np.median(recent) if recent else 0,
           "score_mean": np.mean(recent) if recent else 0, "lines_median": np.median(recent_l) if recent_l else 0,
           "holes": surf[:, 0].mean(), "height": surf[:, 1].mean(), "bumpiness": surf[:, 2].mean()}
    row.update(q_mean=learn["q"] / max(learn["q_n"], 1), loss=learn["loss"] / max(learn["n"], 1),
               td_error=learn["td"] / max(learn["n"], 1))
    row.update({f"r_{k}": window[k] / steps * 1000 for k in TERMS})
    print(f"\nstep {t}  eps {eps:.2f}  games finished {len(scores)}")
    print("  reward per 1000 pieces:  " + "  ".join(f"{k} {row['r_' + k]:+7.1f}" for k in TERMS)
          + f"  | total {total / steps * 1000:+7.1f}")
    rot, col = placement_share(win_actions)
    print("  rotation %:  " + "  ".join(f"{i} {v:4.1f}" for i, v in enumerate(rot)))
    print("  column %:  " + "  ".join(f"{i} {v:4.1f}" for i, v in enumerate(col)))
    print(f"  this window: {st['pieces']} pieces placed, {st['lines']} lines cleared, {st['deaths']} games ended"
          f"  ({st['pieces'] / max(st['deaths'], 1):.1f} pieces/game)")
    if recent:
        print(f"  last {len(recent)} games: score median {row['score_median']:.0f} mean {row['score_mean']:.1f} max {max(recent)}"
              f" | lines median {row['lines_median']:.0f}")
    print(f"  network: mean max-Q {row['q_mean']:.2f}  loss {row['loss']:.4f}  TD error {row['td_error']:.3f}")
    print(f"  boards now (mean): holes {row['holes']:.1f}  height {row['height']:.1f}  bumpiness {row['bumpiness']:.1f}", flush=True)
    return row


def main():
    ap = config.add_flags(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    train(config.from_args(ap.parse_args()))


if __name__ == "__main__":
    main()
