# Experiment log

One entry per training run, newest last. Purpose: record what changed between runs and why, for the paper.
Each run's exact settings are also saved in `runs/<run>/config.json` (including the git commit).
Fill in the **Result** of each run after `make eval RUN=<folder>`.

## Run 1: `ghost` (baseline), runs/20261208-132648-ghost

- **Commit:** 01c6855. **Settings:** all defaults, 500k steps, 64 envs, gamma 0.99, lr 1e-3, batch 256, death 1.0, time 0.03.
- **Model:** MLP 607 -> 256 -> 128 -> 7 (DQN, Double DQN, ghost reward shaping).
- **Result (end of training, from the log):** about 37 pieces per game, median 2 lines, median score 200;
  boards hold ~14 holes, mean total column height ~68, bumpiness ~8-10.
  Per 1000 env-steps the time penalty (-30) was larger than the line reward (+21).
- **Diagnosis:** the agent plateaus after ~300k steps and dies early. The death penalty (-1) is much smaller than the
  discounted cost of staying alive (time -0.03 per frame, about -3 over a horizon of 1/(1-gamma) = 100 frames),
  so dying early is not discouraged.

## Run 2: `death30-long` (running)

- **Changes (combined, so the effect of each one alone is not separated):**
  - `--death 30` (was 1.0)
  - `--steps 1000000` (was 500000)
  - `--eps-decay 0.7` (was 0.5): epsilon falls from 1 to 0.01 over the first 700k steps instead of 250k, so the
    agent keeps exploring for much longer and then has 300k steps at low epsilon.
- **Hypotheses:**
  - With a death penalty larger than the discounted time cost, the agent avoids dying and survives longer.
  - Run 1 plateaued right after epsilon reached its minimum (step 250k), so longer exploration may let it find
    better placements and fewer holes.
- **Command:** `make train NAME=death30-long STEPS=1000000 ARGS="--death 30 --eps-decay 0.7"`
- **Result, training log (eps 0.01, last 20 windows) vs run 1:** pieces per game 42.1 vs 37.7, mean score 272 vs 198,
  lines per window 324 vs 275, holes 20.6 vs 16.1, total height 99 vs 79. Looked better than run 1.
- **Result, greedy eval (`make eval`, 3000 steps, 64 envs, seed 123, no random actions):**

  | | run 1 `ghost` | run 2 `death30-long` |
  |---|---|---|
  | pieces per game | 43.98 | 25.05 |
  | lines per game | 1.16 | 0.29 |
  | mean score | 70.9 | 15.3 |
  | frames per piece (median / p90) | 5 / 272 | 60 / 360 |
  | slow pieces (>300 frames) | 8.4% | 14.9% |
  | noop share of actions | 33.8% | 45.2% |

  **Run 2 is worse than run 1 under greedy play**, the opposite of what the training log suggested. The training log
  is collected at eps 0.01 (1 random action in 100), which hides stalling behaviour. For both runs the greedy eval
  is far below the training-log numbers, and the gap is much larger for run 2.
- **Test of "the 1% random actions in training hide the problem" (`evaluate.py --eps`, same seed and steps):**

  | | run 1 eps 0.0 | run 1 eps 0.01 | run 2 eps 0.0 | run 2 eps 0.01 |
  |---|---|---|---|---|
  | pieces per game | 43.98 | 46.65 | 25.05 | 24.51 |
  | lines per game | 1.16 | 1.37 | 0.29 | 0.33 |
  | mean score | 70.9 | 81.3 | 15.3 | 18.5 |
  | frames per piece (median) | 5 | 5 | 60 | 39 |
  | slow pieces (>300 frames) | 8.4% | 3.5% | 14.9% | 6.2% |

  Random actions help both models a little and reduce stalling (slow pieces roughly halve), but run 2 does **not**
  recover: still 0.33 lines per game and 24.5 pieces per game, far below its training-log numbers (about 2 lines and
  42 pieces per game at eps 0.01). So exploration noise at eval time is **not** the main reason for the gap. The cause
  is still unknown.
- **Further checks on the train/eval gap (scratch scripts, nothing written to the run folders):**
  - Save -> load of a model changes its outputs by exactly 0.0, so saving is not the problem.
  - Eval is stable: run 2 gets 0.12-0.33 lines per game and 20-25 pieces per game over seeds 1, 2, 7, 123, 4000-6000
    steps, eps 0 and 0.01.
  - The saved model stepped exactly like `train.py` steps it (64 envs, seed 0, eps 0.01) gives 19.8 pieces per game,
    0.23 lines per game, last-100 score 19. This matches `make eval`, not the training log (42 / ~2.7 / 272). So
    `evaluate.py` is not the odd one out: the log's numbers cannot be reproduced from the final weights.
  - Run 1 has a smaller gap of the same kind: log last 20 windows 37.7 pieces, ~1.9 lines per game, score 198; same
    stepping on the saved model 36.1 pieces, 1.14 lines, score 104.
  - More random actions do not rescue run 2 (eps 0.05 / 0.1 / 0.2 / 0.3: lines per game 0.24 / 0.16 / 0.10 / 0.07),
    so "the frozen policy loops and noise breaks the loops" is **rejected** as the main cause. Noise only removes the slow pieces.
  - Keras on the JAX backend is not the cause: after 300 gradient steps `model(x)`, a clone built from `get_weights()`
    and the save -> load copy agree exactly (max difference 0.0).
  - Weight jitter is not the cause: adding random noise of the size of one training step (sigma 1e-4 to 1e-2) to the
    saved weights never brings back the log's performance (0.0-0.3 lines per game). The saved model is robustly weak.
  - The environment (`crates/tetris-core/src/vec.rs`, `crates/tetris-py/src/lib.rs`) restarts games itself, returns
    fresh observation copies and scores 100 per line, so a log score of 272 really means about 2.7 lines per game.
  - The log's own numbers show the gap opens late: at step 362k its deaths and lines imply about 0.18 lines per game
    (like the saved model today); the 2.7 lines per game appear only in the last third of training.
- **Still unexplained.** What differs between the playing during training and the saved weights is not known. Not a
  random-action effect, not Keras, not weight jitter, not `evaluate.py`.
- **Instrumentation added (code change, commit pending):** `train.py` now runs a greedy test of the live model every
  `--eval-every` steps (default 50000, `--eval-steps` 3000) and writes `greedy_eval.jsonl` and `checkpoints/step_*.keras`
  into the run folder. At the end it tests the in-memory model and the reloaded `model.keras` and stores both in
  `config.json` (`final_greedy`). `evaluate.py` gained `--eps`. The next run therefore gives an honest learning curve and
  shows whether the live model, the saved file and the training log agree.
- **Rule from now on:** any number in the paper comes from a greedy test (`greedy_eval.jsonl` or `make eval`), not from the
  training log.
- **Lesson for the paper:** report greedy eval numbers, not training-log numbers. One eval seed only so far.
- **Not isolated:** if it improves, a later run changing only `--death 30` (500k, default exploration) would show
  how much of the gain comes from the death penalty alone.

## Run 3: `check` (diagnostic, 300k steps, `--eval-every 25000`), runs/20261209-170110-check

- **Purpose:** find why the saved model of run 2 played far worse than the training log said.
- **Saving is fine:** `final_greedy.in_memory` and `final_greedy.reloaded` are identical (0.47 lines per game, 24.13 pieces per game).
- **Cause found: the policy is unstable between snapshots, and the final snapshot was an unlucky one.** Every checkpoint
  from 150k on was re-tested on 3 seeds x 5000 steps (200-370 finished games each; per-seed spread is small, e.g. 0.55 / 0.57 / 0.78):

  | checkpoint | lines per game | pieces per game | score |
  |---|---|---|---|
  | 150k | 0.50 | 33.8 | 33 |
  | 175k | **1.70** | 48.3 | 117 |
  | 200k | 0.63 | 32.9 | 46 |
  | 225k | 1.29 | 41.3 | 96 |
  | 250k | 1.03 | 42.4 | 75 |
  | 275k | 1.03 | 39.0 | 73 |
  | 300k (final, `model.keras`) | **0.29** | 19.7 | 18 |

  Greedy quality swings between 0.3 and 1.7 lines per game across checkpoints only 25k steps apart, although the
  training log is steady at about 1.5-2.0 lines per game (log score_mean 150-200 from step 150k). The log is an average over a
  policy that keeps changing and keeps exploring, so it hides these swings; a single saved snapshot does not.
  Even the best snapshots (1.7) stay a bit below the log's level, so the log also overstates greedy play somewhat.
- **Consequences:** (1) a run's last model is not its best model; (2) one greedy test per run is not enough,
  because its quality depends on the exact step; (3) the training log must not be reported as the model's skill.
- **Likely explanation (not yet tested):** DQN instability, with action values that barely differ (best vs second-best Q gap
  about 0.08), lr 1e-3, and the target network refreshed only every 500 steps. Remedies to test, one per run:
  lower lr (`--lr 3e-4`), slower target refresh (`--target-every 2000`), and keeping the best checkpoint (by greedy test) as the model.
- **Run 2 reinterpreted:** its poor eval (0.29 lines per game) is probably the same effect, a bad final snapshot, not
  proof that `--death 30` or longer exploration is worse. Its checkpoints were not saved, so this cannot be checked.

## Runs 4-6: stability tests, one change each, 300k steps, commit 9c0d3d3 (clean), same seed 0 and same settings as run 3 `check` otherwise

Greedy comparison on fresh seeds 1, 2, 3 (5000 steps each, 64 boards, no random actions; the models were picked on seed 777, so this is not the selection test):

| run | change vs `check` | model | games | lines / 1000 frames | lines per game | pieces per game | score | median frames per piece |
|---|---|---|---|---|---|---|---|---|
| `lr3e4` | `--lr 0.0003` | best (275k) | 677 | **1.46** | 2.06 | 42.4 | 180 | 4.7 |
| `lr3e4` | | final (300k) | 700 | **1.52** | 2.09 | 40.3 | 183 | 5.0 |
| `tgt2000` | `--target-every 2000` | best (225k) | 351 | 0.74 | 2.01 | 45.5 | 149 | 6.7 |
| `tgt2000` | | final | 217 | 0.28 | 1.23 | 35.3 | 77 | 60.3 |
| `death30` | `--death 30` | best (200k) | 312 | 0.49 | 1.50 | 42.8 | 114 | 9.3 |
| `death30` | | final | 235 | 0.30 | 1.24 | 44.9 | 80 | 30.3 |

For reference, run 3 `check` (lr 1e-3, target 500, death 1): its best checkpoint (175k) gave 1.4-1.7 lines per game and its final model 0.29.

- **Learning rate 3e-4 fixed the instability.** Its greedy curve (lines per 1000 frames at 25k..275k) rises almost steadily:
  0.01, 0.01, 0.04, 0.07, 0.45, 0.66, 0.66, 1.01, 1.26, 1.11, 1.44, and the final model (1.52) is as good as the best. The run's
  last model can be used directly.
- **`--target-every 2000` and `--death 30` did not fix it.** Their curves still swing (tgt2000 0.34-0.83, death30 0.12-0.67), and
  the final model is far worse than the best one (0.28 vs 0.74, 0.30 vs 0.49).
- **The training log cannot tell the runs apart.** Last 20 windows: score mean 206 / 205 / 210 and pieces per game 38.5 / 38.6 / 39.6 for
  lr3e4 / tgt2000 / death30. The greedy test separates them clearly (final model score 183 / 77 / 80).
  So the log is not a way to compare runs.
- **The gap between log and greedy is much smaller for `lr3e4`** (lines per 1000 frames: log 2.45, greedy 1.5; score 206 vs 183) than for the others
  (log ~1.5 vs final greedy ~0.3). It is not zero.
- **Death penalty:** in this setup `--death 30` alone did not help (best 0.49 vs 1.46 for lr3e4, and it stays unstable). Run 2's
  combination (death 30 + longer exploration) is not separated from this; it saved no checkpoints.
- **Caveats:** one seed per configuration; 300k steps only; the runs differ from `check` by one setting but `check` itself ran
  on an earlier, uncommitted version of the code (the training dynamics are the same). Differences between the unstable runs
  (tgt2000 vs death30) are within what checkpoint-to-checkpoint noise allows, so only the lr3e4 result is clear.

**Default changed after runs 4-6:** `--lr` now defaults to 3e-4 (it was 1e-3). Runs 1-3 and the `tgt2000` / `death30` runs used 1e-3;
`python -m training.report` lists `lr=0.001` under "changes" for them because it compares against today's defaults.

## Decision: next iteration changes the action space to "select rotation and column, then place the piece" (2026-12-10)

- **Decision:** the next iteration stops using per-frame actions (7 actions: move, rotate, drop, noop, ...) and instead lets the agent pick
  where the current piece ends up: one action = a (rotation, column) pair, and the piece is placed there in one step. The reward and the
  network input are then evaluated once per piece, not once per frame.
- **Why (from the runs so far):**
  - After runs 1-6 the per-frame agent reaches about 2 lines and 40 pieces per game at best (`lr3e4`), and most of the logged behaviour
    problems are about timing, not about placement: noop share 34-45% of actions, slow pieces (>300 frames) 8-15%, median frames per piece
    5 to 60 between models.
  - The agent has to learn the movement sequence and the placement together, with a time penalty running in between and a horizon of
    about 100 frames. A piece takes many frames, so credit for a good or bad placement arrives late.
  - Picking the final position removes the movement problem: no noop, no stalling, and the credit for a placement is immediate.
- **Not decided yet (to settle when implementing):** how the final position is validated (unreachable / colliding placements masked out or
  not offered), whether the network scores each placement (afterstate value) or outputs one Q per (rotation, column), the reward
  (line clears and holes/height shaping per piece, the time penalty no longer applies), and how `frames per piece` and the dashboard
  diagnostics map to the new setup.
- **Comparison caveat:** this changes the action space, the environment interface and the reward at once, so the result cannot be attributed to one
  factor and is not comparable to runs 1-6 by "lines per 1000 frames" (frames no longer matter). Compare on lines per game, pieces per game and score
  from the greedy test. The best per-frame result to beat is `lr3e4`: 2.06-2.09 lines per game, 40-42 pieces per game, score about 180.
- **Kept from earlier runs:** `--lr 3e-4` default, greedy tests every `--eval-every` steps, and the rule that paper numbers come from greedy tests only.

### Implemented (2026-12-10): placement environment and masked Q over 40 placements ("option A")

- **Rust:** `Game::plan(rot, col)` builds the frames (turns, then sidesteps, then a hard drop) and checks them by playing them on a copy with the real
  `step`, so gravity and wall kicks apply and a piece that lands early makes the placement illegal. `legal_placements()` finds all of them in one sweep
  per rotation (tested equal to `plan` for 40 placements on hundreds of states at gravity 30, 4 and 1). `place` plays the plan. Redundant rotations are
  not offered (O 1, I S Z 2, T J L 4 distinct). Tucks under overhangs are not planned. The frame-by-frame `step` is unchanged (the terminal player and
  the older runs use it).
- **Python:** `VecTetris.placements()` (n x 40 mask), `step_place(p)` (error on an illegal one, `info["frames"]` = frames taken), `episode_boards()`.
  The `ghost` plane is gone from the observation (only the old shaping used it).
- **Training:** network input is the board, one-hot current piece, one-hot next piece and the speed (215 numbers, was 607); output 40 Q-values, masked
  to the legal ones for choosing, for random exploration (uniform over legal) and for the target (the replay buffer stores the next state's mask).
  Same MLP, same DQN loop, same Double DQN. The `time` and ghost `shape` reward terms were removed; the other terms and all their weights are unchanged.
  Rewards are to be tuned in a later step.
- **Units changed:** one step is now one piece on each board, so `--steps`, `--eval-steps`, `--target-every` and `--eps-decay` mean something else than in
  runs 1-6, and gamma 0.99 now looks about 100 pieces ahead. The headline number is **lines per 1000 pieces** (before: per 1000 frames). Old and new runs are labelled
  in `make runs` / `make report` and are not comparable by that number. Compare on lines per game and score only with care (the games are different games).
- **Smoke test only** (6000 steps, 77 s, not a result): the greedy test reached about 1.25 lines per game and 32 lines per 1000 pieces, with about 4 frames per placement.
  No real run has been done yet.

## Placement runs and the evaluation change (2026-12-11)

- **`placing-base`** (100k steps, eps-decay 0.5): greedy 9.2 lines per game, 63 pieces per game, still rising at the end.
- **`placing-500k`** (500k steps, seed 1, eps-decay 0.5): 351 lines per game, 914 pieces per game, still rising at the end. Far above the best
  per-frame run (about 2 lines per game). Progress was slow while epsilon was high (1.5 -> 18 lines per game over the first 225k steps) and took off once
  epsilon reached its 0.01 floor at step 250k (25 -> 351 over the next 250k).
- **The line rate saturated:** the greedy test's lines per 1000 pieces reached about 384 of a maximum of 400 (a line every 2.5 pieces), so the total
  lines of a test no longer separates strong models; survival does. `keep_best` now picks the model with the most pieces per game, and the greedy test
  records `first_death_pieces` (mean pieces until each board's first game over, capped at the test length) and `boards_survived`.
  Games are still ending often (about 7 per board in a 6000-piece test), so the per-game numbers were not badly cut off. Defaults: `--eval-steps` 12000, `--eval-every` 50000.
- **Greedy tests wait for a number of finished games** (`--eval-games` 2000, `--eval-max-steps` 150000; `--eval-steps` is now the minimum length). A fixed length
  gives fewer finished games the longer the model survives, so the test got noisier as the model improved (about 1000 games at 750 pieces per game,
  about 250 at 3000). Now the noise stays about constant; the price is longer tests for strong models. Tests recorded before this change used a fixed length.
- **Final re-ranking of the best model** (`training/rank.py`, runs at the end of every run: `--rank-top 4 --rank-games 5000`; `make rank RUN=<folder>` for any
  run): the best of ~20 noisy tests is biased upwards, and every training test uses the same seed, so the winner is partly lucky. At the end the top 4 checkpoints
  (by their training test) and the final model play the same fresh boards (seed 4242, which neither training nor `make eval` uses) until 5000 games have ended;
  the longest-surviving becomes `best.keras`. Results with standard errors go to `rank.json`; candidates within 2 standard errors of the difference are marked
  tied. A first look on `placing-500k` (only 150 games each, so rough): step 500k scored 914 pieces per game in its training test but 776 +- 63 on fresh boards,
  and 450k, 475k, 500k could not be told apart. That is the size of the bias.
- **Dashboard:** a pieces-per-game chart with error bars (tests tied with the best get a ring), the verdict LEARNING / PLATEAU now uses pieces per game (lines per 1000 pieces is
  saturated), and a table of the final re-test.
- **Smoothed weights (EMA), a measurement only** (`--ema-decay 0.9995`, 0 = off): training keeps a second copy of the weights, a running average of the live
  ones (updated every 10 steps), and every greedy test also tests it (`ema` field of `greedy_eval.jsonl`, `checkpoints_ema/`, `model_ema.keras`). It is never fed back,
  so the live model is exactly the same with or without it (tested). The re-ranking also re-tests the best smoothed checkpoint and the final smoothed model. Motivation:
  in `placing-1m-eps02` greedy survival swung between ~1000 and ~1900 pieces per game from checkpoint to checkpoint (far outside the standard errors) while max-Q
  (about 500, std 15) and loss (0.3) were flat. If the smoothed model plays steadily and better, the swings are weight jitter; if it swings the same, the cause is elsewhere.
- **`--seed` now also seeds the network's initial weights** (it only seeded the games before, so two runs with the same seed differed). Runs before 2026-12-11 are not reproducible from their seed.
- **Result of `placing-1m-eps02`, re-test on 5000 fresh games each:** final model 1420 +- 20 pieces per game, step 700k 1364 +- 19 (tied), 600k 1281, 800k 1101, 900k 1047.
  The training test had 700k at 1873: the peak was luck. The run improved on `placing-500k` (about 800-900), but did not improve over its second half.
- **Next run:** `--buffer-size 2000000` on the same settings as `placing-1m-eps02` (seed 2, eps-decay 0.2), with the smoothed weights measured. The buffer held only about 3,100 steps of 1M.
- **Next run:** 1M steps with `--eps-decay 0.2` (epsilon at its floor by step 200k instead of 500k). Everything else as in `placing-500k`.

## Ideas for later runs (one change per run, so the effect can be attributed)

- **More learning updates per environment step.** The current loop does 1 gradient step per iteration, and one
  iteration produces 64 new transitions (one per game), so the network sees each memory only about 4 times
  (256 per batch / 64 new per step) before it is overwritten. Doing 2-4 gradient steps per iteration (an
  "update-to-data ratio" of 2-4) usually makes DQN learn faster per environment step, at the cost of slower wall time.
- **Longer training** (1M steps).
- **CNN** over the board instead of the flat MLP.

## Tooling note: dashboard v2

The dashboard now shows the greedy test's own diagnostics (action mix, frames per piece, holes/height/bumpiness at game over, and up to 8
game-over boards with holes marked) next to the curves, and a learning/plateau verdict (OLS slope over the last 6 greedy tests, 2 standard-error rule).
`greedy_eval.jsonl` gains those fields (boards included) and a final-model record at the last step; runs started earlier lack them (the dashboard falls back to the training log). No change to training itself.

The dashboard is now an interactive HTML page (uPlot, MIT, vendored in `training/web/`) instead of a matplotlib PNG: the charts resize with the window, show values on hover and zoom; clicking a test shows its game-over boards.
