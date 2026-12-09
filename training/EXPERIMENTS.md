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

## Ideas for later runs (one change per run, so the effect can be attributed)

- **More learning updates per environment step.** The current loop does 1 gradient step per iteration, and one
  iteration produces 64 new transitions (one per game), so the network sees each memory only about 4 times
  (256 per batch / 64 new per step) before it is overwritten. Doing 2-4 gradient steps per iteration (an
  "update-to-data ratio" of 2-4) usually makes DQN learn faster per environment step, at the cost of slower wall time.
- **Longer training** (1M steps).
- **CNN** over the board instead of the flat MLP.
