"""Steps per second of the batched environment with random actions."""
import sys
import time

import numpy as np
import tetris

n = int(sys.argv[1]) if len(sys.argv) > 1 else 256
threads = int(sys.argv[2]) if len(sys.argv) > 2 else 1
env = tetris.VecTetris(n, seed=0, threads=threads)
env.reset()
rng = np.random.default_rng(0)
actions = [rng.integers(0, tetris.NUM_ACTIONS, n).astype(np.uint8) for _ in range(64)]
steps = 2000
t = time.perf_counter()
for i in range(steps):
    env.step(actions[i % 64])
dt = time.perf_counter() - t
print(f"n={n:5d} threads={threads}: {steps * n / dt / 1e6:6.2f} M game-steps/s, {dt / steps * 1e6:7.1f} us per batch step")
