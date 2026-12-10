"""Train an agent to play Tetris with deep Q-learning (DQN). New here? Read the files in this order:

    1. config.py     every setting in one list (learning speed, reward sizes, ...)
    2. features.py   what the network "sees" (the board, the current and next piece, the speed) and how a board is measured
    3. rewards.py    what counts as playing well: the points the agent earns or loses for each placed piece
    4. model.py      the neural network that scores the 40 placements (rotation x column)
    5. train.py      the training loop that ties it all together

Tools for working with the results:

    evaluate.py      test a trained model          python -m training.evaluate
    plot.py          live training charts          python -m training.plot
    runs.py          one folder per training run   python -m training.runs
    agent.py         lets `make watch` play a trained model (piece by piece)

Only model.py, train.py, evaluate.py and agent.py need keras; the rest is plain numpy.
"""
import os

os.environ.setdefault("KERAS_BACKEND", "jax")  # must be set before keras is imported; override with KERAS_BACKEND
