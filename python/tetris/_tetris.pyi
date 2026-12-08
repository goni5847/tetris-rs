"""Type stubs for the native module."""

from typing import Final, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray

WIDTH: Final[int]
HEIGHT: Final[int]
NUM_ACTIONS: Final[int]
PIECE_NAMES: Final[str]  # "IOTSZJL": the piece kind 0..6 as a letter

NOOP: Final[int]
LEFT: Final[int]
RIGHT: Final[int]
ROTATE_CW: Final[int]
ROTATE_CCW: Final[int]
SOFT_DROP: Final[int]
HARD_DROP: Final[int]

class VecObservation(TypedDict):
    board: NDArray[np.uint8]  # (n, 20, 10) locked cells, 0 empty, 1..7 = piece kind + 1
    piece: NDArray[np.uint8]  # (n, 20, 10) falling piece
    ghost: NDArray[np.uint8]  # (n, 20, 10) where the falling piece lands if hard-dropped now
    current: NDArray[np.uint8]  # (n,) kind of the falling piece
    next: NDArray[np.uint8]  # (n,) kind of the next piece
    speed: NDArray[np.float32]  # (n,) rows fallen per frame

class VecInfo(TypedDict):
    lines: NDArray[np.uint32]
    score_delta: NDArray[np.uint32]
    locked: NDArray[np.bool_]
    done: NDArray[np.bool_]
    episode_score: NDArray[np.uint32]
    episode_lines: NDArray[np.uint32]
    episode_pieces: NDArray[np.uint32]

class Observation(TypedDict):
    board: NDArray[np.uint8]  # (20, 10)
    piece: NDArray[np.uint8]  # (20, 10)
    ghost: NDArray[np.uint8]  # (20, 10) where the falling piece lands if hard-dropped now
    current: int
    next: int
    speed: float

class Info(TypedDict):
    lines: int
    score_delta: int
    locked: bool
    done: bool
    episode_score: int
    episode_lines: int
    episode_pieces: int

class VecTetris:
    def __init__(self, n: int, seed: int = 0, gravity_frames: int = 30, threads: int = 1) -> None: ...
    @property
    def n(self) -> int: ...
    def reset(self) -> VecObservation: ...
    def observe(self) -> VecObservation: ...
    def step(self, actions: ArrayLike) -> tuple[VecObservation, VecInfo]: ...

class Tetris:
    def __init__(self, seed: int = 0, gravity_frames: int = 30) -> None: ...
    def reset(self) -> Observation: ...
    def observe(self) -> Observation: ...
    def step(self, action: int) -> tuple[Observation, Info]: ...
    def render(self) -> str: ...
