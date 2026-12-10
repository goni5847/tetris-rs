"""Type stubs for the native module."""

from typing import Final, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray

WIDTH: Final[int]
HEIGHT: Final[int]
NUM_ACTIONS: Final[int]
NUM_PLACEMENTS: Final[int]  # 4 rotations x 10 columns; placement = rotation * 10 + leftmost column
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
    frames: NDArray[np.uint32]  # frames the step took: 1, or the whole turn-move-drop of a placement

class Observation(TypedDict):
    board: NDArray[np.uint8]  # (20, 10)
    piece: NDArray[np.uint8]  # (20, 10)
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
    frames: int

class VecTetris:
    def __init__(self, n: int, seed: int = 0, gravity_frames: int = 30, threads: int = 1) -> None: ...
    @property
    def n(self) -> int: ...
    def reset(self) -> VecObservation: ...
    def observe(self) -> VecObservation: ...
    def step(self, actions: ArrayLike) -> tuple[VecObservation, VecInfo]: ...
    def placements(self) -> NDArray[np.bool_]: ...  # (n, NUM_PLACEMENTS): where each game's piece can go before gravity lands it
    def step_place(self, placements: ArrayLike) -> tuple[VecObservation, VecInfo]: ...  # ValueError if one is not legal
    def episode_boards(self) -> NDArray[np.uint8]: ...  # (n, 20, 10): the board of each slot's last finished game

class Tetris:
    def __init__(self, seed: int = 0, gravity_frames: int = 30) -> None: ...
    def reset(self) -> Observation: ...
    def observe(self) -> Observation: ...
    def step(self, action: int) -> tuple[Observation, Info]: ...
    def placements(self) -> NDArray[np.bool_]: ...  # (NUM_PLACEMENTS,)
    def plan(self, placement: int) -> bytes | None: ...  # the frame actions (iterate for ints) that carry it out, None if not legal
    def render(self) -> str: ...
