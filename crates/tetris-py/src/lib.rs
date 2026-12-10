//! Native part of the Python package `tetris` (imported as `tetris._tetris`): `VecTetris(n)` steps n games in one call, `Tetris()` is a single game.
//!
//! Observations are dicts of numpy arrays (single game: plain numbers for the scalars):
//!   board   (n, 20, 10) uint8   locked cells, 0 = empty, 1..7 = piece kind + 1 (I O T S Z J L)
//!   piece   (n, 20, 10) uint8   the falling piece, same numbering, 0 elsewhere
//!   current (n,) uint8          kind 0..6 of the falling piece
//!   next    (n,) uint8          kind 0..6 of the next piece
//!   speed   (n,) float32        rows fallen per frame, from about 0.03 up to 1.0
//!
//! `step` returns `(obs, info)`. Games that end restart on their own: `info["done"]` marks the frame on which the old game
//! ended, `obs` already shows the new game, and `info["episode_score"]` etc. hold the final numbers of the old one.
//!
//! Besides stepping frame by frame, a game can be played one piece at a time: `placements()` says which of the `NUM_PLACEMENTS`
//! (rotation * 10 + leftmost column) placements the piece can reach before gravity lands it, and `step_place(placements)` carries
//! them out (rotate, slide, hard drop) and reports in `info["frames"]` how many frames that took.

use numpy::{AllowTypeChange, PyArray1, PyArrayLike1, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use tetris_core::game::{split_placement, Action, H, NUM_ACTIONS, NUM_PLACEMENTS, W};
use tetris_core::piece::NAMES;
use tetris_core::vec::{Slot, VecGame};

const CELLS: usize = H * W;

fn observation<'py>(py: Python<'py>, slots: &[Slot], single: bool) -> PyResult<Bound<'py, PyDict>> {
    let n = slots.len();
    let mut board: Vec<u8> = Vec::with_capacity(n * CELLS);
    let mut piece = vec![0u8; n * CELLS];
    let (planes, _) = piece.as_chunks_mut::<CELLS>();
    for (s, plane) in slots.iter().zip(planes) {
        board.extend_from_slice(s.game.board_rows().as_flattened());
        s.game.write_piece(plane);
    }
    let current: Vec<u8> = slots.iter().map(|s| s.game.current()).collect();
    let next: Vec<u8> = slots.iter().map(|s| s.game.next()).collect();
    let speed: Vec<f32> = slots.iter().map(|s| s.game.speed()).collect();

    let d = PyDict::new(py);
    if single {
        d.set_item("board", PyArray1::from_vec(py, board).reshape([H, W])?)?;
        d.set_item("piece", PyArray1::from_vec(py, piece).reshape([H, W])?)?;
        d.set_item("current", current[0])?;
        d.set_item("next", next[0])?;
        d.set_item("speed", speed[0])?;
    } else {
        d.set_item("board", PyArray1::from_vec(py, board).reshape([n, H, W])?)?;
        d.set_item("piece", PyArray1::from_vec(py, piece).reshape([n, H, W])?)?;
        d.set_item("current", PyArray1::from_vec(py, current))?;
        d.set_item("next", PyArray1::from_vec(py, next))?;
        d.set_item("speed", PyArray1::from_vec(py, speed))?;
    }
    Ok(d)
}

fn info<'py>(py: Python<'py>, slots: &[Slot], single: bool) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    // One column per name: a plain number for a single game, a numpy array over the games otherwise.
    macro_rules! col {
        ($name:literal, $($field:ident).+) => {
            if single {
                d.set_item($name, slots[0].$($field).+)?
            } else {
                d.set_item($name, PyArray1::from_vec(py, slots.iter().map(|s| s.$($field).+).collect::<Vec<_>>()))?
            }
        };
    }
    col!("lines", info.lines);
    col!("score_delta", info.score_delta);
    col!("locked", info.locked);
    col!("done", info.done);
    col!("episode_score", episode_score);
    col!("episode_lines", episode_lines);
    col!("episode_pieces", episode_pieces);
    col!("frames", frames);
    Ok(d)
}

fn check_action(a: u8) -> PyResult<()> {
    match Action::from_u8(a) {
        Some(_) => Ok(()),
        None => Err(PyValueError::new_err(format!("action {a} is not in 0..{NUM_ACTIONS}"))),
    }
}

/// n independent games stepped together in one call.
#[pyclass]
struct VecTetris {
    inner: VecGame,
}

#[pymethods]
impl VecTetris {
    /// `n` games; `seed` makes the whole batch reproducible; `gravity_frames` is the frames per row at the start;
    /// `threads` > 1 steps games on that many threads (only worth it for thousands of games).
    #[new]
    #[pyo3(signature = (n, seed=0, gravity_frames=30, threads=1))]
    fn new(n: usize, seed: u64, gravity_frames: u32, threads: usize) -> PyResult<Self> {
        if n == 0 {
            return Err(PyValueError::new_err("n must be at least 1"));
        }
        Ok(VecTetris { inner: VecGame::new(n, seed, gravity_frames, threads) })
    }

    #[getter]
    fn n(&self) -> usize {
        self.inner.len()
    }

    /// Restart every game and return the observation.
    fn reset<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.inner.reset();
        observation(py, &self.inner.slots, false)
    }

    /// The current observation without stepping.
    fn observe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        observation(py, &self.inner.slots, false)
    }

    /// One frame for every game. `actions` is an integer array of length n with values 0..7:
    /// 0 noop, 1 left, 2 right, 3 rotate cw, 4 rotate ccw, 5 soft drop, 6 hard drop.
    fn step<'py>(&mut self, py: Python<'py>, actions: PyArrayLike1<'py, u8, AllowTypeChange>) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
        let a: Vec<u8> = actions.as_array().iter().copied().collect();
        if a.len() != self.inner.len() {
            return Err(PyValueError::new_err(format!("expected {} actions, got {}", self.inner.len(), a.len())));
        }
        a.iter().try_for_each(|&x| check_action(x))?;
        self.inner.step(&a);
        Ok((observation(py, &self.inner.slots, false)?, info(py, &self.inner.slots, false)?))
    }

    /// Legal placements of every game: bool array `(n, NUM_PLACEMENTS)`, placement = rotation * 10 + leftmost column.
    fn placements<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(PyArray1::from_vec(py, self.inner.legal_placements()).reshape([self.inner.len(), NUM_PLACEMENTS])?.into_any())
    }

    /// One piece for every game: `placements` is an integer array of length n (see `placements()`). Raises ValueError, naming
    /// the first game, if one of them is not legal. Returns `(obs, info)` like `step`; `info["frames"]` is how long each took.
    fn step_place<'py>(&mut self, py: Python<'py>, placements: PyArrayLike1<'py, u8, AllowTypeChange>) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
        let a: Vec<u8> = placements.as_array().iter().copied().collect();
        if a.len() != self.inner.len() {
            return Err(PyValueError::new_err(format!("expected {} placements, got {}", self.inner.len(), a.len())));
        }
        if let Some(i) = a.iter().position(|&x| x as usize >= NUM_PLACEMENTS) {
            return Err(PyValueError::new_err(format!("game {i}: placement {} is not in 0..{NUM_PLACEMENTS}", a[i])));
        }
        self.inner.place(&a).map_err(|i| PyValueError::new_err(format!("game {i}: placement {} is not legal now (placements() says which are)", a[i])))?;
        Ok((observation(py, &self.inner.slots, false)?, info(py, &self.inner.slots, false)?))
    }

    /// The visible board of the game each slot finished last, `(n, 20, 10)` (zeros for a slot that has not finished one).
    fn episode_boards<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cells: Vec<u8> = self.inner.slots.iter().flat_map(|s| s.episode_board.as_flattened().iter().copied()).collect();
        Ok(PyArray1::from_vec(py, cells).reshape([self.inner.len(), H, W])?.into_any())
    }
}

/// A single game (a `VecTetris` of one, with plain numbers instead of arrays of length 1).
#[pyclass]
struct Tetris {
    inner: VecGame,
}

#[pymethods]
impl Tetris {
    #[new]
    #[pyo3(signature = (seed=0, gravity_frames=30))]
    fn new(seed: u64, gravity_frames: u32) -> Self {
        Tetris { inner: VecGame::new(1, seed, gravity_frames, 1) }
    }

    fn reset<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.inner.reset();
        observation(py, &self.inner.slots, true)
    }

    fn observe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        observation(py, &self.inner.slots, true)
    }

    /// One frame with `action` (0..7, see `VecTetris.step`). Returns `(obs, info)`.
    fn step<'py>(&mut self, py: Python<'py>, action: u8) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
        check_action(action)?;
        self.inner.step(&[action]);
        Ok((observation(py, &self.inner.slots, true)?, info(py, &self.inner.slots, true)?))
    }

    /// Legal placements of the game: bool array `(NUM_PLACEMENTS,)`.
    fn placements<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        PyArray1::from_vec(py, self.inner.legal_placements())
    }

    /// The frame actions (0..7) that carry out `placement`: turns, sideways moves, then a hard drop. `None` if it is not legal.
    /// Playing them one by one with `step` has the same result as a `step_place`.
    fn plan(&self, placement: usize) -> Option<Vec<u8>> {
        let (rot, col) = split_placement(placement);
        self.inner.slots[0].game.plan(rot, col).map(|frames| frames.into_iter().map(|a| a as u8).collect())
    }

    /// The board as text, for printing in a terminal or notebook.
    fn render(&self) -> String {
        let g = &self.inner.slots[0].game;
        let (board, piece) = (g.board(), g.piece_mask());
        let mut out = String::new();
        for r in 0..H {
            out.push('|');
            for c in 0..W {
                let v = if piece[r][c] != 0 { piece[r][c] } else { board[r][c] };
                out.push(if v == 0 { '.' } else { NAMES[(v - 1) as usize] });
            }
            out.push_str("|\n");
        }
        out.push_str(&format!("score {}  lines {}  level {}\n", g.score, g.lines, g.level()));
        out
    }
}

#[pymodule]
fn _tetris(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VecTetris>()?;
    m.add_class::<Tetris>()?;
    m.add("WIDTH", W)?;
    m.add("HEIGHT", H)?;
    m.add("NUM_ACTIONS", NUM_ACTIONS)?;
    m.add("NUM_PLACEMENTS", NUM_PLACEMENTS)?;
    m.add("PIECE_NAMES", NAMES.iter().collect::<String>())?;
    let actions = [
        ("NOOP", Action::Noop),
        ("LEFT", Action::Left),
        ("RIGHT", Action::Right),
        ("ROTATE_CW", Action::RotateCw),
        ("ROTATE_CCW", Action::RotateCcw),
        ("SOFT_DROP", Action::SoftDrop),
        ("HARD_DROP", Action::HardDrop),
    ];
    for (name, action) in actions {
        m.add(name, action as u8)?;
    }
    Ok(())
}
