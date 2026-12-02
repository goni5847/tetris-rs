//! A small, deterministic Tetris (10x20) meant for training agents. No UI here: see the `tetris-tui` crate for the
//! terminal player and `tetris-py` for the Python module.

pub mod game;
pub mod piece;
pub mod rng;
pub mod vec;

pub use game::{Action, Game, StepInfo, H, NUM_ACTIONS, W};
pub use vec::VecGame;
