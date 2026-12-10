//! Many independent games stepped together, with automatic restart of finished games.
//!
//! This is the batch the Python side steps in one call. It has no Python in it, so it is tested here.

use rayon::prelude::*;

use crate::game::{split_placement, Action, Game, StepInfo, H, NUM_PLACEMENTS, W};
use crate::rng::Rng;

/// Games per rayon task: a game step is about 100 ns, so smaller tasks would cost more in scheduling than they save.
const MIN_GAMES_PER_TASK: usize = 64;

/// One game plus the numbers reported for its latest frame.
#[derive(Clone, Debug)]
pub struct Slot {
    pub game: Game,
    rng: Rng,
    /// Result of the last `step` for this game. `info.done` means the game that was running ended on that frame and
    /// `game` is already a fresh one.
    pub info: StepInfo,
    /// Final score, lines and pieces of the game that just ended; only meaningful when `info.done`.
    pub episode_score: u32,
    pub episode_lines: u32,
    pub episode_pieces: u32,
    /// Visible board of the game that just ended (its last piece included); only meaningful when `info.done`.
    pub episode_board: [[u8; W]; H],
    /// Frames the last step took: 1 for `step`, the whole turn-move-drop sequence for `place`.
    pub frames: u32,
}

impl Slot {
    fn new(seed: u64, gravity_frames: u32) -> Slot {
        let mut rng = Rng::new(seed);
        let game = Game::with_gravity(rng.next_u64(), gravity_frames);
        Slot { game, rng, info: StepInfo::default(), episode_score: 0, episode_lines: 0, episode_pieces: 0, episode_board: [[0; W]; H], frames: 0 }
    }

    fn step(&mut self, action: u8) {
        self.info = self.game.step(Action::from_u8(action).unwrap_or(Action::Noop));
        self.frames = 1;
        self.finish_if_done();
    }

    /// Put the falling piece at placement `action` (see `Game::place`). False, with the game untouched, if that is not possible.
    fn place(&mut self, action: u8) -> bool {
        let (rot, col) = split_placement(action as usize);
        match self.game.place(rot, col) {
            Some((info, frames)) => {
                (self.info, self.frames) = (info, frames);
                self.finish_if_done();
                true
            }
            None => false,
        }
    }

    /// If the game ended, remember how it ended and start the next one.
    fn finish_if_done(&mut self) {
        if self.info.done {
            self.episode_score = self.game.score;
            self.episode_lines = self.game.lines;
            self.episode_pieces = self.game.pieces;
            self.episode_board = self.game.board();
            self.restart();
        }
    }

    /// Start a new game with the next seed from this slot's own generator (so the batch stays reproducible).
    fn restart(&mut self) {
        let seed = self.rng.next_u64();
        self.game.reset(seed);
    }
}

#[derive(Debug)]
pub struct VecGame {
    pub slots: Vec<Slot>,
    pool: Option<rayon::ThreadPool>,
}

impl VecGame {
    /// `n` games. Game `i` is seeded from `seed` and `i`, so every game differs and the batch is reproducible.
    /// `threads` > 1 steps the games on that many threads; 1 runs on the caller's thread.
    pub fn new(n: usize, seed: u64, gravity_frames: u32, threads: usize) -> VecGame {
        let slots = (0..n)
            .map(|i| Slot::new(seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)), gravity_frames))
            .collect();
        let pool = if threads > 1 { rayon::ThreadPoolBuilder::new().num_threads(threads).build().ok() } else { None };
        VecGame { slots, pool }
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Restart every game from fresh seeds.
    pub fn reset(&mut self) {
        for s in &mut self.slots {
            s.restart();
            s.info = StepInfo::default();
            (s.episode_score, s.episode_lines, s.episode_pieces, s.episode_board) = (0, 0, 0, [[0; W]; H]);
        }
    }

    /// One frame for every game; `actions[i]` is game `i`'s action. Panics if the lengths differ.
    pub fn step(&mut self, actions: &[u8]) {
        assert_eq!(actions.len(), self.slots.len(), "one action per game");
        match &self.pool {
            Some(pool) => {
                let slots = &mut self.slots;
                pool.install(|| {
                    slots
                        .par_iter_mut()
                        .zip(actions.par_iter())
                        .with_min_len(MIN_GAMES_PER_TASK)
                        .for_each(|(s, &a)| s.step(a))
                });
            }
            None => {
                for (s, &a) in self.slots.iter_mut().zip(actions) {
                    s.step(a);
                }
            }
        }
    }

    /// One placement for every game: `actions[i]` is game `i`'s placement number (`rot * W + col`). Every game that could,
    /// moved on, also when another one could not. `Err(i)` names the first game whose placement was not legal (that game stays as it was).
    pub fn place(&mut self, actions: &[u8]) -> Result<(), usize> {
        assert_eq!(actions.len(), self.slots.len(), "one action per game");
        let ok: Vec<bool> = match &self.pool {
            Some(pool) => {
                let slots = &mut self.slots;
                pool.install(|| {
                    slots.par_iter_mut().zip(actions.par_iter()).with_min_len(MIN_GAMES_PER_TASK).map(|(s, &a)| s.place(a)).collect()
                })
            }
            None => self.slots.iter_mut().zip(actions).map(|(s, &a)| s.place(a)).collect(),
        };
        ok.iter().position(|&placed| !placed).map_or(Ok(()), Err)
    }

    /// Which placements each game can do now, `NUM_PLACEMENTS` flags per game, game after game.
    pub fn legal_placements(&self) -> Vec<bool> {
        let rows: Vec<[bool; NUM_PLACEMENTS]> = match &self.pool {
            Some(pool) => pool.install(|| self.slots.par_iter().with_min_len(MIN_GAMES_PER_TASK).map(|s| s.game.legal_placements()).collect()),
            None => self.slots.iter().map(|s| s.game.legal_placements()).collect(),
        };
        rows.into_iter().flatten().collect()
    }
}
