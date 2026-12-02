//! Many independent games stepped together, with automatic restart of finished games.
//!
//! This is the batch the Python side steps in one call. It has no Python in it, so it is tested here.

use rayon::prelude::*;

use crate::game::{Action, Game, StepInfo};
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
}

impl Slot {
    fn new(seed: u64, gravity_frames: u32) -> Slot {
        let mut rng = Rng::new(seed);
        let game = Game::with_gravity(rng.next_u64(), gravity_frames);
        Slot { game, rng, info: StepInfo::default(), episode_score: 0, episode_lines: 0, episode_pieces: 0 }
    }

    fn step(&mut self, action: u8) {
        self.info = self.game.step(Action::from_u8(action).unwrap_or(Action::Noop));
        if self.info.done {
            self.episode_score = self.game.score;
            self.episode_lines = self.game.lines;
            self.episode_pieces = self.game.pieces;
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
            (s.episode_score, s.episode_lines, s.episode_pieces) = (0, 0, 0);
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{H, W};

    type Board = [[u8; W]; H];

    fn run(n: usize, threads: usize) -> (Vec<Board>, usize) {
        let mut v = VecGame::new(n, 123, 3, threads);
        let mut ended = 0;
        for t in 0..2000usize {
            let actions: Vec<u8> = (0..n).map(|i| ((t * 7 + i * 3) % 7) as u8).collect();
            v.step(&actions);
            ended += v.slots.iter().filter(|s| s.info.done).count();
        }
        (v.slots.iter().map(|s| s.game.board()).collect(), ended)
    }

    #[test]
    fn games_in_a_batch_differ() {
        let v = VecGame::new(4, 5, 30, 1);
        let kinds: Vec<(u8, u8)> = v.slots.iter().map(|s| (s.game.current(), s.game.next())).collect();
        assert!(kinds.iter().any(|&k| k != kinds[0]));
    }

    #[test]
    fn same_seed_same_batch() {
        assert_eq!(run(8, 1), run(8, 1));
    }

    #[test]
    fn finished_games_restart_by_themselves() {
        let mut v = VecGame::new(2, 1, 30, 1);
        let mut ended = 0;
        for _ in 0..300 {
            v.step(&[6, 6]);
            for s in v.slots.iter().filter(|s| s.info.done) {
                ended += 1;
                assert!(s.episode_pieces > 1);
                assert!(!s.game.done, "the slot already holds a fresh game");
                assert_eq!(s.game.score, 0);
            }
        }
        assert!(ended > 2);
    }

    #[test]
    fn threads_give_the_same_result() {
        assert_eq!(run(300, 1), run(300, 4));
    }
}
