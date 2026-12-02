//! A batch of games: reproducibility, restarts and threads.

use tetris_core::game::{H, W};
use tetris_core::vec::VecGame;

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
