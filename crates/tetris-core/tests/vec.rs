//! A batch of games: reproducibility, restarts and threads.

use tetris_core::game::{H, NUM_PLACEMENTS, W};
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

#[test]
fn placing_matches_the_legal_mask_and_reports_frames() {
    let mut v = VecGame::new(8, 3, 30, 1);
    for _ in 0..200 {
        let legal = v.legal_placements();
        assert_eq!(legal.len(), 8 * NUM_PLACEMENTS);
        let picks: Vec<u8> = legal.chunks(NUM_PLACEMENTS).map(|row| row.iter().rposition(|&l| l).unwrap() as u8).collect();
        v.place(&picks).expect("every pick is legal");
        assert!(v.slots.iter().all(|s| s.frames >= 1 && s.info.locked));
    }
    assert!(v.slots.iter().any(|s| s.episode_pieces > 0), "some games ended and restarted on their own");
}

#[test]
fn an_illegal_placement_is_reported_and_leaves_that_game_alone() {
    let mut v = VecGame::new(3, 1, 30, 1);
    let before = v.slots[1].game.pieces;
    // the last placement is rotation 3 in the last column: only T, J and L have a rotation 3 of their own, and they are 2 wide
    let first_legal = v.legal_placements()[..NUM_PLACEMENTS].iter().position(|&l| l).unwrap() as u8;
    assert_eq!(v.place(&[first_legal, NUM_PLACEMENTS as u8 - 1, first_legal]), Err(1));
    assert_eq!(v.slots[1].game.pieces, before);
}

#[test]
fn threads_give_the_same_placements() {
    let (mut a, mut b) = (VecGame::new(200, 5, 30, 1), VecGame::new(200, 5, 30, 4));
    for _ in 0..50 {
        let (la, lb) = (a.legal_placements(), b.legal_placements());
        assert_eq!(la, lb);
        let picks: Vec<u8> = la.chunks(NUM_PLACEMENTS).map(|row| row.iter().position(|&l| l).unwrap() as u8).collect();
        a.place(&picks).unwrap();
        b.place(&picks).unwrap();
    }
    assert!(a.slots.iter().zip(&b.slots).all(|(x, y)| x.game.board() == y.game.board()));
}
