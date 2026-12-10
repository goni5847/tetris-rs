//! White-box unit tests for the game rules. Compiled as a child module of `game` (see the `#[path]` there), so they can set up private state directly.

use super::*;
use crate::piece::{I, J, L, O, S, T, Z};

/// A game whose falling piece is `kind`, on an empty board.
fn game_with(kind: u8) -> Game {
    let mut g = Game::new(1);
    g.cur = spawn(kind);
    g
}

fn fill_row(g: &mut Game, row: usize, except: &[usize]) {
    for c in 0..W {
        if !except.contains(&c) {
            g.grid[row][c] = 1;
        }
    }
}

/// A vertical I (state 1) on an empty board; it occupies board column 5.
fn vertical_i_over_col5() -> Game {
    let mut g = game_with(I);
    g.step(Action::RotateCw);
    g
}

fn cols_of(g: &Game) -> (usize, usize) {
    let p = g.cur;
    let cols: Vec<i8> = piece::cells(p.kind, p.rot).iter().map(|&(_, c)| p.col + c).collect();
    (*cols.iter().min().unwrap() as usize, *cols.iter().max().unwrap() as usize)
}

#[test]
fn spawns_in_the_middle() {
    assert_eq!(cols_of(&game_with(O)), (4, 5));
    assert_eq!(cols_of(&game_with(I)), (3, 6));
    for k in [T, S, Z, J, L] {
        assert_eq!(cols_of(&game_with(k)), (3, 5), "piece {}", piece::NAMES[k as usize]);
    }
}

#[test]
fn every_piece_is_visible_at_spawn() {
    for k in 0..KINDS as u8 {
        let g = game_with(k);
        assert!(g.piece_mask().iter().flatten().any(|&c| c != 0), "piece {}", piece::NAMES[k as usize]);
    }
}

#[test]
fn ghost_is_where_a_hard_drop_lands() {
    let mut g = game_with(T);
    g.step(Action::Left);
    let ghost = g.ghost_mask();
    g.step(Action::HardDrop);
    let landed = g.board();
    assert_eq!(ghost, landed, "ghost on an empty board equals the locked piece");
}

#[test]
fn walls_stop_movement() {
    let mut g = game_with(O);
    for _ in 0..20 {
        g.step(Action::Left);
    }
    assert_eq!(cols_of(&g).0, 0);
    for _ in 0..20 {
        g.step(Action::Right);
    }
    assert_eq!(cols_of(&g).1, W - 1);
}

#[test]
fn hard_drop_lands_on_the_floor() {
    let mut g = game_with(O);
    let info = g.step(Action::HardDrop);
    assert!(info.locked && !info.done);
    let b = g.board();
    assert_eq!(b[H - 1][4], 2);
    assert_eq!(b[H - 1][5], 2);
    assert_eq!(b[H - 2][4], 2);
    assert_eq!(b[H - 2][5], 2);
    assert_eq!(b.iter().flatten().filter(|&&c| c != 0).count(), 4);
}

#[test]
fn gravity_pulls_down_every_n_frames() {
    let mut g = Game::with_gravity(3, 5);
    let top = |g: &Game| g.cur.row;
    let start = top(&g);
    for _ in 0..4 {
        g.step(Action::Noop);
    }
    assert_eq!(top(&g), start);
    g.step(Action::Noop);
    assert_ne!(top(&g), start);
}

#[test]
fn soft_drop_moves_one_row() {
    let mut g = game_with(T);
    let before = g.cur.row;
    g.step(Action::SoftDrop);
    assert_eq!(g.cur.row, before + 1);
}

#[test]
fn rotation_cycles_and_returns() {
    for k in [I, T, S, Z, J, L] {
        let mut g = game_with(k);
        g.cur.row = 8;
        g.cur.col = 3;
        for i in 1..=4 {
            g.step(Action::RotateCw);
            assert_eq!(g.rotation(), i % 4);
        }
        g.step(Action::RotateCcw);
        assert_eq!(g.rotation(), 3);
    }
}

#[test]
fn wall_kick_keeps_a_vertical_i_inside_the_board() {
    // Vertical I on the left wall: its column is box col 2 in state 1, box col 1 in state 3.
    let mut g = game_with(I);
    g.cur.row = 8;
    g.step(Action::RotateCw); // state 1, cells in box column 2
    for _ in 0..10 {
        g.step(Action::Left);
    }
    assert_eq!(cols_of(&g), (0, 0));
    g.step(Action::RotateCw); // state 2: horizontal, needs 4 columns starting at box col 0
    assert_eq!(g.rotation(), 2);
    let (lo, hi) = cols_of(&g);
    assert_eq!(hi - lo, 3);
}

#[test]
fn rotation_is_refused_when_nothing_fits() {
    let mut g = game_with(I);
    g.cur.row = 8;
    // Wall the piece in with filled cells everywhere except its horizontal row.
    for r in 0..ROWS {
        for c in 0..W {
            g.grid[r][c] = 1;
        }
    }
    for c in 3..7 {
        g.grid[9][c] = 0;
    }
    g.step(Action::RotateCw);
    assert_eq!(g.rotation(), 0);
}

#[test]
fn clearing_lines_scores() {
    for (n, points) in [(1usize, 100u32), (2, 300), (3, 500), (4, 800)] {
        let mut g = vertical_i_over_col5();
        for r in 0..n {
            fill_row(&mut g, ROWS - 1 - r, &[5]);
        }
        let info = g.step(Action::HardDrop);
        assert_eq!(info.lines, n as u32);
        assert_eq!(info.score_delta, points);
        assert_eq!(g.score, points);
        assert_eq!(g.lines, n as u32);
    }
}

#[test]
fn rows_above_a_clear_fall_down() {
    let mut g = vertical_i_over_col5();
    fill_row(&mut g, ROWS - 1, &[5]);
    g.grid[ROWS - 2][0] = 9; // marker above the row that will clear
    g.step(Action::HardDrop);
    assert_eq!(g.grid[ROWS - 1][0], 9);
}

#[test]
fn game_ends_when_the_stack_reaches_the_spawn() {
    let mut g = Game::new(5);
    let mut frames = 0;
    while !g.done {
        let info = g.step(Action::HardDrop);
        frames += 1;
        assert!(frames < 200, "stacking in the middle must end the game");
        assert_eq!(info.done, g.done);
    }
    assert!(g.step(Action::Left).done);
}

#[test]
fn same_seed_same_actions_same_game() {
    let actions = [1u8, 3, 5, 0, 2, 6, 4, 2, 2, 6, 1, 1, 3, 6];
    let run = |seed| {
        let mut g = Game::with_gravity(seed, 4);
        for i in 0..400 {
            g.step(Action::from_u8(actions[i % actions.len()]).unwrap());
        }
        (g.board(), g.score, g.pieces)
    };
    assert_eq!(run(11), run(11));
    assert_ne!(run(11).0, run(12).0);
}

#[test]
fn gravity_speeds_up_with_every_line_and_stops_at_one_row_per_frame() {
    assert_eq!(game_with(I).gravity_frames().round(), 30.0);
    let mut speed = game_with(I).speed;
    let mut after_one_line = 0.0;
    for line in 1..=100 {
        let mut g = vertical_i_over_col5();
        g.speed = speed;
        fill_row(&mut g, ROWS - 1, &[5]);
        g.step(Action::HardDrop);
        assert!(g.speed >= speed, "speed must never go down");
        speed = g.speed;
        if line == 1 {
            after_one_line = g.speed();
        }
    }
    assert!(after_one_line > 1.0 / 30.0 && after_one_line < 1.0 / 28.0, "one line is a small step");
    assert_eq!(speed, ONE, "capped at one row per frame");
}

#[test]
fn level_label_rises_every_ten_lines() {
    let mut g = vertical_i_over_col5();
    assert_eq!(g.level(), 0);
    g.lines = 9;
    fill_row(&mut g, ROWS - 1, &[5]);
    g.step(Action::HardDrop);
    assert_eq!((g.lines, g.level()), (10, 1));
    g.reset(9);
    assert_eq!((g.level(), g.gravity_frames().round()), (0, 30.0));
}

#[test]
fn reset_starts_over() {
    let mut g = Game::with_gravity(1, 7);
    while !g.done {
        g.step(Action::HardDrop);
    }
    g.reset(2);
    assert!(!g.done && g.score == 0 && g.gravity_frames().round() == 7.0);
    assert!(g.board().iter().flatten().all(|&c| c == 0));
}

#[test]
fn alternating_rotations_cannot_hold_a_piece_in_the_air() {
    // Floor kicks lift the piece one row; without a limit, CW/CCW alternation undoes gravity forever.
    for kind in 0..7 {
        let mut g = game_with(kind);
        let mut locked = false;
        for f in 0..2000 {
            let a = if f % 2 == 0 { Action::RotateCw } else { Action::RotateCcw };
            locked |= g.step(a).locked;
        }
        assert!(locked, "piece kind {kind} never locked");
    }
}

// ---- placements: the piece is put somewhere in one go, through the same frames a player would use

fn legal_count(g: &Game) -> usize {
    g.legal_placements().iter().filter(|&&l| l).count()
}

#[test]
fn distinct_rotations_per_piece() {
    let distinct = |k: u8| (0..4).filter(|&r| piece::is_distinct_rotation(k, r)).count();
    assert_eq!([I, O, T, S, Z, J, L].map(distinct), [2, 1, 4, 2, 2, 4, 4]);
}

#[test]
fn on_an_empty_slow_board_every_column_and_distinct_rotation_is_legal() {
    // width of each distinct shape = columns it can start in: O 9 | I flat 7, upright 10 | S, Z flat 8, upright 9 | T J L flat 8, upright 9 (x2)
    let expected = [(O, 9), (I, 7 + 10), (S, 8 + 9), (Z, 8 + 9), (T, 2 * 8 + 2 * 9), (J, 2 * 8 + 2 * 9), (L, 2 * 8 + 2 * 9)];
    for (kind, count) in expected {
        assert_eq!(legal_count(&game_with(kind)), count, "piece {}", piece::NAMES[kind as usize]);
    }
}

#[test]
fn legal_placements_agree_with_plan_everywhere() {
    for (seed, gravity) in [(1, 30), (2, 4), (3, 1)] {
        let mut g = Game::with_gravity(seed, gravity);
        for _ in 0..300 {
            let legal = g.legal_placements();
            let mut reachable = Vec::new();
            for a in 0..NUM_PLACEMENTS {
                let (rot, col) = split_placement(a);
                assert_eq!(legal[a], g.plan(rot, col).is_some(), "seed {seed} gravity {gravity} placement {a}");
                if legal[a] {
                    reachable.push((rot, col));
                }
            }
            assert!(!reachable.is_empty(), "a running game always has a placement");
            let (rot, col) = reachable[(g.pieces as usize * 7) % reachable.len()];
            g.place(rot, col).unwrap();
            if g.done {
                g.reset(seed + g.pieces as u64);
            }
        }
    }
}

#[test]
fn place_equals_playing_the_planned_frames() {
    let mut a = Game::new(7);
    let mut b = a.clone();
    let plan = a.plan(1, 2).expect("legal on an empty board");
    assert_eq!(plan.last(), Some(&Action::HardDrop));
    let (info, frames) = a.place(1, 2).unwrap();
    let mut last = StepInfo::default();
    for action in &plan {
        last = b.step(*action);
    }
    assert_eq!((info, frames), (last, plan.len() as u32));
    assert_eq!(a.board(), b.board());
    assert_eq!((a.current(), a.next(), a.pieces), (b.current(), b.next(), b.pieces));
    assert!(info.locked);
}

#[test]
fn the_piece_ends_up_in_the_asked_rotation_and_column() {
    for kind in 0..KINDS as u8 {
        let g = game_with(kind);
        for (rot, col) in (0..NUM_PLACEMENTS).map(split_placement) {
            let Some((ready, _)) = g.approach(rot, col) else { continue };
            assert_eq!((ready.cur.rot, ready.left_col()), (rot, col as i8), "piece {} rot {rot} col {col}", piece::NAMES[kind as usize]);
        }
    }
}

#[test]
fn illegal_placements_change_nothing() {
    let mut g = game_with(O);
    let before = g.board();
    assert!(g.place(0, 9).is_none(), "the O is two wide: it cannot start in the last column");
    assert!(g.place(1, 4).is_none(), "its other rotation states repeat the first");
    assert!(g.place(4, 0).is_none() && g.place(0, 10).is_none(), "out of range");
    assert_eq!((g.board(), g.pieces), (before, 1));
}

#[test]
fn a_fast_piece_cannot_get_far_before_it_lands() {
    // The stack starts at row 5 with a gap in column 0 (so no line clears). At one row per frame the piece locks in its third
    // frame: it can slide two columns, not three.
    let build = |gravity| {
        let mut g = Game::with_gravity(1, gravity);
        g.cur = spawn(T);
        for row in 5..ROWS {
            fill_row(&mut g, row, &[0]);
        }
        g
    };
    let (slow, fast) = (build(30), build(1));
    assert!(slow.plan(0, 0).is_some(), "slow gravity: all the way left is fine");
    assert!(fast.plan(0, 0).is_none() && fast.plan(0, 6).is_none(), "fast gravity: the piece lands first");
    assert!(fast.plan(0, 1).is_some() && fast.plan(0, 5).is_some(), "two columns away is still in time");
    assert!(fast.plan(0, 3).is_some(), "the spawn column itself always works");
    assert!(legal_count(&fast) < legal_count(&slow));
}

#[test]
fn a_blocked_rotation_or_move_is_not_a_placement() {
    // a vertical wall of locked cells right of the spawn column: the piece cannot slide through it
    let mut g = game_with(O);
    for row in 0..ROWS {
        g.grid[row][7] = 1;
    }
    assert!(g.plan(0, 5).is_some() && g.plan(0, 6).is_none() && g.plan(0, 8).is_none());
}
