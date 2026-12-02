//! The game: a 10x20 board (plus two hidden rows above it), one falling piece, a next piece, gravity counted in frames.
//!
//! One call to [`Game::step`] is one frame: the chosen action is applied, then gravity may pull the piece down one row.
//! The game is fully deterministic for a given seed and action sequence.

use crate::piece::{self, KINDS};
use crate::rng::Bag;

pub const W: usize = 10;
/// Visible rows.
pub const H: usize = 20;
/// Rows above the visible board where pieces spawn.
const HIDDEN: usize = 2;
const ROWS: usize = H + HIDDEN;

/// Frames between two gravity steps at level 0 unless told otherwise.
pub const DEFAULT_GRAVITY_FRAMES: u32 = 30;

/// Lines per displayed level. The level is only a label: gravity speeds up with every single line, not per level.
pub const LINES_PER_LEVEL: u32 = 10;

/// Gravity is a fixed-point number of rows fallen per frame; `ONE` is exactly one row per frame (the fastest speed).
const ONE: u64 = 1 << 24;

/// Every cleared line makes gravity 4% faster: 30 frames per row at the start, about 11 at 25 lines,
/// 3.5 at 55 lines, and one row per frame (the cap) after about 87 lines. Integer maths, so exactly reproducible.
const SPEEDUP_PERCENT: u64 = 104;

/// Fixed-point speed for "one row every `frames` frames", rounded up so a row falls on exactly the `frames`-th frame.
fn speed_for(frames: u32) -> u64 {
    let frames = frames.max(1) as u64;
    ONE.div_ceil(frames)
}

/// Points for clearing 0, 1, 2, 3 or 4 lines with one piece.
const LINE_SCORE: [u32; 5] = [0, 100, 300, 500, 800];

/// Wall kicks tried in order after a rotation collides: `(d_row, d_col)`, negative row is up.
const KICKS: [(i8, i8); 6] = [(0, 0), (0, -1), (0, 1), (0, -2), (0, 2), (-1, 0)];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Action {
    Noop = 0,
    Left = 1,
    Right = 2,
    RotateCw = 3,
    RotateCcw = 4,
    SoftDrop = 5,
    HardDrop = 6,
}

pub const NUM_ACTIONS: usize = 7;

impl Action {
    pub fn from_u8(a: u8) -> Option<Action> {
        Some(match a {
            0 => Action::Noop,
            1 => Action::Left,
            2 => Action::Right,
            3 => Action::RotateCw,
            4 => Action::RotateCcw,
            5 => Action::SoftDrop,
            6 => Action::HardDrop,
            _ => return None,
        })
    }
}

/// What happened during one frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepInfo {
    /// Lines cleared this frame.
    pub lines: u32,
    /// Points gained this frame.
    pub score_delta: u32,
    /// A piece locked into the board this frame.
    pub locked: bool,
    /// The game is over (and stays over until `reset`).
    pub done: bool,
}

#[derive(Clone, Copy, Debug)]
struct Falling {
    kind: u8,
    rot: u8,
    /// Top-left of the 4x4 box on the board (row may be negative while kicking).
    row: i8,
    col: i8,
}

#[derive(Clone, Debug)]
pub struct Game {
    grid: [[u8; W]; ROWS],
    cur: Falling,
    next: u8,
    bag: Bag,
    /// Fraction of a row accumulated towards the next gravity step (fixed point, `ONE` = a whole row).
    fall: u64,
    /// Frames per row at the start of the game.
    base_gravity: u32,
    /// Rows per frame now (fixed point), growing with every cleared line.
    speed: u64,
    pub score: u32,
    pub lines: u32,
    pub pieces: u32,
    pub done: bool,
}

impl Game {
    pub fn new(seed: u64) -> Game {
        Game::with_gravity(seed, DEFAULT_GRAVITY_FRAMES)
    }

    pub fn with_gravity(seed: u64, gravity_frames: u32) -> Game {
        let mut bag = Bag::new(seed);
        let first = bag.deal();
        let next = bag.deal();
        Game {
            grid: [[0; W]; ROWS],
            cur: spawn(first),
            next,
            bag,
            fall: 0,
            base_gravity: gravity_frames.max(1),
            speed: speed_for(gravity_frames),
            score: 0,
            lines: 0,
            pieces: 1,
            done: false,
        }
    }

    /// Start a fresh game with a new seed, keeping the gravity setting.
    pub fn reset(&mut self, seed: u64) {
        *self = Game::with_gravity(seed, self.base_gravity);
    }

    fn collides(&self, kind: u8, rot: u8, row: i8, col: i8) -> bool {
        piece::cells(kind, rot).iter().any(|&(r, c)| {
            let (br, bc) = (row + r, col + c);
            br < 0 || br >= ROWS as i8 || bc < 0 || bc >= W as i8 || self.grid[br as usize][bc as usize] != 0
        })
    }

    fn try_move(&mut self, d_row: i8, d_col: i8) -> bool {
        let p = self.cur;
        if self.collides(p.kind, p.rot, p.row + d_row, p.col + d_col) {
            false
        } else {
            self.cur.row += d_row;
            self.cur.col += d_col;
            true
        }
    }

    fn try_rotate(&mut self, turn: u8) {
        let p = self.cur;
        let rot = (p.rot + turn) & 3;
        for (dr, dc) in KICKS {
            if !self.collides(p.kind, rot, p.row + dr, p.col + dc) {
                self.cur = Falling { rot, row: p.row + dr, col: p.col + dc, ..p };
                return;
            }
        }
    }

    /// Write the falling piece into the grid, clear full rows, score, and bring in the next piece.
    fn lock(&mut self, info: &mut StepInfo) {
        let p = self.cur;
        let mut all_hidden = true;
        for (r, c) in piece::cells(p.kind, p.rot) {
            let (br, bc) = ((p.row + r) as usize, (p.col + c) as usize);
            self.grid[br][bc] = p.kind + 1;
            all_hidden &= br < HIDDEN;
        }

        // Remove full rows, keeping the order of the rest.
        let mut cleared = 0usize;
        let mut write = ROWS;
        for read in (0..ROWS).rev() {
            if self.grid[read].iter().all(|&c| c != 0) {
                cleared += 1;
            } else {
                write -= 1;
                self.grid[write] = self.grid[read];
            }
        }
        for row in self.grid.iter_mut().take(write) {
            *row = [0; W];
        }

        let points = LINE_SCORE[cleared];
        self.lines += cleared as u32;
        self.score += points;
        for _ in 0..cleared {
            self.speed = (self.speed * SPEEDUP_PERCENT / 100).min(ONE);
        }
        info.lines = cleared as u32;
        info.score_delta = points;
        info.locked = true;

        // Next piece; the game ends if it cannot spawn, or if the last piece locked entirely above the board.
        let kind = self.next;
        self.next = self.bag.deal();
        self.cur = spawn(kind);
        self.pieces += 1;
        self.fall = 0;
        if all_hidden || self.collides(self.cur.kind, self.cur.rot, self.cur.row, self.cur.col) {
            self.done = true;
        }
    }

    /// How many rows the falling piece can still fall.
    fn drop_distance(&self) -> i8 {
        let p = self.cur;
        let mut drop = 0;
        while !self.collides(p.kind, p.rot, p.row + drop + 1, p.col) {
            drop += 1;
        }
        drop
    }

    fn hard_drop(&mut self) {
        self.cur.row += self.drop_distance();
    }

    /// Advance one frame with `action`.
    pub fn step(&mut self, action: Action) -> StepInfo {
        let mut info = StepInfo::default();
        if self.done {
            info.done = true;
            return info;
        }

        match action {
            Action::Noop => {}
            Action::Left => {
                self.try_move(0, -1);
            }
            Action::Right => {
                self.try_move(0, 1);
            }
            Action::RotateCw => self.try_rotate(1),
            Action::RotateCcw => self.try_rotate(3),
            Action::SoftDrop => {
                if self.try_move(1, 0) {
                    self.fall = 0;
                }
            }
            Action::HardDrop => {
                self.hard_drop();
                self.lock(&mut info);
            }
        }

        if !info.locked {
            self.fall += self.speed;
            if self.fall >= ONE {
                self.fall -= ONE;
                if !self.try_move(1, 0) {
                    self.lock(&mut info);
                }
            }
        }

        info.done = self.done;
        info
    }

    /// Locked cells of the visible board, one row per item: 0 empty, 1..=7 piece kind + 1. Row 0 is the top.
    pub fn board_rows(&self) -> &[[u8; W]] {
        &self.grid[HIDDEN..]
    }

    /// Locked cells of the visible board as an owned array (see `board_rows`).
    pub fn board(&self) -> [[u8; W]; H] {
        let mut out = [[0; W]; H];
        out.copy_from_slice(self.board_rows());
        out
    }

    /// Write the falling piece moved down `drop` rows into `out` (the visible board, row-major, `W` per row): its cells
    /// get kind + 1, other entries are left untouched.
    fn stamp(&self, out: &mut [u8], drop: i8) {
        let p = self.cur;
        for (r, c) in piece::cells(p.kind, p.rot) {
            let br = p.row + drop + r - HIDDEN as i8;
            if br >= 0 {
                out[br as usize * W + (p.col + c) as usize] = p.kind + 1;
            }
        }
    }

    /// Write the falling piece into `out`, a zeroed buffer of `H * W` bytes, without making a copy of the board.
    pub fn write_piece(&self, out: &mut [u8]) {
        self.stamp(out, 0);
    }

    /// The falling piece on the visible board: its cells hold kind + 1, everything else 0.
    pub fn piece_mask(&self) -> [[u8; W]; H] {
        let mut out = [[0; W]; H];
        self.stamp(out.as_flattened_mut(), 0);
        out
    }

    /// Where the falling piece would land if it were hard-dropped now (the "ghost"): cells hold kind + 1.
    pub fn ghost_mask(&self) -> [[u8; W]; H] {
        let mut out = [[0; W]; H];
        self.stamp(out.as_flattened_mut(), self.drop_distance());
        out
    }

    /// Kind (0..7, order I O T S Z J L) of the falling piece.
    pub fn current(&self) -> u8 {
        self.cur.kind
    }

    /// Kind of the piece that comes next.
    pub fn next(&self) -> u8 {
        self.next
    }

    /// Rotation state (0..4) of the falling piece.
    pub fn rotation(&self) -> u8 {
        self.cur.rot
    }

    /// Current level: one more every `LINES_PER_LEVEL` cleared lines.
    pub fn level(&self) -> u32 {
        self.lines / LINES_PER_LEVEL
    }

    /// Frames per row right now (starts at the value given to `with_gravity`, shrinks towards 1).
    pub fn gravity_frames(&self) -> f32 {
        ONE as f32 / self.speed as f32
    }

    /// Rows fallen per frame right now, from about 0.03 up to 1.0: handy as a number in an agent's observation.
    pub fn speed(&self) -> f32 {
        self.speed as f32 / ONE as f32
    }
}

fn spawn(kind: u8) -> Falling {
    debug_assert!((kind as usize) < KINDS);
    // Box top on the last hidden row but one: every piece has at least one filled row on the visible board at once.
    Falling { kind, rot: 0, row: 1, col: 3 }
}

#[cfg(test)]
mod tests {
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
}
