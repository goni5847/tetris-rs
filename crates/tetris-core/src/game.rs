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

/// Placements: 4 rotation states x `W` columns. Placement number = `rot * W + col`, where `col` is the leftmost board column the
/// piece occupies (not its 4x4 box), so it is always in `0..W`. Rotation states that repeat an earlier shape are never legal.
pub const NUM_PLACEMENTS: usize = 4 * W;

/// Placement number of rotation state `rot` with its leftmost cell in column `col`.
pub const fn placement(rot: u8, col: u8) -> usize {
    rot as usize * W + col as usize
}

/// The other way round: `(rot, col)` of a placement number.
pub const fn split_placement(p: usize) -> (u8, u8) {
    ((p / W) as u8, (p % W) as u8)
}

/// The key presses that turn a piece into rotation state `rot`.
fn turns(rot: u8) -> &'static [Action] {
    match rot {
        0 => &[],
        1 => &[Action::RotateCw],
        2 => &[Action::RotateCw, Action::RotateCw],
        _ => &[Action::RotateCcw],
    }
}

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
    /// The falling piece has already been lifted by a floor kick; it may not be lifted again, or alternating
    /// rotations would hold it in the air forever.
    lifted: bool,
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
            lifted: false,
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
            if dr < 0 && self.lifted {
                continue;
            }
            if !self.collides(p.kind, rot, p.row + dr, p.col + dc) {
                self.cur = Falling { rot, row: p.row + dr, col: p.col + dc, ..p };
                self.lifted |= dr < 0;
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
        self.lifted = false;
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

    /// Leftmost board column of the falling piece's cells.
    fn left_col(&self) -> i8 {
        let p = self.cur;
        piece::cells(p.kind, p.rot).iter().map(|&(_, c)| p.col + c).min().unwrap_or(p.col)
    }

    /// One sideways frame; false if the piece did not move (wall or block) or landed.
    fn slide(&mut self, action: Action) -> bool {
        let before = self.cur.col;
        self.advance(action) && self.cur.col != before
    }

    /// One frame with `action`; false if the piece locked or the game ended in it (so the piece is no longer in the air).
    fn advance(&mut self, action: Action) -> bool {
        let info = self.step(action);
        !info.locked && !info.done
    }

    /// Turn and slide a copy of the game so the falling piece is in rotation state `rot` with its leftmost cell in column `col`,
    /// ready for a hard drop. Returns that copy and the frames it took. Every frame is a real `step`, so gravity pulls the piece
    /// down meanwhile and wall kicks apply; if it lands before it is there, or something blocks it, the placement is not
    /// possible (`None`). Tucking a piece under an overhang is not attempted.
    fn approach(&self, rot: u8, col: u8) -> Option<(Game, Vec<Action>)> {
        if self.done || rot >= 4 || col as usize >= W || !piece::is_distinct_rotation(self.cur.kind, rot) {
            return None;
        }
        let mut g = self.clone();
        let mut frames = Vec::new();
        for &turn in turns(rot) {
            if !g.advance(turn) {
                return None;
            }
            frames.push(turn);
        }
        if g.cur.rot != rot {
            return None; // a turn found no room
        }
        while g.left_col() != col as i8 {
            let action = if g.left_col() > col as i8 { Action::Left } else { Action::Right };
            if !g.slide(action) {
                return None;
            }
            frames.push(action);
        }
        Some((g, frames))
    }

    /// The frames a player needs to put the falling piece at placement (`rot`, `col`): the turns, the sideways moves, then the
    /// hard drop. `None` if it cannot be done (see `approach`).
    pub fn plan(&self, rot: u8, col: u8) -> Option<Vec<Action>> {
        let (_, mut frames) = self.approach(rot, col)?;
        frames.push(Action::HardDrop);
        Some(frames)
    }

    /// Which of the `NUM_PLACEMENTS` placements `plan` can do right now. Always at least one while the game is running
    /// (the piece where it spawned). Same answer as calling `plan` for each, found in one sweep per rotation.
    pub fn legal_placements(&self) -> [bool; NUM_PLACEMENTS] {
        let mut legal = [false; NUM_PLACEMENTS];
        if self.done {
            return legal;
        }
        for rot in (0..4).filter(|&r| piece::is_distinct_rotation(self.cur.kind, r)) {
            let mut turned = self.clone();
            if !turns(rot).iter().all(|&t| turned.advance(t)) || turned.cur.rot != rot {
                continue;
            }
            legal[placement(rot, turned.left_col() as u8)] = true;
            for side in [Action::Left, Action::Right] {
                let mut g = turned.clone();
                while g.slide(side) {
                    legal[placement(rot, g.left_col() as u8)] = true;
                }
            }
        }
        legal
    }

    /// Carry out `plan(rot, col)` for real. Returns what the last frame (the drop) did and how many frames the whole
    /// placement took, or `None` (the game is not touched) if the placement is not possible.
    pub fn place(&mut self, rot: u8, col: u8) -> Option<(StepInfo, u32)> {
        let (mut g, frames) = self.approach(rot, col)?;
        let info = g.step(Action::HardDrop);
        *self = g;
        Some((info, frames.len() as u32 + 1))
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

// White-box tests need the private fields, so they stay a child module, but the file lives with the other tests.
#[cfg(test)]
#[path = "../tests/unit/game.rs"]
mod tests;
