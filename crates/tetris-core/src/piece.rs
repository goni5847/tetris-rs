//! The seven tetrominoes with their four rotation states (guideline / SRS orientations).
//!
//! State 0 is the spawn orientation, state 1 is one clockwise turn, 2 is 180 degrees, 3 is one counter-clockwise turn.
//! Every state is a 4x4 box of `#` (filled) and `.` (empty). Pieces I and O live in the full 4x4 box; the other five
//! live in the top-left 3x3 of it (their rotation pivot is the centre of that 3x3).

use std::sync::LazyLock;

/// Piece kinds in the order I, O, T, S, Z, J, L. A cell of piece `k` is stored on the board as `k + 1`.
pub const I: u8 = 0;
pub const O: u8 = 1;
pub const T: u8 = 2;
pub const S: u8 = 3;
pub const Z: u8 = 4;
pub const J: u8 = 5;
pub const L: u8 = 6;
pub const KINDS: usize = 7;

pub const NAMES: [char; KINDS] = ['I', 'O', 'T', 'S', 'Z', 'J', 'L'];

type Shape = [&'static str; 4];

const SHAPES: [[Shape; 4]; KINDS] = [
    // I
    [
        ["....", "####", "....", "...."],
        ["..#.", "..#.", "..#.", "..#."],
        ["....", "....", "####", "...."],
        [".#..", ".#..", ".#..", ".#.."],
    ],
    // O
    [
        [".##.", ".##.", "....", "...."],
        [".##.", ".##.", "....", "...."],
        [".##.", ".##.", "....", "...."],
        [".##.", ".##.", "....", "...."],
    ],
    // T
    [
        [".#..", "###.", "....", "...."],
        [".#..", ".##.", ".#..", "...."],
        ["....", "###.", ".#..", "...."],
        [".#..", "##..", ".#..", "...."],
    ],
    // S
    [
        [".##.", "##..", "....", "...."],
        [".#..", ".##.", "..#.", "...."],
        ["....", ".##.", "##..", "...."],
        ["#...", "##..", ".#..", "...."],
    ],
    // Z
    [
        ["##..", ".##.", "....", "...."],
        ["..#.", ".##.", ".#..", "...."],
        ["....", "##..", ".##.", "...."],
        [".#..", "##..", "#...", "...."],
    ],
    // J
    [
        ["#...", "###.", "....", "...."],
        [".##.", ".#..", ".#..", "...."],
        ["....", "###.", "..#.", "...."],
        [".#..", ".#..", "##..", "...."],
    ],
    // L
    [
        ["..#.", "###.", "....", "...."],
        [".#..", ".#..", ".##.", "...."],
        ["....", "###.", "#...", "...."],
        ["##..", ".#..", ".#..", "...."],
    ],
];

/// The shape of `kind` in rotation state `rot` (0..4) as four rows of four characters.
pub fn shape(kind: u8, rot: u8) -> &'static Shape {
    &SHAPES[kind as usize][(rot & 3) as usize]
}

/// Every state as its four filled cells `(row, col)` in the 4x4 box, built once at compile time from `SHAPES`.
const fn build_cells() -> [[[(i8, i8); 4]; 4]; KINDS] {
    let mut table = [[[(0i8, 0i8); 4]; 4]; KINDS];
    let mut kind = 0;
    while kind < KINDS {
        let mut rot = 0;
        while rot < 4 {
            let (mut n, mut r) = (0, 0);
            while r < 4 {
                let row = SHAPES[kind][rot][r].as_bytes();
                let mut c = 0;
                while c < 4 {
                    if row[c] == b'#' {
                        table[kind][rot][n] = (r as i8, c as i8);
                        n += 1;
                    }
                    c += 1;
                }
                r += 1;
            }
            rot += 1;
        }
        kind += 1;
    }
    table
}

static CELLS: [[[(i8, i8); 4]; 4]; KINDS] = build_cells();

/// The four filled cells `(row, col)` inside the 4x4 box.
#[inline]
pub fn cells(kind: u8, rot: u8) -> [(i8, i8); 4] {
    CELLS[kind as usize][(rot & 3) as usize]
}

/// The filled cells shifted so that the top-left corner of their bounding box is `(0, 0)`, in a fixed order.
fn normalized(kind: u8, rot: u8) -> [(i8, i8); 4] {
    let cs = cells(kind, rot);
    let top = cs.iter().map(|&(r, _)| r).min().unwrap_or(0);
    let left = cs.iter().map(|&(_, c)| c).min().unwrap_or(0);
    let mut out = cs.map(|(r, c)| (r - top, c - left));
    out.sort();
    out
}

/// For every piece and rotation state: does it look different from every earlier state of the same piece (O has 1 such state,
/// I S Z have 2, T J L have 4)? The others are the same shape again, so a placement in them would duplicate an earlier one.
static DISTINCT: LazyLock<[[bool; 4]; KINDS]> =
    LazyLock::new(|| std::array::from_fn(|k| std::array::from_fn(|r| (0..r).all(|e| normalized(k as u8, e as u8) != normalized(k as u8, r as u8)))));

pub fn is_distinct_rotation(kind: u8, rot: u8) -> bool {
    DISTINCT[kind as usize][(rot & 3) as usize]
}
