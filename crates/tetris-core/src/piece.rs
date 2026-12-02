//! The seven tetrominoes with their four rotation states (guideline / SRS orientations).
//!
//! State 0 is the spawn orientation, state 1 is one clockwise turn, 2 is 180 degrees, 3 is one counter-clockwise turn.
//! Every state is a 4x4 box of `#` (filled) and `.` (empty). Pieces I and O live in the full 4x4 box; the other five
//! live in the top-left 3x3 of it (their rotation pivot is the centre of that 3x3).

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

#[cfg(test)]
mod tests {
    use super::*;

    /// Side of the rotation box: 4 for I and O, 3 for the others.
    fn box_size(kind: u8) -> usize {
        if kind == I || kind == O {
            4
        } else {
            3
        }
    }

    #[test]
    fn every_state_has_four_cells_in_its_box() {
        for k in 0..KINDS as u8 {
            for rot in 0..4 {
                let s = shape(k, rot);
                let filled: usize = s.iter().map(|r| r.bytes().filter(|&b| b == b'#').count()).sum();
                assert_eq!(filled, 4, "piece {} state {}", NAMES[k as usize], rot);
                let n = box_size(k) as i8;
                for (r, c) in cells(k, rot) {
                    assert!(r < n && c < n, "piece {} state {} leaves its {}x{} box", NAMES[k as usize], rot, n, n);
                }
            }
        }
    }

    /// Rotate a shape 90 degrees clockwise inside its n x n box: new[r][c] = old[n-1-c][r].
    fn rotate_cw(kind: u8, rot: u8) -> Vec<Vec<u8>> {
        let n = box_size(kind);
        let old = shape(kind, rot);
        let mut new = vec![vec![b'.'; 4]; 4];
        for r in 0..n {
            for c in 0..n {
                new[r][c] = old[n - 1 - c].as_bytes()[r];
            }
        }
        new
    }

    #[test]
    fn state_k_plus_one_is_state_k_turned_clockwise() {
        for k in [I, T, S, Z, J, L] {
            for rot in 0..4u8 {
                let want = rotate_cw(k, rot);
                let got: Vec<Vec<u8>> = shape(k, rot + 1).iter().map(|r| r.bytes().collect()).collect();
                assert_eq!(want, got, "piece {} state {} -> {}", NAMES[k as usize], rot, (rot + 1) % 4);
            }
        }
    }

    #[test]
    fn o_never_changes() {
        for rot in 1..4 {
            assert_eq!(shape(O, 0), shape(O, rot));
        }
    }

    #[test]
    fn spawn_states_match_the_guideline() {
        assert_eq!(shape(I, 0), &["....", "####", "....", "...."]);
        assert_eq!(shape(T, 0), &[".#..", "###.", "....", "...."]);
        assert_eq!(shape(S, 0), &[".##.", "##..", "....", "...."]);
        assert_eq!(shape(Z, 0), &["##..", ".##.", "....", "...."]);
        assert_eq!(shape(J, 0), &["#...", "###.", "....", "...."]);
        assert_eq!(shape(L, 0), &["..#.", "###.", "....", "...."]);
    }
}
