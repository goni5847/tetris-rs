//! Checks on the piece shapes and rotation states.

use tetris_core::piece::*;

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
