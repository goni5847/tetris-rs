//! The 7-bag randomizer.

use tetris_core::piece::KINDS;
use tetris_core::rng::Bag;

#[test]
fn every_bag_of_seven_has_all_pieces() {
    let mut bag = Bag::new(42);
    for _ in 0..50 {
        let mut seen = [false; KINDS];
        for _ in 0..KINDS {
            seen[bag.deal() as usize] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }
}

#[test]
fn same_seed_same_sequence() {
    let (mut a, mut b) = (Bag::new(7), Bag::new(7));
    for _ in 0..100 {
        assert_eq!(a.deal(), b.deal());
    }
}
