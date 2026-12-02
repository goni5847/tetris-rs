//! Tiny seeded PRNG (splitmix64) and the 7-bag randomizer. No external dependency, fully deterministic per seed.

use crate::piece::KINDS;

#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform integer in `0..n`.
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// Shuffles the seven pieces, deals them out one by one, then shuffles again.
#[derive(Clone, Debug)]
pub struct Bag {
    rng: Rng,
    pieces: [u8; KINDS],
    index: usize,
}

impl Bag {
    pub fn new(seed: u64) -> Self {
        let mut bag = Bag { rng: Rng::new(seed), pieces: [0; KINDS], index: KINDS };
        bag.refill();
        bag
    }

    fn refill(&mut self) {
        self.pieces = std::array::from_fn(|i| i as u8);
        for i in (1..KINDS).rev() {
            let j = self.rng.below(i + 1);
            self.pieces.swap(i, j);
        }
        self.index = 0;
    }

    pub fn deal(&mut self) -> u8 {
        if self.index == KINDS {
            self.refill();
        }
        let p = self.pieces[self.index];
        self.index += 1;
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
