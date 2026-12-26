//! HyperLogLog counters with one byte a register, joined eight registers at a time.
//! The kernels in `kernels/` do the same arithmetic, to the bit.

use crate::bias::BiasTable;

/// Registers in a word.
pub const LANES: usize = 8;
const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
/// Fixed point for sums of 2^-register, so that adding them up in any order gives the same sum.
const ONE: u64 = 1 << 40;

/// 64-bit words in a counter.
pub fn words(precision: u8) -> usize {
    (1 << precision) / LANES
}

fn hash(node: u32) -> u64 {
    let mut x = (node as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Count a node in an empty counter. Another seed gives another estimate.
pub fn start(counter: &mut [u64], node: u32, precision: u8, seed: u64) {
    let hash = hash(node) ^ seed;
    let hash = if seed == 0 { hash } else { (hash ^ (hash >> 31)).wrapping_mul(0x94d0_49bb_1331_11eb) };
    let hash = hash ^ (if seed == 0 { 0 } else { hash >> 29 });
    let register = (hash & ((1 << precision) - 1)) as usize;
    let rank = ((hash >> precision) | (1 << (63 - precision))).trailing_zeros() as u64 + 1;
    counter[register / LANES] = rank << (8 * (register % LANES));
}

/// The larger of each pair of bytes. Ranks are below 128, so their high bits are free.
#[inline]
pub fn larger(a: u64, b: u64) -> u64 {
    let a_wins = ((a | HIGH_BITS) - b) & HIGH_BITS;
    let mask = (a_wins >> 7).wrapping_mul(0xFF);
    (a & mask) | (b & !mask)
}

pub struct Estimator {
    registers: f64,
    pub alpha: f64,
    pub bias: BiasTable,
}

impl Estimator {
    pub fn new(precision: u8) -> Self {
        let registers = (1u32 << precision) as f64;
        let alpha = match precision {
            4 => 0.673,
            5 => 0.697,
            6 => 0.709,
            _ => 0.7213 / (1.0 + 1.079 / registers),
        };
        Estimator { registers, alpha, bias: BiasTable::new(precision) }
    }

    pub fn count(&self, counter: &[u64]) -> f64 {
        let (mut sum, mut zeros) = (0u64, 0u32);
        for byte in counter.iter().flat_map(|word| word.to_le_bytes()) {
            sum += ONE >> byte.min(63);
            zeros += (byte == 0) as u32;
        }
        if zeros > 0 {
            let linear = self.registers * (self.registers / zeros as f64).ln();
            if linear <= self.bias.linear_up_to {
                return linear;
            }
        }
        let raw = self.alpha * self.registers * self.registers / (sum as f64 / ONE as f64);
        if raw <= 5.0 * self.registers {
            raw - self.bias.at(raw)
        } else {
            raw
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn larger_takes_the_larger_of_each_byte() {
        let (a, b) = ([0u8, 1, 5, 60, 7, 7, 0, 33], [0u8, 2, 4, 61, 7, 0, 9, 32]);
        let expected: Vec<u8> = a.iter().zip(&b).map(|(x, y)| *x.max(y)).collect();
        assert_eq!(larger(u64::from_le_bytes(a), u64::from_le_bytes(b)).to_le_bytes().to_vec(), expected);
    }

    #[test]
    fn counts_are_close() {
        for (precision, seed) in [(6, 0), (8, 0), (10, 0), (10, 77), (12, 5)] {
            let estimator = Estimator::new(precision);
            for nodes in [1u32, 100, 5_000, 1_000_000] {
                let mut counter = vec![0; words(precision)];
                for node in 0..nodes {
                    let mut one = vec![0; words(precision)];
                    start(&mut one, node, precision, seed);
                    counter.iter_mut().zip(one).for_each(|(c, o)| *c = larger(*c, o));
                }
                let error = (estimator.count(&counter) / nodes as f64 - 1.0).abs();
                assert!(error < 4.0 * 1.04 / ((1 << precision) as f64).sqrt(), "p={precision} n={nodes}: {error}");
            }
        }
    }
}
