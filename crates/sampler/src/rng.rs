//! The per-request random number generator.

/// SplitMix64, as published at <https://prng.di.unimi.it/splitmix64.c>.
/// Every seed is valid, zero included.
#[derive(Debug, PartialEq)]
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`, from the top 53 bits.
    pub(crate) fn next_f64(&mut self) -> f64 {
        unit(self.next_u64())
    }
}

fn unit(bits: u64) -> f64 {
    const ULP: f64 = 1.0 / (1_u64 << 53) as f64;
    (bits >> 11) as f64 * ULP
}

#[cfg(test)]
mod tests {
    use super::*;

    // Both references are from the task description at
    // <https://rosettacode.org/wiki/Pseudo-random_numbers/Splitmix64>.

    #[test]
    fn matches_the_published_integers() {
        let mut rng = SplitMix64::new(1_234_567);
        let got: [u64; 5] = std::array::from_fn(|_| rng.next_u64());
        assert_eq!(
            got,
            [
                6_457_827_717_110_365_317,
                3_203_168_211_198_807_973,
                9_817_491_932_198_370_423,
                4_593_380_528_125_082_431,
                16_408_922_859_458_223_821,
            ]
        );
    }

    #[test]
    fn matches_the_published_fifths() {
        let mut rng = SplitMix64::new(987_654_321);
        let mut counts = [0; 5];
        for _ in 0..100_000 {
            counts[(rng.next_f64() * 5.0) as usize] += 1;
        }
        assert_eq!(counts, [20_027, 19_892, 20_073, 19_978, 20_030]);
    }

    /// The smallest and the largest 53-bit value, in `[0, 1)`.
    #[test]
    fn the_unit_interval_excludes_one() {
        assert_eq!(unit(0), 0.0);
        assert_eq!(unit(u64::MAX), 1.0 - f64::EPSILON / 2.0);
    }
}
