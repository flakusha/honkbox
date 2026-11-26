//! CPU stub graph: walks a block schedule so the golden harness runs without
//! a device.
//!
//! Not a model. Block `i` derives its output from the previous block's output
//! (the seed for the first block) with exact integer arithmetic, so every
//! output is bit-identical on any platform and a wrong (perturbed) block
//! changes each later block: the shape of divergence the first-divergence
//! report has to localize.

/// Which block of a run computes a wrong output.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Perturb(Option<usize>);

impl Perturb {
    /// A faithful run.
    pub const NONE: Self = Self(None);

    /// Block `index` outputs a wrong tensor.
    pub const fn block(index: usize) -> Self {
        Self(Some(index))
    }
}

/// Latent side every stub output is sized for (the parity harness side).
#[cfg(feature = "ash-sd")]
pub(super) const SIDE: usize = 8;

/// Walk `schedule` (`(name, elements)` per block), reporting every block
/// output to `tap`; block `perturb`, if any, outputs a wrong tensor.
pub(super) fn walk(
    schedule: &[(&str, usize)],
    seed: u64,
    perturb: Perturb,
    mut tap: impl FnMut(&str, &[f32]),
) {
    const MODULUS: u64 = 251;
    let mut previous: Vec<u64> = Vec::new();
    for (position, &(name, len)) in schedule.iter().enumerate() {
        let block = u64::try_from(position).expect("block index fits u64");
        let mut codes = Vec::with_capacity(len);
        for element in 0..len {
            let index = u64::try_from(element).expect("element index fits u64");
            let base = if previous.is_empty() {
                splitmix64(seed ^ index) % MODULUS
            } else {
                previous[element % previous.len()]
            };
            codes.push((base * 31 + block * 7 + index * 13) % MODULUS);
        }
        if perturb == Perturb::block(position) {
            for code in &mut codes {
                *code += 1;
            }
        }
        let values: Vec<f32> = codes
            .iter()
            .map(|&code| f32::from(u16::try_from(code).expect("code fits u16")) - 125.0)
            .collect();
        tap(name, &values);
        previous = codes;
    }
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::tensor_hash;

    const SCHEDULE: &[(&str, usize)] = &[("a", 8), ("b", 4), ("c", 16)];

    fn hashes(seed: u64, perturb: Perturb) -> Vec<String> {
        let mut hashes = Vec::new();
        walk(SCHEDULE, seed, perturb, |_, values| {
            hashes.push(tensor_hash(values));
        });
        hashes
    }

    #[test]
    fn walk_is_deterministic_per_seed_and_sized_by_the_schedule() {
        assert_eq!(hashes(7, Perturb::NONE), hashes(7, Perturb::NONE));
        assert_ne!(hashes(7, Perturb::NONE), hashes(8, Perturb::NONE));
        let mut lens = Vec::new();
        walk(SCHEDULE, 7, Perturb::NONE, |_, values| {
            lens.push(values.len());
        });
        assert_eq!(lens, [8, 4, 16]);
        let mut finite = true;
        walk(SCHEDULE, 7, Perturb::NONE, |_, values| {
            finite &= values.iter().all(|value| value.is_finite());
        });
        assert!(finite, "stub outputs are finite");
    }

    #[test]
    fn a_perturbed_block_changes_itself_and_every_later_block_only() {
        let faithful = hashes(7, Perturb::NONE);
        for index in 0..SCHEDULE.len() {
            let perturbed = hashes(7, Perturb::block(index));
            assert_eq!(&perturbed[..index], &faithful[..index], "block {index}");
            assert_ne!(perturbed[index], faithful[index], "block {index}");
            for (later, expected) in perturbed[index + 1..].iter().zip(&faithful[index + 1..]) {
                assert_ne!(later, expected, "block {index}");
            }
        }
    }
}
