//! KV storage helpers (f16, q8_0). No deps; encode/decode only.

use crate::dequant_q8_0::{Q8_0_BLOCK_BYTES, Q8_0_BLOCK_VALUES};

/// Encode one f32 to f16 bits (round-to-nearest-even).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)] // rebias casts bounded by construction
#[must_use]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7fff_ffff;

    // NaN / Inf
    if abs >= 0x7f80_0000 {
        let mant = bits & 0x007f_ffff;
        if mant == 0 {
            return sign | 0x7c00; // Inf
        }
        let payload = (mant >> 13) as u16;
        return sign | 0x7c00 | payload | u16::from(payload == 0);
    }

    // Rebias exponent: f32 bias 127, f16 bias 15 => shift by 112.
    let exp = (abs >> 23) as i32 - 127;
    if exp > 15 {
        return sign | 0x7c00; // overflow -> Inf
    }
    if exp >= -14 {
        // Normal
        let mant = abs & 0x007f_ffff;
        // round-to-nearest-even: bit 12 is the half-way bit
        let round = mant.wrapping_add(0x0000_0fff + ((mant >> 13) & 1));
        if round & 0x0080_0000 != 0 {
            // mantissa overflowed into exponent
            let new_exp = (exp + 1 + 15) as u16;
            if new_exp >= 0x1f {
                return sign | 0x7c00;
            }
            return sign | (new_exp << 10);
        }
        let hexp = ((exp + 15) as u16) << 10;
        let hmant = ((round >> 13) & 0x03ff) as u16;
        return sign | hexp | hmant;
    }

    // Subnormal or zero (exp < -14, so exp <= -15)
    if exp < -25 {
        return sign; // underflow to signed zero
    }
    let mant = (abs & 0x007f_ffff) | 0x0080_0000;
    let shift = (-exp - 1) as u32; // 14..=24
    let hmant = mant >> shift;
    let round_bit = 1u32 << (shift - 1);
    let round = if (mant & round_bit) != 0 && ((mant & (round_bit - 1)) != 0 || (hmant & 1) != 0) {
        hmant + 1
    } else {
        hmant
    };
    sign | (round as u16)
}

/// Decode one f16 bits to f32.
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = (u32::from(bits) & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    let out = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // subnormal: normalize
            let mut e = 127 - 14;
            let mut m = mant;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        // Inf/NaN
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        let e = exp + (127 - 15);
        sign | (e << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

/// Encode a slice of f32 values into f16 bits.
#[must_use]
pub fn encode_f16(values: &[f32]) -> Vec<u16> {
    values.iter().copied().map(f32_to_f16).collect()
}

/// Decode f16 bits into f32 values, appending into `out`.
pub fn decode_f16_into(bits: &[u16], out: &mut Vec<f32>) {
    out.extend(bits.iter().copied().map(f16_to_f32));
}

/// Encoded byte length for `n` f32 values in Q8_0 blocks (zero-padded tail).
#[must_use]
pub fn q8_0_encoded_len(n: usize) -> usize {
    n.div_ceil(Q8_0_BLOCK_VALUES) * Q8_0_BLOCK_BYTES
}

/// Encode f32 values into Q8_0 blocks (34 bytes per 32 values, tail padded).
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // clamped to [-127, 127] before cast
pub fn encode_q8_0(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(q8_0_encoded_len(values.len()));
    for chunk in values.chunks(Q8_0_BLOCK_VALUES) {
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let scale = amax / 127.0;
        let inv = if scale == 0.0 { 0.0 } else { 1.0 / scale };
        out.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
        for i in 0..Q8_0_BLOCK_VALUES {
            let v = chunk.get(i).copied().unwrap_or(0.0);
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

/// Decode Q8_0 blocks into f32 values, appending exactly `n` values into `out`.
///
/// Panics if `bytes` is shorter than the encoded length for `n` values.
#[allow(clippy::cast_possible_wrap)] // deliberate two's-complement reinterpret
pub fn decode_q8_0_into(bytes: &[u8], n: usize, out: &mut Vec<f32>) {
    let blocks = n.div_ceil(Q8_0_BLOCK_VALUES);
    assert!(
        bytes.len() >= blocks * Q8_0_BLOCK_BYTES,
        "q8_0 decode: buffer too small"
    );
    let mut remaining = n;
    for b in 0..blocks {
        let base = b * Q8_0_BLOCK_BYTES;
        let scale = f16_to_f32(u16::from_le_bytes([bytes[base], bytes[base + 1]]));
        let take = remaining.min(Q8_0_BLOCK_VALUES);
        for i in 0..take {
            let q = bytes[base + 2 + i] as i8;
            out.push(scale * f32::from(q));
        }
        remaining -= take;
    }
}

/// Host-RAM KV spill tier: bounded, byte-preserving payload storage.
mod host_ram {
    use std::collections::VecDeque;
    use std::sync::Arc;

    /// Spill-tier counters plus the current resident gauge.
    ///
    /// Every field except `bytes_resident` is monotonic; `bytes_resident` is
    /// the live gauge and `bytes_high_water` is its monotonic maximum.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct HostSpillStats {
        /// Payloads accepted into host RAM, including replacements.
        pub spills: u64,
        /// Payloads returned to the caller.
        pub fetches: u64,
        /// Payloads dropped to respect the byte cap.
        pub evictions: u64,
        /// Cumulative payload bytes accepted.
        pub bytes_spilled: usize,
        /// Payload bytes currently held in host RAM.
        pub bytes_resident: usize,
        /// Largest `bytes_resident` ever observed.
        pub bytes_high_water: usize,
    }

    /// Why a host-RAM KV spill operation was refused.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum HostSpillError {
        /// The tier is disabled (`cap_bytes == 0`); nothing was stored.
        Disabled,
        /// One payload is larger than the whole cap; it was not stored.
        BlockExceedsCap {
            /// Payload size in bytes.
            block_bytes: usize,
            /// Configured cap in bytes.
            cap_bytes: usize,
        },
        /// The requested block is not resident.
        MissingBlock {
            /// Token block identifier.
            block: u64,
        },
    }

    impl std::fmt::Display for HostSpillError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                Self::Disabled => write!(f, "host KV spill is disabled (byte cap 0)"),
                Self::BlockExceedsCap {
                    block_bytes,
                    cap_bytes,
                } => write!(
                    f,
                    "host KV spill block of {block_bytes} bytes exceeds cap {cap_bytes}"
                ),
                Self::MissingBlock { block } => {
                    write!(f, "host KV spill block {block} is not resident")
                }
            }
        }
    }

    impl std::error::Error for HostSpillError {}

    /// One resident spill payload.
    #[derive(Debug, Clone)]
    struct Entry {
        block: u64,
        bytes: Arc<[u8]>,
    }

    /// Byte-preserving host-RAM spill tier for encoded KV payloads.
    ///
    /// Payloads are opaque bytes keyed by token block, so every KV storage
    /// dtype (f32, f16, q8_0) round-trips exactly. Eviction is FIFO across
    /// blocks and a fetched block leaves the tier. `cap_bytes == 0` disables
    /// the tier without changing any counter.
    #[derive(Debug, Clone)]
    pub struct HostKvSpill {
        cap_bytes: usize,
        blocks: VecDeque<Entry>,
        stats: HostSpillStats,
    }

    impl HostKvSpill {
        /// Create a tier with a hard byte cap (`0` disables it).
        #[must_use]
        pub fn new(cap_bytes: usize) -> Self {
            Self {
                cap_bytes,
                blocks: VecDeque::new(),
                stats: HostSpillStats::default(),
            }
        }

        /// Configured byte cap.
        #[must_use]
        pub const fn cap_bytes(&self) -> usize {
            self.cap_bytes
        }

        /// Whether the tier stores anything (`cap_bytes > 0`).
        #[must_use]
        pub const fn is_enabled(&self) -> bool {
            self.cap_bytes > 0
        }

        /// Counter snapshot.
        #[must_use]
        pub const fn stats(&self) -> HostSpillStats {
            self.stats
        }

        /// Number of resident payloads.
        #[must_use]
        #[allow(dead_code)] // consumer-facing: reserved for budget diagnostics
        pub fn resident_blocks(&self) -> usize {
            self.blocks.len()
        }

        /// Store `bytes` for token `block`, evicting oldest blocks to fit.
        ///
        /// Re-spilling a resident block replaces its payload in place.
        pub fn spill(&mut self, block: u64, bytes: Vec<u8>) -> Result<(), HostSpillError> {
            if !self.is_enabled() {
                return Err(HostSpillError::Disabled);
            }
            if bytes.len() > self.cap_bytes {
                return Err(HostSpillError::BlockExceedsCap {
                    block_bytes: bytes.len(),
                    cap_bytes: self.cap_bytes,
                });
            }
            if let Some(position) = self.blocks.iter().position(|entry| entry.block == block) {
                let old = self.blocks.remove(position).expect("position was found");
                self.stats.bytes_resident -= old.bytes.len();
            }
            while self.stats.bytes_resident + bytes.len() > self.cap_bytes {
                let evicted = self.blocks.pop_front().expect("cap admits one block");
                self.stats.evictions += 1;
                self.stats.bytes_resident -= evicted.bytes.len();
            }
            let len = bytes.len();
            self.blocks.push_back(Entry {
                block,
                bytes: Arc::from(bytes),
            });
            self.stats.spills += 1;
            self.stats.bytes_spilled += len;
            self.stats.bytes_resident += len;
            self.stats.bytes_high_water =
                self.stats.bytes_high_water.max(self.stats.bytes_resident);
            Ok(())
        }

        /// Remove and return the exact bytes stored for token `block`.
        pub fn fetch(&mut self, block: u64) -> Result<Vec<u8>, HostSpillError> {
            if !self.is_enabled() {
                return Err(HostSpillError::Disabled);
            }
            let Some(position) = self.blocks.iter().position(|entry| entry.block == block) else {
                return Err(HostSpillError::MissingBlock { block });
            };
            let entry = self.blocks.remove(position).expect("position was found");
            self.stats.fetches += 1;
            self.stats.bytes_resident -= entry.bytes.len();
            Ok(entry.bytes.as_ref().to_vec())
        }

        /// Whether token `block` is resident.
        #[must_use]
        pub fn contains(&self, block: u64) -> bool {
            self.blocks.iter().any(|entry| entry.block == block)
        }

        /// Drop every resident payload and reset the counters; the cap stays.
        pub fn clear(&mut self) {
            self.blocks.clear();
            self.stats = HostSpillStats::default();
        }
    }
}

pub(crate) use host_ram::{HostKvSpill, HostSpillStats};

#[cfg(test)]
mod tests {
    use super::host_ram::{HostKvSpill, HostSpillError, HostSpillStats};
    use super::*;

    #[test]
    fn round_trip_common_values() {
        let values = [
            0.0_f32, -0.0, 1.0, -1.0, 0.5, -0.5, 128.0, -128.0, 0.1, -0.1,
        ];
        for &v in &values {
            let got = f16_to_f32(f32_to_f16(v));
            let tol = if v == 0.0 { 0.0 } else { v.abs() * 0.002 };
            assert!((got - v).abs() <= tol, "v={v} got={got}");
        }
    }

    #[test]
    fn round_trip_preserves_sign_zero() {
        assert_eq!(f16_to_f32(f32_to_f16(0.0_f32)).to_bits(), 0.0_f32.to_bits());
        assert_eq!(
            f16_to_f32(f32_to_f16(-0.0_f32)).to_bits(),
            (-0.0_f32).to_bits()
        );
    }

    #[test]
    fn handles_inf_nan() {
        assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NEG_INFINITY)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    #[allow(clippy::cast_precision_loss)] // small test range values
    fn q8_0_round_trip_and_bounds() {
        let values: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.03125).collect();
        let enc = encode_q8_0(&values);
        assert_eq!(enc.len(), 2 * Q8_0_BLOCK_BYTES);
        let mut dec = Vec::new();
        decode_q8_0_into(&enc, values.len(), &mut dec);
        assert_eq!(dec.len(), values.len());
        let amax = values.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        // q8_0 quantization error is bounded by half-step: scale/2 = amax/254
        let tol = amax / 254.0 + 1e-6;
        for (i, (&a, &b)) in values.iter().zip(&dec).enumerate() {
            assert!((a - b).abs() <= tol, "i={i} a={a} b={b} tol={tol}");
        }
    }

    #[test]
    fn q8_0_partial_block_pads_tail() {
        let values = [1.0f32, -2.0, 3.5, -0.25, 0.0];
        let enc = encode_q8_0(&values);
        assert_eq!(enc.len(), Q8_0_BLOCK_BYTES);
        let mut dec = Vec::new();
        decode_q8_0_into(&enc, values.len(), &mut dec);
        assert_eq!(dec, {
            let mut full = Vec::new();
            decode_q8_0_into(&enc, Q8_0_BLOCK_VALUES, &mut full);
            full.truncate(values.len());
            full
        });
        let amax = 3.5f32;
        let tol = amax / 254.0 + 1e-6;
        for (&a, &b) in values.iter().zip(&dec) {
            assert!((a - b).abs() <= tol, "a={a} b={b} tol={tol}");
        }
    }

    #[test]
    fn q8_0_zeros_encode_cleanly() {
        let values = vec![0.0f32; 40];
        let enc = encode_q8_0(&values);
        let mut dec = Vec::new();
        decode_q8_0_into(&enc, values.len(), &mut dec);
        assert!(dec.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn f16_subnormals_round_to_nearest_even() {
        // (f32 bits, expected f16 bits), independently derived from exact
        // 24-bit significand rounding.
        let cases: [(u32, u16); 10] = [
            (0x3800_0000, 0x0200), // 2^-15
            (0x37fb_a882, 0x01f7), // 3e-5
            (0x3880_0000, 0x0400), // 2^-14, smallest normal
            (0x3380_0000, 0x0001), // 2^-24, smallest subnormal
            (0x3300_0000, 0x0000), // 2^-25, tie rounds to even zero
            (0x3340_0000, 0x0001), // 1.5 * 2^-25 rounds up
            (0x3800_2000, 0x0200), // tie rounds down to even
            (0x3800_6000, 0x0202), // tie rounds up to even
            (0x387f_ffff, 0x0400), // largest subnormal rounds up to normal
            (0xb800_0000, 0x8200), // sign is preserved
        ];
        for (bits, expected) in cases {
            assert_eq!(
                f32_to_f16(f32::from_bits(bits)),
                expected,
                "bits={bits:#010x}"
            );
        }
    }

    #[test]
    fn q8_0_subnormal_scale_keeps_the_block() {
        // Smallest f16 subnormal quantum (2^-24): a block whose amax is
        // 127 * 2^-24 gets exactly that scale instead of flushing to zero.
        let quantum = f32::from_bits(0x3380_0000);
        let amax = 127.0 * quantum;
        let values: Vec<f32> = (0..32)
            .map(|i| {
                let centered = f32::from(u8::try_from(i).expect("0..32")) - 16.0;
                amax * centered / 16.0
            })
            .collect();
        let enc = encode_q8_0(&values);
        assert_eq!(u16::from_le_bytes([enc[0], enc[1]]), 0x0001);
        let mut dec = Vec::new();
        decode_q8_0_into(&enc, values.len(), &mut dec);
        assert!(
            dec.iter().any(|&v| v != 0.0),
            "subnormal amax must not flush the block"
        );
        for (i, (&a, &b)) in values.iter().zip(&dec).enumerate() {
            assert!((a - b).abs() <= quantum, "i={i} a={a} b={b}");
        }
    }

    #[test]
    fn f16_storage_halves_f32_bytes_within_declared_tolerance() {
        // f16 carries 11 significand bits, so round-to-nearest keeps the
        // relative error at or below 2^-11.
        const F16_RELATIVE: f32 = 1.0 / 2048.0;
        let values: Vec<f32> = (0..96)
            .map(|index| {
                let step = f32::from(i16::try_from(index).expect("small index")) - 48.0;
                step * 0.713
            })
            .collect();
        let halves = encode_f16(&values);
        let f32_bytes = values.len() * std::mem::size_of::<f32>();
        let f16_bytes = halves.len() * std::mem::size_of::<u16>();
        assert_eq!(
            f16_bytes * 2,
            f32_bytes,
            "f16 storage must be exactly half the f32 bytes"
        );
        let mut decoded = Vec::new();
        decode_f16_into(&halves, &mut decoded);
        assert_eq!(decoded.len(), values.len());
        for (&raw, &stored) in values.iter().zip(&decoded) {
            let tolerance = raw.abs() * F16_RELATIVE + 1e-6;
            assert!(
                (raw - stored).abs() <= tolerance,
                "raw={raw} stored={stored} tolerance={tolerance}"
            );
        }
    }

    fn f32_payload(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn f16_payload(values: &[f32]) -> Vec<u8> {
        encode_f16(values)
            .iter()
            .flat_map(|bits| bits.to_le_bytes())
            .collect()
    }

    #[test]
    fn host_spill_round_trips_f32_and_f16_bytes_exactly() {
        let values = [0.5_f32, -1.25, 3.0, -0.0, 1024.0];
        let f32_bytes = f32_payload(&values);
        let f16_bytes = f16_payload(&values);
        assert_eq!(f16_bytes.len(), values.len() * 2);

        let mut spill = HostKvSpill::new(4096);
        spill.spill(1, f32_bytes.clone()).expect("f32 block fits");
        spill.spill(2, f16_bytes.clone()).expect("f16 block fits");
        assert_eq!(spill.fetch(1).expect("f32 resident"), f32_bytes);
        assert_eq!(spill.fetch(2).expect("f16 resident"), f16_bytes);

        let stats = spill.stats();
        assert_eq!(stats.spills, 2);
        assert_eq!(stats.fetches, 2);
        assert_eq!(stats.evictions, 0);
        assert_eq!(stats.bytes_resident, 0);
        assert_eq!(stats.bytes_spilled, f32_bytes.len() + f16_bytes.len());
        assert_eq!(stats.bytes_high_water, f32_bytes.len() + f16_bytes.len());
    }

    #[test]
    fn host_spill_evicts_oldest_blocks_first() {
        let mut spill = HostKvSpill::new(8);
        spill.spill(10, vec![1; 4]).expect("fits");
        spill.spill(11, vec![2; 4]).expect("fits");
        spill.spill(12, vec![3; 4]).expect("evicts block 10");

        assert_eq!(
            spill.fetch(10),
            Err(HostSpillError::MissingBlock { block: 10 })
        );
        assert_eq!(spill.fetch(11).expect("block 11"), vec![2; 4]);
        assert_eq!(spill.fetch(12).expect("block 12"), vec![3; 4]);
        assert_eq!(spill.stats().evictions, 1);
    }

    #[test]
    fn host_spill_counters_track_resident_and_high_water() {
        let mut spill = HostKvSpill::new(8);
        spill.spill(1, vec![7; 4]).expect("fits");
        spill.spill(2, vec![8; 4]).expect("fits");
        assert_eq!(spill.stats().bytes_resident, 8);
        assert_eq!(spill.stats().bytes_high_water, 8);

        spill.fetch(1).expect("block 1");
        assert_eq!(spill.stats().bytes_resident, 4);
        spill.spill(3, vec![9; 4]).expect("fits after fetch");
        assert_eq!(spill.stats().bytes_resident, 8);
        assert_eq!(spill.stats().bytes_high_water, 8, "high water is monotonic");

        // Replacing a resident block keeps the gauge flat.
        spill.spill(3, vec![0; 4]).expect("replaces block 3");
        let stats = spill.stats();
        assert_eq!(stats.bytes_resident, 8);
        assert_eq!(stats.spills, 4);
        assert_eq!(stats.fetches, 1);
        assert_eq!(stats.evictions, 0);
        assert_eq!(stats.bytes_spilled, 16);
    }

    #[test]
    fn host_spill_disabled_by_default_is_a_noop() {
        let mut spill = HostKvSpill::new(0);
        assert!(!spill.is_enabled());
        assert_eq!(spill.spill(1, vec![1, 2, 3]), Err(HostSpillError::Disabled));
        assert_eq!(spill.fetch(1), Err(HostSpillError::Disabled));
        assert_eq!(spill.resident_blocks(), 0);
        assert_eq!(spill.stats(), HostSpillStats::default());
    }

    #[test]
    fn host_spill_refuses_a_single_block_over_cap() {
        let mut spill = HostKvSpill::new(16);
        assert_eq!(
            spill.spill(1, vec![0; 17]),
            Err(HostSpillError::BlockExceedsCap {
                block_bytes: 17,
                cap_bytes: 16,
            })
        );
        assert_eq!(spill.stats(), HostSpillStats::default());
        spill.spill(1, vec![0; 16]).expect("exact cap fits");
        assert_eq!(spill.stats().bytes_high_water, 16);
    }
}
