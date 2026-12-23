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

#[cfg(test)]
mod tests {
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
}
