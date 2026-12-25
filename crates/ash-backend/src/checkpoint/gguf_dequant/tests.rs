use super::*;

fn tensor(dtype: u32, shape: &[usize], byte_len: usize) -> GgufTensor {
    GgufTensor {
        name: "w".into(),
        dtype,
        shape: shape.to_vec(),
        offset: 0,
        byte_len,
    }
}

fn block(d: u16, dmin: u16, scales: [u8; 12], quant: u8) -> [u8; Q4_K_BYTES] {
    let mut bytes = [0; Q4_K_BYTES];
    bytes[..2].copy_from_slice(&d.to_le_bytes());
    bytes[2..4].copy_from_slice(&dmin.to_le_bytes());
    bytes[4..16].copy_from_slice(&scales);
    bytes[16..].fill(quant);
    bytes
}

fn q8_0_block(scale_bits: u16, quants: &[i8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(Q8_0_BLOCK_BYTES);
    bytes.extend_from_slice(&scale_bits.to_le_bytes());
    bytes.extend(quants.iter().map(|&quant| quant.cast_unsigned()));
    bytes
}

#[test]
fn supported_ggml_dtypes_match_row_block_coverage() {
    for dtype in 0..64u32 {
        assert_eq!(
            SUPPORTED_GGML_DTYPES.contains(&dtype),
            row_block(dtype).is_some(),
            "dtype {dtype}"
        );
    }
}

#[test]
fn gguf_dequant_q5_k_matches_hand_computed_values() {
    // d = dmin = 1. `qh` stays put across the four halves while its masks
    // shift left by two; `qs` advances 32 bytes per half.
    let mut bytes = [0_u8; Q5_K_BYTES];
    bytes[..4].copy_from_slice(&0x3c00_u16.to_le_bytes().repeat(2));
    bytes[4..16].copy_from_slice(&[1, 0, 1, 2, 3, 0, 3, 1, 0, 0, 0, 0]);
    // Half 0 (groups 0 / 1): the low nibble gains 16 through u1 = 1.
    bytes[48] = 0x21;
    bytes[16] = 0x01;
    let values =
        decode_gguf_tensor(&bytes, &tensor(13, &[Q5_K_VALUES], bytes.len())).expect("decode");
    assert_eq!(values.len(), Q5_K_VALUES);
    assert_eq!(&values[..3], &[14.0, -3.0, -3.0]);
    // Half 1 (groups 2 / 3) reads qs[32..] against the same qh bytes with
    // u1 = 4 and u2 = 8.
    bytes[48] = 0;
    bytes[16] = 0x0c;
    bytes[80] = 0x21;
    let values =
        decode_gguf_tensor(&bytes, &tensor(13, &[Q5_K_VALUES], bytes.len())).expect("decode");
    assert_eq!(&values[..3], &[-3.0, -3.0, -3.0]);
    assert_eq!(&values[64..67], &[14.0, -3.0, -3.0]);
    assert_eq!(&values[96..98], &[35.0, -1.0]);
    assert!(decode_gguf_tensor(&bytes, &tensor(13, &[31], bytes.len())).is_err());
    assert!(decode_gguf_tensor(&bytes, &tensor(13, &[Q5_K_VALUES], 175)).is_err());
}

#[test]
fn gguf_dequant_q6_k_matches_hand_computed_values() {
    // d = 1, every scale 1, quants zero: every value is -32.
    let mut bytes = [0_u8; Q6_K_BYTES];
    bytes[192..208].fill(1);
    bytes[208..].copy_from_slice(&0x3c00_u16.to_le_bytes());
    let values =
        decode_gguf_tensor(&bytes, &tensor(14, &[Q6_K_VALUES], bytes.len())).expect("decode");
    assert_eq!(values, vec![-32.0; Q6_K_VALUES]);
    // q1 and q2 of l = 0: 0x0F | (3 << 4) = 63 -> 31; q3 reads the high
    // nibble, 0. Each run of 32 lands in its own quarter of the chunk.
    bytes[0] = 0x0f;
    bytes[32] = 0x0f;
    bytes[128] = 0x0f;
    // chunk 1, q4 of l = 0: high nibble 1 | (2 << 4) = 33 -> 1, scale 2.
    bytes[64 + 32] = 0x10;
    bytes[128 + 32] = 0x80;
    bytes[192 + 8 + 6] = 2;
    let values =
        decode_gguf_tensor(&bytes, &tensor(14, &[Q6_K_VALUES], bytes.len())).expect("decode");
    assert_eq!(values[0], 31.0);
    assert_eq!(values[32], 31.0);
    assert_eq!(values[64], -32.0);
    assert_eq!(values[128 + 96], 2.0);
    assert!(decode_gguf_tensor(&bytes, &tensor(14, &[Q5_K_VALUES], 176)).is_err());
    bytes[208..].copy_from_slice(&0x7e00_u16.to_le_bytes());
    assert!(decode_gguf_tensor(&bytes, &tensor(14, &[Q6_K_VALUES], bytes.len())).is_err());
    // Scales are signed: 0xFF is -1 and flips every value.
    let mut bytes = [0_u8; Q6_K_BYTES];
    bytes[192..208].fill(0xff);
    bytes[208..].copy_from_slice(&0x3c00_u16.to_le_bytes());
    let values =
        decode_gguf_tensor(&bytes, &tensor(14, &[Q6_K_VALUES], bytes.len())).expect("decode");
    assert_eq!(values, vec![32.0; Q6_K_VALUES]);
}

#[test]
fn gguf_dequant_q8_0_matches_hand_computed_values() {
    let quants: Vec<i8> = (0..Q8_0_BLOCK_VALUES)
        .map(|i| i8::try_from(i % 5).expect("small") - 2)
        .collect();
    let bytes = q8_0_block(0x3800, &quants);
    let values =
        decode_gguf_tensor(&bytes, &tensor(8, &[Q8_0_BLOCK_VALUES], bytes.len())).expect("decode");
    let expected: Vec<f32> = (0..Q8_0_BLOCK_VALUES)
        .map(|i| match i % 5 {
            0 => -1.0,
            1 => -0.5,
            2 => 0.0,
            3 => 0.5,
            _ => 1.0,
        })
        .collect();
    assert_eq!(values, expected);
}

#[test]
fn gguf_dequant_q8_0_multiple_blocks_and_refusals() {
    let mut bytes = q8_0_block(0x3800, &[1_i8; Q8_0_BLOCK_VALUES]);
    bytes.extend(q8_0_block(0x4000, &[-1_i8; Q8_0_BLOCK_VALUES]));
    let values = decode_gguf_tensor(&bytes, &tensor(8, &[2, Q8_0_BLOCK_VALUES], bytes.len()))
        .expect("decode");
    assert_eq!(&values[..Q8_0_BLOCK_VALUES], &[0.5; Q8_0_BLOCK_VALUES]);
    assert_eq!(&values[Q8_0_BLOCK_VALUES..], &[-2.0; Q8_0_BLOCK_VALUES]);

    assert!(decode_gguf_tensor(&bytes, &tensor(8, &[31], bytes.len())).is_err());
    assert!(decode_gguf_tensor(&[0_u8; 33], &tensor(8, &[Q8_0_BLOCK_VALUES], 33)).is_err());
    // Real FP8->Q8_0 checkpoints carry non-finite scales; those blocks decode to zero.
    let nan = q8_0_block(0x7e00, &[1_i8; Q8_0_BLOCK_VALUES]);
    let values = decode_gguf_tensor(&nan, &tensor(8, &[Q8_0_BLOCK_VALUES], nan.len()))
        .expect("non-finite scale decodes as zero");
    assert_eq!(values, vec![0.0; Q8_0_BLOCK_VALUES]);
}

#[test]
fn gguf_dequant_q8_0_feeds_pooled_embedding_reference() {
    use crate::embedding_pool::{PoolMode, l2_normalize, pool_rows};

    let bytes = q8_0_block(0x4000, &[1_i8; Q8_0_BLOCK_VALUES]);
    let values =
        decode_gguf_tensor(&bytes, &tensor(8, &[Q8_0_BLOCK_VALUES], bytes.len())).expect("decode");
    let mut pooled = pool_rows(&values[..8], 2, 4, &[true, false], PoolMode::Last).expect("pool");
    assert_eq!(pooled, [2.0_f32; 4]);
    l2_normalize(&mut pooled).expect("normalize");
    assert_eq!(pooled, [0.5_f32; 4]);
}

#[test]
fn gguf_dequant_q4_k_scale_boundaries_and_nibble_order() {
    let scales = [
        0x40, 0x80, 0xc0, 0x41, 0x80, 0xc0, 0x40, 0x80, 0xa7, 0xb6, 0xc5, 0xd4,
    ];
    let bytes = block(0x3c00, 0x3c00, scales, 0x11);
    assert_eq!(half_bits_to_f32(0x3c00), 1.0);
    assert_eq!(scale_min(&scales, 4), (23, 42));
    let values = decode_gguf_tensor(&bytes, &tensor(12, &[256], bytes.len())).expect("decode");
    let expected = [0.0, 0.0, 0.0, 1.0, -19.0, -21.0, 25.0, -25.0]
        .into_iter()
        .flat_map(|value| std::iter::repeat_n(value, 32))
        .collect::<Vec<_>>();
    assert_eq!(values, expected);

    let unit_scales = [1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1];
    let bytes = block(0x3c00, 0, unit_scales, 0x21);
    let values = decode_gguf_tensor(&bytes, &tensor(12, &[8, 32], bytes.len())).expect("decode");
    let expected = [1.0, 2.0]
        .into_iter()
        .flat_map(|value| std::iter::repeat_n(value, 32))
        .cycle()
        .take(256)
        .collect::<Vec<_>>();
    assert_eq!(values, expected);
}

#[test]
#[allow(clippy::float_cmp)] // exact decoded block values
fn gguf_dequant_q4_k_signed_scales_and_multiple_blocks() {
    let scales = [2, 2, 2, 2, 3, 3, 3, 3, 0x32, 0x32, 0x32, 0x32];
    let bytes = block(0xb800, 0x3400, scales, 0xf0);
    let values = decode_gguf_tensor(&bytes, &tensor(12, &[256], bytes.len())).expect("decode");
    let expected = [-0.75, -15.75]
        .into_iter()
        .flat_map(|value| std::iter::repeat_n(value, 32))
        .cycle()
        .take(256)
        .collect::<Vec<_>>();
    assert_eq!(values, expected);

    let ones = block(0x3c00, 0, [1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1], 0xff);
    let minus_ones = block(
        0,
        0x3c00,
        [0, 0, 0, 0, 1, 1, 1, 1, 0x10, 0x10, 0x10, 0x10],
        0,
    );
    let mut bytes = Vec::from(ones);
    bytes.extend_from_slice(&minus_ones);
    let values = decode_gguf_tensor(&bytes, &tensor(12, &[512], bytes.len())).expect("decode");
    assert!(values[..256].iter().all(|&value| value == 15.0));
    assert!(values[256..].iter().all(|&value| value == -1.0));
}

#[test]
fn gguf_dequant_scalars_preserve_ieee_bits() {
    let f16 = [
        0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3c00, 0x7bff, 0x7c00, 0xfc00, 0x7e00,
    ];
    let bytes = f16
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
    let values = decode_gguf_tensor(&bytes, &tensor(1, &[f16.len()], bytes.len())).expect("f16");
    assert_eq!(
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [
            0x0000_0000,
            0x8000_0000,
            0x3380_0000,
            0x387f_c000,
            0x3880_0000,
            0x3f80_0000,
            0x477f_e000,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_0000,
        ]
    );

    let bf16 = [
        0x0000, 0x8000, 0x0001, 0x007f, 0x0080, 0x3f80, 0x7f7f, 0x7f80, 0xff80, 0x7fc0,
    ];
    let bytes = bf16
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
    let values = decode_gguf_tensor(&bytes, &tensor(30, &[bf16.len()], bytes.len())).expect("bf16");
    for (value, bits) in values.iter().zip(bf16) {
        assert_eq!(value.to_bits(), u32::from(bits) << 16);
    }

    let f32 = [1.0_f32, -0.0, f32::INFINITY, f32::NAN];
    let bytes = f32
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let values = decode_gguf_tensor(&bytes, &tensor(0, &[f32.len()], bytes.len())).expect("f32");
    assert_eq!(
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        f32.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    );
}

#[test]
fn gguf_dequant_rejects_malformed_metadata_and_payloads() {
    let valid = block(0x3c00, 0, [0; 12], 0);
    let cases = [
        (tensor(12, &[], 0), Vec::new(), "empty shape"),
        (tensor(12, &[0], 0), Vec::new(), "zero dimension"),
        (tensor(12, &[1], 0), Vec::new(), "not a multiple of 256"),
        (
            tensor(12, &[usize::MAX, 2], 0),
            Vec::new(),
            "element count overflow",
        ),
        // Q8_1 is outside the shared decoder's dtype set.
        (tensor(9, &[256], 144), vec![0; 144], "unsupported dtype 9"),
        (
            tensor(12, &[257], 288),
            vec![0; 288],
            "not a multiple of 256",
        ),
        (
            tensor(12, &[256], 144),
            valid[..143].to_vec(),
            "read 143 bytes",
        ),
        (
            tensor(12, &[256], 145),
            [valid.as_slice(), &[0]].concat(),
            "payload has 145 bytes",
        ),
        (
            tensor(12, &[256], 144),
            block(0x7c00, 0, [0; 12], 0).to_vec(),
            "non-finite Q4_K scale",
        ),
        (
            tensor(12, &[256], 144),
            block(0, 0xfc00, [0; 12], 0).to_vec(),
            "non-finite Q4_K scale",
        ),
    ];
    for (meta, bytes, needle) in cases {
        let error = decode_gguf_tensor(&bytes, &meta).expect_err(needle);
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains(needle), "{error}");
    }
}

#[test]
fn gguf_dequant_values_feed_cpu_dot_reference() {
    let bytes = block(0x3c00, 0, [1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1], 0x21);
    let weights = decode_gguf_tensor(&bytes, &tensor(12, &[256], bytes.len())).expect("decode");
    let rhs = (0..256)
        .map(|index| f32::from(u8::try_from(index % 7).expect("0..7")) * 0.25)
        .collect::<Vec<_>>();
    let actual = weights
        .iter()
        .zip(&rhs)
        .map(|(left, right)| left * right)
        .sum::<f32>();
    let expected = (0..256)
        .map(|index| {
            let quant = if (index / 32) % 2 == 0 { 1.0 } else { 2.0 };
            quant * f32::from(u8::try_from(index % 7).expect("0..7")) * 0.25
        })
        .sum::<f32>();
    assert_eq!(actual, expected);
}

#[test]
fn gguf_dequant_iq4_nl_matches_independent_table_decode() {
    // Independent reference: the fixed 16-entry table and the ggml layout
    // (low nibble of byte j is value j, high nibble is value j + 16), scale
    // d = 0.5.
    const TABLE: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    let mut bytes = [0_u8; IQ4_NL_BYTES];
    bytes[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
    for (index, byte) in bytes[2..].iter_mut().enumerate() {
        let low = u8::try_from(index).expect("16 nibbles");
        let high = u8::try_from(15 - index).expect("16 nibbles");
        *byte = low | (high << 4);
    }
    let mut expected = [0.0_f32; IQ4_NL_VALUES];
    for index in 0..16 {
        expected[index] = f32::from(TABLE[index]) * 0.5;
        expected[index + 16] = f32::from(TABLE[15 - index]) * 0.5;
    }
    let values =
        decode_gguf_tensor(&bytes, &tensor(20, &[IQ4_NL_VALUES], bytes.len())).expect("decode");
    assert_eq!(values, expected);
    let mut row = [0.0_f32; IQ4_NL_VALUES];
    decode_gguf_row(20, &bytes, &mut row).expect("row decode");
    assert_eq!(row, expected);
    // Every other dtype is a named error, never a silent fallback.
    assert!(decode_gguf_row(8, &bytes, &mut row).is_err());
    assert!(decode_gguf_row(20, &bytes, &mut row[..16]).is_err());
    // A non-finite scale is rejected by both paths.
    bytes[..2].copy_from_slice(&0x7e00_u16.to_le_bytes());
    assert!(decode_gguf_tensor(&bytes, &tensor(20, &[IQ4_NL_VALUES], bytes.len())).is_err());
    assert!(decode_gguf_row(20, &bytes, &mut row).is_err());
}

#[test]
fn gguf_dequant_q4_1_matches_hand_computed_values() {
    // Independent reference: d = 0.5, m = -1 and qs[j] = j | ((15 - j) << 4),
    // so value j is j * d + m and value j + 16 is (15 - j) * d + m.
    let mut bytes = [0_u8; Q4_1_BYTES];
    bytes[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
    bytes[2..4].copy_from_slice(&0xBC00_u16.to_le_bytes());
    for (index, byte) in bytes[4..].iter_mut().enumerate() {
        let low = u8::try_from(index).expect("16 nibbles");
        let high = u8::try_from(15 - index).expect("16 nibbles");
        *byte = low | (high << 4);
    }
    let mut expected = [0.0_f32; Q4_1_VALUES];
    for index in 0..16 {
        expected[index] = f32::from(u8::try_from(index).expect("nibble")) * 0.5 - 1.0;
        expected[index + 16] = f32::from(u8::try_from(15 - index).expect("nibble")) * 0.5 - 1.0;
    }
    let values =
        decode_gguf_tensor(&bytes, &tensor(3, &[Q4_1_VALUES], bytes.len())).expect("q4_1 decode");
    assert_eq!(values, expected);
    let mut row = [0.0_f32; Q4_1_VALUES];
    decode_gguf_row(3, &bytes, &mut row).expect("q4_1 row decode");
    assert_eq!(row, expected);
    // A non-finite min is rejected by both paths.
    bytes[2..4].copy_from_slice(&0x7e00_u16.to_le_bytes());
    assert!(decode_gguf_tensor(&bytes, &tensor(3, &[Q4_1_VALUES], bytes.len())).is_err());
    assert!(decode_gguf_row(3, &bytes, &mut row).is_err());
}

/// Shared strictness checks for one legacy low-bit dtype: a truncated
/// payload, a payload padded past the block count and a row shorter than
/// one block are named errors.
fn assert_lowbit_rejections(dtype: u32, bytes: &[u8], values_per_block: usize) {
    let shape = [values_per_block];
    assert!(
        decode_gguf_tensor(
            &bytes[..bytes.len() - 1],
            &tensor(dtype, &shape, bytes.len())
        )
        .is_err()
    );
    let mut padded = bytes.to_vec();
    padded.push(0);
    assert!(decode_gguf_tensor(&padded, &tensor(dtype, &shape, padded.len())).is_err());
    let mut row = vec![0.0_f32; values_per_block];
    assert!(decode_gguf_row(dtype, bytes, &mut row[..values_per_block - 1]).is_err());
}

#[test]
fn gguf_dequant_q4_0_matches_hand_computed_values() {
    // Independent reference: d = 0.5 and qs[j] = j | ((15 - j) << 4), so
    // value j is (j - 8) * d and value j + 16 is (15 - j - 8) * d.
    let mut bytes = [0_u8; Q4_0_BYTES];
    bytes[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
    for (index, byte) in bytes[2..].iter_mut().enumerate() {
        let low = u8::try_from(index).expect("16 nibbles");
        let high = u8::try_from(15 - index).expect("16 nibbles");
        *byte = low | (high << 4);
    }
    let mut expected = [0.0_f32; Q4_0_VALUES];
    for index in 0..16 {
        let low = f32::from(u8::try_from(index).expect("nibble"));
        let high = f32::from(u8::try_from(15 - index).expect("nibble"));
        expected[index] = (low - 8.0) * 0.5;
        expected[index + 16] = (high - 8.0) * 0.5;
    }
    let values =
        decode_gguf_tensor(&bytes, &tensor(2, &[Q4_0_VALUES], bytes.len())).expect("q4_0 decode");
    assert_eq!(values, expected);
    let mut row = [0.0_f32; Q4_0_VALUES];
    decode_gguf_row(2, &bytes, &mut row).expect("q4_0 row decode");
    assert_eq!(row, expected);
    assert_lowbit_rejections(2, &bytes, Q4_0_VALUES);
    // A non-finite scale is rejected by both paths.
    bytes[..2].copy_from_slice(&0x7e00_u16.to_le_bytes());
    assert!(decode_gguf_tensor(&bytes, &tensor(2, &[Q4_0_VALUES], bytes.len())).is_err());
    assert!(decode_gguf_row(2, &bytes, &mut row).is_err());
}

#[test]
fn gguf_dequant_q5_0_matches_hand_computed_values() {
    // Independent reference: d = 0.5 and qh = 0x0000ffff sets the 5th bit of
    // every low-nibble value but no high-nibble value; qs[j] = j | ((15 - j) << 4).
    let mut bytes = [0_u8; Q5_0_BYTES];
    bytes[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
    bytes[2..6].copy_from_slice(&0x0000_ffff_u32.to_le_bytes());
    for (index, byte) in bytes[6..].iter_mut().enumerate() {
        let low = u8::try_from(index).expect("16 nibbles");
        let high = u8::try_from(15 - index).expect("16 nibbles");
        *byte = low | (high << 4);
    }
    let mut expected = [0.0_f32; Q5_0_VALUES];
    for index in 0..16 {
        let low = f32::from(u8::try_from(index).expect("nibble"));
        let high = f32::from(u8::try_from(15 - index).expect("nibble"));
        // The 5th bit makes the low quant j + 16 before the -16 offset.
        expected[index] = low * 0.5;
        expected[index + 16] = (high - 16.0) * 0.5;
    }
    let values =
        decode_gguf_tensor(&bytes, &tensor(6, &[Q5_0_VALUES], bytes.len())).expect("q5_0 decode");
    assert_eq!(values, expected);
    // 0 rather than -8 proves the 5th bit was added before the -16 offset.
    assert_eq!(values[0], 0.0);
    assert_eq!(values[16], -0.5);
    let mut row = [0.0_f32; Q5_0_VALUES];
    decode_gguf_row(6, &bytes, &mut row).expect("q5_0 row decode");
    assert_eq!(row, expected);
    assert_lowbit_rejections(6, &bytes, Q5_0_VALUES);
    bytes[..2].copy_from_slice(&0x7e00_u16.to_le_bytes());
    assert!(decode_gguf_tensor(&bytes, &tensor(6, &[Q5_0_VALUES], bytes.len())).is_err());
    assert!(decode_gguf_row(6, &bytes, &mut row).is_err());
}

#[test]
fn gguf_dequant_q5_1_matches_hand_computed_values() {
    // Independent reference: d = 0.5, m = -1 and qh = 0x0000ffff as for Q5_0.
    let mut bytes = [0_u8; Q5_1_BYTES];
    bytes[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
    bytes[2..4].copy_from_slice(&0xbc00_u16.to_le_bytes());
    bytes[4..8].copy_from_slice(&0x0000_ffff_u32.to_le_bytes());
    for (index, byte) in bytes[8..].iter_mut().enumerate() {
        let low = u8::try_from(index).expect("16 nibbles");
        let high = u8::try_from(15 - index).expect("16 nibbles");
        *byte = low | (high << 4);
    }
    let mut expected = [0.0_f32; Q5_1_VALUES];
    for index in 0..16 {
        let low = f32::from(u8::try_from(index).expect("nibble"));
        let high = f32::from(u8::try_from(15 - index).expect("nibble"));
        expected[index] = f32::midpoint(low, 16.0) - 1.0;
        expected[index + 16] = high * 0.5 - 1.0;
    }
    let values =
        decode_gguf_tensor(&bytes, &tensor(7, &[Q5_1_VALUES], bytes.len())).expect("q5_1 decode");
    assert_eq!(values, expected);
    let mut row = [0.0_f32; Q5_1_VALUES];
    decode_gguf_row(7, &bytes, &mut row).expect("q5_1 row decode");
    assert_eq!(row, expected);
    assert_lowbit_rejections(7, &bytes, Q5_1_VALUES);
    // A non-finite min is rejected by both paths.
    bytes[2..4].copy_from_slice(&0x7e00_u16.to_le_bytes());
    assert!(decode_gguf_tensor(&bytes, &tensor(7, &[Q5_1_VALUES], bytes.len())).is_err());
    assert!(decode_gguf_row(7, &bytes, &mut row).is_err());
}

#[test]
fn gguf_dequant_rows_match_tensor_decode_for_legacy_lowbit() {
    let mut q4_0 = [0_u8; Q4_0_BYTES];
    q4_0[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
    q4_0[2..].fill(0x21);
    let mut q5_0 = [0_u8; Q5_0_BYTES];
    q5_0[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
    q5_0[2..6].copy_from_slice(&0x0000_ffff_u32.to_le_bytes());
    q5_0[6..].fill(0x21);
    let mut q5_1 = [0_u8; Q5_1_BYTES];
    q5_1[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
    q5_1[2..4].copy_from_slice(&0xbc00_u16.to_le_bytes());
    q5_1[4..8].copy_from_slice(&0x0000_ffff_u32.to_le_bytes());
    q5_1[8..].fill(0x21);
    for (dtype, block) in [
        (2, q4_0.as_slice()),
        (6, q5_0.as_slice()),
        (7, q5_1.as_slice()),
    ] {
        let bytes = [block, block].concat();
        let (values_per_block, bytes_per_block) = row_block(dtype).expect("row-supported");
        assert_eq!(bytes_per_block, block.len());
        let elements = bytes.len() / bytes_per_block * values_per_block;
        let expected =
            decode_gguf_tensor(&bytes, &tensor(dtype, &[2, values_per_block], bytes.len()))
                .expect("tensor decode");
        assert_eq!(expected.len(), elements);
        let mut row = vec![0.0_f32; elements];
        decode_gguf_row(dtype, &bytes, &mut row).expect("row decode");
        assert_eq!(row, expected, "dtype {dtype}");
    }
}
#[test]
fn gguf_dequant_iq4_xs_matches_independent_scale_decode() {
    // Independent reference: d = 1; scales_h sets the two-bit pair of every
    // sub-block to 2, so with scales_l giving sub-block lows 0..7 the scale of
    // sub-block ib is d * (32 + ib - 32) = ib; qs[j] = j | ((15 - j) << 4) feeds
    // the shared 16-entry table: value j is scale * TABLE[j] and value j + 16
    // is scale * TABLE[15 - j].
    const TABLE: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    let mut bytes = [0_u8; IQ4_XS_BYTES];
    bytes[..2].copy_from_slice(&0x3C00_u16.to_le_bytes());
    bytes[2..4].copy_from_slice(&0xAAAA_u16.to_le_bytes());
    bytes[4..8].copy_from_slice(&[0x10, 0x32, 0x54, 0x76]);
    for (index, byte) in bytes[8..].iter_mut().enumerate() {
        let low = u8::try_from(index % 16).expect("nibble");
        let high = u8::try_from(15 - index % 16).expect("nibble");
        *byte = low | (high << 4);
    }
    let mut expected = [0.0_f32; IQ4_XS_VALUES];
    for ib in 0..8 {
        let scale = f32::from(u8::try_from(ib).expect("sub-block"));
        for j in 0..16 {
            expected[ib * 32 + j] = scale * f32::from(TABLE[j]);
            expected[ib * 32 + j + 16] = scale * f32::from(TABLE[15 - j]);
        }
    }
    let values = decode_gguf_tensor(&bytes, &tensor(23, &[IQ4_XS_VALUES], bytes.len()))
        .expect("iq4_xs decode");
    assert_eq!(values, expected);
    let mut row = [0.0_f32; IQ4_XS_VALUES];
    decode_gguf_row(23, &bytes, &mut row).expect("iq4_xs row decode");
    assert_eq!(row, expected);
    // A non-finite scale and a truncated row are named errors.
    bytes[..2].copy_from_slice(&0x7e00_u16.to_le_bytes());
    assert!(decode_gguf_tensor(&bytes, &tensor(23, &[IQ4_XS_VALUES], bytes.len())).is_err());
    assert!(decode_gguf_row(23, &bytes, &mut row).is_err());
    bytes[..2].copy_from_slice(&0x3C00_u16.to_le_bytes());
    assert!(decode_gguf_row(23, &bytes, &mut row[..32]).is_err());
}

#[test]
fn gguf_dequant_rows_match_tensor_decode_for_k_quants() {
    let q8_0 = q8_0_block(0x3800, &[1_i8; Q8_0_BLOCK_VALUES]);
    let q4_k = block(
        0xb800,
        0x3400,
        [2, 2, 2, 2, 3, 3, 3, 3, 0x32, 0x32, 0x32, 0x32],
        0xf0,
    )
    .to_vec();
    let mut q5_k = [0_u8; Q5_K_BYTES];
    q5_k[..4].copy_from_slice(&0x3c00_u16.to_le_bytes().repeat(2));
    q5_k[4..16].copy_from_slice(&[1, 0, 1, 2, 3, 0, 3, 1, 0, 0, 0, 0]);
    q5_k[48] = 0x21;
    q5_k[16] = 0x01;
    let mut q6_k = [0_u8; Q6_K_BYTES];
    q6_k[192..208].fill(1);
    q6_k[208..].copy_from_slice(&0x3c00_u16.to_le_bytes());
    q6_k[0] = 0x0f;
    for (dtype, bytes) in [
        (8, q8_0.as_slice()),
        (12, q4_k.as_slice()),
        (13, q5_k.as_slice()),
        (14, q6_k.as_slice()),
    ] {
        let (values_per_block, bytes_per_block) = row_block(dtype).expect("row-supported");
        let elements = bytes.len() / bytes_per_block * values_per_block;
        let expected = decode_gguf_tensor(bytes, &tensor(dtype, &[elements], bytes.len()))
            .expect("tensor decode");
        let mut row = vec![0.0_f32; elements];
        decode_gguf_row(dtype, bytes, &mut row).expect("row decode");
        assert_eq!(row, expected, "dtype {dtype}");
        // Truncated payload and a row shorter than one block are named errors.
        assert!(decode_gguf_row(dtype, &bytes[..bytes.len() - 1], &mut row).is_err());
        assert!(decode_gguf_row(dtype, bytes, &mut row[..values_per_block - 1]).is_err());
    }
    assert_eq!(row_block(2), Some((Q4_0_VALUES, Q4_0_BYTES)));
    assert_eq!(row_block(9), None);
}

#[test]
fn gguf_dequant_q2_k_matches_independent_layout_decode() {
    // Independent reference from `block_q2_K` (ggml-common.h): scales[16],
    // qs[64], d (F16), dmin (F16). Group `g` covers 16 values starting at
    // (g / 8) * 128 + (g % 8) * 16; its 2-bit quants are bits
    // 2 * ((g % 8) / 2) of qs[(g / 8) * 32 + (g % 2) * 16 + l], and the byte
    // scales[g] splits into a 4-bit scale (low) and min (high), so the value
    // is d * scale * q - dmin * min.
    let mut bytes = [0_u8; Q2_K_BYTES];
    bytes[80..82].copy_from_slice(&0x3C00_u16.to_le_bytes()); // d = 1
    bytes[82..84].copy_from_slice(&0x3800_u16.to_le_bytes()); // dmin = 0.5
    for (index, scale) in bytes[..16].iter_mut().enumerate() {
        let index = u8::try_from(index).expect("16 scales");
        *scale = (index << 4) | (15 - index);
    }
    for (index, quant) in bytes[16..80].iter_mut().enumerate() {
        *quant = u8::try_from(index).expect("64 quants");
    }
    let mut expected = Vec::new();
    for group in 0..16 {
        let scale = bytes[group];
        let dl = f32::from(scale & 0xF);
        let ml = 0.5 * f32::from(scale >> 4);
        let shift = 2 * ((group % 8) / 2);
        for l in 0..16 {
            let quant = (bytes[16 + (group / 8) * 32 + (group % 2) * 16 + l] >> shift) & 3;
            expected.push(dl * f32::from(quant) - ml);
        }
    }
    let values =
        decode_gguf_tensor(&bytes, &tensor(10, &[Q2_K_VALUES], bytes.len())).expect("q2_k decode");
    assert_eq!(values, expected);
    // Spot pins by hand: group 0 is scale 15 / min 0 with q = l & 3, group 1
    // is scale 14 / min 1 with q = (16 + l) & 3.
    assert_eq!(&values[..4], &[0.0, 15.0, 30.0, 45.0]);
    assert_eq!(&values[16..20], &[-0.5, 13.5, 27.5, 41.5]);
    let mut row = [0.0_f32; Q2_K_VALUES];
    decode_gguf_row(10, &bytes, &mut row).expect("q2_k row decode");
    assert_eq!(row.as_slice(), expected.as_slice());
    assert_lowbit_rejections(10, &bytes, Q2_K_VALUES);
    // A non-finite d or dmin is rejected by both paths.
    bytes[80..82].copy_from_slice(&0x7e00_u16.to_le_bytes());
    assert!(decode_gguf_tensor(&bytes, &tensor(10, &[Q2_K_VALUES], bytes.len())).is_err());
    assert!(decode_gguf_row(10, &bytes, &mut row).is_err());
    bytes[80..82].copy_from_slice(&0x3C00_u16.to_le_bytes());
    bytes[82..84].copy_from_slice(&0x7e00_u16.to_le_bytes());
    assert!(decode_gguf_tensor(&bytes, &tensor(10, &[Q2_K_VALUES], bytes.len())).is_err());
    assert!(decode_gguf_row(10, &bytes, &mut row).is_err());
}

#[test]
fn gguf_dequant_q3_k_unpacks_six_bit_scales() {
    // Twelve scale bytes: b0..b7 hold the low nibbles, and byte 8 + k holds
    // the two high bits of scales k, 4 + k, 8 + k and 12 + k as bit pairs
    // 0-1, 2-3, 4-5 and 6-7. For example b8 = 0xE4 contributes high pairs
    // 0, 1, 2, 3 to scales 0, 4, 8 and 12.
    let bytes = [
        0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE, 0xE4, 0x1B, 0x27, 0x3C,
    ];
    assert_eq!(
        q3_k_scales(&bytes),
        [0, 50, 52, 6, 24, 42, 28, 62, 33, 19, 37, 55, 57, 11, 13, 15]
    );
}

#[test]
fn gguf_dequant_q3_k_matches_independent_layout_decode() {
    // Independent reference from `block_q3_K` (ggml-common.h): hmask[32],
    // qs[64], scales[12], d (F16). Group `g` covers 16 values starting at
    // (g / 8) * 128 + (g % 8) * 16; its 2-bit low quants are bits
    // 2 * ((g % 8) / 2) of qs[(g / 8) * 32 + (g % 2) * 16 + l], and bit
    // (g / 8) * 4 + (g % 8) / 2 of hmask[(g % 2) * 16 + l] is the third bit
    // (set: low, clear: low - 4). The signed six-bit scale comes from
    // q3_k_scales and is biased by 32; d = 1.
    let mut bytes = [0_u8; Q3_K_BYTES];
    bytes[96..108].copy_from_slice(&[
        0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE, 0xE4, 0x1B, 0x27, 0x3C,
    ]);
    bytes[108..110].copy_from_slice(&0x3C00_u16.to_le_bytes());
    for (index, high) in bytes[..32].iter_mut().enumerate() {
        *high = (u8::try_from(index).expect("32 mask bytes") * 7) ^ 0x55;
    }
    for (index, quant) in bytes[32..96].iter_mut().enumerate() {
        *quant = u8::try_from(index)
            .expect("64 quants")
            .wrapping_mul(5)
            .wrapping_add(3);
    }
    let scales = q3_k_scales(&bytes[96..108]);
    let mut expected = Vec::new();
    for group in 0..16 {
        let dl = f32::from(scales[group]) - 32.0;
        let shift = 2 * ((group % 8) / 2);
        let mask = 1_u8 << ((group / 8) * 4 + (group % 8) / 2);
        for l in 0..16 {
            let low = (bytes[32 + (group / 8) * 32 + (group % 2) * 16 + l] >> shift) & 3;
            let high = if bytes[(group % 2) * 16 + l] & mask != 0 {
                0.0
            } else {
                4.0
            };
            expected.push(dl * (f32::from(low) - high));
        }
    }
    let values =
        decode_gguf_tensor(&bytes, &tensor(11, &[Q3_K_VALUES], bytes.len())).expect("q3_k decode");
    assert_eq!(values, expected);
    // Spot pins by hand: scale 0 is -32; hmask bits 1, 0, 1 make the high
    // adjustment 0, 4, 0 for low quants 3, 0, 1.
    assert_eq!(&values[..3], &[-96.0, 128.0, -32.0]);
    let mut row = [0.0_f32; Q3_K_VALUES];
    decode_gguf_row(11, &bytes, &mut row).expect("q3_k row decode");
    assert_eq!(row.as_slice(), expected.as_slice());
    assert_lowbit_rejections(11, &bytes, Q3_K_VALUES);
    // A non-finite d is rejected by both paths.
    bytes[108..110].copy_from_slice(&0x7e00_u16.to_le_bytes());
    assert!(decode_gguf_tensor(&bytes, &tensor(11, &[Q3_K_VALUES], bytes.len())).is_err());
    assert!(decode_gguf_row(11, &bytes, &mut row).is_err());
}

#[test]
fn gguf_dequant_rows_match_tensor_decode_for_q2_k_q3_k() {
    let mut q2_k_a = [0_u8; Q2_K_BYTES];
    q2_k_a[80..82].copy_from_slice(&0x3C00_u16.to_le_bytes());
    q2_k_a[82..84].copy_from_slice(&0x3800_u16.to_le_bytes());
    q2_k_a[..16].fill(0x21);
    q2_k_a[16..80].fill(0x1B);
    let mut q2_k_b = [0_u8; Q2_K_BYTES];
    q2_k_b[80..82].copy_from_slice(&0x3400_u16.to_le_bytes());
    q2_k_b[82..84].copy_from_slice(&0x3000_u16.to_le_bytes());
    q2_k_b[..16].fill(0xC3);
    q2_k_b[16..80].fill(0xE4);
    let mut q3_k_a = [0_u8; Q3_K_BYTES];
    q3_k_a[..32].fill(0x55);
    q3_k_a[32..96].fill(0x1B);
    q3_k_a[96..108].fill(0x24);
    q3_k_a[108..].copy_from_slice(&0x3C00_u16.to_le_bytes());
    let mut q3_k_b = [0_u8; Q3_K_BYTES];
    q3_k_b[..32].fill(0xAA);
    q3_k_b[32..96].fill(0xE4);
    q3_k_b[96..108].fill(0x8D);
    q3_k_b[108..].copy_from_slice(&0x3400_u16.to_le_bytes());
    for (dtype, first, second) in [
        (10, q2_k_a.as_slice(), q2_k_b.as_slice()),
        (11, q3_k_a.as_slice(), q3_k_b.as_slice()),
    ] {
        let bytes = [first, second].concat();
        let (values_per_block, bytes_per_block) = row_block(dtype).expect("row-supported");
        assert_eq!(bytes_per_block, first.len());
        let elements = bytes.len() / bytes_per_block * values_per_block;
        let expected =
            decode_gguf_tensor(&bytes, &tensor(dtype, &[2, values_per_block], bytes.len()))
                .expect("tensor decode");
        assert_eq!(expected.len(), elements);
        let mut row = vec![0.0_f32; elements];
        decode_gguf_row(dtype, &bytes, &mut row).expect("row decode");
        assert_eq!(row, expected, "dtype {dtype}");
    }
    assert_eq!(row_block(10), Some((Q2_K_VALUES, Q2_K_BYTES)));
    assert_eq!(row_block(11), Some((Q3_K_VALUES, Q3_K_BYTES)));
}

#[test]
fn gguf_dequant_mxfp4_matches_hand_computed_values() {
    // Independent reference: dequantize_row_mxfp4 (ggml-quants.c of
    // llama-cpp-sys-4 0.12.0) multiplies kvalues_fp4 by the E8M0 half scale.
    // e = 127 decodes to 2^(127 - 128) = 0.5 and kvalues_fp4 holds the E2M1
    // magnitudes doubled: 0, 1, 2, 3, 4, 6, 8, 12 then their negatives.
    // qs[j] = j | ((15 - j) << 4), so value j is kvalues[j] * 0.5 and value
    // j + 16 is kvalues[15 - j] * 0.5.
    let table = [
        0.0_f32, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
    ];
    let mut bytes = [0_u8; MXFP4_BYTES];
    bytes[0] = 127;
    for (index, byte) in bytes[1..].iter_mut().enumerate() {
        let low = u8::try_from(index).expect("16 nibbles");
        let high = u8::try_from(15 - index).expect("16 nibbles");
        *byte = low | (high << 4);
    }
    let mut expected = [0.0_f32; MXFP4_VALUES];
    for index in 0..16 {
        expected[index] = table[index] * 0.5;
        expected[index + 16] = table[15 - index] * 0.5;
    }
    let values = decode_gguf_tensor(&bytes, &tensor(39, &[MXFP4_VALUES], bytes.len()))
        .expect("mxfp4 decode");
    assert_eq!(values, expected);
    let mut row = [0.0_f32; MXFP4_VALUES];
    decode_gguf_row(39, &bytes, &mut row).expect("mxfp4 row decode");
    assert_eq!(row, expected);
    assert_lowbit_rejections(39, &bytes, MXFP4_VALUES);
}

#[test]
fn gguf_dequant_iq2_xs_matches_hand_computed_values() {
    // Independent reference: dequantize_row_iq2_xs. d = 0.5 and every scale
    // byte is 0x01, so the first 16 values of a group use
    // 0.5 * (0.5 + 1) * 0.25 = 0.1875 and the rest 0.5 * 0.5 * 0.25 = 0.0625.
    // Every qs word is 0x0201: grid index 0x0201 & 511 = 1 gives iq2xs_grid[1]
    // bytes [43, 8, 8, 8, 8, 8, 8, 8] and signs index 0x0201 >> 9 = 1 gives
    // ksigns_iq2xs[1] = 129, flipping j = 0 and j = 7.
    let mut bytes = [0_u8; IQ2_XS_BYTES];
    bytes[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
    for offset in (2..66).step_by(2) {
        bytes[offset..offset + 2].copy_from_slice(&0x0201_u16.to_le_bytes());
    }
    bytes[66..].fill(0x01);
    let magnitudes = [43.0_f32, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0];
    let mut expected = [0.0_f32; IQ2_XS_VALUES];
    for ib32 in 0..8 {
        for l in 0..4 {
            let db = if l < 2 { 0.1875 } else { 0.0625 };
            for j in 0..8 {
                let sign = if j == 0 || j == 7 { -1.0 } else { 1.0 };
                expected[32 * ib32 + 8 * l + j] = db * magnitudes[j] * sign;
            }
        }
    }
    let values = decode_gguf_tensor(&bytes, &tensor(17, &[IQ2_XS_VALUES], bytes.len()))
        .expect("iq2_xs decode");
    assert_eq!(values, expected);
    let mut row = [0.0_f32; IQ2_XS_VALUES];
    decode_gguf_row(17, &bytes, &mut row).expect("iq2_xs row decode");
    assert_eq!(row, expected);
    assert_lowbit_rejections(17, &bytes, IQ2_XS_VALUES);
    // A non-finite scale is rejected by both paths.
    bytes[..2].copy_from_slice(&0x7e00_u16.to_le_bytes());
    assert!(decode_gguf_tensor(&bytes, &tensor(17, &[IQ2_XS_VALUES], bytes.len())).is_err());
    assert!(decode_gguf_row(17, &bytes, &mut row).is_err());
}

#[test]
fn gguf_dequant_iq3_xxs_matches_hand_computed_values() {
    // Independent reference: dequantize_row_iq3_xxs. d = 0.5 and every aux
    // word is 0x1000_0001: scale nibble 1 gives db = 0.5 * (0.5 + 1) * 0.5 =
    // 0.375, the l = 0 signs byte is ksigns_iq2xs[1] = 129 (flips j = 0 and
    // j = 7) and l > 0 has no flips. Index pair (0, 1) reads
    // iq3xxs_grid[0] = 0x04040404 -> [4, 4, 4, 4] and
    // iq3xxs_grid[1] = 0x04040414 -> [20, 4, 4, 4].
    let mut bytes = [0_u8; IQ3_XXS_BYTES];
    bytes[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
    for ib32 in 0..8 {
        for l in 0..4 {
            bytes[2 + 8 * ib32 + 2 * l] = 0;
            bytes[2 + 8 * ib32 + 2 * l + 1] = 1;
        }
        let offset = 66 + 4 * ib32;
        bytes[offset..offset + 4].copy_from_slice(&0x1000_0001_u32.to_le_bytes());
    }
    let grid1 = [4.0_f32, 4.0, 4.0, 4.0];
    let grid2 = [20.0_f32, 4.0, 4.0, 4.0];
    let mut expected = [0.0_f32; IQ3_XXS_VALUES];
    for ib32 in 0..8 {
        for l in 0..4 {
            for j in 0..4 {
                let sign1 = if l == 0 && j == 0 { -1.0 } else { 1.0 };
                let sign2 = if l == 0 && j == 3 { -1.0 } else { 1.0 };
                expected[32 * ib32 + 8 * l + j] = 0.375 * grid1[j] * sign1;
                expected[32 * ib32 + 8 * l + j + 4] = 0.375 * grid2[j] * sign2;
            }
        }
    }
    let values = decode_gguf_tensor(&bytes, &tensor(18, &[IQ3_XXS_VALUES], bytes.len()))
        .expect("iq3_xxs decode");
    assert_eq!(values, expected);
    let mut row = [0.0_f32; IQ3_XXS_VALUES];
    decode_gguf_row(18, &bytes, &mut row).expect("iq3_xxs row decode");
    assert_eq!(row, expected);
    assert_lowbit_rejections(18, &bytes, IQ3_XXS_VALUES);
    bytes[..2].copy_from_slice(&0x7e00_u16.to_le_bytes());
    assert!(decode_gguf_tensor(&bytes, &tensor(18, &[IQ3_XXS_VALUES], bytes.len())).is_err());
    assert!(decode_gguf_row(18, &bytes, &mut row).is_err());
}

#[test]
fn gguf_dequant_rows_match_tensor_decode_for_mxfp4_and_iq() {
    let mut mxfp4 = [0_u8; MXFP4_BYTES];
    mxfp4[0] = 126;
    mxfp4[1..].fill(0x5a);
    let mut iq2_xs = [0_u8; IQ2_XS_BYTES];
    iq2_xs[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
    iq2_xs[2..66].fill(0x21);
    iq2_xs[66..].fill(0x32);
    let mut iq3_xxs = [0_u8; IQ3_XXS_BYTES];
    iq3_xxs[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
    iq3_xxs[2..].fill(0x47);
    for (dtype, block) in [
        (39, mxfp4.as_slice()),
        (17, iq2_xs.as_slice()),
        (18, iq3_xxs.as_slice()),
    ] {
        let bytes = [block, block].concat();
        let (values_per_block, bytes_per_block) = row_block(dtype).expect("row-supported");
        assert_eq!(bytes_per_block, block.len());
        let elements = bytes.len() / bytes_per_block * values_per_block;
        let expected =
            decode_gguf_tensor(&bytes, &tensor(dtype, &[2, values_per_block], bytes.len()))
                .expect("tensor decode");
        assert_eq!(expected.len(), elements);
        let mut row = vec![0.0_f32; elements];
        decode_gguf_row(dtype, &bytes, &mut row).expect("row decode");
        assert_eq!(row, expected, "dtype {dtype}");
    }
    // The next IQ codebook format stays unadmitted until its own lane.
    assert_eq!(row_block(16), None);
}

#[test]
fn gguf_dequant_nvfp4_matches_vendor_scale_and_e2m1_table() {
    // Four UE4M3 sub-block scales (0x38 = 0.5) + 32 packed E2M1 nibbles.
    let mut block = [0_u8; 36];
    block[..4].fill(0x38);
    block[4..].fill(0x12); // low nibble 2 -> 2 * 0.5 = 1.0; high nibble 1 -> 0.5 (second half)
    let bytes = [block, block].concat();
    let decoded = decode_gguf_tensor(&bytes, &tensor(40, &[2, 64], bytes.len()))
        .expect("nvfp4 tensor decode");
    assert_eq!(decoded.len(), 128);
    assert_eq!(decoded[0], 1.0);
    assert_eq!(decoded[8], 0.5);
    assert_eq!(decoded[16], 1.0); // UE4M3 scale applies to each 16-value sub-block
    assert_eq!(row_block(40), Some((64, 36)));
    let mut row = [0.0_f32; 64];
    decode_gguf_row(40, &block, &mut row).expect("nvfp4 row decode");
    assert_eq!(&row[..16], &decoded[..16]);
    // NaN scale (0x7F) decodes to zero; 0x00 also decodes to zero.
    let mut zero = block;
    zero[0] = 0x7F;
    zero[1] = 0x00;
    let zero_decoded =
        decode_gguf_tensor(&zero, &tensor(40, &[64], zero.len())).expect("nvfp4 zero scales");
    assert!(zero_decoded[..16].iter().all(|&value| value == 0.0));
    assert!(zero_decoded[16..32].iter().all(|&value| value == 0.0));
}
