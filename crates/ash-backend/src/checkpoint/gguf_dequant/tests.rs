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
    let mut bytes = Vec::with_capacity(Q8_0_BYTES);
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
    let quants: Vec<i8> = (0..Q8_0_VALUES)
        .map(|i| i8::try_from(i % 5).expect("small") - 2)
        .collect();
    let bytes = q8_0_block(0x3800, &quants);
    let values =
        decode_gguf_tensor(&bytes, &tensor(8, &[Q8_0_VALUES], bytes.len())).expect("decode");
    let expected: Vec<f32> = (0..Q8_0_VALUES)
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
    let mut bytes = q8_0_block(0x3800, &[1_i8; Q8_0_VALUES]);
    bytes.extend(q8_0_block(0x4000, &[-1_i8; Q8_0_VALUES]));
    let values =
        decode_gguf_tensor(&bytes, &tensor(8, &[2, Q8_0_VALUES], bytes.len())).expect("decode");
    assert_eq!(&values[..Q8_0_VALUES], &[0.5; Q8_0_VALUES]);
    assert_eq!(&values[Q8_0_VALUES..], &[-2.0; Q8_0_VALUES]);

    assert!(decode_gguf_tensor(&bytes, &tensor(8, &[31], bytes.len())).is_err());
    assert!(decode_gguf_tensor(&[0_u8; 33], &tensor(8, &[Q8_0_VALUES], 33)).is_err());
    let nan = q8_0_block(0x7e00, &[1_i8; Q8_0_VALUES]);
    let error = decode_gguf_tensor(&nan, &tensor(8, &[Q8_0_VALUES], nan.len()))
        .expect_err("non-finite scale")
        .to_string();
    assert!(error.contains("non-finite"), "{error}");
}

#[test]
fn gguf_dequant_q8_0_feeds_pooled_embedding_reference() {
    use crate::embedding_pool::{PoolMode, l2_normalize, pool_rows};

    let bytes = q8_0_block(0x4000, &[1_i8; Q8_0_VALUES]);
    let values =
        decode_gguf_tensor(&bytes, &tensor(8, &[Q8_0_VALUES], bytes.len())).expect("decode");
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
        // Q4_0 is outside the shared decoder's dtype set.
        (tensor(2, &[256], 144), vec![0; 144], "unsupported dtype 2"),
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
    let q8_0 = q8_0_block(0x3800, &[1_i8; Q8_0_VALUES]);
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
    assert_eq!(row_block(2), None);
}
