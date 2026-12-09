use super::*;

/// Hand-built block in `block_q5_K` field order: `d = dmin = 0.5` (`0x3800`),
/// eight (scale, min) pairs (8,3), (4,1), (16,2), (32,0), (1,2), (3,4), (5,6),
/// (7,0), then 32 `qh` bytes and 128 `qs` bytes (low quants cycling over
/// 0..16, high nibble set on every other run of 16).
fn fixture_block() -> [u8; Q4_K_XL_BYTES] {
    let mut block = [0_u8; Q4_K_XL_BYTES];
    block[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
    block[2..4].copy_from_slice(&0x3800_u16.to_le_bytes());
    block[4..16].copy_from_slice(&[8, 4, 16, 32, 3, 1, 2, 0, 0x21, 0x43, 0x65, 0x07]);
    for l in 0..32 {
        block[16 + l] = if l % 3 == 0 { 0b1010 } else { 0b0101 };
    }
    for l in 0..128 {
        block[48 + l] = u8::try_from(l % 16).expect("nibble")
            | u8::try_from(((l / 16) % 2) << 4).expect("high nibble");
    }
    block
}

#[test]
fn q4k_xl_block_matches_hand_computed_unpack() {
    let block = fixture_block();
    let values = decode(&block, Q4_K_XL_VALUES).expect("decode");
    // Independent reference: codes written out by hand, quant bits unpacked
    // straight from the `block_q5_K` field offsets (`ggml-common.h:344-356`)
    // rather than via the production helpers.
    let pairs = [
        (8_u8, 3_u8),
        (4, 1),
        (16, 2),
        (32, 0),
        (1, 2),
        (3, 4),
        (5, 6),
        (7, 0),
    ];
    assert_eq!(values.len(), Q4_K_XL_VALUES);
    for (i, value) in values.iter().enumerate() {
        let half = i / 64;
        let lane = (i % 64) / 32;
        let pos = i % 32;
        let (scale, min) = pairs[half * 2 + lane];
        let q = if lane == 0 {
            (block[48 + half * 32 + pos] & 0x0f)
                + if block[16 + pos] & (1 << (2 * half)) != 0 {
                    16
                } else {
                    0
                }
        } else {
            (block[48 + half * 32 + pos] >> 4)
                + if block[16 + pos] & (2 << (2 * half)) != 0 {
                    16
                } else {
                    0
                }
        };
        // 0x3800 is binary16 0.5, so both super-block halves are 0.5.
        let d = 0.5_f32;
        let dmin = 0.5_f32;
        assert_eq!(
            *value,
            d * f32::from(scale) * f32::from(q) - dmin * f32::from(min),
            "value {i}"
        );
    }
    // Hand-computed spot values from the field order: they pin `qh` (bytes
    // 16..48) ahead of `qs` (bytes 48..176), which a reference sharing the
    // production offsets cannot see.
    for (i, want) in [
        (0, -1.5),
        (1, 66.5),
        (17, 66.5),
        (32, 31.5),
        (33, -0.5),
        (49, 1.5),
        (64, -1.0),
        (65, 135.0),
        (96, 256.0),
        (128, -1.0),
        (160, -2.0),
        (192, -3.0),
        (223, 34.5),
        (224, 0.0),
        (255, 3.5),
    ] {
        assert_eq!(values[i], want, "hand-computed value {i}");
    }
}

#[test]
fn q4k_xl_refuses_non_finite_super_scales() {
    let mut block = fixture_block();
    block[..2].copy_from_slice(&0x7c00_u16.to_le_bytes()); // +inf
    let err = decode(&block, Q4_K_XL_VALUES).expect_err("infinite scale");
    assert!(matches!(err, VkError::Device(_)));
    assert!(format!("{err:?}").contains("non-finite super-block scale"));

    let mut block = fixture_block();
    block[2..4].copy_from_slice(&0x7e01_u16.to_le_bytes()); // NaN
    let err = decode(&block, Q4_K_XL_VALUES).expect_err("NaN min");
    assert!(matches!(err, VkError::Device(_)));
    assert!(format!("{err:?}").contains("non-finite super-block min"));
}

#[test]
fn q4k_xl_refuses_wrong_lengths() {
    let block = fixture_block();
    let err = decode(&block[..175], Q4_K_XL_VALUES).expect_err("short payload");
    assert!(format!("{err:?}").contains("exactly 176 bytes"));
    let mut two = block.to_vec();
    two.extend_from_slice(&block);
    let err = decode(&two, Q4_K_XL_VALUES).expect_err("long payload");
    assert!(format!("{err:?}").contains("exactly 176 bytes"));
    let err = decode(&block, 255).expect_err("non-multiple elements");
    assert!(format!("{err:?}").contains("non-zero multiple"));
}

#[test]
fn q4k_xl_repeated_decode_is_stable() {
    let mut bytes = fixture_block().to_vec();
    bytes.extend_from_slice(&fixture_block());
    let first = decode(&bytes, 2 * Q4_K_XL_VALUES).expect("first decode");
    let second = decode(&bytes, 2 * Q4_K_XL_VALUES).expect("second decode");
    assert_eq!(first.len(), 512);
    assert_eq!(first, second);
    assert!(first.iter().all(|value| value.is_finite()));
    let single = decode(&bytes[..Q4_K_XL_BYTES], Q4_K_XL_VALUES).expect("single block");
    assert_eq!(&first[..Q4_K_XL_VALUES], single.as_slice());
}
