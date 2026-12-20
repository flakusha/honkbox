use super::*;

fn q8_0_block(scale_bits: u16, quants: &[i8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(Q8_0_BLOCK_BYTES);
    bytes.extend_from_slice(&scale_bits.to_le_bytes());
    bytes.extend(quants.iter().map(|&quant| quant.cast_unsigned()));
    bytes
}

#[test]
#[allow(clippy::float_cmp)] // exact ggml decode values
fn q8_0_matches_hand_computed_multiblock_values() {
    let mut quants = [0_i8; Q8_0_BLOCK_VALUES];
    for (index, quant) in quants.iter_mut().enumerate() {
        *quant = match index % 5 {
            0 => -2,
            1 => -1,
            2 => 0,
            3 => 1,
            _ => 2,
        };
    }
    let mut bytes = q8_0_block(0x3800, &quants);
    bytes.extend(q8_0_block(0x4000, &quants));
    bytes.extend(q8_0_block(0xc000, &[1_i8; Q8_0_BLOCK_VALUES]));

    assert_eq!(validate_q8_0(&bytes, 96).expect("valid"), 3);
    let values = decode_q8_0(&bytes, 96).expect("decode");
    let expected: Vec<f32> = quants
        .iter()
        .map(|&quant| f32::from(quant) * 0.5)
        .chain(quants.iter().map(|&quant| f32::from(quant) * 2.0))
        .chain([-2.0_f32; Q8_0_BLOCK_VALUES])
        .collect();
    assert_eq!(values, expected);
}

#[test]
#[allow(clippy::float_cmp)] // exact IEEE bit parity
fn q8_0_f16_scale_conversion_preserves_ieee_bits() {
    let cases = [
        (0x0000, 0x0000_0000),
        (0x8000, 0x8000_0000),
        (0x0001, 0x3380_0000),
        (0x03ff, 0x387f_c000),
        (0x0400, 0x3880_0000),
        (0x3c00, 0x3f80_0000),
        (0x7bff, 0x477f_e000),
        (0x7c00, 0x7f80_0000),
        (0xfc00, 0xff80_0000),
        (0x7e00, 0x7fc0_0000),
    ];
    for (half, float) in cases {
        assert_eq!(half_bits_to_f32(half).to_bits(), float);
    }
}

#[test]
fn q8_0_rejects_malformed_payloads_and_non_finite_scales() {
    let valid = q8_0_block(0x3800, &[1_i8; Q8_0_BLOCK_VALUES]);
    assert!(validate_q8_0(&valid, 0).is_err());
    assert!(validate_q8_0(&valid, 31).is_err());
    assert!(validate_q8_0(&valid[..33], Q8_0_BLOCK_VALUES).is_err());
    assert!(validate_q8_0(&[valid.as_slice(), &[0]].concat(), Q8_0_BLOCK_VALUES).is_err());
    for bits in [0x7c00, 0xfc00, 0x7e00] {
        let bytes = q8_0_block(bits, &[1_i8; Q8_0_BLOCK_VALUES]);
        assert!(decode_q8_0(&bytes, Q8_0_BLOCK_VALUES).is_err());
    }
}

#[test]
#[allow(clippy::float_cmp)] // exact pooling vectors
fn pooling_modes_match_hand_computed_vectors() {
    let rows = [0.0_f32, 0.0, 9.0, 9.0, 2.0, 4.0];
    let valid = [true, false, true];
    assert_eq!(
        pool_rows(&rows, 3, 2, &valid, PoolMode::Mean).expect("mean"),
        [1.0, 2.0]
    );
    assert_eq!(
        pool_rows(&rows, 3, 2, &valid, PoolMode::Cls).expect("cls"),
        [0.0, 0.0]
    );
    assert_eq!(
        pool_rows(&rows, 3, 2, &valid, PoolMode::Last).expect("last"),
        [2.0, 4.0]
    );
    assert!(pool_rows(&rows, 3, 2, &[false; 3], PoolMode::Mean).is_err());
    assert!(pool_rows(&rows[..5], 3, 2, &valid, PoolMode::Mean).is_err());
    assert!(pool_rows(&rows, 3, 2, &valid[..2], PoolMode::Mean).is_err());
}

#[test]
#[allow(clippy::float_cmp)] // exact zero policy and normalised fixture
fn l2_normalize_matches_reference_and_zero_policy() {
    let mut vector = [3.0_f32, 4.0];
    l2_normalize(&mut vector).expect("normalize");
    assert_eq!(vector, [0.6, 0.8]);

    let mut zero = [0.0_f32, 0.0];
    l2_normalize(&mut zero).expect("zero policy");
    assert_eq!(zero, [1.0, 0.0]);
    assert!(l2_normalize(&mut []).is_err());
    assert!(l2_normalize(&mut [f32::NAN]).is_err());
    assert!(l2_normalize(&mut [f32::MAX, f32::MAX]).is_err());
}

#[test]
#[allow(clippy::float_cmp)] // exact decoded/pooled fixture
fn q8_0_decode_feeds_pooling_and_l2_parity() {
    let bytes = q8_0_block(0x4000, &[1_i8; Q8_0_BLOCK_VALUES]);
    let values = decode_q8_0(&bytes, Q8_0_BLOCK_VALUES).expect("decode");
    let mut pooled = pool_rows(&values[..8], 2, 4, &[true, false], PoolMode::Last).expect("pool");
    assert_eq!(pooled, [2.0_f32; 4]);
    l2_normalize(&mut pooled).expect("normalize");
    assert_eq!(pooled, [0.5_f32; 4]);
}
