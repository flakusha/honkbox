use super::*;

fn block(d: u16, dmin: u16, scales: [u8; 12], quant: u8) -> [u8; Q4_K_BYTES] {
    let mut bytes = [0; Q4_K_BYTES];
    bytes[..2].copy_from_slice(&d.to_le_bytes());
    bytes[2..4].copy_from_slice(&dmin.to_le_bytes());
    bytes[4..16].copy_from_slice(&scales);
    bytes[16..].fill(quant);
    bytes
}

fn assert_invalid(bytes: &[u8], dtype: u32, needle: &str) {
    let error = decode(bytes, dtype).expect_err(needle);
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert!(error.to_string().contains(needle), "{error}");
}

#[test]
fn f16_and_bf16_preserve_ieee_bits() {
    let f16 = [
        0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3c00, 0x7bff, 0x7c00, 0xfc00, 0x7e00,
    ];
    let bytes = f16
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
    let values = decode(&bytes, 1).expect("F16 decode");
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
    let values = decode(&bytes, 30).expect("BF16 decode");
    for (value, bits) in values.iter().zip(bf16) {
        assert_eq!(value.to_bits(), u32::from(bits) << 16);
    }
}

#[test]
fn q4_k_scale_boundaries_and_nibble_order() {
    let scales = [
        0x40, 0x80, 0xc0, 0x41, 0x80, 0xc0, 0x40, 0x80, 0xa7, 0xb6, 0xc5, 0xd4,
    ];
    let bytes = block(0x3c00, 0x3c00, scales, 0x11);
    assert_eq!(scale_min(&scales, 4), (23, 42));
    let values = decode(&bytes, 12).expect("Q4_K decode");
    let expected = [0.0, 0.0, 0.0, 1.0, -19.0, -21.0, 25.0, -25.0]
        .into_iter()
        .flat_map(|value| std::iter::repeat_n(value, 32))
        .collect::<Vec<_>>();
    assert_eq!(values, expected);

    let unit_scales = [1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1];
    let bytes = block(0x3c00, 0, unit_scales, 0x21);
    let values = decode(&bytes, 12).expect("Q4_K decode");
    let expected = [1.0, 2.0]
        .into_iter()
        .flat_map(|value| std::iter::repeat_n(value, 32))
        .cycle()
        .take(Q4_K_VALUES)
        .collect::<Vec<_>>();
    assert_eq!(values, expected);
}

#[test]
fn q4_k_signed_scales_and_multiple_blocks() {
    let scales = [2, 2, 2, 2, 3, 3, 3, 3, 0x32, 0x32, 0x32, 0x32];
    let bytes = block(0xb800, 0x3400, scales, 0xf0);
    let values = decode(&bytes, 12).expect("Q4_K decode");
    let expected = [-0.75, -15.75]
        .into_iter()
        .flat_map(|value| std::iter::repeat_n(value, 32))
        .cycle()
        .take(Q4_K_VALUES)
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
    let values = decode(&bytes, 12).expect("multi-block Q4_K decode");
    assert!(values[..Q4_K_VALUES].iter().all(|&value| value == 15.0));
    assert!(values[Q4_K_VALUES..].iter().all(|&value| value == -1.0));
}

#[test]
fn malformed_payloads_return_named_invalid_data_errors() {
    assert_invalid(&[], 12, "payload must not be empty");
    assert_invalid(&[0; 2], 13, "unsupported dtype 13");
    assert_invalid(&[0; 3], 1, "F16 payload must hold exactly 2 bytes");
    assert_invalid(&[0; 3], 30, "BF16 payload must hold exactly 2 bytes");
    assert_invalid(
        &[0; Q4_K_BYTES - 1],
        12,
        "Q4_K payload must hold exactly 144 bytes",
    );
    assert_invalid(
        &[0; Q4_K_BYTES + 1],
        12,
        "Q4_K payload must hold exactly 144 bytes",
    );
    assert_invalid(
        &block(0x7c00, 0, [0; 12], 0),
        12,
        "non-finite Q4_K scale in block 0",
    );
    assert_invalid(
        &block(0, 0xfc00, [0; 12], 0),
        12,
        "non-finite Q4_K scale in block 0",
    );

    let mut bytes = Vec::from(block(0, 0, [0; 12], 0));
    bytes.extend_from_slice(&block(0x7e00, 0, [0; 12], 0));
    assert_invalid(&bytes, 12, "non-finite Q4_K scale in block 1");
}
