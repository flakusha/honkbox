use super::*;

#[test]
fn per_row_quantization_loses_at_most_half_a_step() {
    let values = [-1.0_f32, -0.25, 0.0, 0.4, 1.0, 0.01];
    let (codes, scales) = quantize_rows(&values, 2, 3);
    assert_eq!(scales.len(), 2);
    for (row, chunk) in codes.chunks(3).enumerate() {
        for (&original, &code) in values[row * 3..(row + 1) * 3].iter().zip(chunk) {
            assert!(
                (original - f32::from(code) * scales[row]).abs()
                    <= scales[row] / 2.0 + f32::EPSILON
            );
        }
    }
    assert_eq!(quantize_rows(&[0.0, 0.0], 1, 2).1, vec![1.0]);
}

#[test]
fn per_column_scales_follow_column_magnitudes() {
    let values = [1.0_f32, 2.0, 100.0, 200.0];
    let (codes, scales) = quantize_columns(&values, 2, 2);
    assert_eq!(scales.len(), 2);
    assert!(scales[1] > scales[0], "scales={scales:?}");
    assert_eq!(codes, vec![1, 1, 127, 127]);
}

#[test]
fn dequantize_applies_row_and_column_scales() {
    let actual = dequantize(&[10, 20, 30, 40], &[2.0, 3.0], &[5.0, 7.0], 2, 2);
    assert_eq!(actual, vec![100.0, 280.0, 450.0, 840.0]);
}

#[test]
fn tile_uniform_ids_rejects_mixed_experts() {
    assert!(tile_uniform_ids(&[0, 0, 1, 1], 2));
    assert!(!tile_uniform_ids(&[0, 1, 1, 1], 2));
}

#[test]
fn caps_reject_untiled_shapes() {
    let caps = CoopMatCaps {
        tile: [16, 16, 16],
        a_sint8: true,
        b_sint8: true,
        acc_sint32: true,
    };
    assert!(caps.supports(16, 32, 16));
    assert!(!caps.supports(17, 32, 16));
    assert!(!caps.supports(16, 0, 16));
    assert!(
        !CoopMatCaps {
            a_sint8: false,
            ..caps
        }
        .supports(16, 16, 16)
    );
}

#[test]
fn i32_output_decodes_little_endian_words() {
    assert_eq!(
        i32_from_bytes(&[1, 0, 0, 0, 255, 255, 255, 255]),
        vec![1, -1]
    );
}

#[test]
fn expert_dequantization_uses_selected_column_scales() {
    let actual = dequantize_with_experts(
        &[1, 2, 3, 4],
        &[10.0, 20.0],
        &[2.0, 3.0, 5.0, 7.0],
        &[1, 0],
        2,
    );
    assert_eq!(actual, vec![50.0, 140.0, 120.0, 240.0]);
}

#[test]
fn scalar_mul_mat_id_selects_per_row_expert() {
    let lhs = [1.0_f32, 2.0];
    let stack = [3.0_f32, 4.0];
    assert_eq!(
        scalar_mul_mat_id(&lhs, &stack, &[1, 0], 2, 1, 1),
        vec![4.0, 6.0]
    );
}

#[test]
fn grouped_quantization_uses_one_scale_per_32_values() {
    let values: Vec<f32> = (0..64)
        .map(|index| if index < 32 { 1.0 } else { 100.0 })
        .collect();
    let (codes, scales) = quantize_grouped(&values, 1, 64);
    assert_eq!(scales.len(), 2);
    assert!(scales[1] > scales[0], "scales={scales:?}");
    for (index, &code) in codes.iter().enumerate() {
        let group = index / 32;
        assert!(
            (values[index] - f32::from(code) * scales[group]).abs()
                <= scales[group] / 2.0 + f32::EPSILON
        );
    }
    assert_eq!(quantize_grouped(&[0.0; 32], 1, 32).1, vec![1.0]);
}

#[test]
fn grouped_shape_requires_full_32_value_groups() {
    assert_eq!(grouped_shape(64).expect("two groups"), 2);
    assert!(grouped_shape(0).is_err());
    assert!(grouped_shape(31).is_err());
}

#[test]
fn f32_output_decodes_little_endian_words() {
    assert_eq!(
        f32_from_bytes(&[0, 0, 128, 63, 0, 0, 0, 192]),
        vec![1.0_f32, -2.0]
    );
}
