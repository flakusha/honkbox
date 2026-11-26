#![allow(
    clippy::cast_precision_loss, // small integer fixtures are exactly representable in f32
    clippy::float_cmp // pixel shuffle permutes f32 values; exact comparison is intended
)]

use super::*;

fn at(input: &[f32], c: usize, h: usize, w: usize, height: usize, width: usize) -> f32 {
    input[(c * height + h) * width + w]
}

#[test]
fn single_pixel_sixteen_channels_fold_into_one_block_in_order() {
    let input: Vec<f32> = (0..16).map(|i| i as f32).collect();
    let output = pixel_shuffle_4x(&input, 16, 1, 1).expect("shuffle");

    assert_eq!(output.len(), 16);
    for out_y in 0..4 {
        for out_x in 0..4 {
            let src_c = (out_y % 4) * 4 + (out_x % 4);
            assert_eq!(
                output[out_y * 4 + out_x],
                at(&input, src_c, 0, 0, 1, 1),
                "block position ({out_y}, {out_x})"
            );
        }
    }
    assert_eq!(
        output,
        vec![
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0
        ]
    );
}

#[test]
fn multi_channel_multi_pixel_fixture_matches_the_index_mapping() {
    let (channels, height, width) = (32, 3, 2);
    let input: Vec<f32> = (0..channels * height * width)
        .map(|i| i as f32 * 0.5)
        .collect();

    let output = pixel_shuffle_4x(&input, channels, height, width).expect("shuffle");
    let out_channels = channels / SCALE;
    let out_height = height * FACTOR;
    let out_width = width * FACTOR;
    assert_eq!(output.len(), out_channels * out_height * out_width);

    for c in 0..out_channels {
        for out_y in 0..out_height {
            for out_x in 0..out_width {
                let src_c = c * SCALE + (out_y % FACTOR) * FACTOR + (out_x % FACTOR);
                let src_y = out_y / FACTOR;
                let src_x = out_x / FACTOR;
                let want = at(&input, src_c, src_y, src_x, height, width);
                let got = output[(c * out_height + out_y) * out_width + out_x];
                assert_eq!(got, want, "output ({c}, {out_y}, {out_x})");
            }
        }
    }
}

#[test]
fn invalid_geometries_are_rejected_by_name() {
    assert_eq!(
        pixel_shuffle_4x(&[], 0, 1, 1),
        Err(PixelShuffleError::EmptyDimension {
            dimension: "channels"
        })
    );
    assert_eq!(
        pixel_shuffle_4x(&[], 16, 0, 1),
        Err(PixelShuffleError::EmptyDimension {
            dimension: "height"
        })
    );
    assert_eq!(
        pixel_shuffle_4x(&[], 16, 1, 0),
        Err(PixelShuffleError::EmptyDimension { dimension: "width" })
    );
    assert_eq!(
        pixel_shuffle_4x(&[0.0; 3], 3, 1, 1),
        Err(PixelShuffleError::ChannelsNotDivisible { channels: 3 })
    );
    assert_eq!(
        pixel_shuffle_4x(&[0.0; 5], 16, 1, 1),
        Err(PixelShuffleError::LengthMismatch {
            expected: 16,
            actual: 5
        })
    );
    assert_eq!(
        pixel_shuffle_4x(&[0.0; 32], 16, 2, 2),
        Err(PixelShuffleError::LengthMismatch {
            expected: 64,
            actual: 32
        })
    );
}

#[test]
fn repeated_calls_are_identical() {
    let input: Vec<f32> = (0..16 * 2 * 3).map(|i| i as f32).collect();
    let first = pixel_shuffle_4x(&input, 16, 2, 3).expect("shuffle");
    let second = pixel_shuffle_4x(&input, 16, 2, 3).expect("shuffle");
    assert_eq!(first, second);
}
