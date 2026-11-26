use super::*;

/// Local copy of the 2D `patch_flatten` gather contract: `[c, h, w]` with
/// `[patch, patch]`, token-major `[token, channel, dy, dx]`.
fn patch_flatten_2d(
    latent: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    patch: usize,
) -> Vec<f32> {
    let rows = height / patch;
    let cols = width / patch;
    let mut out = Vec::new();
    for token in 0..rows * cols {
        let y = (token / cols) * patch;
        let x = (token % cols) * patch;
        for channel in 0..channels {
            for dy in 0..patch {
                for dx in 0..patch {
                    out.push(latent[(channel * height + y + dy) * width + x + dx]);
                }
            }
        }
    }
    out
}

/// Local copy of the 2D centered grid from `position_grid(Image)`.
fn position_grid_2d(rows: usize, cols: usize) -> Vec<[f32; 3]> {
    let center_y = (rows - 1) as f32 / 2.0;
    let center_x = (cols - 1) as f32 / 2.0;
    let mut out = Vec::new();
    for y in 0..rows {
        for x in 0..cols {
            out.push([y as f32 - center_y, x as f32 - center_x, 0.0]);
        }
    }
    out
}

#[test]
fn t_equals_one_matches_2d_reference() {
    let latent: Vec<f32> = (0..(2 * 4 * 6)).map(|i| i as f32 * 0.25 - 3.0).collect();
    let (tokens, positions) = patchify3d(
        &latent,
        Patch3d {
            channels: 2,
            time: 1,
            height: 4,
            width: 6,
            patch: 2,
            temporal_extent: 1,
        },
    )
    .unwrap();

    assert_eq!(tokens, patch_flatten_2d(&latent, 2, 4, 6, 2));
    let reference = position_grid_2d(2, 3);
    assert_eq!(positions.len(), reference.len());
    for (got, want) in positions.iter().zip(&reference) {
        assert_eq!(*got, [0.0, want[0], want[1]]);
    }
}

#[test]
fn t_greater_one_uses_explicit_t_h_w_order() {
    let latent: Vec<f32> = (0..(2 * 4 * 4)).map(|i| i as f32).collect();
    let shape = Patch3d {
        channels: 1,
        time: 2,
        height: 4,
        width: 4,
        patch: 2,
        temporal_extent: 1,
    };
    let (tokens, positions) = patchify3d(&latent, shape).unwrap();

    assert_eq!(tokens.len(), 32);
    for token in 0..8 {
        let t = token / 4;
        let h = (token / 2) % 2;
        let w = token % 2;
        let origin = t * 16 + h * 8 + w * 2;
        assert_eq!(
            tokens[token * 4..(token + 1) * 4],
            [
                latent[origin],
                latent[origin + 1],
                latent[origin + 4],
                latent[origin + 5]
            ]
        );
        assert_eq!(
            positions[token],
            [t as f32 - 0.5, h as f32 - 0.5, w as f32 - 0.5]
        );
    }
}

#[test]
fn zero_rotation_is_identity() {
    let values: Vec<f32> = (0..(2 * 14)).map(|i| i as f32 * 0.5).collect();
    let mut out = vec![0.0; values.len()];
    rope3d(
        &values,
        &mut out,
        Rope3dShape {
            tokens: 2,
            heads: 1,
            head_dim: 14,
            rotary_dim: 12,
        },
        &[[0.0; 3]; 2],
        [4.0, 9.0, 16.0],
    )
    .unwrap();
    assert_eq!(out, values);
}

#[test]
fn hand_computed_rotation_matches_fixture() {
    // bases [4, 9, 16] -> axis frequencies [1, 1/2], [1, 1/3], [1, 1/4];
    // positions [1, 2, 3] -> angles 1, 1/2, 2, 2/3, 3, 3/4. Each axis
    // segment uses half-split pairs: (i, i + segment/2), segment = 4.
    let pairs = [
        (0, 2, 0.841_471_f32, 0.540_302_3_f32),
        (1, 3, 0.479_425_54_f32, 0.877_582_56_f32),
        (4, 6, 0.909_297_4_f32, -0.416_146_84_f32),
        (5, 7, 0.618_369_8_f32, 0.785_887_26_f32),
        (8, 10, 0.141_120_01_f32, -0.989_992_5_f32),
        (9, 11, 0.681_638_8_f32, 0.731_688_9_f32),
    ];
    let values: Vec<f32> = (0..14).map(|i| i as f32 + 1.0).collect();
    let mut out = vec![0.0; values.len()];
    rope3d(
        &values,
        &mut out,
        Rope3dShape {
            tokens: 1,
            heads: 1,
            head_dim: 14,
            rotary_dim: 12,
        },
        &[[1.0, 2.0, 3.0]],
        [4.0, 9.0, 16.0],
    )
    .unwrap();

    for &(i, j, sin, cos) in &pairs {
        let (x, y) = (values[i], values[j]);
        assert!((out[i] - (x * cos - y * sin)).abs() < 1e-5);
        assert!((out[j] - (y * cos + x * sin)).abs() < 1e-5);
    }
    assert_eq!(&out[12..], &[13.0, 14.0]);
}

#[test]
fn refusals_are_named() {
    let latent = vec![0.0; 16];
    let shape = Patch3d {
        channels: 1,
        time: 2,
        height: 4,
        width: 4,
        patch: 2,
        temporal_extent: 1,
    };
    let patch_zero = Patch3d { patch: 0, ..shape };
    let error = patchify3d(&latent, patch_zero).unwrap_err().to_string();
    assert!(
        error.contains("patchify3d: patch must be positive"),
        "{error}"
    );

    let temporal_zero = Patch3d {
        temporal_extent: 0,
        ..shape
    };
    let error = patchify3d(&latent, temporal_zero).unwrap_err().to_string();
    assert!(
        error.contains("patchify3d: temporal_extent must be positive"),
        "{error}"
    );

    let not_divisible = Patch3d {
        time: 3,
        temporal_extent: 2,
        ..shape
    };
    let error = patchify3d(&[0.0; 48], not_divisible)
        .unwrap_err()
        .to_string();
    assert!(error.contains("divisible by temporal_extent"), "{error}");

    let error = patchify3d(&latent[..15], shape).unwrap_err().to_string();
    assert!(error.contains("patchify3d: latent length"), "{error}");

    let dims = Rope3dShape {
        tokens: 1,
        heads: 1,
        head_dim: 14,
        rotary_dim: 12,
    };
    let values = vec![1.0; 14];
    let mut out = vec![0.0; 14];
    let error = rope3d(&values, &mut out, dims, &[], [4.0, 9.0, 16.0])
        .unwrap_err()
        .to_string();
    assert!(error.contains("rope3d: positions length"), "{error}");

    let error = rope3d(&values, &mut out, dims, &[[0.0; 3]], [f32::NAN, 9.0, 16.0])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("rope3d: bases must be finite and positive"),
        "{error}"
    );

    let error = rope3d(
        &values,
        &mut out,
        dims,
        &[[f32::INFINITY, 0.0, 0.0]],
        [4.0, 9.0, 16.0],
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("rope3d: positions must be finite"),
        "{error}"
    );

    let bad_dim = Rope3dShape {
        rotary_dim: 10,
        ..dims
    };
    let error = rope3d(&values, &mut out, bad_dim, &[[0.0; 3]], [4.0, 9.0, 16.0])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("rope3d: rotary_dim must be a positive multiple of 6"),
        "{error}"
    );
}
