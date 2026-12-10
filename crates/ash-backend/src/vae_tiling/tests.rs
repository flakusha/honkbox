use super::*;

#[test]
fn tile_ranges_cover_axis_with_exact_overlap_and_no_triple_overlap() {
    // Default 512px tile / 64px overlap at scale 8 -> 64 latent / 8 overlap / 56 stride.
    let ranges = tile_ranges(128, 64, 8);
    assert_eq!(ranges, vec![(0, 64), (56, 120), (112, 128)]);
    assert_eq!(ranges[0].1 - ranges[1].0, 8);
    assert_eq!(ranges[1].1 - ranges[2].0, 8);
    assert!(ranges[2].0 >= ranges[0].1);

    assert_eq!(tile_ranges(64, 64, 8), vec![(0, 64)]);
    assert_eq!(tile_ranges(32, 64, 8), vec![(0, 32)]);
}

#[test]
fn overlap_ramps_sum_to_unity_across_seam() {
    let overlap = 8;
    let span = 32;
    for k in 0..overlap {
        let left_tile = blend::ramp_weight(span - overlap + k, span, 0, overlap);
        let right_tile = blend::ramp_weight(k, span, overlap, 0);
        assert!(left_tile > 0.0 && right_tile > 0.0);
        assert!(((left_tile + right_tile) - 1.0).abs() < 1e-12);
    }
}

#[test]
fn budget_headroom_check_handles_max_u64_without_overflow() {
    let budget = VaeDecodeBudget {
        free_bytes: Some(u64::MAX),
        bytes_per_pixel: 4096,
    };
    assert!(!budget.exceeds_budget(u64::MAX / 2));
    assert!(budget.exceeds_budget(u64::MAX));

    let tight = VaeDecodeBudget {
        free_bytes: Some(1_000),
        bytes_per_pixel: 1,
    };
    assert!(!tight.exceeds_budget(800));
    assert!(tight.exceeds_budget(801));
}

#[test]
fn validate_rejects_image_buffer_product_overflow() {
    // 4x1x1 latent stays tiny, but 3 * scale * scale overflows usize.
    let layout = VaeLatentLayout {
        latent_channels: 4,
        latent_h: 1,
        latent_w: 1,
        out_channels: 3,
    };
    let scale = usize::MAX / 2;
    let config = VaeTileConfig {
        tile: VaeTileSpec {
            size: usize::MAX,
            overlap: 0,
        },
        mode: VaeTileRetryMode::Auto,
        spatial_scale: scale,
    };
    let err = validate(&[0.0; 4], layout, config).unwrap_err();
    assert_eq!(
        err,
        VaeTilingError::InvalidConfig("image buffer overflow".into())
    );
}
