//! Synthetic CPU contract tests for host-side VAE tiling retry
//! (`TASK-ash-vae-tiling-retry`): no GPU, no weights, no downloads.

#![cfg(feature = "ash-sd")]

use honkbox_ash_backend::vae_tiling::{
    DEFAULT_VAE_OVERLAP_PX, DEFAULT_VAE_TILE_PX, TileDecodeFailure, VAE_OOM_ERROR_CODE,
    VaeDecodeBudget, VaeLatentLayout, VaeOomError, VaeTileConfig, VaeTileRetryMode, VaeTileSpec,
    VaeTilingError, decode_with_tiling_retry,
};

/// Deterministic synthetic pointwise decoder: maps 4 latent channels into 3 RGB
/// channels by repeating each latent sample across its `scale × scale` block.
fn synthetic_decode_tile(latent: &[f32], th: usize, tw: usize, scale: usize) -> Vec<f32> {
    let out_h = th * scale;
    let out_w = tw * scale;
    let in_plane = th * tw;
    let out_plane = out_h * out_w;
    let mut out = vec![0.0_f32; 3 * out_plane];
    for y in 0..out_h {
        let ly = y / scale;
        for x in 0..out_w {
            let lx = x / scale;
            let idx = ly * tw + lx;
            let c0 = latent[idx];
            let c1 = latent[in_plane + idx];
            let c2 = latent[2 * in_plane + idx];
            let c3 = latent[3 * in_plane + idx];
            let oidx = y * out_w + x;
            out[oidx] = c0 + 0.25 * c3;
            out[out_plane + oidx] = c1 - 0.5 * c3;
            out[2 * out_plane + oidx] = c2 + 0.125 * c0;
        }
    }
    out
}

fn synthetic_latent(channels: usize, h: usize, w: usize) -> Vec<f32> {
    (0..channels * h * w)
        .map(|i| {
            let bucket = u16::try_from(i % 97).expect("mod 97 fits u16");
            f32::from(bucket) * 0.03 - 1.4
        })
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn vae_tiling_retry_recovers_oversized_decode_on_oom() {
    // 64x64 image (8x8 latent at scale 8); decoder refuses anything larger than 4x4 latent.
    let layout = VaeLatentLayout {
        latent_channels: 4,
        latent_h: 8,
        latent_w: 8,
        out_channels: 3,
    };
    let latent = synthetic_latent(4, 8, 8);
    let reference = synthetic_decode_tile(&latent, 8, 8, 8);

    let mut full_attempts = 0_usize;
    let mut tile_attempts = 0_usize;
    let config = VaeTileConfig {
        tile: VaeTileSpec {
            size: DEFAULT_VAE_TILE_PX,
            overlap: DEFAULT_VAE_OVERLAP_PX,
        },
        mode: VaeTileRetryMode::Auto,
        spatial_scale: 8,
    };
    let outcome = decode_with_tiling_retry(
        &latent,
        layout,
        config,
        VaeDecodeBudget::sd15(None),
        |tile, th, tw| {
            if th == 8 && tw == 8 {
                full_attempts += 1;
                return Err(TileDecodeFailure::OutOfMemory {
                    needed_bytes: Some(16_777_216),
                });
            }
            assert!(
                th <= 4 && tw <= 4,
                "expected half-size tiles, got {th}x{tw}"
            );
            tile_attempts += 1;
            Ok(synthetic_decode_tile(tile, th, tw, 8))
        },
    )
    .expect("tiled retry must recover from full-frame OOM");

    assert_eq!(full_attempts, 1, "auto mode must attempt full-frame first");
    assert!(
        tile_attempts >= 4,
        "expected tiled grid, got {tile_attempts}"
    );
    assert!(outcome.tiled);
    assert!(outcome.retry_ok);
    assert_eq!(outcome.tiles_decoded, tile_attempts);
    assert_eq!(
        (outcome.channels, outcome.height, outcome.width),
        (3, 64, 64)
    );
    for (got, want) in outcome.pixels.iter().zip(&reference) {
        assert!((got - want).abs() < 1e-5, "got {got}, want {want}");
    }
}

#[test]
fn vae_tiling_retry_pre_estimate_over_budget_skips_full_frame() {
    // 16x16 latent -> 128x128 image = 16_384 px * 100 B/px = 1_638_400 B.
    // Budget free_bytes = 1_000_000 -> 80% ceiling = 800_000 B (exceeded for full frame,
    // satisfied by 64x64 tile = 4_096 px * 100 = 409_600 B <= 800_000 B).
    let layout = VaeLatentLayout {
        latent_channels: 4,
        latent_h: 16,
        latent_w: 16,
        out_channels: 3,
    };
    let latent = synthetic_latent(4, 16, 16);
    let config = VaeTileConfig {
        tile: VaeTileSpec {
            size: 64,
            overlap: 16,
        },
        mode: VaeTileRetryMode::Auto,
        spatial_scale: 8,
    };
    let budget = VaeDecodeBudget {
        free_bytes: Some(1_000_000),
        bytes_per_pixel: 100,
    };
    let mut full_called = false;
    let outcome = decode_with_tiling_retry(&latent, layout, config, budget, |tile, th, tw| {
        if th == 16 && tw == 16 {
            full_called = true;
        }
        Ok(synthetic_decode_tile(tile, th, tw, 8))
    })
    .expect("pre-estimate overrun must route directly to tiling");

    assert!(
        !full_called,
        "full-frame must be skipped when estimate exceeds 80% budget"
    );
    assert!(outcome.tiled);
    assert!(outcome.retry_ok);
}

#[test]
fn vae_tiling_retry_fitting_input_is_byte_identical_with_tiling_on_vs_off() {
    // 32x32 image fits inside 512px tile (and 32px tile): On, Auto, and Off must all
    // execute single-pass full-frame decode and return bit-exact identical pixels.
    let layout = VaeLatentLayout {
        latent_channels: 4,
        latent_h: 4,
        latent_w: 4,
        out_channels: 3,
    };
    let latent = synthetic_latent(4, 4, 4);
    let budget = VaeDecodeBudget::sd15(None);

    let run = |mode: VaeTileRetryMode| {
        let config = VaeTileConfig {
            tile: VaeTileSpec {
                size: DEFAULT_VAE_TILE_PX,
                overlap: DEFAULT_VAE_OVERLAP_PX,
            },
            mode,
            spatial_scale: 8,
        };
        decode_with_tiling_retry(&latent, layout, config, budget, |tile, th, tw| {
            Ok(synthetic_decode_tile(tile, th, tw, 8))
        })
        .expect("fitting input decodes")
    };

    let off = run(VaeTileRetryMode::Off);
    let auto = run(VaeTileRetryMode::Auto);
    let on = run(VaeTileRetryMode::On);

    assert!(!off.tiled && !auto.tiled && !on.tiled);
    assert_eq!(off.tiles_decoded, 1);
    assert_eq!(auto.tiles_decoded, 1);
    assert_eq!(on.tiles_decoded, 1);
    assert_eq!(bits(&on.pixels), bits(&off.pixels));
    assert_eq!(bits(&auto.pixels), bits(&off.pixels));
}

#[test]
fn vae_tiling_retry_linear_ramp_blends_overlap_smoothly_without_seam() {
    // 1x6 latent at scale 2 -> 2x12 image. Tile width 4 latent (8px), overlap 2 latent (4px).
    // Tile 0 covers x=[0..8) returning constant 0.0; Tile 1 covers x=[4..12) returning constant 1.0.
    // Overlap x=[4..8) must ramp monotonically from 0.125 to 0.875.
    let layout = VaeLatentLayout {
        latent_channels: 1,
        latent_h: 1,
        latent_w: 6,
        out_channels: 1,
    };
    let latent = vec![0.0_f32; 6];
    let config = VaeTileConfig {
        tile: VaeTileSpec {
            size: 8,
            overlap: 4,
        },
        mode: VaeTileRetryMode::On,
        spatial_scale: 2,
    };
    let mut tile_index = 0_usize;
    let outcome = decode_with_tiling_retry(
        &latent,
        layout,
        config,
        VaeDecodeBudget::sd15(None),
        |_tile, th, tw| {
            let val = if tile_index == 0 { 0.0_f32 } else { 1.0_f32 };
            tile_index += 1;
            Ok(vec![val; th * 2 * tw * 2])
        },
    )
    .expect("blended tiled decode succeeds");

    assert_eq!(tile_index, 2);
    assert!(outcome.tiled);
    // Row 0: x=0..4 are pure tile 0 (0.0), x=4..8 ramp linearly, x=8..12 pure tile 1 (1.0).
    let expected_row = [
        0.0_f32, 0.0, 0.0, 0.0, 0.125, 0.375, 0.625, 0.875, 1.0, 1.0, 1.0, 1.0,
    ];
    for (x, want) in expected_row.iter().enumerate() {
        let got = outcome.pixels[x];
        assert!((got - want).abs() < 1e-6, "x={x}: got {got}, want {want}");
    }
}

#[test]
fn vae_tiling_retry_exhausted_oom_returns_typed_error_never_partial_image() {
    let layout = VaeLatentLayout {
        latent_channels: 4,
        latent_h: 8,
        latent_w: 8,
        out_channels: 3,
    };
    let latent = synthetic_latent(4, 8, 8);
    let config = VaeTileConfig::default();
    let budget = VaeDecodeBudget {
        free_bytes: Some(500_000),
        bytes_per_pixel: 1,
    };

    // Fail on the second tile so we prove partial tiles are discarded and never returned.
    let mut tile_calls = 0_usize;
    let err = decode_with_tiling_retry(&latent, layout, config, budget, |tile, th, tw| {
        if th == 8 && tw == 8 {
            return Err(TileDecodeFailure::OutOfMemory {
                needed_bytes: Some(2_000_000),
            });
        }
        tile_calls += 1;
        if tile_calls == 2 {
            return Err(TileDecodeFailure::OutOfMemory {
                needed_bytes: Some(900_000),
            });
        }
        Ok(synthetic_decode_tile(tile, th, tw, 8))
    })
    .expect_err("exhausted tiled OOM must fail closed");

    let VaeTilingError::Oom(oom) = err else {
        panic!("expected typed Oom error, got {err:?}");
    };
    assert_eq!(oom.error, VAE_OOM_ERROR_CODE);
    assert_eq!(oom.needed_bytes, 900_000);
    assert_eq!(oom.free_bytes, 500_000);
    assert_eq!(oom.retry, "tiled");
    assert!(!oom.retry_ok);
    assert!(oom.tile.size > 0 && oom.tile.overlap < oom.tile.size);

    // Verify JSON wire shape round-trips with documented keys.
    let json = serde_json::to_value(&oom).expect("serialize oom");
    assert_eq!(json["error"], "vae_oom_tiled_retry");
    assert_eq!(json["needed_bytes"], 900_000);
    assert_eq!(json["free_bytes"], 500_000);
    assert_eq!(json["retry"], "tiled");
    assert_eq!(json["retry_ok"], false);
    let roundtrip: VaeOomError = serde_json::from_value(json).expect("deserialize oom");
    assert_eq!(roundtrip, oom);
}

#[test]
fn vae_tiling_retry_off_mode_refuses_without_tiling() {
    let layout = VaeLatentLayout {
        latent_channels: 4,
        latent_h: 8,
        latent_w: 8,
        out_channels: 3,
    };
    let latent = synthetic_latent(4, 8, 8);
    let config = VaeTileConfig {
        mode: VaeTileRetryMode::Off,
        ..VaeTileConfig::default()
    };
    let mut calls = 0_usize;
    let err = decode_with_tiling_retry(
        &latent,
        layout,
        config,
        VaeDecodeBudget::sd15(Some(1024)),
        |_tile, _th, _tw| {
            calls += 1;
            Err(TileDecodeFailure::OutOfMemory {
                needed_bytes: Some(4096),
            })
        },
    )
    .expect_err("off mode must not retry");

    assert_eq!(calls, 1);
    let VaeTilingError::Oom(oom) = err else {
        panic!("expected Oom, got {err:?}");
    };
    assert_eq!(oom.retry, "none");
    assert!(!oom.retry_ok);
    assert_eq!(oom.needed_bytes, 4096);
    assert_eq!(oom.free_bytes, 1024);
}
