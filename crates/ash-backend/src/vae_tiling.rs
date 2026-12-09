//! Host-side spatial tiling retry around VAE decode.
//!
//! Attempts full-frame decode first (in [`VaeTileRetryMode::Auto`]); on
//! allocation failure or a pre-decode budget overrun it splits the latent
//! frame into overlapping spatial tiles, decodes each tile through the same
//! landed decoder (zero new kernels), linear-ramp blends overlap bands, and
//! reassembles the full NCHW image. Inputs that fit decode byte-identical to
//! the un-tiled path. Tiling applies to decode only; encode stays full-frame.

#[path = "vae_tiling/blend.rs"]
mod blend;
#[path = "vae_tiling/types.rs"]
mod types;

pub use blend::tile_ranges;
pub use types::{
    DEFAULT_SD15_VAE_BYTES_PER_PIXEL, DEFAULT_VAE_OVERLAP_PX, DEFAULT_VAE_SCALE,
    DEFAULT_VAE_TILE_PX, TileDecodeFailure, VAE_OOM_ERROR_CODE, VaeDecodeBudget, VaeDecodeOutcome,
    VaeLatentLayout, VaeOomError, VaeTileConfig, VaeTileRetryMode, VaeTileSpec, VaeTilingError,
    estimate_decode_bytes,
};

use blend::{BlendCanvas, TilePlacement, extract_tile, resolve_tile_grid};

fn oom_error(
    needed_bytes: u64,
    free_bytes: Option<u64>,
    tile: VaeTileSpec,
    retry: &str,
) -> VaeTilingError {
    VaeTilingError::Oom(VaeOomError {
        error: VAE_OOM_ERROR_CODE.to_owned(),
        needed_bytes,
        free_bytes: free_bytes.unwrap_or(0),
        tile,
        retry: retry.to_owned(),
        retry_ok: false,
    })
}

fn validate(
    latent: &[f32],
    layout: VaeLatentLayout,
    config: VaeTileConfig,
) -> Result<(usize, usize), VaeTilingError> {
    if layout.latent_channels == 0
        || layout.latent_h == 0
        || layout.latent_w == 0
        || layout.out_channels == 0
    {
        return Err(VaeTilingError::InvalidConfig(
            "latent dimensions and channel counts must be non-zero".into(),
        ));
    }
    if config.spatial_scale == 0 {
        return Err(VaeTilingError::InvalidConfig(
            "spatial_scale must be non-zero".into(),
        ));
    }
    if config.tile.size < config.spatial_scale || config.tile.overlap >= config.tile.size {
        return Err(VaeTilingError::InvalidConfig(
            "tile.size must be >= spatial_scale and > tile.overlap".into(),
        ));
    }
    let expected = layout
        .latent_channels
        .checked_mul(layout.latent_h)
        .and_then(|n| n.checked_mul(layout.latent_w))
        .ok_or_else(|| VaeTilingError::InvalidConfig("latent length overflow".into()))?;
    if latent.len() != expected {
        return Err(VaeTilingError::InvalidConfig(format!(
            "latent length {} does not match {}x{}x{}",
            latent.len(),
            layout.latent_channels,
            layout.latent_h,
            layout.latent_w
        )));
    }
    let image_h = layout
        .latent_h
        .checked_mul(config.spatial_scale)
        .ok_or_else(|| VaeTilingError::InvalidConfig("image height overflow".into()))?;
    let image_w = layout
        .latent_w
        .checked_mul(config.spatial_scale)
        .ok_or_else(|| VaeTilingError::InvalidConfig("image width overflow".into()))?;
    layout
        .out_channels
        .checked_mul(image_h)
        .and_then(|n| n.checked_mul(image_w))
        .ok_or_else(|| VaeTilingError::InvalidConfig("image buffer overflow".into()))?;
    Ok((image_h, image_w))
}

fn full_outcome(
    pixels: Vec<f32>,
    channels: usize,
    height: usize,
    width: usize,
) -> Result<VaeDecodeOutcome, VaeTilingError> {
    let expected = channels
        .checked_mul(height)
        .and_then(|n| n.checked_mul(width))
        .ok_or_else(|| VaeTilingError::InvalidConfig("image buffer overflow".into()))?;
    if pixels.len() != expected {
        return Err(VaeTilingError::Decode(format!(
            "decoder returned {} floats, expected {expected}",
            pixels.len()
        )));
    }
    Ok(VaeDecodeOutcome {
        pixels,
        channels,
        height,
        width,
        tiled: false,
        tiles_decoded: 1,
        retry_ok: true,
    })
}

/// Decode an NCHW latent frame with host-side spatial tiling retry.
///
/// `decode_tile` receives `(tile_latent, tile_latent_h, tile_latent_w)` and
/// returns decoded NCHW `[1, out_channels, tile_h * scale, tile_w * scale]`.
pub fn decode_with_tiling_retry<F>(
    latent: &[f32],
    layout: VaeLatentLayout,
    config: VaeTileConfig,
    budget: VaeDecodeBudget,
    mut decode_tile: F,
) -> Result<VaeDecodeOutcome, VaeTilingError>
where
    F: FnMut(&[f32], usize, usize) -> Result<Vec<f32>, TileDecodeFailure>,
{
    let (image_h, image_w) = validate(latent, layout, config)?;
    let full_needed = estimate_decode_bytes(image_h, image_w, budget.bytes_per_pixel)
        .ok_or_else(|| VaeTilingError::InvalidConfig("byte estimate overflow".into()))?;

    let fits_single_tile = image_h <= config.tile.size && image_w <= config.tile.size;
    let try_full_first = match config.mode {
        VaeTileRetryMode::Off => true,
        VaeTileRetryMode::Auto => !budget.exceeds_budget(full_needed),
        VaeTileRetryMode::On => fits_single_tile && !budget.exceeds_budget(full_needed),
    };

    if try_full_first {
        match decode_tile(latent, layout.latent_h, layout.latent_w) {
            Ok(pixels) => return full_outcome(pixels, layout.out_channels, image_h, image_w),
            Err(TileDecodeFailure::Other(msg)) => return Err(VaeTilingError::Decode(msg)),
            Err(TileDecodeFailure::OutOfMemory { needed_bytes }) => {
                if config.mode == VaeTileRetryMode::Off {
                    return Err(oom_error(
                        needed_bytes.unwrap_or(full_needed),
                        budget.free_bytes,
                        config.tile,
                        "none",
                    ));
                }
            }
        }
    }

    decode_tiled(
        latent,
        layout,
        config,
        budget,
        (image_h, image_w),
        decode_tile,
    )
}

fn decode_tiled<F>(
    latent: &[f32],
    layout: VaeLatentLayout,
    config: VaeTileConfig,
    budget: VaeDecodeBudget,
    image_hw: (usize, usize),
    mut decode_tile: F,
) -> Result<VaeDecodeOutcome, VaeTilingError>
where
    F: FnMut(&[f32], usize, usize) -> Result<Vec<f32>, TileDecodeFailure>,
{
    let (image_h, image_w) = image_hw;
    let scale = config.spatial_scale;
    let full_needed =
        estimate_decode_bytes(image_h, image_w, budget.bytes_per_pixel).unwrap_or(u64::MAX);
    let Some(grid) = resolve_tile_grid(layout, config) else {
        return Err(oom_error(
            full_needed,
            budget.free_bytes,
            config.tile,
            "tiled",
        ));
    };
    let attempted = VaeTileSpec {
        size: grid.tile_h.max(grid.tile_w) * scale,
        overlap: grid.ov_h.max(grid.ov_w) * scale,
    };
    let tile_needed = estimate_decode_bytes(
        grid.tile_h * scale,
        grid.tile_w * scale,
        budget.bytes_per_pixel,
    )
    .ok_or_else(|| VaeTilingError::InvalidConfig("tile byte estimate overflow".into()))?;
    if budget.exceeds_budget(tile_needed) {
        return Err(oom_error(
            tile_needed,
            budget.free_bytes,
            attempted,
            "tiled",
        ));
    }

    let y_tiles = tile_ranges(layout.latent_h, grid.tile_h, grid.ov_h);
    let x_tiles = tile_ranges(layout.latent_w, grid.tile_w, grid.ov_w);
    let mut canvas = BlendCanvas::new(layout.out_channels, image_h, image_w);

    for (yi, &(ly0, ly1)) in y_tiles.iter().enumerate() {
        for (xi, &(lx0, lx1)) in x_tiles.iter().enumerate() {
            let sub = extract_tile(latent, layout, (ly0, ly1), (lx0, lx1));
            let decoded = match decode_tile(&sub, ly1 - ly0, lx1 - lx0) {
                Ok(pixels) => pixels,
                Err(TileDecodeFailure::OutOfMemory { needed_bytes }) => {
                    return Err(oom_error(
                        needed_bytes.unwrap_or(tile_needed),
                        budget.free_bytes,
                        attempted,
                        "tiled",
                    ));
                }
                Err(TileDecodeFailure::Other(msg)) => return Err(VaeTilingError::Decode(msg)),
            };
            let tile_h = (ly1 - ly0) * scale;
            let tile_w = (lx1 - lx0) * scale;
            let expected = layout.out_channels * tile_h * tile_w;
            if decoded.len() != expected {
                return Err(VaeTilingError::Decode(format!(
                    "tiled decoder returned {} floats, expected {expected}",
                    decoded.len()
                )));
            }
            canvas.accumulate(
                &decoded,
                TilePlacement {
                    py0: ly0 * scale,
                    px0: lx0 * scale,
                    tile_h,
                    tile_w,
                    fade_top: if yi > 0 { grid.ov_h * scale } else { 0 },
                    fade_bottom: if yi + 1 < y_tiles.len() {
                        grid.ov_h * scale
                    } else {
                        0
                    },
                    fade_left: if xi > 0 { grid.ov_w * scale } else { 0 },
                    fade_right: if xi + 1 < x_tiles.len() {
                        grid.ov_w * scale
                    } else {
                        0
                    },
                },
            );
        }
    }

    Ok(VaeDecodeOutcome {
        pixels: canvas.finish(),
        channels: layout.out_channels,
        height: image_h,
        width: image_w,
        tiled: true,
        tiles_decoded: y_tiles.len() * x_tiles.len(),
        retry_ok: true,
    })
}

#[cfg(test)]
#[path = "vae_tiling/tests.rs"]
mod tests;
