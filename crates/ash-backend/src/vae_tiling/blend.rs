//! Spatial tile grid, NCHW slice extraction, and linear-ramp overlap blending.

use super::{VaeLatentLayout, VaeTileConfig};

/// Resolved latent-space tile size and overlap for one tiled decode pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct TileGridSpec {
    pub(super) tile_h: usize,
    pub(super) tile_w: usize,
    pub(super) ov_h: usize,
    pub(super) ov_w: usize,
}

/// Compute covering 1D tile intervals `[start, end)` along an axis of `total` elements.
pub fn tile_ranges(total: usize, tile: usize, overlap: usize) -> Vec<(usize, usize)> {
    if total == 0 || tile == 0 {
        return Vec::new();
    }
    if tile >= total {
        return vec![(0, total)];
    }
    let stride = tile.saturating_sub(overlap).max(1);
    let mut ranges = Vec::new();
    let mut start = 0_usize;
    loop {
        let end = start.saturating_add(tile).min(total);
        ranges.push((start, end));
        if end == total {
            break;
        }
        start = start.saturating_add(stride);
    }
    ranges
}

/// Choose effective latent tile dimensions and overlap for a tiled pass.
///
/// If the full frame already fits inside the configured tile edge (e.g. a
/// full-frame OOM on a smaller-than-default image), halving splits each axis
/// of length `>= 2` in half; returns `None` if the frame is `1×1` and cannot
/// split further.
pub(super) fn resolve_tile_grid(
    layout: VaeLatentLayout,
    config: VaeTileConfig,
) -> Option<TileGridSpec> {
    let cfg_tile_l = (config.tile.size / config.spatial_scale).max(1);
    let (tile_h, tile_w) = if layout.latent_h <= cfg_tile_l && layout.latent_w <= cfg_tile_l {
        let half_h = if layout.latent_h >= 2 {
            layout.latent_h / 2
        } else {
            1
        };
        let half_w = if layout.latent_w >= 2 {
            layout.latent_w / 2
        } else {
            1
        };
        if half_h == layout.latent_h && half_w == layout.latent_w {
            return None;
        }
        (half_h, half_w)
    } else {
        (
            cfg_tile_l.min(layout.latent_h),
            cfg_tile_l.min(layout.latent_w),
        )
    };
    let cfg_ov_l = config.tile.overlap / config.spatial_scale;
    let ov_h = if tile_h < layout.latent_h {
        cfg_ov_l.min(tile_h / 2)
    } else {
        0
    };
    let ov_w = if tile_w < layout.latent_w {
        cfg_ov_l.min(tile_w / 2)
    } else {
        0
    };
    Some(TileGridSpec {
        tile_h,
        tile_w,
        ov_h,
        ov_w,
    })
}

/// Linear-ramp feathering weight along one axis (`(0, 1]`, partition of unity
/// across every adjacent overlap band).
pub(super) fn ramp_weight(local: usize, span: usize, fade_start: usize, fade_end: usize) -> f64 {
    let mut weight = 1.0_f64;
    if fade_start > 0 && local < fade_start {
        let ov = f64::from(u32::try_from(fade_start).unwrap_or(u32::MAX));
        let pos = f64::from(u32::try_from(local).unwrap_or(u32::MAX));
        weight = weight.min((pos + 0.5) / ov);
    }
    if fade_end > 0 && local >= span.saturating_sub(fade_end) {
        let ov = f64::from(u32::try_from(fade_end).unwrap_or(u32::MAX));
        let dist = span.saturating_sub(local);
        let pos = f64::from(u32::try_from(dist).unwrap_or(u32::MAX));
        weight = weight.min((pos - 0.5) / ov);
    }
    weight
}

/// Copy one spatial tile from an NCHW `[1, C, H, W]` latent slice.
pub(super) fn extract_tile(
    latent: &[f32],
    layout: VaeLatentLayout,
    y_range: (usize, usize),
    x_range: (usize, usize),
) -> Vec<f32> {
    let (y0, y1) = y_range;
    let (x0, x1) = x_range;
    let mut out = Vec::with_capacity(layout.latent_channels * (y1 - y0) * (x1 - x0));
    let plane = layout.latent_h * layout.latent_w;
    for c in 0..layout.latent_channels {
        let base = c * plane;
        for y in y0..y1 {
            let row = base + y * layout.latent_w;
            out.extend_from_slice(&latent[row + x0..row + x1]);
        }
    }
    out
}

/// Running `f64` blend canvas for reassembling decoded NCHW image tiles.
pub(super) struct BlendCanvas {
    channels: usize,
    height: usize,
    width: usize,
    accum: Vec<f64>,
    weights: Vec<f64>,
}

/// Placement of one decoded tile on a [`BlendCanvas`].
#[derive(Debug, Clone, Copy)]
pub(super) struct TilePlacement {
    pub(super) py0: usize,
    pub(super) px0: usize,
    pub(super) tile_h: usize,
    pub(super) tile_w: usize,
    pub(super) fade_top: usize,
    pub(super) fade_bottom: usize,
    pub(super) fade_left: usize,
    pub(super) fade_right: usize,
}

impl BlendCanvas {
    pub(super) fn new(channels: usize, height: usize, width: usize) -> Self {
        let plane = height * width;
        Self {
            channels,
            height,
            width,
            accum: vec![0.0_f64; channels * plane],
            weights: vec![0.0_f64; plane],
        }
    }

    pub(super) fn accumulate(&mut self, tile_pixels: &[f32], place: TilePlacement) {
        let wy: Vec<f64> = (0..place.tile_h)
            .map(|dy| ramp_weight(dy, place.tile_h, place.fade_top, place.fade_bottom))
            .collect();
        let wx: Vec<f64> = (0..place.tile_w)
            .map(|dx| ramp_weight(dx, place.tile_w, place.fade_left, place.fade_right))
            .collect();
        let image_plane = self.height * self.width;
        let tile_plane = place.tile_h * place.tile_w;
        for (dy, &wy_val) in wy.iter().enumerate() {
            let row = (place.py0 + dy) * self.width + place.px0;
            for (dst, &wx_val) in self.weights[row..row + place.tile_w].iter_mut().zip(&wx) {
                *dst += wy_val * wx_val;
            }
        }
        for c in 0..self.channels {
            let dst_plane = c * image_plane;
            let src_plane = c * tile_plane;
            for (dy, &wy_val) in wy.iter().enumerate() {
                let dst_row = dst_plane + (place.py0 + dy) * self.width + place.px0;
                let src_row = src_plane + dy * place.tile_w;
                let dst_slice = &mut self.accum[dst_row..dst_row + place.tile_w];
                let src_slice = &tile_pixels[src_row..src_row + place.tile_w];
                for ((dst, &src), &wx_val) in dst_slice.iter_mut().zip(src_slice).zip(&wx) {
                    *dst += wy_val * wx_val * f64::from(src);
                }
            }
        }
    }

    pub(super) fn finish(self) -> Vec<f32> {
        let plane = self.height * self.width;
        let mut pixels = vec![0.0_f32; self.channels * plane];
        for (dst_plane, src_plane) in pixels
            .chunks_exact_mut(plane)
            .zip(self.accum.chunks_exact(plane))
        {
            for ((dst, &acc), &weight) in dst_plane.iter_mut().zip(src_plane).zip(&self.weights) {
                *dst = f64_to_f32(acc / weight);
            }
        }
        pixels
    }
}

#[allow(clippy::cast_possible_truncation)]
fn f64_to_f32(value: f64) -> f32 {
    value as f32
}
