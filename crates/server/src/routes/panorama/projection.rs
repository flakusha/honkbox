//! CPU-side equirect projection for location panoramas: closes the
//! wrap-around seam of a 2:1 SD frame so a sky consumer sees no hard
//! vertical edge where the right side meets the left.
//!
//! The frame is already in equirect layout (the generator rendered 2:1); this
//! step is the 360-continuity pass plus a bounded preview. Poles are not
//! treated — zenith/nadir pinching stays and the manifest says so.

use std::fmt;

use honkbox_sd_core::GeneratedImage;

/// Projection identifier recorded in the bundle manifest.
pub(crate) const PROJECTION_ID: &str = "equirect_seam_blend_v1";

/// Why a source frame cannot be projected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProjectionError {
    /// Source is not exactly 2:1 (equirect needs twice as many columns as
    /// rows) or its buffer does not match its declared size.
    NotEquirectAspect {
        /// Source width.
        width: u32,
        /// Source height.
        height: u32,
    },
    /// Blend band must leave the frame untouched between the two bands.
    BlendTooWide {
        /// Requested band width.
        blend: u32,
        /// Largest accepted band width (`width / 2`).
        max: u32,
    },
}

impl fmt::Display for ProjectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotEquirectAspect { width, height } => {
                write!(f, "equirect source must be 2:1, got {width}x{height}")
            }
            Self::BlendTooWide { blend, max } => {
                write!(f, "seam blend {blend}px exceeds the maximum of {max}px")
            }
        }
    }
}

impl std::error::Error for ProjectionError {}

/// One projected panorama: the blended equirect RGBA plus the seam
/// measurements taken before and after the blend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Panorama {
    /// Equirect width in pixels.
    pub width: u32,
    /// Equirect height in pixels.
    pub height: u32,
    /// Blend band width in pixels.
    pub seam_blend_px: u32,
    /// Wrap-around column jump before the blend, times 100.
    pub seam_delta_before_x100: u32,
    /// Wrap-around column jump after the blend, times 100.
    pub seam_delta_after_x100: u32,
    /// `width * height * 4` bytes, row-major RGBA.
    pub rgba: Vec<u8>,
}

/// Mean absolute RGB difference between the last and first column, times
/// 100 and rounded: the vertical jump a sky consumer sees at the wrap.
pub(crate) fn seam_delta_x100(rgba: &[u8], width: u32, height: u32) -> u32 {
    let stride = width as usize * 4;
    let sum = (0..height as usize)
        .map(|row| {
            let left = row * stride;
            let right = left + (width as usize - 1) * 4;
            (0..3)
                .map(|channel| u64::from(rgba[left + channel].abs_diff(rgba[right + channel])))
                .sum::<u64>()
        })
        .sum::<u64>();
    let samples = (u64::from(height) * 3).max(1);
    u32::try_from((sum * 100 + samples / 2) / samples).unwrap_or(u32::MAX)
}

/// Close the wrap-around seam: over the last `seam_blend_px` columns the
/// frame cross-fades toward column 0 of the same row, so the last column
/// equals column 0 and the wrap jump is zero. Every column step inside the
/// band is at most one band step wide (no new vertical edge). Deterministic:
/// integer fixed-point math on the source.
// ponytail: bounded 4-channel seam math; no state machine for four lanes.
#[allow(clippy::manual_checked_ops, clippy::needless_range_loop)]
pub(crate) fn project(
    source: &GeneratedImage,
    seam_blend_px: u32,
) -> Result<Panorama, ProjectionError> {
    let (width, height) = (source.width, source.height);
    if width != height.saturating_mul(2)
        || width == 0
        || source.rgba.len() != width as usize * height as usize * 4
    {
        return Err(ProjectionError::NotEquirectAspect { width, height });
    }
    let max_blend = width / 2;
    if seam_blend_px > max_blend {
        return Err(ProjectionError::BlendTooWide {
            blend: seam_blend_px,
            max: max_blend,
        });
    }
    let before = seam_delta_x100(&source.rgba, width, height);
    let stride = width as usize * 4;
    let band = seam_blend_px as usize;
    // Reach column 0 before the final block so a box-filtered preview sees a
    // closed wrap too; the tail of the band is a constant seam colour.
    let ramp = (band * 7 / 8).max(1);
    let blend_from = width as usize - band;
    let mut rgba = source.rgba.clone();
    if band > 0 {
        for row in 0..height as usize {
            let row_start = row * stride;
            for x in blend_from..width as usize {
                // Weight of column 0, 1/ramp ..= 1: the last column is
                // exactly column 0, never a blend.
                let weight = u32::try_from((x - blend_from + 1) * 256 / ramp)
                    .unwrap_or(256)
                    .min(256);
                let left = row_start;
                let right = row_start + x * 4;
                for channel in 0..4 {
                    let a = u32::from(rgba[right + channel]);
                    let b = u32::from(source.rgba[left + channel]);
                    rgba[right + channel] =
                        u8::try_from((a * (256 - weight) + b * weight) / 256).unwrap_or(u8::MAX);
                }
            }
        }
    }
    let after = seam_delta_x100(&rgba, width, height);
    Ok(Panorama {
        width,
        height,
        seam_blend_px,
        seam_delta_before_x100: before,
        seam_delta_after_x100: after,
        rgba,
    })
}

impl Panorama {
    /// Box-filtered whole-number downscale with a longest edge of at most
    /// `max_edge` (a 1024x512 panorama at 256 gives the 256x128 preview).
    // ponytail: fixed four-channel box filter; allow the indexed inner loops.
    #[allow(clippy::needless_range_loop)]
    pub(crate) fn preview(&self, max_edge: u32) -> GeneratedImage {
        let factor = (self.width.max(self.height) / max_edge.max(1)).max(1);
        let out_width = (self.width / factor).max(1);
        let out_height = (self.height / factor).max(1);
        let mut rgba = Vec::with_capacity(out_width as usize * out_height as usize * 4);
        for oy in 0..out_height {
            for ox in 0..out_width {
                let mut sum = [0u64; 4];
                let mut count = 0u64;
                for y in oy * factor..(oy * factor + factor).min(self.height) {
                    for x in ox * factor..(ox * factor + factor).min(self.width) {
                        let pixel = (y * self.width + x) as usize * 4;
                        for channel in 0..4 {
                            sum[channel] += u64::from(self.rgba[pixel + channel]);
                        }
                        count += 1;
                    }
                }
                for channel in 0..4 {
                    rgba.push(u8::try_from(sum[channel] / count.max(1)).unwrap_or(u8::MAX));
                }
            }
        }
        GeneratedImage {
            width: out_width,
            height: out_height,
            rgba,
        }
    }
}

#[cfg(test)]
#[path = "projection_tests.rs"]
mod tests;
