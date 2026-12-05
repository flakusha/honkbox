//! Deterministic CPU frame interpolation (`FEAT-video-i2v-frames`).
//!
//! Slow zoom-out plus ordered dither from an init image: the honkbox-side
//! stand-in sequence until a video model is staged. Pure functions only.

use crate::video::MAX_VIDEO_FRAMES;
use crate::{GeneratedImage, splitmix64};

/// Ordered 4x4 Bayer thresholds for the CPU frame dither.
const BAYER4: [u8; 16] = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];

/// Deterministic CPU frame interpolation (FEAT-video-i2v-frames): a slow
/// zoom-out from the init image with ordered dither, a pure function of
/// (init, frames, seed). This is the honkbox-side stand-in until a video
/// model is staged; the ignore-gated live test proves the same bundle shape
/// from a real checkpoint.
///
/// Frame i of n > 1 crops z(i) permille (800 up to 1000, a zoom-out), pans
/// the crop window along a seed-derived diagonal, and upscales
/// nearest-neighbor to full size; the dither amplitude ramps
/// min(i, n-1-i), so the first frame is pure zoom and the last frame is the
/// init image byte-identical. n == 1 returns the init image unchanged.
///
/// Contract: 1 <= frames <= `MAX_VIDEO_FRAMES` (callers enforce the family
/// minimum through `ValidatedClipRequest`); the init buffer must hold
/// width times height times 4 bytes.
#[must_use]
pub fn cpu_frame_sequence(init: &GeneratedImage, frames: u32, seed: u64) -> Vec<GeneratedImage> {
    assert!(
        (1..=MAX_VIDEO_FRAMES).contains(&frames),
        "frames out of 1..=MAX_VIDEO_FRAMES"
    );
    let expected = (init.width as usize)
        .checked_mul(init.height as usize)
        .and_then(|px| px.checked_mul(4));
    assert_eq!(Some(init.rgba.len()), expected, "bad init pixel buffer");
    let mut out = Vec::with_capacity(frames as usize);
    for i in 0..frames {
        let last = frames.saturating_sub(1);
        // n == 1 is the identity frame: last == 0 would divide by zero, so
        // the max(1) divisor pairs with a +200 bump that only fires then.
        let permille = 800 + 200 * i / last.max(1) + 200 * u32::from(last == 0);
        let crop_w = (init.width.saturating_mul(permille) / 1000)
            .max(1)
            .min(init.width);
        let crop_h = (init.height.saturating_mul(permille) / 1000)
            .max(1)
            .min(init.height);
        let travel_x = init.width - crop_w;
        let travel_y = init.height - crop_h;
        let hash = splitmix64(seed ^ u64::from(i).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let progress = u64::from(last.max(1));
        let ox = u32::try_from(hash % u64::from(travel_x + 1) * u64::from(i) / progress)
            .unwrap_or(travel_x);
        let oy = u32::try_from((hash >> 32) % u64::from(travel_y + 1) * u64::from(i) / progress)
            .unwrap_or(travel_y);
        let amp = i32::try_from(i.min(last.saturating_sub(i))).unwrap_or(0);
        let mut rgba = vec![0u8; init.rgba.len()];
        for y in 0..init.height {
            for x in 0..init.width {
                let sx = ox + x * crop_w / init.width;
                let sy = oy + y * crop_h / init.height;
                let src = ((sy * init.width + sx) as usize) * 4;
                let dst = ((y * init.width + x) as usize) * 4;
                let cell = BAYER4[((y & 3) * 4 + (x & 3)) as usize];
                let dither = (i32::from(cell) - 8) * amp / 4;
                for c in 0..4 {
                    let base = i32::from(init.rgba[src + c]);
                    let shifted = if c < 3 { base + dither } else { base };
                    rgba[dst + c] = u8::try_from(shifted.clamp(0, 255)).unwrap_or(0);
                }
            }
        }
        out.push(GeneratedImage {
            width: init.width,
            height: init.height,
            rgba,
        });
    }
    out
}
#[cfg(test)]
mod tests {
    use super::*;

    fn gradient16() -> GeneratedImage {
        let rgba = (0..16u8)
            .flat_map(|y| {
                (0..16u8).flat_map(move |x| [x.wrapping_mul(16), y.wrapping_mul(16), 128, 255])
            })
            .collect();
        GeneratedImage {
            width: 16,
            height: 16,
            rgba,
        }
    }

    #[test]
    fn cpu_sequence_is_deterministic_and_shaped() {
        let init = gradient16();
        let first = cpu_frame_sequence(&init, 5, 11);
        let second = cpu_frame_sequence(&init, 5, 11);
        assert_eq!(first.len(), 5);
        for (a, b) in first.iter().zip(second.iter()) {
            assert_eq!(a.width, 16);
            assert_eq!(a.height, 16);
            assert_eq!(a.rgba.len(), 1024);
            assert_eq!(a.rgba, b.rgba);
        }
    }

    #[test]
    fn cpu_sequence_zooms_out_to_the_init_image() {
        let init = gradient16();
        let frames = cpu_frame_sequence(&init, 5, 11);
        assert_ne!(frames[0].rgba, init.rgba);
        assert_eq!(frames[4].rgba, init.rgba);
        let solo = cpu_frame_sequence(&init, 1, 11);
        assert_eq!(solo.len(), 1);
        assert_eq!(solo[0].rgba, init.rgba);
    }

    #[test]
    #[should_panic(expected = "frames out of")]
    fn cpu_sequence_rejects_empty() {
        let _ = cpu_frame_sequence(&gradient16(), 0, 0);
    }
}
