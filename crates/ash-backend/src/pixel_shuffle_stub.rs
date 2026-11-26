//! Disconnected CPU PixelShuffle 4x contract.
//!
//! PixelShuffle is the last step of a sub-pixel convolution: an input with
//! `C * 16` channels is folded into `C` channels of a spatial image that is
//! four times taller and wider. This module implements the index mapping only,
//! on the host, over plain `f32` slices in channel-major (`CHW`) order. It is
//! not wired into the crate module tree, a route, or a pipeline yet.
//!
//! The mapping follows the standard convention used by the upscaler block:
//! for an output pixel `(c, out_y, out_x)` the source is
//!
//! ```text
//! src_c = c * 16 + (out_y % 4) * 4 + (out_x % 4)
//! src_y = out_y / 4
//! src_x = out_x / 4
//! ```

use crate::VkError;

/// Up-sampling factor of the PixelShuffle contract.
const FACTOR: usize = 4;

/// Squared factor: the number of source channels folded into one output
/// channel.
const SCALE: usize = FACTOR * FACTOR;

/// Rejected PixelShuffle inputs.
///
/// Each variant names one violated precondition so callers can react to the
/// specific failure instead of parsing a message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PixelShuffleError {
    /// A dimension (channels, height, or width) was zero.
    EmptyDimension {
        /// Name of the zero dimension.
        dimension: &'static str,
    },
    /// The input channel count was not a multiple of `SCALE`.
    ChannelsNotDivisible {
        /// The rejected input channel count.
        channels: usize,
    },
    /// The input slice length did not equal `channels * height * width`.
    LengthMismatch {
        /// The length the geometry requires.
        expected: usize,
        /// The length that was supplied.
        actual: usize,
    },
}

impl std::fmt::Display for PixelShuffleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyDimension { dimension } => {
                write!(f, "pixel_shuffle: {dimension} must be nonzero")
            }
            Self::ChannelsNotDivisible { channels } => write!(
                f,
                "pixel_shuffle: channels must be a multiple of {SCALE}, got {channels}"
            ),
            Self::LengthMismatch { expected, actual } => write!(
                f,
                "pixel_shuffle: input length mismatch, expected {expected}, got {actual}"
            ),
        }
    }
}

impl std::error::Error for PixelShuffleError {}

impl From<PixelShuffleError> for VkError {
    fn from(error: PixelShuffleError) -> Self {
        VkError::Device(error.to_string())
    }
}

/// Fold `C * 16` channels of `height * width` into `C` channels of
/// `height * 4` by `width * 4`.
///
/// The input is channel-major: element `(c, y, x)` lives at
/// `(c * height + y) * width + x`. The output uses the same layout with the
/// folded channel count and the scaled spatial extent.
pub fn pixel_shuffle_4x(
    input: &[f32],
    channels: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>, PixelShuffleError> {
    if channels == 0 {
        return Err(PixelShuffleError::EmptyDimension {
            dimension: "channels",
        });
    }
    if height == 0 {
        return Err(PixelShuffleError::EmptyDimension {
            dimension: "height",
        });
    }
    if width == 0 {
        return Err(PixelShuffleError::EmptyDimension { dimension: "width" });
    }
    if !channels.is_multiple_of(SCALE) {
        return Err(PixelShuffleError::ChannelsNotDivisible { channels });
    }
    let expected = channels * height * width;
    if input.len() != expected {
        return Err(PixelShuffleError::LengthMismatch {
            expected,
            actual: input.len(),
        });
    }

    let out_channels = channels / SCALE;
    let out_height = height * FACTOR;
    let out_width = width * FACTOR;
    let mut output = Vec::with_capacity(out_channels * out_height * out_width);
    for c in 0..out_channels {
        for out_y in 0..out_height {
            for out_x in 0..out_width {
                let src_c = c * SCALE + (out_y % FACTOR) * FACTOR + (out_x % FACTOR);
                let src_y = out_y / FACTOR;
                let src_x = out_x / FACTOR;
                output.push(input[(src_c * height + src_y) * width + src_x]);
            }
        }
    }
    Ok(output)
}

#[cfg(test)]
#[path = "pixel_shuffle_stub/tests.rs"]
mod tests;
