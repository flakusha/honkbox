//! Centered patch-grid positions for the flow-DiT substrate.
//!
//! ponytail: host-side grid generation; add a shader only if profiling shows
//! position lookup on the GPU matters.

#![allow(clippy::cast_precision_loss)]

use crate::VkError;

use super::invalid;
use super::spec::PositionAxes;

/// Row-major positions in `[row, column, 0]` or video axis order.
pub fn position_grid(axes: PositionAxes) -> Result<Vec<[f32; 3]>, VkError> {
    let dims = axes.dims();
    for (axis, size) in dims.into_iter().enumerate() {
        if size == 0 {
            return Err(invalid("axes", &format!("axis {axis} must be non-zero")));
        }
    }
    let count = axes.product()?;
    let centers = dims.map(|size| (size - 1) as f32 / 2.0);

    let mut out = Vec::with_capacity(count);
    for first in 0..dims[0] {
        for second in 0..dims[1] {
            for third in 0..dims[2] {
                out.push([
                    first as f32 - centers[0],
                    second as f32 - centers[1],
                    third as f32 - centers[2],
                ]);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // position tests compare exact reference coordinates
#[path = "positions/tests.rs"]
mod tests;
