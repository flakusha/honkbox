//! Synthetic 3D patchify + 3D RoPE for video latents (video diffusion, MiniMax H3).
//!
//! ponytail: host-side f32 reference; add a shader only if profiling shows this
//! path dominates a denoising step.

#![allow(clippy::cast_precision_loss)] // grid indices -> f32 RoPE positions

use crate::VkError;

fn invalid(op: &str, field: &str, detail: &str) -> VkError {
    VkError::Device(format!("{op}: {field} {detail}"))
}

fn require_positive(value: usize, op: &str, field: &str) -> Result<(), VkError> {
    if value == 0 {
        Err(invalid(op, field, "must be positive"))
    } else {
        Ok(())
    }
}

fn checked_mul(a: usize, b: usize, op: &str, field: &str) -> Result<usize, VkError> {
    a.checked_mul(b)
        .ok_or_else(|| invalid(op, field, "element count overflow"))
}

/// Geometry of a `[channels, time, height, width]` latent. `patch` covers both
/// spatial axes; `temporal_extent` is the temporal patch size (1 keeps frames).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Patch3d {
    pub channels: usize,
    pub time: usize,
    pub height: usize,
    pub width: usize,
    pub patch: usize,
    pub temporal_extent: usize,
}

/// Gather into token-major `[token, channel, temporal_extent, patch, patch]`
/// and return centered token positions along `(t, h, w)`.
///
/// Tokens are row-major over `(t, h, w)` with `w` fastest, matching
/// `dit::patch_flatten`. With `time = 1` the tokens and `(h, w)` positions
/// match the 2D `patch_flatten` + `position_grid` path exactly, with a leading
/// zero time coordinate.
pub fn patchify3d(latent: &[f32], shape: Patch3d) -> Result<(Vec<f32>, Vec<[f32; 3]>), VkError> {
    const OP: &str = "patchify3d";
    require_positive(shape.channels, OP, "channels")?;
    require_positive(shape.time, OP, "time")?;
    require_positive(shape.height, OP, "height")?;
    require_positive(shape.width, OP, "width")?;
    require_positive(shape.patch, OP, "patch")?;
    require_positive(shape.temporal_extent, OP, "temporal_extent")?;

    if !shape.time.is_multiple_of(shape.temporal_extent) {
        return Err(invalid(OP, "time", "must be divisible by temporal_extent"));
    }
    if !shape.height.is_multiple_of(shape.patch) || !shape.width.is_multiple_of(shape.patch) {
        return Err(invalid(OP, "height/width", "must be divisible by patch"));
    }

    let grid = [
        shape.time / shape.temporal_extent,
        shape.height / shape.patch,
        shape.width / shape.patch,
    ];
    let tokens = checked_mul(
        checked_mul(grid[0], grid[1], OP, "token grid")?,
        grid[2],
        OP,
        "token grid",
    )?;
    let patch_volume = checked_mul(
        checked_mul(shape.temporal_extent, shape.patch, OP, "patch volume")?,
        shape.patch,
        OP,
        "patch volume",
    )?;
    let latent_len = checked_mul(
        checked_mul(
            checked_mul(shape.channels, shape.time, OP, "latent")?,
            shape.height,
            OP,
            "latent",
        )?,
        shape.width,
        OP,
        "latent",
    )?;
    if latent.len() != latent_len {
        return Err(invalid(
            OP,
            "latent",
            &format!("length {} must be {latent_len}", latent.len()),
        ));
    }
    if latent.iter().any(|value| !value.is_finite()) {
        return Err(invalid(OP, "latent", "must be finite"));
    }
    let out_len = checked_mul(
        checked_mul(tokens, shape.channels, OP, "tokens")?,
        patch_volume,
        OP,
        "tokens",
    )?;

    let mut out = Vec::with_capacity(out_len);
    for token in 0..tokens {
        let (t, h, w) = grid_position(token, grid);
        for channel in 0..shape.channels {
            for flat in 0..patch_volume {
                let dx = flat % shape.patch;
                let dy = (flat / shape.patch) % shape.patch;
                let dt = flat / (shape.patch * shape.patch);
                let index = ((channel * shape.time + t * shape.temporal_extent + dt)
                    * shape.height
                    + h * shape.patch
                    + dy)
                    * shape.width
                    + w * shape.patch
                    + dx;
                out.push(latent[index]);
            }
        }
    }

    let centers = grid.map(|size| (size - 1) as f32 / 2.0);
    let positions = (0..tokens)
        .map(|token| {
            let (t, h, w) = grid_position(token, grid);
            [
                t as f32 - centers[0],
                h as f32 - centers[1],
                w as f32 - centers[2],
            ]
        })
        .collect();
    Ok((out, positions))
}

fn grid_position(token: usize, grid: [usize; 3]) -> (usize, usize, usize) {
    let w = token % grid[2];
    let h = (token / grid[2]) % grid[1];
    let t = token / (grid[2] * grid[1]);
    (t, h, w)
}

/// Dimensions of `[tokens, heads, head_dim]` values. `rotary_dim` is split
/// into three equal even segments, one per axis, in `(t, h, w)` order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rope3dShape {
    pub tokens: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
}

/// Half-split RoPE on `[tokens, heads, head_dim]`. Within each axis segment of
/// `rotary_dim / 3`, pair `(i, i + segment / 2)` rotates by
/// `position[axis] * base[axis]^(-2i / segment)`; `head_dim > rotary_dim` is
/// copied unchanged. Zero positions are an exact identity.
pub fn rope3d(
    values: &[f32],
    out: &mut [f32],
    shape: Rope3dShape,
    positions: &[[f32; 3]],
    bases: [f32; 3],
) -> Result<(), VkError> {
    const OP: &str = "rope3d";
    require_positive(shape.tokens, OP, "tokens")?;
    require_positive(shape.heads, OP, "heads")?;
    require_positive(shape.head_dim, OP, "head_dim")?;
    if shape.rotary_dim == 0 || !shape.rotary_dim.is_multiple_of(6) {
        return Err(invalid(
            OP,
            "rotary_dim",
            "must be a positive multiple of 6",
        ));
    }
    if shape.rotary_dim > shape.head_dim {
        return Err(invalid(OP, "rotary_dim", "must not exceed head_dim"));
    }
    if positions.len() != shape.tokens {
        return Err(invalid(
            OP,
            "positions",
            &format!("length {} must be {}", positions.len(), shape.tokens),
        ));
    }
    let per_token = checked_mul(shape.heads, shape.head_dim, OP, "heads * head_dim")?;
    let len = checked_mul(shape.tokens, per_token, OP, "values")?;
    if values.len() != len {
        return Err(invalid(
            OP,
            "values",
            &format!("length {} must be {len}", values.len()),
        ));
    }
    if out.len() != len {
        return Err(invalid(
            OP,
            "output",
            &format!("length {} must be {len}", out.len()),
        ));
    }
    if positions.iter().flatten().any(|value| !value.is_finite()) {
        return Err(invalid(OP, "positions", "must be finite"));
    }
    if bases.iter().any(|base| !base.is_finite() || *base <= 0.0) {
        return Err(invalid(OP, "bases", "must be finite and positive"));
    }

    let segment = shape.rotary_dim / 3;
    let half = segment / 2;
    let mut frequencies = Vec::with_capacity(shape.rotary_dim / 2);
    for base in bases {
        for pair in 0..half {
            frequencies.push(base.powf(-2.0 * pair as f32 / segment as f32));
        }
    }
    if frequencies.iter().any(|frequency| !frequency.is_finite()) {
        return Err(invalid(OP, "frequencies", "must be finite"));
    }

    for (token, position) in positions.iter().enumerate() {
        for head in 0..shape.heads {
            let base = token * per_token + head * shape.head_dim;
            let tail = (shape.rotary_dim + base)..(shape.head_dim + base);
            out[tail.clone()].copy_from_slice(&values[tail]);
            for axis in 0..3 {
                for pair in 0..half {
                    let (sin, cos) = (position[axis] * frequencies[axis * half + pair]).sin_cos();
                    let i = base + axis * segment + pair;
                    let x = values[i];
                    let y = values[i + half];
                    out[i] = x * cos - y * sin;
                    out[i + half] = y * cos + x * sin;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // reference grids and identity assert exact f32 values
#[path = "patchify3d_rope_stub/tests.rs"]
mod tests;
