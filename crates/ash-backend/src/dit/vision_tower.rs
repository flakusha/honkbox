//! Disconnected CPU Qwen3-VL-style vision tower composed from landed primitives.
//!
//! The caller supplies the latent, dtype tag, projection and token policy: no
//! model download, bundling, HTTP availability claim, device, route or
//! cross-call state. 3D patchify and 3D RoPE come from
//! [`crate::patchify3d_rope_stub`], row normalization from
//! [`crate::model::decoder_ops`], matrix multiply from [`crate::dit::block`]
//! and pooling from [`crate::embedding_pool`]. An in-process Qwen3-VL runtime
//! is an explicit non-goal.
//!
//! ponytail: host-f32 reference; add a shader only if a profiled real
//! checkpoint shows the gather/rope copies dominate a denoising step.

#![allow(clippy::cast_precision_loss)]

use crate::VkError;
use crate::dit::block::matmul_rows;
use crate::embedding_pool::{PoolMode, l2_normalize, pool_rows};
use crate::model::decoder_ops::rms_norm;
use crate::patchify3d_rope_stub::{Patch3d, Rope3dShape, patchify3d, rope3d};

fn invalid(message: impl Into<String>) -> VkError {
    VkError::Device(format!("vision_tower: {}", message.into()))
}

fn area(a: usize, b: usize, field: &str) -> Result<usize, VkError> {
    a.checked_mul(b)
        .ok_or_else(|| invalid(format!("'{field}' element count overflow")))
}

fn require_len(actual: usize, expected: usize, field: &str) -> Result<(), VkError> {
    if actual == expected {
        Ok(())
    } else {
        Err(invalid(format!(
            "'{field}' length {actual} must be {expected}"
        )))
    }
}

fn require_finite(values: &[f32], field: &str) -> Result<(), VkError> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(invalid(format!("'{field}' must be finite")))
    }
}

/// Weight dtype tag supplied with the caller's decoded f32 values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionDtype {
    F32,
    F16,
    Bf16,
}

/// Published-weight family: BF16-only families never admit F16 payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionFamily {
    Qwen3VlBf16Only,
    Flexible,
}

/// Named dtype admission before any latent or projection value is read.
pub fn admit_dtype(family: VisionFamily, dtype: VisionDtype) -> Result<(), VkError> {
    match (family, dtype) {
        (_, VisionDtype::F32) | (_, VisionDtype::Bf16) => Ok(()),
        (VisionFamily::Flexible, VisionDtype::F16) => Ok(()),
        (VisionFamily::Qwen3VlBf16Only, VisionDtype::F16) => {
            Err(invalid("dtype F16 is not admitted for a BF16-only family"))
        }
    }
}

/// Geometry of one vision tower; patch geometry is the landed `Patch3d`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisionTowerGeometry {
    pub shape: Patch3d,
    pub out_dim: usize,
    pub heads: usize,
    pub rotary_dim: usize,
    pub bases: [f32; 3],
    pub eps: f32,
    pub max_tokens: usize,
}

impl VisionTowerGeometry {
    /// Reject impossible geometry before any latent is gathered.
    pub fn validate(&self) -> Result<(), VkError> {
        for (field, value) in [
            ("out_dim", self.out_dim),
            ("heads", self.heads),
            ("rotary_dim", self.rotary_dim),
            ("max_tokens", self.max_tokens),
        ] {
            if value == 0 {
                return Err(invalid(format!("geometry: '{field}' must be non-zero")));
            }
        }
        if !self.out_dim.is_multiple_of(self.heads) {
            return Err(invalid("geometry: 'heads' must divide 'out_dim'"));
        }
        if self.rotary_dim % 6 != 0 {
            return Err(invalid("geometry: 'rotary_dim' must be a multiple of 6"));
        }
        if self.rotary_dim > self.out_dim / self.heads {
            return Err(invalid("geometry: 'rotary_dim' must not exceed head_dim"));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(invalid("geometry: 'eps' must be finite and positive"));
        }
        if self
            .bases
            .iter()
            .any(|base| !base.is_finite() || *base <= 0.0)
        {
            return Err(invalid("geometry: 'bases' must be finite and positive"));
        }
        Ok(())
    }
}

/// Caller-owned projection and normalization parameters.
#[derive(Debug, Clone, Copy)]
pub struct VisionTowerWeights<'a> {
    /// `[channels * temporal_extent * patch * patch, out_dim]`.
    pub projection: &'a [f32],
    /// `[out_dim]` RMSNorm gain.
    pub norm_gain: &'a [f32],
}

/// Run the tower over a caller-supplied `[channels, time, height, width]` latent.
///
/// `valid` is a caller-owned mask over the derived token count. Every refusal
/// is named and happens before the corresponding buffer is written.
pub fn run_vision_tower(
    latent: &[f32],
    geometry: VisionTowerGeometry,
    family: VisionFamily,
    dtype: VisionDtype,
    weights: &VisionTowerWeights<'_>,
    valid: &[bool],
    mode: PoolMode,
) -> Result<Vec<f32>, VkError> {
    admit_dtype(family, dtype)?;
    geometry.validate()?;
    let (tokens, positions) = patchify3d(latent, geometry.shape)
        .map_err(|error| invalid(format!("patchify3d refused: {error}")))?;
    if tokens.len() > geometry.max_tokens {
        return Err(invalid(format!(
            "geometry: token count {} exceeds max_tokens {}",
            tokens.len(),
            geometry.max_tokens
        )));
    }
    let token_count = positions.len();
    require_len(valid.len(), token_count, "valid")?;
    if valid.iter().all(|&flag| !flag) {
        return Err(invalid("valid mask has no tokens"));
    }

    let patch_volume = area(
        geometry.shape.temporal_extent,
        area(geometry.shape.patch, geometry.shape.patch, "patch area")?,
        "patch volume",
    )?;
    let inner = area(geometry.shape.channels, patch_volume, "projection inner")?;
    require_len(
        weights.projection.len(),
        area(inner, geometry.out_dim, "projection")?,
        "projection",
    )?;
    require_finite(weights.projection, "projection")?;
    require_len(weights.norm_gain.len(), geometry.out_dim, "norm_gain")?;
    require_finite(weights.norm_gain, "norm_gain")?;

    let mut projected = vec![0.0_f32; area(token_count, geometry.out_dim, "projected")?];
    matmul_rows(
        &tokens,
        weights.projection,
        &mut projected,
        token_count,
        inner,
        geometry.out_dim,
    )
    .map_err(|error| invalid(format!("projection: {error}")))?;
    require_finite(&projected, "projected")?;

    let head_dim = geometry.out_dim / geometry.heads;
    let mut rotated = vec![0.0_f32; projected.len()];
    rope3d(
        &projected,
        &mut rotated,
        Rope3dShape {
            tokens: token_count,
            heads: geometry.heads,
            head_dim,
            rotary_dim: geometry.rotary_dim,
        },
        &positions,
        geometry.bases,
    )
    .map_err(|error| invalid(format!("rope3d refused: {error}")))?;
    require_finite(&rotated, "rotated")?;

    let mut normalized = vec![0.0_f32; rotated.len()];
    rms_norm(
        &rotated,
        &mut normalized,
        token_count,
        geometry.out_dim,
        weights.norm_gain,
        geometry.eps,
    )
    .map_err(|error| invalid(format!("rms_norm: {error}")))?;

    let mut pooled = pool_rows(&normalized, token_count, geometry.out_dim, valid, mode)
        .map_err(|error| invalid(format!("pool: {error}")))?;
    l2_normalize(&mut pooled).map_err(|error| invalid(format!("normalize: {error}")))?;
    Ok(pooled)
}
