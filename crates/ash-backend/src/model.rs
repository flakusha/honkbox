//! Ops vocabulary and declarative model contracts.
//!
//! A model is an ordered list of compute passes. New passes arrive as new
//! [`Op`] variants plus a kernel module; dispatch, buffers and admission stay
//! shared. Checkpoint tensor names live in [`crate::model_spec`]; this module
//! only declares the compute passes a device must admit.

#[path = "decoder_ops.rs"]
pub mod decoder_ops;

use crate::{
    VkError,
    device::{CapacityRequirements, PhysicalDeviceInfo},
};

/// Compute passes the backend can schedule. Add a variant when a kernel lands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    /// `out[i] = lhs[i] + rhs[i]`.
    ElementwiseAdd,
    /// Row-major `C = A * B`.
    MatMul,
    /// Stable row-wise normalization.
    Softmax,
    /// Scaled dot-product attention (composed from matmul + softmax).
    Attention,
    /// Affine row-wise layer norm.
    LayerNorm,
    /// Direct NCHW convolution.
    Conv2d,
    /// Elementwise `SiLU` activation.
    Silu,
    /// NCHW group normalization.
    GroupNorm,
    /// NCHW transposed convolution (VAE upsampling).
    ConvTranspose2d,
    /// One DDIM eta=0 scheduler step over a latent tensor.
    SamplingStep,
    /// Classifier-free guidance on conditional/unconditional vectors.
    ClassifierFreeGuidance,
    /// Row gather from a token/positional embedding table.
    EmbeddingGather,
    /// Elementwise GELU (tanh approximation).
    Gelu,
    /// Row/column transpose of a f32 matrix.
    Transpose,
    /// Row-wise RMS normalization with a per-column gain.
    RmsNorm,
    /// Half-split rotary position embedding over `[rows, heads, head_dim]`.
    Rope,
    /// Elementwise `silu(gate) * up` gated activation.
    SwiGlu,
    /// Per-head RMS normalization of Q/K heads.
    QkNorm,
    /// One-shot depthwise causal short convolution.
    ShortConv,
}

impl Op {
    /// Static floor for this pass; per-call shapes are checked again in `run`.
    pub fn requirements(self) -> CapacityRequirements {
        match self {
            Self::ElementwiseAdd | Self::Silu | Self::Gelu | Self::SwiGlu => {
                CapacityRequirements {
                    workgroup_count: [1, 1, 1],
                    storage_range: 4, // length uniform
                    ..CapacityRequirements::default()
                }
            }
            Self::MatMul
            | Self::Attention
            | Self::LayerNorm
            | Self::EmbeddingGather
            | Self::Transpose => {
                CapacityRequirements {
                    workgroup_count: [1, 1, 1],
                    storage_range: 12, // shape/param buffer
                    ..CapacityRequirements::default()
                }
            }
            Self::RmsNorm | Self::QkNorm | Self::Rope | Self::ShortConv => {
                CapacityRequirements {
                    workgroup_count: [1, 1, 1],
                    storage_range: 24, // up to six shape/parameter u32s
                    ..CapacityRequirements::default()
                }
            }
            Self::Softmax | Self::ClassifierFreeGuidance => CapacityRequirements {
                workgroup_count: [1, 1, 1],
                storage_range: 8, // two shape/scale u32s
                ..CapacityRequirements::default()
            },
            Self::Conv2d | Self::ConvTranspose2d => CapacityRequirements {
                workgroup_count: [1, 1, 1],
                storage_range: 40, // ten shape u32s
                ..CapacityRequirements::default()
            },
            Self::GroupNorm => CapacityRequirements {
                workgroup_count: [1, 1, 1],
                storage_range: 24, // six shape u32s
                ..CapacityRequirements::default()
            },
            Self::SamplingStep => CapacityRequirements {
                workgroup_count: [1, 1, 1],
                storage_range: 20, // length + four alpha u32s
                ..CapacityRequirements::default()
            },
        }
    }
}

/// A model expressed as an ordered pass list.
#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    /// Human-readable model family name (diagnostics only).
    pub name: &'static str,
    /// Passes in execution order.
    pub ops: &'static [Op],
}

impl ModelSpec {
    /// Reject a device that cannot satisfy any pass's static floor.
    pub fn validate(self, info: &PhysicalDeviceInfo) -> Result<(), VkError> {
        for &op in self.ops {
            info.admit(&op.requirements())?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "model/tests.rs"]
mod tests;
