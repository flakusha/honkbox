//! Classifier-free guidance and the text-conditioning container it consumes.
//!
//! Text encoding is deliberately not here: CLIP tokenization needs vocab and
//! merge assets plus an encoder checkpoint. Callers supply embeddings; nothing
//! is derived from a prompt string, so no embedding or image is faked.

use crate::{
    VkError,
    compute::{CFG_GUIDANCE_SPIRV, GpuBuffer, Kernel, f32_bytes, f32_from_bytes, spirv_words},
    device::{CapacityRequirements, VulkanDevice},
};
use std::sync::Arc;

const LOCAL_SIZE: usize = 64;

/// Positive/negative text embeddings for one conditioning batch.
#[derive(Debug, Clone, PartialEq)]
pub struct TextConditioning {
    positive: Vec<f32>,
    negative: Vec<f32>,
    tokens: usize,
    dim: usize,
}

impl TextConditioning {
    /// Accept only finite, equally shaped positive and negative embeddings.
    pub fn new(
        positive: Vec<f32>,
        negative: Vec<f32>,
        tokens: usize,
        dim: usize,
    ) -> Result<Self, VkError> {
        let invalid = || {
            VkError::Device("conditioning: finite, equally shaped token embeddings required".into())
        };
        let len = tokens.checked_mul(dim).ok_or_else(invalid)?;
        if tokens == 0
            || dim == 0
            || positive.len() != len
            || negative.len() != len
            || !positive.iter().all(|v| v.is_finite())
            || !negative.iter().all(|v| v.is_finite())
        {
            return Err(invalid());
        }
        Ok(Self {
            positive,
            negative,
            tokens,
            dim,
        })
    }

    /// Conditional token states.
    pub fn positive(&self) -> &[f32] {
        &self.positive
    }

    /// Unconditional token states.
    pub fn negative(&self) -> &[f32] {
        &self.negative
    }

    /// Number of tokens in each embedding.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Per-token embedding width.
    pub fn dim(&self) -> usize {
        self.dim
    }
}

/// CPU form of final-prediction `CFG`, shared by synthetic proofs.
///
/// `scale == 1.0` returns the conditional vector unchanged.
pub fn blend_cpu(
    conditional: &[f32],
    unconditional: &[f32],
    scale: f32,
) -> Result<Vec<f32>, VkError> {
    let invalid =
        || VkError::Device("cfg: non-empty vectors of equal length and scale > 0 required".into());
    if !scale.is_finite() || scale <= 0.0 {
        return Err(invalid());
    }
    if conditional.is_empty() || conditional.len() != unconditional.len() {
        return Err(invalid());
    }
    Ok(conditional
        .iter()
        .zip(unconditional)
        .map(|(cond, uncond)| uncond + scale * (cond - uncond))
        .collect())
}

/// Reusable pipeline for `uncond + scale * (cond - uncond)`.
pub struct Cfg {
    kernel: Kernel,
}

impl Cfg {
    /// Compile-time-embedded SPIR-V → shader module, layout and pipeline.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        Ok(Self {
            kernel: Kernel::new(device, &spirv_words(CFG_GUIDANCE_SPIRV))?,
        })
    }

    /// Blend conditional and unconditional vectors with guidance `scale`.
    ///
    /// `scale == 1.0` returns the conditional vector unchanged.
    pub fn run(
        &self,
        conditional: &[f32],
        unconditional: &[f32],
        scale: f32,
    ) -> Result<Vec<f32>, VkError> {
        let invalid = || {
            VkError::Device("cfg: non-empty vectors of equal length and scale > 0 required".into())
        };
        if !scale.is_finite() || scale <= 0.0 {
            return Err(invalid());
        }
        if conditional.is_empty() || conditional.len() != unconditional.len() {
            return Err(invalid());
        }
        let length = u32::try_from(conditional.len()).map_err(|_| invalid())?;
        let bytes = conditional
            .len()
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| VkError::Device("cfg: byte length overflow".into()))?;
        let bytes_u64 =
            u64::try_from(bytes).map_err(|_| VkError::Device("cfg: buffer too large".into()))?;
        let workgroups = u32::try_from(conditional.len().div_ceil(LOCAL_SIZE))
            .map_err(|_| VkError::Device("cfg: too many elements".into()))?;

        self.kernel.device.info.admit(&CapacityRequirements {
            workgroup_count: [workgroups, 1, 1],
            storage_range: bytes_u64,
            ..CapacityRequirements::default()
        })?;

        let params = [length, scale.to_bits()]
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect::<Vec<u8>>();
        let cond_buf = GpuBuffer::new(&self.kernel.device, &f32_bytes(conditional))?;
        let uncond_buf = GpuBuffer::new(&self.kernel.device, &f32_bytes(unconditional))?;
        let output = GpuBuffer::new(&self.kernel.device, &vec![0u8; bytes])?;
        let params_buf = GpuBuffer::new(&self.kernel.device, &params)?;
        let result = self.kernel.dispatch(
            &[cond_buf, uncond_buf, output, params_buf],
            [bytes_u64, bytes_u64, bytes_u64, 8],
            2,
            bytes,
            [workgroups, 1, 1],
        )?;
        Ok(f32_from_bytes(&result))
    }
}

#[cfg(test)]
#[path = "conditioning/tests.rs"]
mod tests;
