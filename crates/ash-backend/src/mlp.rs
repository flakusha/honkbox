//! Transformer MLP stage: `GELU` activation and a two-matrix feed-forward
//! block composed from the shared Vulkan kernels.
//!
//! Projections and biases stay with the caller — no model weights are bundled
//! and no token sequence is produced here.

use crate::{
    VkError,
    compute::{
        ElementwiseAdd, GELU_SPIRV, GpuBuffer, Kernel, QUICK_GELU_SPIRV, f32_bytes, f32_from_bytes,
        spirv_words,
    },
    device::{CapacityRequirements, VulkanDevice},
    matmul::MatMul,
};
use std::sync::Arc;

const ELEMENTS_PER_GROUP: usize = 64;

/// Selects the elementwise activation used by the MLP block.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Activation {
    /// Tanh-approximated GELU: `0.5*x*(1 + tanh(0.7978846*(x + 0.044715*x^3)))`.
    TanhGelu,
    /// Sigmoid-approximated GELU: `x / (1 + exp(-1.702*x))`.
    QuickGelu,
}

/// Reusable pipeline for elementwise GELU activations.
pub struct Gelu {
    tanh: Kernel,
    quick: Kernel,
}

impl Gelu {
    /// Compile-time-embedded SPIR-V → shader module, layout and pipeline.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        Ok(Self {
            tanh: Kernel::new(Arc::clone(&device), &spirv_words(GELU_SPIRV))?,
            quick: Kernel::new(device, &spirv_words(QUICK_GELU_SPIRV))?,
        })
    }

    /// Apply the selected activation elementwise; rejects an empty input.
    pub fn run_with_activation(
        &self,
        values: &[f32],
        activation: Activation,
    ) -> Result<Vec<f32>, VkError> {
        let kernel = match activation {
            Activation::TanhGelu => &self.tanh,
            Activation::QuickGelu => &self.quick,
        };
        if values.is_empty() {
            return Err(VkError::Device("gelu: input must not be empty".into()));
        }
        let count = u32::try_from(values.len())
            .map_err(|_| VkError::Device("gelu: too many elements".into()))?;
        let bytes = values
            .len()
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| VkError::Device("gelu: byte length overflow".into()))?;
        let bytes_u64 =
            u64::try_from(bytes).map_err(|_| VkError::Device("gelu: buffer too large".into()))?;
        let workgroups = u32::try_from(values.len().div_ceil(ELEMENTS_PER_GROUP))
            .map_err(|_| VkError::Device("gelu: too many workgroups".into()))?;

        kernel.device.info.admit(&CapacityRequirements {
            workgroup_count: [workgroups, 1, 1],
            storage_range: bytes_u64,
            ..CapacityRequirements::default()
        })?;

        let input = GpuBuffer::new(&kernel.device, &f32_bytes(values))?;
        let spare = GpuBuffer::new(&kernel.device, &[0u8; 4])?;
        let output = GpuBuffer::new(&kernel.device, &vec![0u8; bytes])?;
        let shape = GpuBuffer::new(&kernel.device, &count.to_le_bytes())?;
        let result = kernel.dispatch(
            &[input, spare, output, shape],
            [bytes_u64, 4, bytes_u64, 4],
            2,
            bytes,
            [workgroups, 1, 1],
        )?;
        Ok(f32_from_bytes(&result))
    }

    /// Apply tanh-approximated GELU elementwise; rejects an empty input.
    pub fn run(&self, values: &[f32]) -> Result<Vec<f32>, VkError> {
        self.run_with_activation(values, Activation::TanhGelu)
    }
}

/// `w2 · GELU(w1 · x)` for a `rows × dim` input batch.
pub struct FeedForward {
    expand: MatMul,
    activation: Gelu,
    project: MatMul,
    add: ElementwiseAdd,
}

impl FeedForward {
    /// Pipelines: expand matmul, both GELU activations, project matmul, bias add.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        Ok(Self {
            expand: MatMul::new(Arc::clone(&device))?,
            activation: Gelu::new(Arc::clone(&device))?,
            project: MatMul::new(Arc::clone(&device))?,
            add: ElementwiseAdd::new(device)?,
        })
    }

    /// Run one MLP block with optional row-wise biases and the selected
    /// activation. Empty slices mean "no bias".
    #[allow(clippy::too_many_arguments)] // two matrices + two biases + shape + activation
    pub fn run_with_bias_activation(
        &self,
        input: &[f32],
        w1: &[f32],
        b1: &[f32],
        w2: &[f32],
        b2: &[f32],
        rows: usize,
        dim: usize,
        hidden: usize,
        activation: Activation,
    ) -> Result<Vec<f32>, VkError> {
        let mut expanded = self.expand.run(input, w1, rows, dim, hidden)?;
        if !b1.is_empty() {
            expanded = self.add.run_broadcast(&expanded, b1)?;
        }
        let activated = self.activation.run_with_activation(&expanded, activation)?;
        let mut projected = self.project.run(&activated, w2, rows, hidden, dim)?;
        if !b2.is_empty() {
            projected = self.add.run_broadcast(&projected, b2)?;
        }
        Ok(projected)
    }

    /// Run one MLP block with optional row-wise biases, using tanh GELU.
    #[allow(clippy::too_many_arguments)] // kernel signature: two matrices + two biases + shape
    pub fn run_with_bias(
        &self,
        input: &[f32],
        w1: &[f32],
        b1: &[f32],
        w2: &[f32],
        b2: &[f32],
        rows: usize,
        dim: usize,
        hidden: usize,
    ) -> Result<Vec<f32>, VkError> {
        self.run_with_bias_activation(
            input,
            w1,
            b1,
            w2,
            b2,
            rows,
            dim,
            hidden,
            Activation::TanhGelu,
        )
    }

    /// Run one MLP block with caller-supplied `[dim, hidden]` and
    /// `[hidden, dim]` row-major weight matrices.
    pub fn run(
        &self,
        input: &[f32],
        w1: &[f32],
        w2: &[f32],
        rows: usize,
        dim: usize,
        hidden: usize,
    ) -> Result<Vec<f32>, VkError> {
        self.run_with_bias(input, w1, &[], w2, &[], rows, dim, hidden)
    }
}

#[cfg(test)]
#[path = "mlp/tests.rs"]
mod tests;
