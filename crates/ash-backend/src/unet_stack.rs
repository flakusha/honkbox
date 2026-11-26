//! Stack `UnetInputBlock`s with per-block checkpoint keys and chained shapes.
//!
//! Still one stage type only: no timestep embedding, attention or residual
//! path. A real `predict` closure needs those before it can be honest.

use crate::{
    VkError,
    checkpoint::CheckpointMap,
    device::VulkanDevice,
    unet_checkpoint::{UnetInputKeys, load_unet_input},
    unet_input::{UnetInputBlock, UnetInputShape, UnetInputWeights},
};
use std::error::Error;
use std::fmt;
use std::io;
use std::path::Path;
use std::sync::Arc;

/// Checkpoint keys plus geometry for one stacked block.
#[derive(Debug, Clone, Copy)]
pub struct UnetStackBlockSpec<'a> {
    /// Four tensor names for this block.
    pub keys: UnetInputKeys<'a>,
    /// NCHW geometry; must chain with the preceding block.
    pub shape: UnetInputShape,
}

/// Failure while loading or running the stack.
#[derive(Debug)]
pub enum UnetStackError {
    /// Checkpoint read, key lookup or dtype failure.
    Io(io::Error),
    /// Vulkan dispatch or capacity failure.
    Vk(VkError),
    /// Block count or adjacent shape mismatch.
    Shape(String),
}

impl fmt::Display for UnetStackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "unet stack checkpoint: {e}"),
            Self::Vk(e) => write!(f, "unet stack dispatch: {e}"),
            Self::Shape(msg) => write!(f, "unet stack shape: {msg}"),
        }
    }
}

impl Error for UnetStackError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Vk(e) => Some(e),
            Self::Shape(_) => None,
        }
    }
}

impl From<UnetStackError> for VkError {
    fn from(error: UnetStackError) -> Self {
        Self::Device(error.to_string())
    }
}

impl From<io::Error> for UnetStackError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<VkError> for UnetStackError {
    fn from(value: VkError) -> Self {
        Self::Vk(value)
    }
}

/// Fixed-depth stack of input-style blocks over one checkpoint.
pub struct UnetStack {
    blocks: Vec<UnetInputBlock>,
}

impl UnetStack {
    /// Instantiate `blocks` pipelines.
    pub fn new(device: &Arc<VulkanDevice>, blocks: usize) -> Result<Self, VkError> {
        let mut pipelines = Vec::with_capacity(blocks);
        for _ in 0..blocks {
            pipelines.push(UnetInputBlock::new(Arc::clone(device))?);
        }
        Ok(Self { blocks: pipelines })
    }

    /// Validate the chain, load each block's tensors, then run in order.
    pub fn run(
        &self,
        input: &[f32],
        map: &CheckpointMap,
        path: &Path,
        specs: &[UnetStackBlockSpec<'_>],
        eps: f32,
    ) -> Result<Vec<f32>, UnetStackError> {
        if specs.len() != self.blocks.len() || specs.is_empty() {
            return Err(UnetStackError::Shape(format!(
                "expected {} block specs, got {}",
                self.blocks.len(),
                specs.len()
            )));
        }
        for (index, spec) in specs.iter().enumerate() {
            let Some(previous) = index.checked_sub(1).map(|i| &specs[i].shape) else {
                continue;
            };
            let prev_h = UnetInputShape::out_side(
                previous.in_h,
                previous.kernel,
                previous.stride,
                previous.padding,
            )
            .ok_or_else(|| UnetStackError::Shape("previous block: invalid height".into()))?;
            let prev_w = UnetInputShape::out_side(
                previous.in_w,
                previous.kernel,
                previous.stride,
                previous.padding,
            )
            .ok_or_else(|| UnetStackError::Shape("previous block: invalid width".into()))?;
            if previous.out_c != spec.shape.in_c
                || prev_h != spec.shape.in_h
                || prev_w != spec.shape.in_w
            {
                return Err(UnetStackError::Shape(format!(
                    "block {index}: input {}x{}x{} does not follow block {} output {prev_h}x{prev_w}x{}",
                    spec.shape.in_c,
                    spec.shape.in_h,
                    spec.shape.in_w,
                    index - 1,
                    previous.out_c
                )));
            }
        }

        let mut hidden = input.to_vec();
        for (block, spec) in self.blocks.iter().zip(specs) {
            let tensors = load_unet_input(map, path, &spec.keys, spec.shape)?;
            let weights = UnetInputWeights {
                kernel: &tensors.kernel,
                bias: &tensors.bias,
                gamma: &tensors.gamma,
                beta: &tensors.beta,
            };
            hidden = block.run(&hidden, &weights, spec.shape, eps)?;
        }
        Ok(hidden)
    }
}

#[cfg(test)]
#[path = "unet_stack/tests.rs"]
mod tests;
