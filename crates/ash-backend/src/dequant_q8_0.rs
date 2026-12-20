//! Vulkan `Q8_0` dequantization checked against the host GGUF oracle.

use crate::{
    VkError,
    compute::{DEQUANT_Q8_0_SPIRV, GpuBuffer, Kernel, f32_from_bytes, spirv_words},
    device::{CapacityRequirements, VulkanDevice},
};
use std::sync::Arc;

/// `Q8_0` block layout: 32 signed `int8` quants after one little-endian `f16`
/// scale (GGUF-compatible: `[scale: 2 bytes][qs: 32 bytes] = 34 bytes`).
pub(crate) const Q8_0_BLOCK_VALUES: usize = 32;
/// Bytes of the `f16` scale that precedes each `Q8_0` block's quants.
pub(crate) const Q8_0_BLOCK_SCALE_BYTES: usize = 2;
/// Bytes per `Q8_0` block: `f16` scale plus 32 `int8` quants.
pub(crate) const Q8_0_BLOCK_BYTES: usize = Q8_0_BLOCK_SCALE_BYTES + Q8_0_BLOCK_VALUES;

const LOCAL_SIZE: u32 = 64;

fn invalid(message: impl Into<String>) -> VkError {
    VkError::Device(format!("dequant_q8_0: {}", message.into()))
}

/// Refuse malformed blocks and non-finite scales before any device work.
pub fn validate(bytes: &[u8], elements: usize) -> Result<usize, VkError> {
    if elements == 0 || !elements.is_multiple_of(Q8_0_BLOCK_VALUES) {
        return Err(invalid("element count must be a non-zero multiple of 32"));
    }
    let blocks = elements / Q8_0_BLOCK_VALUES;
    let expected = blocks
        .checked_mul(Q8_0_BLOCK_BYTES)
        .ok_or_else(|| invalid("payload length overflow"))?;
    if bytes.len() != expected {
        return Err(invalid("payload must hold exactly 34 bytes per 32 values"));
    }
    for (index, block) in bytes.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
        let bits = u16::from_le_bytes([block[0], block[1]]);
        if !crate::checkpoint::half_bits_to_f32(bits).is_finite() {
            return Err(invalid(format!("non-finite scale in block {index}")));
        }
    }
    Ok(blocks)
}

/// CPU dequantize Q8_0 blocks into flat f32 in GGUF storage order.
/// Only the ash-llm loader/tests consume the host oracle; under
/// ash-compute/ash-sd alone it would be dead code.
#[cfg(any(feature = "ash-llm", test))]
pub(crate) fn dequant_q8_0_cpu(bytes: &[u8], elements: usize) -> Result<Vec<f32>, VkError> {
    let _blocks = validate(bytes, elements)?;
    let mut out = Vec::with_capacity(elements);
    for block in bytes.as_chunks::<Q8_0_BLOCK_BYTES>().0 {
        let scale = crate::checkpoint::half_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for &raw in &block[2..] {
            let q = i8::from_le_bytes([raw]);
            out.push(f32::from(q) * scale);
        }
    }
    Ok(out)
}

/// One-shot `Q8_0` dequant kernel. Output is flat f32 in GGUF storage order.
pub struct Q8Dequant {
    kernel: Kernel,
}

impl Q8Dequant {
    /// Build the kernel from compile-time SPIR-V.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, VkError> {
        Ok(Self {
            kernel: Kernel::new(device, &spirv_words(DEQUANT_Q8_0_SPIRV))?,
        })
    }

    /// Dequantize validated `Q8_0` blocks on the device.
    pub fn run(&self, bytes: &[u8], elements: usize) -> Result<Vec<f32>, VkError> {
        let blocks = validate(bytes, elements)?;
        let elements_u32 =
            u32::try_from(elements).map_err(|_| invalid("element count exceeds u32"))?;
        let blocks_u32 = u32::try_from(blocks).map_err(|_| invalid("block count exceeds u32"))?;
        let output_bytes = elements
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| invalid("output length overflow"))?;
        let words: Vec<u32> = bytes
            .chunks(size_of::<u32>())
            .map(|chunk| {
                let mut word = [0_u8; size_of::<u32>()];
                word[..chunk.len()].copy_from_slice(chunk);
                u32::from_le_bytes(word)
            })
            .collect();
        let mut packed = Vec::with_capacity(words.len() * size_of::<u32>());
        for word in words {
            packed.extend_from_slice(&word.to_le_bytes());
        }
        let storage = u64::try_from(packed.len().max(output_bytes))
            .map_err(|_| invalid("buffer too large"))?;
        let local = usize::try_from(LOCAL_SIZE).expect("constant fits usize");
        let workgroups =
            u32::try_from(elements.div_ceil(local)).map_err(|_| invalid("too many workgroups"))?;
        self.kernel.device.info.admit(&CapacityRequirements {
            workgroup_count: [workgroups, 1, 1],
            storage_range: storage,
            ..CapacityRequirements::default()
        })?;
        let input = GpuBuffer::new(&self.kernel.device, &packed)?;
        let output = GpuBuffer::new(&self.kernel.device, &vec![0_u8; output_bytes])?;
        let params = GpuBuffer::new(&self.kernel.device, &elements_u32.to_le_bytes())?;
        let block_buffer = GpuBuffer::new(&self.kernel.device, &blocks_u32.to_le_bytes())?;
        let result = self.kernel.dispatch(
            &[input, output, params, block_buffer],
            [
                u64::try_from(packed.len()).map_err(|_| invalid("input too large"))?,
                u64::try_from(output_bytes).map_err(|_| invalid("output too large"))?,
                4,
                4,
            ],
            1,
            output_bytes,
            [workgroups, 1, 1],
        )?;
        Ok(f32_from_bytes(&result))
    }
}

#[cfg(test)]
#[path = "dequant_q8_0/tests.rs"]
mod tests;
