//! Safetensors → `UnetInputWeights`: key lookup, shape checks, f32 decode.
//!
//! Callers name the four checkpoint keys explicitly. No model family is
//! assumed: SD 1.x/2.x and SDXL place the first convolution and its norms
//! under different paths, and guessing would bind the wrong tensors silently.

use crate::{
    checkpoint::{CheckpointMap, TensorMeta, bfloat16_bits_to_f32, half_bits_to_f32},
    unet_input::UnetInputShape,
};
use std::io::{self, ErrorKind};
use std::path::Path;

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message.into())
}

/// Checkpoint keys for one convolution + norm block.
#[derive(Debug, Clone, Copy)]
pub struct UnetInputKeys<'a> {
    /// `[out_c, in_c, kernel, kernel]` tensor.
    pub kernel: &'a str,
    /// `[out_c]` tensor.
    pub bias: &'a str,
    /// `[out_c]` group-norm gain tensor.
    pub gamma: &'a str,
    /// `[out_c]` group-norm bias tensor.
    pub beta: &'a str,
}

/// Decoded f32 tensors ready to borrow into `UnetInputWeights`.
pub struct UnetInputTensors {
    /// Convolution kernel in row-major `[out_c, in_c, k, k]` order.
    pub kernel: Vec<f32>,
    /// Convolution bias.
    pub bias: Vec<f32>,
    /// Group-norm gain.
    pub gamma: Vec<f32>,
    /// Group-norm bias.
    pub beta: Vec<f32>,
}

pub(crate) fn decode(bytes: &[u8], meta: &TensorMeta) -> io::Result<Vec<f32>> {
    let expected = meta.byte_len;
    if bytes.len() != expected {
        return Err(invalid(format!(
            "tensor '{}': read {} bytes, expected {expected}",
            meta.name,
            bytes.len()
        )));
    }
    match meta.dtype.as_str() {
        "F32" => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| Ok(f32::from_le_bytes(*chunk)))
            .collect(),
        "F16" => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| Ok(half_bits_to_f32(u16::from_le_bytes(*chunk))))
            .collect(),
        "BF16" => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| Ok(bfloat16_bits_to_f32(u16::from_le_bytes(*chunk))))
            .collect(),
        other => Err(invalid(format!(
            "tensor '{}': dtype '{other}' cannot be converted to f32",
            meta.name
        ))),
    }
}

/// Read one declared tensor as f32. Callers validate the shape first.
pub fn load_tensor(
    map: &CheckpointMap,
    path: &Path,
    name: &str,
    expected_shape: &[usize],
) -> io::Result<Vec<f32>> {
    let meta = map
        .get_aliased(name)
        .ok_or_else(|| invalid(format!("checkpoint missing tensor '{name}'")))?;
    if meta.shape != expected_shape {
        return Err(invalid(format!(
            "tensor '{name}' has shape {:?}, expected {expected_shape:?}",
            meta.shape
        )));
    }
    // Read by the canonical checkpoint name: `get_aliased` may have matched
    // an original single-file key that differs from the spec-style `name`.
    decode(&map.read_tensor(path, &meta.name)?, meta)
}

/// Load and validate the four tensors described by `keys` for `shape`.
///
/// Every tensor is checked against its expected shape before any bytes are
/// read, so a mismatched checkpoint fails without loading the whole payload.
pub fn load_unet_input(
    map: &CheckpointMap,
    path: &Path,
    keys: &UnetInputKeys<'_>,
    shape: UnetInputShape,
) -> io::Result<UnetInputTensors> {
    let kernel_shape = [shape.out_c, shape.in_c, shape.kernel, shape.kernel];
    let channel_shape = [shape.out_c];
    for (name, expected) in [
        (keys.kernel, &kernel_shape[..]),
        (keys.bias, &channel_shape[..]),
        (keys.gamma, &channel_shape[..]),
        (keys.beta, &channel_shape[..]),
    ] {
        let meta = map
            .get_aliased(name)
            .ok_or_else(|| invalid(format!("checkpoint missing tensor '{name}'")))?;
        if meta.shape != expected {
            return Err(invalid(format!(
                "tensor '{name}' has shape {:?}, expected {expected:?}",
                meta.shape
            )));
        }
    }
    Ok(UnetInputTensors {
        kernel: load_tensor(map, path, keys.kernel, &kernel_shape)?,
        bias: load_tensor(map, path, keys.bias, &channel_shape)?,
        gamma: load_tensor(map, path, keys.gamma, &channel_shape)?,
        beta: load_tensor(map, path, keys.beta, &channel_shape)?,
    })
}

#[cfg(test)]
#[path = "unet_checkpoint/tests.rs"]
mod tests;
