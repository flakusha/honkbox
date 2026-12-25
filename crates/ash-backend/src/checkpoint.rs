//! Strict checkpoint header readers: metadata, tensor names and byte ranges.
//!
//! The catalog already probes headers leniently for metadata; inference needs
//! the opposite — names, shapes and byte ranges that are safe to read before
//! any GPU work is queued. Weight bytes are only copied when asked for; no
//! model data is bundled.

use serde::Deserialize;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

#[cfg(test)]
pub(crate) mod fixture;
mod gguf;
mod gguf_dequant;
mod imatrix;
mod sparse_rows;

pub use gguf::{GgufMap, GgufTensor, GgufType, GgufValue};
pub use gguf_dequant::{SUPPORTED_GGML_DTYPES, decode_gguf_row, decode_gguf_tensor, row_block};
pub use imatrix::{
    DEFAULT_STATS_SCHEMA, GgufImatrix, Imatrix, ImatrixEntry, ImatrixError, ImatrixMetadata,
    parse_legacy, read_legacy, sha256_file,
};
pub use sparse_rows::SparseRows;

/// Safetensors header cap and GGUF prologue budget (bounded; 262k-token
/// vocabularies plus ~532k BPE merges exceed 16 MiB).
const MAX_HEADER: u64 = 64 * 1024 * 1024;

/// Map one diffusers-style model-spec key to its original SD 1.5 checkpoint
/// name. Mirrors the subset of vendored stable-diffusion.cpp
/// `convert_diffusers_*_to_original_sd1` used by this backend's spec.
///
/// ponytail: explicit prefixes, not a generic name-conversion engine; extend
/// only when a new spec key is added.
fn sd15_original_key(name: &str) -> Cow<'_, str> {
    let vae = name.starts_with("decoder.");
    let mut mapped = if vae {
        name.strip_prefix("decoder.")
            .expect("checked prefix")
            .to_owned()
    } else {
        name.to_owned()
    };

    if !vae {
        for (from, to) in [
            ("conv_in.", "input_blocks.0.0."),
            ("conv_norm_out.", "out.0."),
            ("conv_out.", "out.2."),
            ("time_embedding.linear_1.", "time_embed.0."),
            ("time_embedding.linear_2.", "time_embed.2."),
            ("down_blocks.0.downsamplers.0.conv.", "input_blocks.3.0.op."),
            ("up_blocks.1.upsamplers.0.conv.", "output_blocks.5.2.conv."),
            ("down_blocks.0.resnets.0.", "input_blocks.1.0."),
            ("down_blocks.0.resnets.1.", "input_blocks.2.0."),
            ("mid_block.resnets.0.", "middle_block.0."),
            ("up_blocks.1.resnets.0.", "output_blocks.3.0."),
            ("up_blocks.1.resnets.1.", "output_blocks.4.0."),
            ("norm1.", "in_layers.0."),
            ("conv1.", "in_layers.2."),
            ("norm2.", "out_layers.0."),
            ("conv2.", "out_layers.3."),
        ] {
            if let Some(pos) = mapped.find(from) {
                mapped.replace_range(pos..pos + from.len(), to);
            }
        }
    } else if let Some(rest) = mapped.strip_prefix("conv_norm_out.") {
        mapped = format!("norm_out.{rest}");
    }

    let prefix = if vae {
        "first_stage_model.decoder."
    } else {
        "model.diffusion_model."
    };
    Cow::Owned(format!("{prefix}{mapped}"))
}

#[derive(Debug, Deserialize)]
struct HeaderTensor {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// One tensor located in a safetensors file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    /// Checkpoint key (`__metadata__` is never included).
    pub name: String,
    /// Safetensors dtype name (`F32`, `F16`, …).
    pub dtype: String,
    /// Tensor dimensions, in file order.
    pub shape: Vec<usize>,
    /// Byte offset relative to the start of the data section.
    pub offset: usize,
    /// Exact byte length of the tensor payload.
    pub byte_len: usize,
}

/// Validated tensor map for one safetensors checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointMap {
    tensors: BTreeMap<String, TensorMeta>,
    data_start: u64,
    file_len: u64,
}

fn dtype_width(dtype: &str) -> Option<usize> {
    match dtype {
        "F64" | "I64" => Some(8),
        "F32" | "I32" => Some(4),
        "F16" | "BF16" | "I16" => Some(2),
        "I8" | "U8" | "BOOL" | "F8_E4M3FN" | "F8_E5M2" => Some(1),
        _ => None,
    }
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// IEEE binary16 → f32 by bit expansion (std `f16` is still unstable here).
pub(crate) fn half_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15);
    let exponent = (bits >> 10) & 0x1f;
    let fraction = u32::from(bits & 0x03ff);
    let result = if exponent == 0 {
        if fraction == 0 {
            sign << 31
        } else {
            let mut mantissa = fraction;
            let mut biased = 127 - 14;
            while mantissa & 0x0400 == 0 {
                mantissa <<= 1;
                biased -= 1;
            }
            (sign << 31) | (biased << 23) | ((mantissa & 0x03ff) << 13)
        }
    } else if exponent == 0x1f {
        (sign << 31) | 0x7f80_0000 | (fraction << 13)
    } else {
        let biased = u32::try_from(i32::from(exponent) - 15 + 127).expect("half exponent range");
        (sign << 31) | (biased << 23) | (fraction << 13)
    };
    f32::from_bits(result)
}

/// bf16 is the top 16 bits of an f32; no rounding is needed.
pub(crate) fn bfloat16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

impl CheckpointMap {
    /// Read and validate the header of `path`. No tensor payload is read.
    pub fn read(path: &Path) -> io::Result<Self> {
        let file_len = std::fs::metadata(path)?.len();
        let mut file = std::fs::File::open(path)?;
        let mut prefix = [0u8; 8];
        file.read_exact(&mut prefix)?;
        let header_len = u64::from_le_bytes(prefix);
        if header_len == 0 || header_len > MAX_HEADER || header_len > file_len.saturating_sub(8) {
            return Err(invalid("safetensors: invalid header length"));
        }
        let mut bytes =
            vec![0u8; usize::try_from(header_len).map_err(|_| invalid("header too large"))?];
        file.read_exact(&mut bytes)?;
        let header: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&bytes)
            .map_err(|e| invalid(format!("safetensors header: {e}")))?;

        let mut tensors = BTreeMap::new();
        let mut ranges = Vec::with_capacity(header.len());
        for (name, value) in header {
            if name == "__metadata__" {
                continue;
            }
            let entry: HeaderTensor = serde_json::from_value(value)
                .map_err(|e| invalid(format!("safetensors tensor '{name}': {e}")))?;
            let width = dtype_width(&entry.dtype)
                .ok_or_else(|| invalid(format!("safetensors tensor '{name}': unknown dtype")))?;
            let elements = entry.shape.iter().copied().try_fold(1usize, |acc, dim| {
                (dim > 0)
                    .then_some(acc)
                    .and_then(|acc| acc.checked_mul(dim))
            });
            let elements = elements.ok_or_else(|| {
                invalid(format!(
                    "safetensors tensor '{name}': empty or overflowing shape"
                ))
            })?;
            let byte_len = elements.checked_mul(width).ok_or_else(|| {
                invalid(format!("safetensors tensor '{name}': byte length overflow"))
            })?;
            let [start, end] = entry.data_offsets;
            if end.checked_sub(start) != Some(byte_len) {
                return Err(invalid(format!(
                    "safetensors tensor '{name}': offsets do not match shape and dtype"
                )));
            }
            ranges.push((start, end));
            tensors.insert(
                name.clone(),
                TensorMeta {
                    name,
                    dtype: entry.dtype,
                    shape: entry.shape,
                    offset: start,
                    byte_len,
                },
            );
        }

        ranges.sort_unstable();
        let mut cursor = 0usize;
        for (start, end) in ranges {
            if start != cursor {
                return Err(invalid("safetensors: tensor ranges overlap or leave gaps"));
            }
            cursor = end;
        }
        let data_start = 8u64
            .checked_add(header_len)
            .ok_or_else(|| invalid("safetensors: data start overflow"))?;
        let data_len =
            u64::try_from(cursor).map_err(|_| invalid("safetensors: data section exceeds u64"))?;
        if data_start
            .checked_add(data_len)
            .is_none_or(|end| end > file_len)
        {
            return Err(invalid("safetensors: tensor data exceeds file length"));
        }
        Ok(Self {
            tensors,
            data_start,
            file_len,
        })
    }

    /// Look up one tensor by checkpoint key.
    pub fn get(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }

    /// Look up a model-spec key in spec-local and single-file layouts.
    ///
    /// Exact matches win. Specs use diffusers names; single-file SD 1.5
    /// checkpoints use the original names mapped by
    /// `sd15_original_key`. Fixtures with bare keys keep working.
    pub fn get_aliased(&self, name: &str) -> Option<&TensorMeta> {
        if let Some(meta) = self.tensors.get(name) {
            return Some(meta);
        }
        let alias = sd15_original_key(name);
        if let Some(meta) = self.tensors.get(alias.as_ref()) {
            return Some(meta);
        }
        // Spec-local fixture layout: spec name with only the family prefix.
        let prefix = if name.starts_with("decoder.") {
            "first_stage_model."
        } else {
            "model.diffusion_model."
        };
        self.tensors.get(&format!("{prefix}{name}"))
    }

    /// Number of tensors in the map.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// True when the checkpoint declares no tensors.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// All tensor names in the map.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Byte offset of the data section in the file.
    pub fn data_start(&self) -> u64 {
        self.data_start
    }

    /// Total file length observed at read time.
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Read one tensor's payload bytes from the file.
    pub fn read_tensor(&self, path: &Path, name: &str) -> io::Result<Vec<u8>> {
        let meta = self
            .get(name)
            .ok_or_else(|| invalid(format!("safetensors: no tensor named '{name}'")))?;
        let mut file = std::fs::File::open(path)?;
        let offset = self
            .data_start
            .checked_add(u64::try_from(meta.offset).map_err(|_| invalid("offset exceeds u64"))?)
            .ok_or_else(|| invalid("tensor offset overflow"))?;
        file.seek(SeekFrom::Start(offset))?;
        let mut bytes = vec![0u8; meta.byte_len];
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }
}

#[cfg(test)]
#[path = "checkpoint/tests.rs"]
mod tests;
