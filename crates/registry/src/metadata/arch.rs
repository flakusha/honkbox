//! The `<arch>.*` keys the catalog probe captures on its single header pass:
//! the block counts that separate a chat model from a multi-token-prediction
//! (MTP) sidecar. Keys match by exact suffix after the declared architecture,
//! so an unknown or absent architecture captures nothing.

use std::fs::File;

use super::{read_gguf_string, read_u32, read_u64, skip_bytes};

/// Tensor infos walked after the KV section: room for every `blk.<n>.*` name
/// in any real file, bounded so a corrupt count cannot stall a scan.
const MAX_TENSOR_INFOS: u64 = 1 << 20;

/// Block facts of one GGUF header.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct ArchMetadata {
    /// `<arch>.block_count`.
    pub block_count: Option<u32>,
    /// `<arch>.nextn_predict_layers`: blocks reserved for multi-token
    /// prediction (absent or `0` on a plain model).
    pub nextn_predict_layers: Option<u32>,
    /// Lowest `blk.<n>.*` index among the tensor infos that follow the KV
    /// section; `None` when the file declares no block tensors or the walk
    /// could not reach them. An MTP sidecar carries only its top block, so
    /// this is the trunk's layer count there and `0` on a full model.
    pub first_tensor_block: Option<u32>,
}

impl ArchMetadata {
    /// Consume the value of `key` when it is `<arch>.<captured field>`.
    /// `None` leaves the value unread for the caller's own handling;
    /// `Some(true)` captured it, `Some(false)` says the walk must stop.
    pub(crate) fn take(
        &mut self,
        arch: Option<&str>,
        key: &str,
        value_type: u32,
        file: &mut File,
    ) -> Option<bool> {
        let field = key.strip_prefix(arch?)?.strip_prefix('.')?;
        let slot = match field {
            "block_count" => &mut self.block_count,
            "nextn_predict_layers" => &mut self.nextn_predict_layers,
            _ => return None,
        };
        if slot.is_some() {
            return None;
        }
        // GGUF integers are unsigned 32- or 64-bit in practice.
        let value = match value_type {
            4 => read_u32(file),
            10 => read_u64(file).and_then(|value| u32::try_from(value).ok()),
            _ => return None,
        };
        match value {
            Some(value) => {
                *slot = Some(value);
                Some(true)
            }
            None => Some(false),
        }
    }
}

/// `n` for a `blk.<n>.*` tensor name.
fn block_index(name: &str) -> Option<u32> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

/// Lowest `blk.<n>.*` index among the `tensor_count` infos from the cursor
/// (an intact KV walk leaves it on the first one). Stops as soon as block `0`
/// is seen: nothing can be lower.
pub(crate) fn first_tensor_block(file: &mut File, tensor_count: u64) -> Option<u32> {
    let mut first: Option<u32> = None;
    for _ in 0..tensor_count.min(MAX_TENSOR_INFOS) {
        let Some(name) = read_gguf_string(file) else {
            break;
        };
        // Tensor info: the dimension count, the dimensions, the ggml type,
        // and the data offset.
        let Some(dims) = read_u32(file) else {
            break;
        };
        if !(1..=4).contains(&dims) || skip_bytes(file, u64::from(dims) * 8 + 12).is_none() {
            break;
        }
        if let Some(block) = block_index(&name) {
            first = Some(first.map_or(block, |lowest| lowest.min(block)));
            if block == 0 {
                break;
            }
        }
    }
    first
}
