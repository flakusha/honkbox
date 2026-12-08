//! KV-shape keys captured on the same bounded GGUF header pass as
//! `ArchMetadata`. Only scalar `<arch>.*` keys are read; per-layer arrays
//! (lfm3/gemma4 KV heads) stay uncaptured rather than guessed.

use std::fs::File;

use super::{read_u32, read_u64};

/// Attention geometry used by KV-cache guidance.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct Geometry {
    /// `<arch>.embedding_length`.
    pub embedding_length: Option<u32>,
    /// `<arch>.attention.head_count` (fallback KV head count).
    pub head_count: Option<u32>,
    /// `<arch>.attention.head_count_kv`, when stored as a scalar.
    pub head_count_kv: Option<u32>,
    /// `<arch>.attention.key_length`.
    pub key_length: Option<u32>,
    /// `<arch>.attention.value_length`.
    pub value_length: Option<u32>,
}

impl Geometry {
    /// Consume the value of `key` when it is one of the captured `<arch>.*`
    /// geometry fields. `None` leaves the value unread for the caller;
    /// `Some(false)` says the integer could not be read and the walk stops.
    pub(crate) fn take(
        &mut self,
        arch: Option<&str>,
        key: &str,
        value_type: u32,
        file: &mut File,
    ) -> Option<bool> {
        let field = key.strip_prefix(arch?)?.strip_prefix('.')?;
        let slot = match field {
            "embedding_length" => &mut self.embedding_length,
            "attention.head_count" => &mut self.head_count,
            "attention.head_count_kv" => &mut self.head_count_kv,
            "attention.key_length" => &mut self.key_length,
            "attention.value_length" => &mut self.value_length,
            _ => return None,
        };
        if slot.is_some() {
            return None;
        }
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
