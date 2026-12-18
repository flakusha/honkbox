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

#[cfg(test)]
mod tests {
    use super::*;

    /// Per-test scratch file (mirrors `metadata::tests::write_scratch`).
    fn write_scratch(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let path = honkbox_residency::bucket_dir("registry-tests")
            .expect("tmp bucket")
            .join(format!("honkbox-meta-{}-{name}", std::process::id()));
        std::fs::write(&path, bytes).expect("write scratch file");
        path
    }

    #[test]
    fn take_captures_every_geometry_field() {
        let mut bytes = Vec::new();
        for value in [10u32, 2, 2, 4, 6] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let mut geom = Geometry::default();
        let path = write_scratch("geom-fields.gguf", &bytes);
        let mut file = File::open(&path).expect("open scratch file");
        assert_eq!(
            geom.take(Some("llama"), "llama.embedding_length", 4, &mut file),
            Some(true)
        );
        assert_eq!(
            geom.take(Some("llama"), "llama.attention.head_count", 4, &mut file),
            Some(true)
        );
        assert_eq!(
            geom.take(Some("llama"), "llama.attention.head_count_kv", 4, &mut file),
            Some(true)
        );
        assert_eq!(
            geom.take(Some("llama"), "llama.attention.key_length", 4, &mut file),
            Some(true)
        );
        assert_eq!(
            geom.take(Some("llama"), "llama.attention.value_length", 4, &mut file),
            Some(true)
        );
        std::fs::remove_file(&path).ok();
        assert_eq!(geom.embedding_length, Some(10));
        assert_eq!(geom.head_count, Some(2));
        assert_eq!(geom.head_count_kv, Some(2));
        assert_eq!(geom.key_length, Some(4));
        assert_eq!(geom.value_length, Some(6));
    }

    #[test]
    fn take_captures_u64_and_narrows() {
        let mut geom = Geometry::default();
        let path = write_scratch("geom-u64.gguf", &8u64.to_le_bytes());
        let mut file = File::open(&path).expect("open scratch file");
        let result = geom.take(Some("llama"), "llama.embedding_length", 10, &mut file);
        std::fs::remove_file(&path).ok();
        assert_eq!(result, Some(true));
        assert_eq!(geom.embedding_length, Some(8));

        let mut geom = Geometry::default();
        let overflow = u64::from(u32::MAX) + 1;
        let path = write_scratch("geom-u64-overflow.gguf", &overflow.to_le_bytes());
        let mut file = File::open(&path).expect("open scratch file");
        let result = geom.take(Some("llama"), "llama.embedding_length", 10, &mut file);
        std::fs::remove_file(&path).ok();
        assert_eq!(result, Some(false));
        assert_eq!(geom.embedding_length, None);
    }

    #[test]
    fn take_rejects_duplicate_key_without_overwriting_slot() {
        let mut geom = Geometry::default();
        let path = write_scratch("geom-dup-first.gguf", &6u32.to_le_bytes());
        let mut file = File::open(&path).expect("open scratch file");
        assert_eq!(
            geom.take(Some("llama"), "llama.attention.head_count", 4, &mut file),
            Some(true)
        );
        std::fs::remove_file(&path).ok();
        assert_eq!(geom.head_count, Some(6));

        let path = write_scratch("geom-dup-second.gguf", &8u32.to_le_bytes());
        let mut file = File::open(&path).expect("open scratch file");
        let result = geom.take(Some("llama"), "llama.attention.head_count", 4, &mut file);
        std::fs::remove_file(&path).ok();
        assert_eq!(result, None);
        assert_eq!(geom.head_count, Some(6));
    }

    #[test]
    fn take_ignores_unknown_fields_and_leaves_value_unread() {
        let mut geom = Geometry::default();
        let path = write_scratch("geom-unread.gguf", &5u32.to_le_bytes());
        let mut file = File::open(&path).expect("open scratch file");
        assert_eq!(
            geom.take(Some("llama"), "llama.context_length", 4, &mut file),
            None
        );
        assert_eq!(
            geom.take(Some("llama"), "llama.attention.head_count", 8, &mut file),
            None
        );
        assert_eq!(
            geom.take(Some("other"), "llama.attention.head_count", 4, &mut file),
            None
        );
        assert_eq!(
            geom.take(None, "llama.attention.head_count", 4, &mut file),
            None
        );
        assert_eq!(
            geom.take(Some("llama"), "llama.attention.head_count", 4, &mut file),
            Some(true)
        );
        std::fs::remove_file(&path).ok();
        assert_eq!(geom.head_count, Some(5));
    }

    #[test]
    fn take_reports_read_failure_and_leaves_slot_empty() {
        let mut geom = Geometry::default();
        let path = write_scratch("geom-eof.gguf", &[]);
        let mut file = File::open(&path).expect("open scratch file");
        assert_eq!(
            geom.take(Some("llama"), "llama.embedding_length", 4, &mut file),
            Some(false)
        );
        std::fs::remove_file(&path).ok();
        assert_eq!(geom.embedding_length, None);

        let path = write_scratch("geom-short.gguf", &[1u8, 2, 3, 4]);
        let mut file = File::open(&path).expect("open scratch file");
        assert_eq!(
            geom.take(Some("llama"), "llama.attention.key_length", 10, &mut file),
            Some(false)
        );
        std::fs::remove_file(&path).ok();
        assert_eq!(geom.key_length, None);
    }
}
