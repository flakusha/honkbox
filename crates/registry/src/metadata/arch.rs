// size-allow: 350 - arch capture + tensor-info walk in one module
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

/// Walk the `tensor_count` infos from the cursor, returning the lowest
/// `blk.<n>.*` index and the distinct ggml type ids. The dtype set is only
/// claimed for a complete walk within the cap: a truncated or over-cap
/// header yields an empty set instead of a partial one.
pub(crate) fn walk_tensor_infos(file: &mut File, tensor_count: u64) -> (Option<u32>, Vec<u32>) {
    let mut first: Option<u32> = None;
    let mut dtypes: Vec<u32> = Vec::new();
    let total = tensor_count.min(MAX_TENSOR_INFOS);
    let mut walked = 0u64;
    for _ in 0..total {
        let Some(name) = read_gguf_string(file) else {
            break;
        };
        // Tensor info: the dimension count, the dimensions, the ggml type,
        // and the data offset.
        let Some(dims) = read_u32(file) else {
            break;
        };
        if !(1..=4).contains(&dims) || skip_bytes(file, u64::from(dims) * 8).is_none() {
            break;
        }
        let Some(dtype) = read_u32(file) else {
            break;
        };
        if skip_bytes(file, 8).is_none() {
            break;
        }
        walked += 1;
        if !dtypes.contains(&dtype) {
            dtypes.push(dtype);
        }
        if let Some(block) = block_index(&name) {
            first = Some(first.map_or(block, |lowest| lowest.min(block)));
        }
    }
    let complete = walked == total && tensor_count <= MAX_TENSOR_INFOS;
    (first, if complete { dtypes } else { Vec::new() })
}

/// Lowest tensor block; see [`walk_tensor_infos`].
pub(crate) fn first_tensor_block(file: &mut File, tensor_count: u64) -> Option<u32> {
    walk_tensor_infos(file, tensor_count).0
}

#[cfg(test)]
mod tests {
    use std::fs::{File, OpenOptions};
    use std::io::{Seek, SeekFrom, Write};
    use std::path::PathBuf;

    use super::{ArchMetadata, block_index};

    /// Temp-file guard: removes the scratch file when the test ends.
    struct Scratch {
        path: PathBuf,
        file: File,
    }

    impl Scratch {
        fn with_bytes(name: &str, bytes: &[u8]) -> Self {
            let path = honkbox_residency::bucket_dir("registry-arch-tests")
                .expect("tmp bucket")
                .join(format!("honkbox-arch-test-{}-{name}", std::process::id()));
            // Read/write: the tests read the bytes back through the same handle,
            // and `File::create` alone opens write-only.
            let mut file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&path)
                .expect("create scratch file");
            file.write_all(bytes).expect("write scratch file");
            file.seek(SeekFrom::Start(0)).expect("rewind scratch file");
            Self { path, file }
        }

        fn pos(&mut self) -> u64 {
            self.file.stream_position().expect("query scratch position")
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            drop(std::fs::remove_file(&self.path));
        }
    }

    #[test]
    fn scratch_files_live_under_the_honkbox_temp_root() {
        let scratch = Scratch::with_bytes("temp-root", b"x");
        assert!(scratch.path.starts_with(honkbox_residency::tmp_root()));
    }

    #[test]
    fn block_index_parses_block_names() {
        assert_eq!(block_index("blk.0.attn"), Some(0));
        assert_eq!(block_index("blk.12.attn_q"), Some(12));
        assert_eq!(block_index("blk.4294967295.x"), Some(u32::MAX));
    }

    #[test]
    fn block_index_rejects_non_block_names() {
        assert_eq!(block_index("blk.4294967296.x"), None); // u32 overflow
        assert_eq!(block_index("blk.x.y"), None);
        assert_eq!(block_index("blk."), None);
        assert_eq!(block_index("blk.7"), Some(7)); // trailing components optional
        assert_eq!(block_index("tensor"), None);
        assert_eq!(block_index(""), None);
        assert_eq!(block_index("blkk.1.a"), None);
    }

    #[test]
    fn take_ignores_absent_arch_and_unrelated_keys() {
        let mut scratch = Scratch::with_bytes("ignore", &u32::to_le_bytes(32));
        let mut meta = ArchMetadata::default();

        assert_eq!(
            meta.take(None, "qwen2.block_count", 4, &mut scratch.file),
            None
        );
        assert_eq!(scratch.pos(), 0);
        assert_eq!(meta, ArchMetadata::default());

        assert_eq!(
            meta.take(Some("qwen2"), "llama.block_count", 4, &mut scratch.file),
            None
        );
        assert_eq!(scratch.pos(), 0);
        assert_eq!(meta, ArchMetadata::default());

        assert_eq!(
            meta.take(
                Some("qwen2"),
                "qwen2.embedding_length",
                4,
                &mut scratch.file
            ),
            None
        );
        assert_eq!(scratch.pos(), 0);
        assert_eq!(meta, ArchMetadata::default());
    }

    #[test]
    fn take_captures_u32_block_count_once() {
        let mut scratch = Scratch::with_bytes("u32", &u32::to_le_bytes(32));
        let mut meta = ArchMetadata::default();

        assert_eq!(
            meta.take(Some("qwen2"), "qwen2.block_count", 4, &mut scratch.file),
            Some(true)
        );
        assert_eq!(meta.block_count, Some(32));
        assert_eq!(scratch.pos(), 4);

        // First capture wins; a repeat leaves the value unread.
        scratch.file.rewind().expect("rewind");
        assert_eq!(
            meta.take(Some("qwen2"), "qwen2.block_count", 4, &mut scratch.file),
            None
        );
        assert_eq!(meta.block_count, Some(32));
    }

    #[test]
    fn take_captures_u64_value_narrowed_to_u32() {
        let mut scratch = Scratch::with_bytes("u64", &u64::to_le_bytes(7));
        let mut meta = ArchMetadata::default();

        assert_eq!(
            meta.take(Some("qwen2"), "qwen2.block_count", 10, &mut scratch.file),
            Some(true)
        );
        assert_eq!(meta.block_count, Some(7));
        assert_eq!(scratch.pos(), 8);
    }

    #[test]
    fn take_reports_read_failure_when_u64_does_not_narrow() {
        let wide = u64::from(u32::MAX) + 1;
        let mut scratch = Scratch::with_bytes("too-wide", &wide.to_le_bytes());
        let mut meta = ArchMetadata::default();

        // The 8 bytes are consumed, then `u32::try_from` fails: `read_u64`
        // succeeded but the narrowed `Option<u32>` is `None`, which lands in
        // the read-failure branch and returns `Some(false)`.
        assert_eq!(
            meta.take(Some("qwen2"), "qwen2.block_count", 10, &mut scratch.file),
            Some(false)
        );
        assert_eq!(meta.block_count, None);
        assert_eq!(scratch.pos(), 8);
    }

    #[test]
    fn take_leaves_unsupported_value_types_unread() {
        let mut scratch = Scratch::with_bytes("type0", &u32::to_le_bytes(32));
        let mut meta = ArchMetadata::default();

        assert_eq!(
            meta.take(Some("qwen2"), "qwen2.block_count", 0, &mut scratch.file),
            None
        );
        assert_eq!(meta.block_count, None);
        assert_eq!(scratch.pos(), 0);
    }

    #[test]
    fn take_reports_read_failure_on_truncated_file() {
        let mut scratch = Scratch::with_bytes("empty", &[]);
        let mut meta = ArchMetadata::default();

        assert_eq!(
            meta.take(Some("qwen2"), "qwen2.block_count", 4, &mut scratch.file),
            Some(false)
        );
        assert_eq!(meta.block_count, None);
    }

    #[test]
    fn take_reports_read_failure_on_truncated_u64_nextn() {
        // Ported from the codegen branch (045d4d6f) onto the Scratch harness:
        // a short read for the u64-typed nextn slot is a read failure, and
        // the slot stays empty.
        let mut scratch = Scratch::with_bytes("short-u64", &[1u8, 2, 3, 4]);
        let mut meta = ArchMetadata::default();

        assert_eq!(
            meta.take(
                Some("qwen2"),
                "qwen2.nextn_predict_layers",
                10,
                &mut scratch.file
            ),
            Some(false)
        );
        assert_eq!(meta.nextn_predict_layers, None);
    }

    #[test]
    fn default_metadata_is_all_none_and_eq() {
        let meta = ArchMetadata::default();
        assert_eq!(meta.block_count, None);
        assert_eq!(meta.nextn_predict_layers, None);
        assert_eq!(meta.first_tensor_block, None);
        assert_eq!(meta, ArchMetadata::default());
    }
}
