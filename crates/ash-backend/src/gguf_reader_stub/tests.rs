use crate::checkpoint::{GgufMap, GgufTensor, GgufValue};
use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let path = honkbox_residency::bucket_dir("ash-tests")
            .expect("tmp bucket")
            .join(format!(
                "honkbox-mc12-{label}-{}-{}",
                std::process::id(),
                NEXT_DIR.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir(&path).expect("create unique test directory");
        Self(path)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, bytes).expect("write GGUF fixture");
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn u64(bytes: &mut Vec<u8>, value: u64) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn i64(bytes: &mut Vec<u8>, value: i64) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn string(bytes: &mut Vec<u8>, value: &str) {
    u64(bytes, value.len() as u64);
    bytes.extend_from_slice(value.as_bytes());
}

fn kv_u32(bytes: &mut Vec<u8>, key: &str, value: u32) {
    string(bytes, key);
    u32(bytes, 4);
    u32(bytes, value);
}

fn build(version: u32, alignment: Option<u32>, tensors: &[GgufTensor], payload: &[u8]) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    u32(&mut bytes, version);
    u64(&mut bytes, tensors.len() as u64);
    u64(&mut bytes, 2 + u64::from(alignment.is_some()));
    string(&mut bytes, "general.architecture");
    u32(&mut bytes, 8);
    string(&mut bytes, "llama");
    kv_u32(&mut bytes, "llama.context_length", 4096);
    if let Some(alignment) = alignment {
        kv_u32(&mut bytes, "general.alignment", alignment);
    }
    for tensor in tensors {
        string(&mut bytes, &tensor.name);
        u32(
            &mut bytes,
            u32::try_from(tensor.shape.len()).expect("dimension count fits u32"),
        );
        for &dimension in &tensor.shape {
            i64(
                &mut bytes,
                i64::try_from(dimension).expect("dimension fits i64"),
            );
        }
        u32(&mut bytes, tensor.dtype);
        u64(&mut bytes, tensor.offset as u64);
    }
    let alignment = alignment.unwrap_or(32) as usize;
    let padding = (alignment - bytes.len() % alignment) % alignment;
    bytes.resize(bytes.len() + padding, 0);
    bytes.extend_from_slice(payload);
    bytes
}

fn tensor(name: &str, shape: &[usize], dtype: u32, offset: usize) -> GgufTensor {
    GgufTensor {
        name: name.to_owned(),
        dtype,
        shape: shape.to_vec(),
        offset,
        byte_len: 0,
    }
}

fn fixture(version: u32, alignment: Option<u32>) -> (Vec<u8>, Vec<u8>) {
    let step = alignment.unwrap_or(32) as usize;
    let tensors = vec![
        tensor("current", &[2, 2], 0, 0),
        tensor("legacy", &[2], 1, step),
    ];
    let mut payload = vec![0xa5; step + 4];
    payload[..4].copy_from_slice(&[1, 2, 3, 4]);
    payload[step..].copy_from_slice(&[0x00, 0x3c, 0x00, 0x40]);
    (build(version, alignment, &tensors, &payload), payload)
}

fn invalid(error: &std::io::Error, needle: &str) {
    assert_eq!(error.kind(), ErrorKind::InvalidData, "{error}");
    assert!(error.to_string().contains(needle), "{error}");
}

#[test]
fn v2_v3_exact_names_and_ordered_aliases_read_only_requested_ranges() {
    for version in [2, 3] {
        for alignment in [None, Some(64)] {
            let dir = TempDir::new(&format!("v{version}-{}", alignment.unwrap_or(32)));
            let (bytes, payload) = fixture(version, alignment);
            let path = dir.write("model.gguf", &bytes);
            let map = GgufMap::read(&path).expect("valid GGUF fixture");
            let step = alignment.unwrap_or(32) as usize;

            assert_eq!(map.version(), version);
            assert_eq!(map.architecture(), "llama");
            assert_eq!(map.alignment(), alignment.unwrap_or(32));
            assert_eq!(map.data_start() % u64::from(map.alignment()), 0);
            assert_eq!(
                map.get_metadata("llama.context_length"),
                Some(&GgufValue::Uint32(4096))
            );
            assert_eq!(map.context_length().expect("typed metadata"), Some(4096));

            let current = map.get("current").expect("exact tensor");
            assert_eq!(current.dtype, 0);
            assert_eq!(current.shape, [2, 2]);
            assert_eq!(current.offset, 0);
            assert_eq!(current.byte_len, 16);
            assert_eq!(map.get("legacy").expect("alias tensor").byte_len, 4);

            assert!(std::ptr::eq(
                map.get_aliased("current", &["legacy"]).expect("exact wins"),
                current
            ));
            assert_eq!(
                map.get_aliased("requested", &["missing", "legacy", "current"])
                    .expect("ordered alias")
                    .name,
                "legacy"
            );
            assert_eq!(
                map.read_tensor_aliased(&path, "current", &["legacy"])
                    .expect("exact payload"),
                payload[..16]
            );
            assert_eq!(
                map.read_tensor_aliased(&path, "requested", &["missing", "legacy"])
                    .expect("alias payload"),
                payload[step..]
            );
            assert!(map.get_aliased("requested", &["missing"]).is_none());
            invalid(
                &map.read_tensor_aliased(&path, "requested", &["missing"])
                    .expect_err("missing tensor"),
                "no tensor named 'requested' or aliases",
            );
        }
    }
}

#[test]
fn metadata_only_files_and_alignment_gaps_are_valid() {
    let dir = TempDir::new("metadata-only");
    let bytes = build(3, Some(64), &[], &[]);
    let path = dir.write("metadata.gguf", &bytes);
    let map = GgufMap::read(&path).expect("metadata-only GGUF");
    assert_eq!(map.len(), 0);
    assert_eq!(map.len(), 0);
    assert_eq!(map.alignment(), 64);
    assert_eq!(map.data_start() % 64, 0);
    assert_eq!(map.file_len(), bytes.len() as u64);
}

#[test]
fn malformed_declarations_fail_closed_with_invalid_data() {
    let dir = TempDir::new("malformed");
    let (valid, _) = fixture(3, None);

    let mut bad_magic = valid.clone();
    bad_magic[0] = b'X';
    let unsupported = build(1, None, &[], &[]);
    let unknown_dtype = build(3, None, &[tensor("weight", &[2], 99, 0)], &[0; 8]);
    let unaligned = build(3, None, &[tensor("weight", &[2], 0, 8)], &[0; 8]);
    let duplicate = build(
        3,
        None,
        &[tensor("weight", &[2], 0, 0), tensor("weight", &[2], 0, 32)],
        &[0; 40],
    );
    let past_eof = build(3, None, &[tensor("weight", &[2], 0, 0)], &[]);

    let mut huge_count = b"GGUF".to_vec();
    u32(&mut huge_count, 3);
    u64(&mut huge_count, u64::MAX);
    u64(&mut huge_count, 0);

    for (label, bytes, needle) in [
        ("magic", bad_magic, "bad magic"),
        ("version", unsupported, "unsupported version"),
        ("dtype", unknown_dtype, "unsupported dtype 99"),
        ("alignment", unaligned, "not aligned to 32"),
        ("duplicate", duplicate, "duplicate tensor name"),
        ("eof", past_eof, "exceeds file length"),
        ("count", huge_count, "tensor count"),
    ] {
        let path = dir.write(&format!("{label}.gguf"), &bytes);
        invalid(&GgufMap::read(&path).expect_err(label), needle);
    }
}

#[test]
fn payload_reads_recheck_observed_file_length() {
    let dir = TempDir::new("changed-length");
    let (bytes, _) = fixture(3, None);
    let path = dir.write("model.gguf", &bytes);
    let map = GgufMap::read(&path).expect("valid GGUF fixture");
    fs::write(&path, &bytes[..bytes.len() - 1]).expect("truncate after map construction");

    invalid(
        &map.read_tensor_aliased(&path, "requested", &["legacy"])
            .expect_err("changed file"),
        "file length changed since read",
    );
}

#[test]
fn parser_does_not_decode_payload_values() {
    let dir = TempDir::new("opaque-payload");
    let (mut bytes, _) = fixture(3, None);
    let payload_start = usize::try_from(
        GgufMap::read(&dir.write("probe.gguf", &bytes))
            .expect("probe map")
            .data_start(),
    )
    .expect("data start fits usize");
    bytes[payload_start..payload_start + 16].fill(0xff);
    let path = dir.write("opaque.gguf", &bytes);
    let map = GgufMap::read(&path).expect("opaque F32 payload");
    assert_eq!(
        map.read_tensor(&path, "current").expect("raw bytes"),
        vec![0xff; 16]
    );
}
