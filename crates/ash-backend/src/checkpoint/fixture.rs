//! Minimal GGUF v3 writer for unit-test fixtures; never compiled into the
//! library.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Unique scratch GGUF path under the system temp dir, removed on drop.
pub(crate) struct Scratch {
    pub(crate) path: PathBuf,
}

impl Scratch {
    pub(crate) fn new(name: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = honkbox_residency::bucket_dir("ash-fixture")
            .expect("fixture bucket")
            .join(format!(
                "{}-{}-{name}.gguf",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        Self { path }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// One metadata key/value pair, already encoded after its type id.
pub(crate) struct Kv {
    key: String,
    type_id: u32,
    value: Vec<u8>,
}

/// One tensor with its raw payload bytes.
pub(crate) struct Tensor {
    name: String,
    dims: Vec<u64>,
    dtype: u32,
    payload: Vec<u8>,
}

fn string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

fn kv(key: &str, type_id: u32, value: Vec<u8>) -> Kv {
    Kv {
        key: key.to_owned(),
        type_id,
        value,
    }
}

pub(crate) fn kv_str(key: &str, value: &str) -> Kv {
    let mut bytes = Vec::new();
    string(&mut bytes, value);
    kv(key, 8, bytes)
}

#[allow(dead_code)]
pub(crate) fn kv_u32(key: &str, value: u32) -> Kv {
    kv(key, 4, value.to_le_bytes().to_vec())
}

#[allow(dead_code)]
pub(crate) fn kv_f32(key: &str, value: f32) -> Kv {
    kv(key, 6, value.to_le_bytes().to_vec())
}

#[allow(dead_code)]
fn array(key: &str, elem_type: u32, count: u64, values: Vec<u8>) -> Kv {
    let mut bytes = elem_type.to_le_bytes().to_vec();
    bytes.extend_from_slice(&count.to_le_bytes());
    bytes.extend(values);
    kv(key, 9, bytes)
}

#[allow(dead_code)]
pub(crate) fn kv_u32_array(key: &str, values: &[u32]) -> Kv {
    let bytes = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    array(key, 4, values.len() as u64, bytes)
}

#[allow(dead_code)]
pub(crate) fn kv_u64_array(key: &str, values: &[u64]) -> Kv {
    let bytes = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    array(key, 10, values.len() as u64, bytes)
}

#[allow(dead_code)]
pub(crate) fn kv_str_array(key: &str, values: &[&str]) -> Kv {
    let mut bytes = Vec::new();
    for value in values {
        string(&mut bytes, value);
    }
    array(key, 8, values.len() as u64, bytes)
}

pub(crate) fn tensor(name: &str, dims: &[u64], dtype: u32, payload: Vec<u8>) -> Tensor {
    Tensor {
        name: name.to_owned(),
        dims: dims.to_vec(),
        dtype,
        payload,
    }
}

/// Write one GGUF v3 file with 32-byte tensor alignment.
pub(crate) fn write_gguf(path: &Path, kvs: &[Kv], tensors: &[Tensor]) {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for entry in kvs {
        string(&mut out, &entry.key);
        out.extend_from_slice(&entry.type_id.to_le_bytes());
        out.extend_from_slice(&entry.value);
    }
    let mut payload = Vec::new();
    for entry in tensors {
        while payload.len() % 32 != 0 {
            payload.push(0);
        }
        string(&mut out, &entry.name);
        let rank = u32::try_from(entry.dims.len()).expect("tensor rank fits u32");
        out.extend_from_slice(&rank.to_le_bytes());
        for dim in &entry.dims {
            out.extend_from_slice(&dim.cast_signed().to_le_bytes());
        }
        out.extend_from_slice(&entry.dtype.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        payload.extend_from_slice(&entry.payload);
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    out.extend_from_slice(&payload);
    std::fs::write(path, out).expect("fixture GGUF write");
}
