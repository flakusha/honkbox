use super::*;
use serde_json::{Value, json};
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn temp_dir() -> TempDir {
    let path = honkbox_residency::bucket_dir("ash-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-moss-manifest-{}-{}",
            std::process::id(),
            TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
    std::fs::create_dir_all(&path).expect("create temp dir");
    TempDir(path)
}

fn component(dir: &TempDir, name: &str, bytes: &[u8]) -> Value {
    let path = dir.0.join(name);
    std::fs::write(&path, bytes).expect("write component");
    json!({
        "path": path.to_str().expect("utf8 path"),
        "sha256": hex_lower(Sha256::digest(bytes)),
        "license": "Apache-2.0",
    })
}

fn safetensors(entries: &[(&str, &[usize])]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, shape) in entries {
        let start = payload.len();
        let elements = shape.iter().product::<usize>();
        payload.resize(start + elements * 4, 0);
        header.insert(
            (*name).to_owned(),
            json!({
                "dtype": "F32",
                "shape": *shape,
                "data_offsets": [start, payload.len()],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&header).expect("header");
    let mut bytes = u64::try_from(header_bytes.len())
        .expect("header length")
        .to_le_bytes()
        .to_vec();
    bytes.extend_from_slice(&header_bytes);
    bytes.extend_from_slice(&payload);
    bytes
}

fn write_manifest(dir: &TempDir, flavor: &str, docs: &[Value]) -> PathBuf {
    let path = dir.0.join("manifest.json");
    let doc = json!({
        "flavor": flavor,
        "dit": docs[0],
        "qwen": docs[1],
        "vae": docs[2],
        "tokenizer": docs[3],
    });
    std::fs::write(&path, serde_json::to_vec(&doc).expect("manifest JSON"))
        .expect("write manifest");
    path
}

fn docs(dir: &TempDir, shapes: &[(&str, &[usize])]) -> [Value; 4] {
    [
        component(dir, "dit.safetensors", &safetensors(shapes)),
        component(dir, "qwen.gguf", b"qwen"),
        component(dir, "vae.safetensors", b"vae"),
        component(dir, "tokenizer.json", b"tokenizer"),
    ]
}

fn standard_shapes() -> [(&'static str, &'static [usize]); 4] {
    [
        ("moss.dit.blocks.0.attn.qkv.weight", &[192, 64]),
        ("moss.dit.blocks.1.attn.qkv.weight", &[192, 64]),
        ("moss.text.hidden.weight", &[4096, 64]),
        ("moss.dit.final.weight", &[4, 64]),
    ]
}

#[test]
fn moss_manifest_infers_geometry_and_verifies_components() {
    let dir = temp_dir();
    let dit_bytes = safetensors(&standard_shapes());
    let mut parts = docs(&dir, &standard_shapes());
    parts[0] = component(&dir, "dit.safetensors", &dit_bytes);
    let manifest = write_manifest(&dir, "base", &parts);
    let read = MossManifest::read(&manifest).expect("manifest");
    assert_eq!(read.flavor, MossFlavor::Base);
    assert_eq!(read.flavor.label(), "base");
    assert_eq!(
        read.geometry,
        MossGeometry {
            width: 64,
            depth: 2,
            text_width: 4096,
            latent_channels: 4,
        }
    );
    assert_eq!(read.dit.sha256, hex_lower(Sha256::digest(&dit_bytes)));
}

#[test]
fn moss_manifest_rejects_bad_components_before_geometry() {
    let dir = temp_dir();
    let mut parts = docs(&dir, &standard_shapes());
    parts[1]["sha256"] = json!("00".repeat(32));
    let bad_hash = MossManifest::read(&write_manifest(&dir, "base", &parts)).unwrap_err();
    assert!(bad_hash.to_string().contains("qwen: sha256 mismatch"));

    let mut parts = docs(&dir, &standard_shapes());
    parts[2]["license"] = json!("Proprietary");
    let bad_license = MossManifest::read(&write_manifest(&dir, "base", &parts)).unwrap_err();
    assert!(bad_license.to_string().contains("vae: unresolved license"));

    let mut parts = docs(&dir, &standard_shapes());
    parts[3]["sha256"] = json!("xyz");
    let bad_digest = MossManifest::read(&write_manifest(&dir, "base", &parts)).unwrap_err();
    assert!(bad_digest.to_string().contains("tokenizer: sha256 must"));
}

#[test]
fn moss_manifest_rejects_bad_geometry_and_flavor() {
    let dir = temp_dir();
    let shapes = [
        ("moss.dit.blocks.0.attn.qkv.weight", &[192, 64][..]),
        ("moss.text.hidden.weight", &[4096, 63][..]),
        ("moss.dit.final.weight", &[4, 64][..]),
    ];
    let bad_width =
        MossManifest::read(&write_manifest(&dir, "sft", &docs(&dir, &shapes))).unwrap_err();
    assert!(bad_width.to_string().contains("text:"));

    let dir = temp_dir();
    let mut shapes = standard_shapes().to_vec();
    shapes.push(("unexpected.tensor", &[1]));
    let extra =
        MossManifest::read(&write_manifest(&dir, "base", &docs(&dir, &shapes))).unwrap_err();
    assert!(extra.to_string().contains("unexpected tensor"));

    let dir = temp_dir();
    let error = MossManifest::read(&write_manifest(
        &dir,
        "preview",
        &docs(&dir, &standard_shapes()),
    ))
    .unwrap_err();
    assert!(error.to_string().contains("flavor:"));
}
