use super::*;

const DIGEST: &str = "a3f8c291d6b04e5781cf2ab9e04d67c5f1308ab52ce9d4b76f8e1a0c9d5b3e47";

const _: () = assert!(DIGEST.len() == 64, "DIGEST must be 64 lowercase hex chars");

/// Write `body` beside `path` as its sidecar.
fn write_sidecar(path: &std::path::Path, body: &str) {
    std::fs::write(sidecar_path(path), body).unwrap();
}

fn stamped_sidecar(sha: &str, bytes: u64, secs: u64, nanos: u32) -> String {
    format!(
        "{{\"sha256\":\"{sha}\",\"origin\":\"source\",\"bytes\":{bytes},\"mtime_secs\":{secs},\"mtime_nanos\":{nanos}}}"
    )
}

/// A scan surface of a file whose sidecar stamp matches reuses the recorded
/// digest, without hashing the weight.
#[test]
fn scan_surfaces_matching_sidecar_digest() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-sidecar-ok-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let llm = base.join("llm");
    std::fs::create_dir_all(&llm).unwrap();
    let model = llm.join("w.gguf");
    std::fs::write(&model, b"weights").unwrap();
    let meta = model.metadata().unwrap();
    let age = meta
        .modified()
        .unwrap()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap();
    write_sidecar(
        &model,
        &stamped_sidecar(DIGEST, meta.len(), age.as_secs(), age.subsec_nanos()),
    );
    let roots = crate::ModelRoots {
        llm_dirs: vec![llm],
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    };
    let found = crate::scan_roots(&roots);
    let digest = found[0].sha256();
    let direct = found[0].sidecar_sha256();
    std::fs::remove_dir_all(&base).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(digest.as_deref(), Some(DIGEST));
    assert_eq!(direct.as_deref(), Some(DIGEST));
}

/// A sidecar whose recorded size no longer matches is stale: no digest is
/// claimed, and the scan neither fails nor touches the stale sidecar.
#[test]
fn size_mismatch_yields_no_digest() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-sidecar-size-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let llm = base.join("llm");
    std::fs::create_dir_all(&llm).unwrap();
    let model = llm.join("w.gguf");
    std::fs::write(&model, b"weights").unwrap();
    let meta = model.metadata().unwrap();
    let age = meta
        .modified()
        .unwrap()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap();
    // Same-path replacement: one more byte, same recorded mtime.
    write_sidecar(
        &model,
        &stamped_sidecar(DIGEST, meta.len() + 1, age.as_secs(), age.subsec_nanos()),
    );
    let roots = crate::ModelRoots {
        llm_dirs: vec![llm.clone()],
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    };
    let found = crate::scan_roots(&roots);
    let digest = found[0].sha256();
    // A replaced file may still be replaced again mid-assert; the scan
    // itself has already returned, so the sidecar decision is stable.
    let direct = sidecar_sha256(&llm.join("w.gguf"));
    std::fs::remove_dir_all(&base).unwrap();
    assert_eq!(digest, None);
    assert_eq!(direct, None);
}

/// A sidecar whose recorded mtime no longer matches is stale: no digest.
#[test]
fn mtime_mismatch_yields_no_digest() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-sidecar-mtime-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let llm = base.join("llm");
    std::fs::create_dir_all(&llm).unwrap();
    let model = llm.join("w.gguf");
    std::fs::write(&model, b"weights").unwrap();
    let meta = model.metadata().unwrap();
    let age = meta
        .modified()
        .unwrap()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap();
    write_sidecar(
        &model,
        &stamped_sidecar(DIGEST, meta.len(), age.as_secs() + 1, age.subsec_nanos()),
    );
    let digest = sidecar_sha256(&model);
    std::fs::remove_dir_all(&base).unwrap();
    assert_eq!(digest, None);
}

/// No sidecar: unchanged behaviour, no digest claimed.
#[test]
fn no_sidecar_yields_no_digest() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-sidecar-none-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let llm = base.join("llm");
    std::fs::create_dir_all(&llm).unwrap();
    let model = llm.join("w.gguf");
    std::fs::write(&model, b"weights").unwrap();
    let digest = sidecar_sha256(&model);
    std::fs::remove_dir_all(&base).unwrap();
    assert_eq!(digest, None);
}

/// A malformed sidecar is ignored, never a scan failure.
#[test]
fn malformed_sidecar_is_ignored() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-sidecar-bad-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let llm = base.join("llm");
    std::fs::create_dir_all(&llm).unwrap();
    let model = llm.join("w.gguf");
    std::fs::write(&model, b"weights").unwrap();
    write_sidecar(&model, "{not json");
    let roots = crate::ModelRoots {
        llm_dirs: vec![llm.clone()],
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    };
    let found = crate::scan_roots(&roots);
    let direct = sidecar_sha256(&llm.join("w.gguf"));
    std::fs::remove_dir_all(&base).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].sha256(), None);
    assert_eq!(direct, None);
}

/// A `local`-origin sidecar and a non-hex digest are both excluded; a
/// legacy sidecar without stamp fields is surfaced as-is.
#[test]
fn origin_and_shape_rules_match_the_server() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-sidecar-orig-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let llm = base.join("llm");
    std::fs::create_dir_all(&llm).unwrap();
    let model = llm.join("w.gguf");
    std::fs::write(&model, b"weights").unwrap();
    write_sidecar(
        &model,
        &format!("{{\"sha256\":\"{DIGEST}\",\"origin\":\"local\"}}"),
    );
    assert_eq!(sidecar_sha256(&model), None);
    write_sidecar(
        &model,
        &format!("{{\"sha256\":\"{}\"}}", DIGEST.to_uppercase()),
    );
    assert_eq!(sidecar_sha256(&model), None);
    write_sidecar(&model, "not-a-hash");
    assert_eq!(sidecar_sha256(&model), None);
    write_sidecar(&model, &format!("{{\"sha256\":\"{DIGEST}\"}}"));
    assert_eq!(sidecar_sha256(&model).as_deref(), Some(DIGEST));
    std::fs::remove_dir_all(&base).unwrap();
}
