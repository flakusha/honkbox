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
/// claimed, and scan admission records the mismatch without failing.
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

/// A loose model file with no sidecar gets one at admission (local origin).
#[test]
fn admit_writes_sidecar_for_loose_file() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-admit-write-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let model = base.join("model.gguf");
    std::fs::write(&model, b"weights").unwrap();

    let out = super::admit(&model).expect("admit");
    assert_eq!(out.state, super::ChecksumState::Verified);
    assert_eq!(out.sha256.len(), 64);
    assert_eq!(
        super::checksum_state(&model),
        super::ChecksumState::Verified
    );
    // Sidecar exists and is reusable on second admission (no rehash needed).
    let raw = std::fs::read_to_string(super::sidecar_path(&model)).unwrap();
    assert!(raw.contains("\"origin\":\"local\""));
    assert!(raw.contains(&out.sha256));

    let out2 = super::admit(&model).expect("second admit reuses sidecar");
    assert_eq!(out2, out);

    std::fs::remove_dir_all(&base).unwrap();
}

/// Admission hash is streamed with a bounded buffer: the reader never sees a
/// buffer larger than `HASH_BUF` and a file larger than the buffer is consumed
/// in multiple reads (no whole-file read).
#[test]
fn admission_hash_is_streamed_with_bounded_buffer() {
    struct Bounded<'a> {
        inner: &'a [u8],
        max_seen: usize,
        reads: usize,
    }
    impl std::io::Read for Bounded<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            assert!(
                buf.len() <= super::HASH_BUF,
                "buffer larger than HASH_BUF: {}",
                buf.len()
            );
            self.max_seen = self.max_seen.max(buf.len());
            let n = self.inner.read(buf)?;
            if n > 0 {
                self.reads += 1;
            }
            Ok(n)
        }
    }

    // Larger than HASH_BUF so a whole-file read is impossible with a bounded buffer.
    let payload = vec![0x5Au8; super::HASH_BUF + 17];
    let mut r = Bounded {
        inner: &payload,
        max_seen: 0,
        reads: 0,
    };
    let digest = super::hash_reader(&mut r).expect("hash");
    let expected = {
        use sha2::Digest;
        let mut h = sha2::Sha256::new();
        h.update(&payload);
        super::hex_lower(&h.finalize())
    };
    assert_eq!(super::hex_lower(&digest), expected);
    assert!(r.max_seen <= super::HASH_BUF);
    assert!(r.reads >= 2, "expected multiple reads, got {}", r.reads);
}

/// A publisher-declared (source-origin, stamp-matching expectation) digest
/// mismatch fails closed with a named code; bytes are kept; sidecar is marked
/// mismatch; repair is never automatic.
#[test]
fn publisher_declared_mismatch_fails_closed_and_marks_mismatch() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-admit-mismatch-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let model = base.join("model.gguf");
    std::fs::write(&model, b"real-bytes").unwrap();
    let meta = model.metadata().unwrap();
    let age = meta
        .modified()
        .unwrap()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap();
    // Stale-stamp source sidecar: publisher declared DIGEST, but file bytes differ.
    write_sidecar(
        &model,
        &stamped_sidecar(DIGEST, meta.len() + 999, age.as_secs(), age.subsec_nanos()),
    );

    let err = super::admit(&model).unwrap_err();
    match &err {
        super::AdmissionError::PublisherDigestMismatch {
            code,
            expected,
            actual,
        } => {
            assert_eq!(*code, super::PUBLISHER_DIGEST_MISMATCH);
            assert_eq!(expected, DIGEST);
            assert_ne!(actual, DIGEST);
            assert_eq!(actual.len(), 64);
        }
        other @ super::AdmissionError::Io(_) => {
            panic!("expected publisher digest mismatch, got {other:?}")
        }
    }

    // Bytes kept.
    assert_eq!(std::fs::read(&model).unwrap(), b"real-bytes");
    // Marked mismatch.
    assert_eq!(
        super::checksum_state(&model),
        super::ChecksumState::Mismatch
    );
    let raw = std::fs::read_to_string(super::sidecar_path(&model)).unwrap();
    assert!(raw.contains("\"checksum_state\":\"mismatch\""));

    // Repair is never automatic: admitting again returns mismatch, does not heal.
    let err2 = super::admit(&model).unwrap_err();
    assert!(matches!(
        err2,
        super::AdmissionError::PublisherDigestMismatch { .. }
    ));
    assert_eq!(std::fs::read(&model).unwrap(), b"real-bytes");
    assert_eq!(
        super::checksum_state(&model),
        super::ChecksumState::Mismatch
    );

    std::fs::remove_dir_all(&base).unwrap();
}

/// Changed bytes on an operator-placed file with a local sidecar are a
/// mismatch: state is recorded as `mismatch`, bytes are kept, the sidecar is
/// never auto-repaired into a fresh digest, and later admissions stay mismatch.
#[test]
fn changed_bytes_mark_local_sidecar_mismatch_and_keep_bytes() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-admit-local-mismatch-{}",
            std::process::id()
        ));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let model = base.join("model.gguf");
    std::fs::write(&model, b"weights").unwrap();

    let first = super::admit(&model).expect("initial admit");
    assert_eq!(first.state, super::ChecksumState::Verified);
    assert_eq!(
        super::checksum_state(&model),
        super::ChecksumState::Verified
    );

    // Same-path replacement: different bytes invalidate the recorded stamp.
    std::fs::write(&model, b"tampered-bytes").unwrap();
    assert_eq!(
        super::checksum_state(&model),
        super::ChecksumState::Unknown,
        "a stale sidecar must not be reported verified"
    );

    let out = super::admit(&model).expect("admit detects mismatch");
    assert_eq!(out.state, super::ChecksumState::Mismatch);
    assert_eq!(out.sha256, first.sha256, "recorded digest is kept");
    assert_eq!(std::fs::read(&model).unwrap(), b"tampered-bytes");

    let raw = std::fs::read_to_string(super::sidecar_path(&model)).unwrap();
    assert!(raw.contains("\"checksum_state\":\"mismatch\""));
    assert!(raw.contains("\"origin\":\"local\""));
    assert_eq!(
        super::checksum_state(&model),
        super::ChecksumState::Mismatch
    );

    // Repair is never automatic: re-admission keeps the mismatch and the bytes.
    let again = super::admit(&model).expect("mismatch stays recorded");
    assert_eq!(again.state, super::ChecksumState::Mismatch);
    assert_eq!(std::fs::read(&model).unwrap(), b"tampered-bytes");
    assert_eq!(
        std::fs::read_to_string(super::sidecar_path(&model)).unwrap(),
        raw
    );
    std::fs::remove_dir_all(&base).unwrap();
}

/// A loose model file placed directly in a model root is NOT admitted by
/// the scan (no hashing on the serve path): it surfaces `Unknown` with no
/// sidecar until the deferred `admit_pending` fill (streamed hash, local
/// origin) stamps it `Verified`; local origin stays excluded from the
/// publisher-sidecar digest surface.
#[test]
fn scan_admission_writes_sidecar_for_loose_file() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-scan-admit-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let llm = base.join("llm");
    std::fs::create_dir_all(&llm).unwrap();
    let model = llm.join("loose.gguf");
    std::fs::write(&model, b"loose-weights").unwrap();
    let roots = crate::ModelRoots {
        llm_dirs: vec![llm],
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    };
    let found = crate::scan_roots(&roots);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].checksum_state(), super::ChecksumState::Unknown);
    assert!(!super::sidecar_path(&model).exists(), "scan must not hash");
    assert_eq!(crate::admit_pending(&roots), 1);
    assert_eq!(found[0].checksum_state(), super::ChecksumState::Verified);
    assert_eq!(found[0].sha256(), None);
    let raw = std::fs::read_to_string(super::sidecar_path(&model)).unwrap();
    assert!(raw.contains("\"origin\":\"local\""));
    assert!(!raw.contains("checksum_state"));
    let parsed: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let digest = parsed["sha256"].as_str().unwrap();
    assert_eq!(digest.len(), 64);
    std::fs::remove_dir_all(&base).unwrap();
}

/// Missing, malformed and stale sidecars yield the honest `Unknown` state
/// (never a false `Verified`); a well-formed stamp-matching sidecar is verified.
#[test]
fn malformed_and_stale_sidecars_yield_unknown_not_verified() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-state-honest-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let model = base.join("model.gguf");
    std::fs::write(&model, b"weights").unwrap();
    let meta = model.metadata().unwrap();
    let age = meta
        .modified()
        .unwrap()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap();

    assert_eq!(super::checksum_state(&model), super::ChecksumState::Unknown);
    write_sidecar(&model, "{not json");
    assert_eq!(super::checksum_state(&model), super::ChecksumState::Unknown);
    write_sidecar(&model, "{\"sha256\":\"not-a-hash\",\"origin\":\"local\"}");
    assert_eq!(super::checksum_state(&model), super::ChecksumState::Unknown);
    write_sidecar(
        &model,
        &stamped_sidecar(DIGEST, meta.len() + 1, age.as_secs(), age.subsec_nanos()),
    );
    assert_eq!(super::checksum_state(&model), super::ChecksumState::Unknown);
    write_sidecar(
        &model,
        &stamped_sidecar(DIGEST, meta.len(), age.as_secs(), age.subsec_nanos()),
    );
    assert_eq!(
        super::checksum_state(&model),
        super::ChecksumState::Verified
    );
    std::fs::remove_dir_all(&base).unwrap();
}

/// When the admission hash cannot be computed the file is never reported
/// verified: admission errors and the recorded state is `Unknown`.
#[test]
fn unhashable_file_yields_unknown_state() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-unhashable-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    // A directory at the model path stats fine but cannot be read as a file.
    let model = base.join("model.gguf");
    std::fs::create_dir_all(&model).unwrap();
    let err = super::admit(&model).expect_err("hashing a directory fails");
    assert!(matches!(err, super::AdmissionError::Io(_)));
    assert_eq!(super::checksum_state(&model), super::ChecksumState::Unknown);
    assert!(!super::sidecar_path(&model).exists());

    // A missing target is likewise unknown, never verified.
    let missing = base.join("absent.gguf");
    assert!(super::admit(&missing).is_err());
    assert_eq!(
        super::checksum_state(&missing),
        super::ChecksumState::Unknown
    );
    std::fs::remove_dir_all(&base).unwrap();
}

/// The catalog scan must never hash: an unstamped (even large) file scans
/// in metadata time, surfaces as `Unknown` with no sidecar written, and
/// only the deferred `admit_pending` fill hashes+stamps it (idempotently).
#[test]
fn scan_never_hashes_and_admit_pending_fills() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-scan-nohash-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let llm = base.join("llm");
    std::fs::create_dir_all(&llm).unwrap();
    // Sparse 256 MiB weight: hashing it would take seconds; scanning must not.
    let model = llm.join("big.gguf");
    let f = std::fs::File::create(&model).unwrap();
    f.set_len(256 * 1024 * 1024).unwrap();
    drop(f);
    let roots = crate::ModelRoots {
        llm_dirs: vec![llm],
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    };
    let started = std::time::Instant::now();
    let found = crate::scan_roots(&roots);
    let elapsed = started.elapsed();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].checksum_state(), super::ChecksumState::Unknown);
    assert_eq!(found[0].sha256(), None);
    assert!(
        !super::sidecar_path(&model).exists(),
        "scan wrote a sidecar"
    );
    assert!(
        elapsed < std::time::Duration::from_secs(2),
        "scan took {elapsed:?} on a 256MiB unstamped file (hashing leaked in?)"
    );
    // Deferred fill: hashes+stamps once, second pass is a no-op.
    assert_eq!(crate::admit_pending(&roots), 1);
    // `FoundModel` reads its sidecar live, so the same handle now verifies.
    assert_eq!(found[0].checksum_state(), super::ChecksumState::Verified);
    assert_eq!(
        super::checksum_state(&model),
        super::ChecksumState::Verified
    );
    assert!(super::sidecar_path(&model).exists());
    assert_eq!(crate::admit_pending(&roots), 0, "fill must be idempotent");
    std::fs::remove_dir_all(&base).unwrap();
}

/// Hardlinked copies of one blob share one hash in a fill pass (the HF
/// snapshot double-hash), while each path still gets its own sidecar.
#[cfg(unix)]
#[test]
fn admit_shared_dedupes_hardlinked_blob() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-dedupe-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let a = base.join("a.gguf");
    let b = base.join("b.gguf");
    std::fs::write(&a, b"shared-blob-bytes").unwrap();
    std::fs::hard_link(&a, &b).unwrap();
    let mut cache = std::collections::HashMap::new();
    let first = super::admit_shared(&a, &mut cache).unwrap();
    let second = super::admit_shared(&b, &mut cache).unwrap();
    assert_eq!(first.state, super::ChecksumState::Verified);
    assert_eq!(second.state, super::ChecksumState::Verified);
    assert_eq!(first.sha256, second.sha256);
    assert_eq!(cache.len(), 1, "same inode must hash once per fill pass");
    assert!(super::sidecar_path(&a).exists());
    assert!(super::sidecar_path(&b).exists());
    std::fs::remove_dir_all(&base).unwrap();
}
