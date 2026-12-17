//! Fixture tests: a shell shim stands in for the vendored `llama-gguf-split`,
//! so no model bytes, GPU, network, or installed binary is needed. The real
//! binary leg is `#[ignore]`-opt-in behind `HONKBOX_GGUF_SPLIT_BIN`.

use super::*;
use std::fs;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let dir = honkbox_residency::bucket_dir("server-tests")
            .expect("tmp bucket")
            .join(format!(
                "honkbox-gguf-merge-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir_all(&dir).expect("fixture dir");
        Self(dir)
    }

    fn part(&self, stem: &str, index: u32, total: u32, tensors: u64) -> PathBuf {
        let path = self.0.join(format!("{stem}-{index:05}-of-{total:05}.gguf"));
        fs::write(&path, gguf_with_tensors(tensors)).expect("write part");
        path
    }

    fn shim(&self, body: &str) -> PathBuf {
        let path = self.0.join("shim");
        fs::write(&path, format!("#!/bin/sh\n{body}\n")).expect("write shim");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("chmod shim");
        path
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Minimal GGUF v3 header with `tensors` count in the header and zero KV
/// entries; the tensor directory is not walked by the header probe.
fn gguf_with_tensors(tensors: u64) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&tensors.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes
}

#[test]
fn merge_tool_args_passes_only_first_part_and_output() {
    let first = Path::new("/models/family-7b-q4-00001-of-00003.gguf");
    let output = Path::new("/models/family-7b-q4.gguf");
    let args = merge_tool_args(first, output);
    assert_eq!(args[0], std::ffi::OsString::from("--merge"));
    assert_eq!(args[1], first.as_os_str());
    assert_eq!(args[2], output.as_os_str());
}

#[test]
fn non_first_part_is_refused_before_spawn() {
    let fixture = Fixture::new();
    let part2 = fixture.part("family-7b-q4", 2, 3, 1);
    let shim = fixture.shim("echo should-not-run");
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let err = gguf_merge_to(
        GgufMergeArgs {
            first_part: part2,
            binary: Some(shim),
        },
        &mut stdout,
        &mut stderr,
    )
    .expect_err("part 2 must be refused");
    assert!(err.contains("requires the first split part"), "{err}");
    assert_eq!(stdout.len(), 0);
}

#[test]
fn missing_first_part_is_a_named_error() {
    let fixture = Fixture::new();
    let missing = fixture.0.join("family-7b-q4-00001-of-00002.gguf");
    let err = gguf_merge_to(
        GgufMergeArgs {
            first_part: missing,
            binary: None,
        },
        &mut Vec::new(),
        &mut Vec::new(),
    )
    .expect_err("missing part must fail");
    assert!(err.contains("first split part not found"), "{err}");
}

#[test]
fn shim_merge_passes_stdout_through_and_reprobes_union_tensor_count() {
    let fixture = Fixture::new();
    let p1 = fixture.part("family-7b-q4", 1, 2, 3);
    let p2 = fixture.part("family-7b-q4", 2, 2, 4);
    // Shim: echo its argv, then write a merged GGUF whose header carries the
    // union count (3 + 4) to the output path given as the last argument.
    let shim = fixture.shim(
        "for a in \"$@\"; do printf 'ARG:%s\\n' \"$a\"; done\nprintf 'stdout-payload\\n'\nprintf 'GGUF\\003\\000\\000\\000\\007\\000\\000\\000\\000\\000\\000\\000\\000\\000\\000\\000\\000\\000\\000\\000\\000' > \"$3\"",
    );
    let _ = p2;
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    gguf_merge_to(
        GgufMergeArgs {
            first_part: p1.clone(),
            binary: Some(shim),
        },
        &mut stdout,
        &mut stderr,
    )
    .expect("delegation");
    let text = String::from_utf8(stdout).expect("utf8 stdout");
    assert!(text.contains("stdout-payload"), "{text}");
    assert!(text.contains("\"tensor_count\":7"), "{text}");
}

#[test]
fn nonzero_tool_status_is_a_named_error() {
    let fixture = Fixture::new();
    let p1 = fixture.part("family-7b-q4", 1, 2, 1);
    let shim = fixture.shim("echo boom >&2; exit 7");
    let mut stderr = Vec::new();
    let err = gguf_merge_to(
        GgufMergeArgs {
            first_part: p1,
            binary: Some(shim),
        },
        &mut Vec::new(),
        &mut stderr,
    )
    .expect_err("nonzero status");
    assert!(err.contains("exited with"), "{err}");
    assert_eq!(stderr, b"boom\n");
}

/// Real vendored binary leg. Opt-in only:
/// `HONKBOX_GGUF_SPLIT_BIN=/path/to/llama-gguf-split HONKBOX_GGUF_SPLIT_MODEL=/path/to/model.gguf \
///   cargo test -p honkbox-server gguf_merge -- --ignored`
/// The model is split in half by size, merged again, and the merged file must
/// re-probe with the source's tensor count.
#[test]
#[ignore = "needs the vendored llama-gguf-split binary and a real GGUF"]
fn real_binary_merges_split_fixtures_into_union_tensor_count() {
    let (Ok(binary), Ok(model)) = (
        std::env::var("HONKBOX_GGUF_SPLIT_BIN"),
        std::env::var("HONKBOX_GGUF_SPLIT_MODEL"),
    ) else {
        return;
    };
    let fixture = Fixture::new();
    let source = fixture.0.join("source.gguf");
    fs::copy(&model, &source).expect("copy model");
    let expected = probe_tensor_count(&source).expect("source probes");
    let half = fs::metadata(&source).expect("source size").len() / 2;
    let split = std::process::Command::new(&binary)
        .arg("--split-max-size")
        .arg(format!("{half}B"))
        .arg(&source)
        .status()
        .expect("run split");
    assert!(split.success());
    let p1 = fixture.0.join("source-00001-of-00002.gguf");
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    gguf_merge_to(
        GgufMergeArgs {
            first_part: p1,
            binary: Some(PathBuf::from(binary)),
        },
        &mut stdout,
        &mut stderr,
    )
    .expect("real merge");
    let text = String::from_utf8(stdout).expect("utf8 stdout");
    assert!(
        text.contains(&format!("\"tensor_count\":{expected}")),
        "{text}"
    );
}
