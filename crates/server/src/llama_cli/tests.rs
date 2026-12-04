//! Fixture-only tests: a shell shim stands in for the vendored tools, so no
//! model bytes, GPU, network, or installed `llama.cpp` binary is needed.

use super::*;
use std::fs;
use std::os::unix::fs::PermissionsExt as _;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "honkbox-llama-cli-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).expect("fixture dir");
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    /// Executable shim printing its argv and a known stdout payload.
    fn shim(&self, name: &str, body: &str) -> PathBuf {
        let path = self.path(name);
        fs::write(&path, format!("#!/bin/sh\n{body}\n")).expect("write shim");
        let mut perms = fs::metadata(&path).expect("shim metadata").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).expect("chmod shim");
        path
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Minimal GGUF header: magic, version, no tensors, one `general.file_type`.
fn gguf(path: &Path, file_type: u32) {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&1u64.to_le_bytes());
    bytes.extend_from_slice(&17u64.to_le_bytes());
    bytes.extend_from_slice(b"general.file_type");
    bytes.extend_from_slice(&4u32.to_le_bytes()); // GGUF u32
    bytes.extend_from_slice(&file_type.to_le_bytes());
    fs::write(path, bytes).expect("write gguf fixture");
}

const ECHO_ARGV: &str =
    "for a in \"$@\"; do printf 'ARG:%s\\n' \"$a\"; done\nprintf 'stdout-payload\\n'";

#[test]
fn quantize_passes_every_flag_and_stdout_byte_identically() {
    let fixture = Fixture::new();
    let input = fixture.path("in.gguf");
    let output = fixture.path("out.gguf");
    let imatrix = fixture.path("imatrix.dat");
    gguf(&input, 1); // F16: no requantize guard
    let shim = fixture.shim("llama-quantize", ECHO_ARGV);

    let mut stdout = Vec::new();
    quantize_to(
        QuantizeArgs {
            input: input.clone(),
            output: output.clone(),
            quant_type: "Q4_K_M".to_owned(),
            imatrix: Some(imatrix.clone()),
            allow_requantize: false,
            tensor_type: vec!["blk.*=Q8_0".to_owned(), "output.weight=Q6_K".to_owned()],
            keep_split: true,
            override_kv: vec!["general.name=fixture".to_owned()],
            leave_output_tensor: true,
            pure: true,
            binary: Some(shim),
        },
        &mut stdout,
    )
    .expect("delegation");
    assert_eq!(
        stdout,
        format!(
            "ARG:{}\nARG:{}\nARG:Q4_K_M\nARG:--imatrix\nARG:{}\nARG:--tensor-type\nARG:blk.*=Q8_0\nARG:--tensor-type\nARG:output.weight=Q6_K\nARG:--override-kv\nARG:general.name=fixture\nARG:--keep-split\nARG:--leave-output-tensor\nARG:--pure\nstdout-payload\n",
            input.display(),
            output.display(),
            imatrix.display()
        )
        .as_bytes()
    );
}

#[test]
fn quantize_guard_refuses_before_spawn_unless_allow_requantize() {
    let fixture = Fixture::new();
    let input = fixture.path("already.gguf");
    gguf(&input, 15); // Q4_K_M
    let marker = fixture.path("spawned");
    let shim = fixture.shim(
        "llama-quantize",
        &format!("printf 'ran' > '{}'", marker.display()),
    );
    let make_args = |allow| QuantizeArgs {
        input: input.clone(),
        output: fixture.path("out.gguf"),
        quant_type: "Q4_K_M".to_owned(),
        imatrix: None,
        allow_requantize: allow,
        tensor_type: Vec::new(),
        keep_split: false,
        override_kv: Vec::new(),
        leave_output_tensor: false,
        pure: false,
        binary: Some(shim.clone()),
    };

    assert_eq!(
        honkbox_registry::probe_quant_label(&input),
        Some("Q4_K_M"),
        "fixture quant label"
    );
    let mut stdout = Vec::new();
    let err = quantize_to(make_args(false), &mut stdout).expect_err("guarded requantize");
    assert_eq!(
        err,
        "already quantized to Q4_K_M: pass --allow-requantize to requantize"
    );
    assert!(stdout.is_empty());
    assert!(!marker.exists(), "guarded requantize must not spawn");

    quantize_to(make_args(true), &mut stdout).expect("allowed requantize");
    assert!(stdout.is_empty()); // this shim signals via the marker file
    assert!(marker.exists());
}

#[test]
fn export_lora_passes_flags_and_writes_a_probeable_gguf() {
    let fixture = Fixture::new();
    let source = fixture.path("merge.gguf");
    let base = fixture.path("base.gguf");
    let output = fixture.path("merged.gguf");
    gguf(&source, 1); // F16
    let shim = fixture.shim(
        "llama-export-lora",
        &format!(
            "cp '{}' '{}'\n{ECHO_ARGV}",
            source.display(),
            output.display()
        ),
    );
    let mut stdout = Vec::new();
    export_lora_to(
        ExportLoraArgs {
            model: base.clone(),
            lora: Some("a.gguf,b.gguf".to_owned()),
            lora_scaled: Some("c.gguf:0.5".to_owned()),
            output: Some(output.clone()),
            binary: Some(shim),
        },
        &mut stdout,
    )
    .expect("delegation");
    assert_eq!(
        stdout,
        format!(
            "ARG:-m\nARG:{}\nARG:--lora\nARG:a.gguf,b.gguf\nARG:--lora-scaled\nARG:c.gguf:0.5\nARG:-o\nARG:{}\nstdout-payload\n",
            base.display(),
            output.display()
        )
        .as_bytes()
    );
    assert_eq!(honkbox_registry::probe_quant_label(&output), Some("F16"));
}

#[test]
fn nonzero_child_status_is_a_named_error() {
    let fixture = Fixture::new();
    let shim = fixture.shim("fail", "exit 7");
    let mut stdout = Vec::new();
    let err = run(&shim, &[OsString::from("x")], &mut stdout).expect_err("nonzero status");
    assert!(err.contains("exited with"), "{err}");
    assert!(stdout.is_empty());
}
