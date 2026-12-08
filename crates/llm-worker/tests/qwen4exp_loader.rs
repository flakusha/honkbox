//! Vendored-loader gate for the `qwen4exp` 40-layer fixture
//! (`TASK-qwen4-registry-worker-fixtures`).
//!
//! llama.cpp v1.12.0 (the pinned vendor rev) knows one `qwen4exp` layer count:
//! `src/models/qwen4exp.cpp` maps `case 48` to `LLM_TYPE_A3B` and everything
//! else to `LLM_TYPE_UNKNOWN`, so the loader refuses a 40-layer header while
//! it reads the hyperparameters, before it looks at a tensor. The vendor bump
//! (`TASK-qwen4-vendor-rev-bump`) adds the 40-layer case and then owns the
//! other half of this gate: give the fixture its tensors and assert here that
//! the same file loads.
//!
//! Opt-in (`--features test-support`): the test links the vendored llama.cpp.
#![cfg(feature = "test-support")]

#[path = "../../registry/src/fixtures.rs"]
mod fixtures;

use llama_cpp_4::{LlamaBackend, LlamaModel, LlamaModelParams};

/// `LlamaBackend::init` is once per process, so every case lives in this one
/// test.
#[test]
fn vendored_loader_refuses_the_qwen4exp_40_layer_fixture() {
    let path =
        std::env::temp_dir().join(format!("honkbox-qwen4exp-40l-{}.gguf", std::process::id()));
    std::fs::write(&path, fixtures::qwen4_35b_a3b().bytes()).expect("write fixture");
    let backend = LlamaBackend::init().expect("llama backend");
    let loaded = LlamaModel::load_from_file(&backend, &path, &LlamaModelParams::default());
    std::fs::remove_file(&path).ok();
    assert!(
        loaded.is_err(),
        "the pinned llama.cpp has no 40-layer qwen4exp type case; a load here means the \
         vendor bump landed: give the fixture tensors and flip this gate"
    );
}
