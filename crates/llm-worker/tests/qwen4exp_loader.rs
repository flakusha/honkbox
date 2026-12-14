//! Vendored-loader gate for the `qwen4exp` 40-layer fixture
//! (`TASK-qwen4-registry-worker-fixtures`).
//!
//! History: at the 0.12.0 pin (llama.cpp `1c2adc75f`) `src/models/qwen4exp.cpp`
//! knew only `case 48`, so this 40-layer header was refused as
//! `LLM_TYPE_UNKNOWN` before any tensor was read. The vendor bump
//! (`TASK-qwen4-vendor-rev-bump`, llama.cpp `74e7f44`) added
//! `case 40: LLM_TYPE_35B_A3B`.
//!
//! Post-bump the fixture is no longer refused at the type switch: the loader
//! now stops while reading hyperparameters
//! (`key not found in model: qwen4exp.attention.layer_norm_rms_epsilon`) and
//! would next fail on the missing tensors, because `qwen4_35b_a3b()` is a
//! header-only fixture. The success leg therefore needs a fixture carrying
//! every required hparam plus tensors; until then this gate only pins that
//! the fixture does not load silently.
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
        "a header-only fixture must not load; a load here means the fixture grew tensors: \
         flip this gate into the post-bump success assertion"
    );
}
