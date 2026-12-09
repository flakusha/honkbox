//! Structural parity for the direct-Vulkan SD 1.5 backend.
//!
//! Opt-in via `HONKBOX_ASH_PARITY_MODEL` (local single-file SD 1.5 checkpoint)
//! and `HONKBOX_ASH_CLIP_VOCAB_DIR` (directory with CLIP `vocab.json` +
//! `merges.txt`). Byte equality against sd.cpp is impossible without GPU
//! determinism; this checks the contract and same-seed repeatability instead.
//! The numeric comparison lives in `ash_numeric_parity.rs`; both harnesses
//! reuse the fixture from `common/sd_parity.rs`.

#![cfg(feature = "ash-sd")]

#[path = "common/sd_parity.rs"]
mod sd_parity;

use honkbox_ash_backend::device::VulkanDevice;
use honkbox_ash_backend::sd::AshSdPipeline;
use honkbox_sd_core::SdPipeline;
use sd_parity::{parity_model, request, same_seed_repeats, structural_checks};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

#[test]
#[ignore = "opt-in: needs a local SD 1.5 checkpoint and CLIP vocab assets"]
fn ash_sd_structural_and_repeatability_parity() {
    let Some(model) = parity_model() else {
        eprintln!(
            "skipping ash parity: set {}=<checkpoint>",
            sd_parity::PARITY_MODEL_ENV
        );
        return;
    };
    let vocab = std::env::var_os("HONKBOX_ASH_CLIP_VOCAB_DIR").map(PathBuf::from);
    assert!(model.is_file(), "parity model is not a file");
    let device =
        Arc::new(VulkanDevice::headless().expect("ash parity needs a headless Vulkan device"));
    let pipeline = AshSdPipeline::new_with_vocab_dir(device, model, vocab);
    let req = request(64, 64);
    let first = pipeline
        .generate(&req, &AtomicBool::new(false))
        .expect("ash generate failed");
    structural_checks(&pipeline, &first, &req);
    same_seed_repeats(&pipeline, &req, &first);
    assert!(matches!(
        pipeline.generate(&request(63, 64), &AtomicBool::new(false)),
        Err(honkbox_sd_core::SdError::Backend(_))
    ));
}
