//! Opt-in real-backend leg of the SD1.5 parity recipe row
//! (`TASK-parity-recipe-rng-guard`).
//!
//! Runs only with `HONKBOX_PARITY_MODEL=path` (a local single-file SD1.5
//! checkpoint; never a download). Without a local asset the leg stays
//! unmeasured. The structural digest is checked; pixels are never compared
//! across RNG modes.

use super::PARITY_MODEL_ENV;
use super::digest::file_sha256;
use super::recipe_table::{sd15_recipe, structural_hash};
use super::rng_guard::{ByteParityError, compare_parity_bytes, identity, output};
use super::structural_checks;
use honkbox_sd_core::{OutputFormat, SdCppPipeline, SdPipeline, StubPipeline, encode_image};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

/// Real leg of the SD1.5 row. The checkpoint digest is asserted when pinned
/// and reported as unmeasured otherwise; pixel digests are never compared
/// across RNG modes.
#[test]
#[ignore = "opt-in: needs HONKBOX_PARITY_MODEL=path to a local SD1.5 checkpoint"]
fn sd15_recipe_real_leg_opt_in() {
    let Some(model) = std::env::var(PARITY_MODEL_ENV)
        .ok()
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
    else {
        eprintln!("skipping sd15 recipe real leg: set {PARITY_MODEL_ENV}=<checkpoint path> to run");
        return;
    };
    assert!(
        model.is_file(),
        "{PARITY_MODEL_ENV}={} is not a readable file",
        model.display()
    );
    let recipe = sd15_recipe();
    let observed = file_sha256(&model);
    match recipe.real.checkpoint.sha256() {
        Some(pinned) => assert_eq!(
            observed, pinned,
            "supplied checkpoint is not the pinned SD1.5 parity asset"
        ),
        None => eprintln!(
            "unmeasured: SD1.5 real-leg checkpoint sha256 {observed}; pin it in the recipe table"
        ),
    }

    let req = recipe.to_request();
    let real = SdCppPipeline::new(model);
    let real_img = real
        .generate(&req, &AtomicBool::new(false))
        .expect("sd-cpp recipe generate failed");
    structural_checks(&real, &real_img, &req);
    let real_png =
        encode_image(real_img.clone(), OutputFormat::Png).expect("real PNG encode failed");
    assert_eq!(
        recipe.real.expected.structural,
        Some(structural_hash(&real_img, &real_png).as_str()),
        "SD1.5 real structural digest drifted"
    );

    let stub = StubPipeline;
    let stub_img = stub
        .generate(&req, &AtomicBool::new(false))
        .expect("stub recipe generate failed");
    let stub_png = encode_image(stub_img, OutputFormat::Png).expect("stub PNG encode failed");
    let refusal = compare_parity_bytes(
        output(&real, recipe.real.rng_mode, &real_png),
        output(&stub, recipe.reference.rng_mode, &stub_png),
    )
    .expect_err(
        "real and stub legs run under different RNG modes; byte comparison must be refused",
    );
    assert_eq!(
        refusal,
        ByteParityError::CrossRngMode {
            left: identity(real.backend_id(), recipe.real.rng_mode),
            right: identity(stub.backend_id(), recipe.reference.rng_mode),
        }
    );
}
