//! Shared fixture for the opt-in ash SD 1.5 parity harnesses
//! (`ash_parity.rs`, `ash_numeric_parity.rs`): the fixed request, the model
//! gate and the structural contract. One copy, reused by both — never
//! duplicated (TASK-ash-sd-numeric-parity-harness).

use honkbox_ash_backend::sd::AshSdPipeline;
use honkbox_sd_core::{GeneratedImage, OutputFormat, SdPipeline, Txt2ImgRequest, encode_image};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

/// Env var naming the local single-file SD 1.5 checkpoint; unset = skip.
pub const PARITY_MODEL_ENV: &str = "HONKBOX_ASH_PARITY_MODEL";

/// The fixed parity prompt: every harness and both backends see one input.
pub const PARITY_PROMPT: &str = "a red cube on a blue table";

/// The fixed parity seed.
pub const PARITY_SEED: u64 = 42;

/// The parity fixture request: fixed prompt and seed, one sampling step.
pub fn request(width: u32, height: u32) -> Txt2ImgRequest {
    Txt2ImgRequest {
        prompt: PARITY_PROMPT.to_owned(),
        seed: PARITY_SEED,
        steps: 1,
        width,
        height,
        model_slug: "parity:ash.safetensors".to_owned(),
        clip: None,
        vae: None,
        sampler: None,
        scheduler: None,
        cfg_scale: None,
        negative_prompt: None,
        loras: None,
        init_image: None,
        mask_image: None,
        strength: None,
        hires: None,
        control_net: None,
        control_image: None,
        controlnet_strength: None,
        control_type: None,
    }
}

/// `HONKBOX_ASH_PARITY_MODEL` as a path, or `None` when unset or empty: a
/// harness skips with a message instead of guessing a checkpoint.
pub fn parity_model() -> Option<PathBuf> {
    std::env::var(PARITY_MODEL_ENV)
        .ok()
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// Structural contract every backend must honor on the fixture: requested
/// dimensions, an opaque RGBA buffer, a real PNG whose IHDR carries the same
/// dimensions, and a non-empty backend tag.
pub fn structural_checks(backend: &dyn SdPipeline, image: &GeneratedImage, req: &Txt2ImgRequest) {
    assert_eq!((image.width, image.height), (req.width, req.height));
    assert_eq!(
        image.rgba.len(),
        req.width as usize * req.height as usize * 4
    );
    assert!(
        image
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .all(|pixel| pixel[3] == 255)
    );
    let bytes = encode_image(image.clone(), OutputFormat::Png).expect("png encode");
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
    let width = u32::from_be_bytes(bytes[16..20].try_into().expect("IHDR width"));
    let height = u32::from_be_bytes(bytes[20..24].try_into().expect("IHDR height"));
    assert_eq!((width, height), (req.width, req.height));
    assert_ne!(backend.backend_id(), "");
}

/// Same-seed repeatability contract of the ash backend: a second run of
/// `req` must be byte-identical to `first`.
pub fn same_seed_repeats(pipeline: &AshSdPipeline, req: &Txt2ImgRequest, first: &GeneratedImage) {
    let second = pipeline
        .generate(req, &AtomicBool::new(false))
        .expect("ash repeat generate failed");
    assert_eq!(first.rgba, second.rgba, "same seed must repeat");
}
