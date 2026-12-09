//! Per-family parity recipe table, SD1.5 first (`TASK-parity-recipe-rng-guard`).
//!
//! - A row pins prompt, seed, sampler, scheduler, steps, CFG and geometry once
//!   per family. Its CPU-only reference leg (`StubPipeline`) is always runnable
//!   with pinned digests; its real-backend leg (`SdCppPipeline`) is opt-in and
//!   keeps its checkpoint and pixel digests unmeasured until an operator
//!   supplies a local asset (never a download).
//! - The legs of a row never share an RNG mode, so pixels are never compared
//!   across them; the structural digest is the cross-leg agreement.
//! - Recipe values come from `SD15_RECIPE` so the harness and the product
//!   cannot drift into two SD1.5 defaults.

use super::digest::sha256_hex;
use super::rng_guard::{RngMode, compare_parity_bytes, output};
use super::structural_checks;
use honkbox_sd_core::{
    GeneratedImage, MAX_EDGE, OutputFormat, SD15_RECIPE, Sampler, Scheduler, SdPipeline,
    StubPipeline, Txt2ImgRequest, encode_image,
};
use std::collections::BTreeSet;
use std::sync::atomic::AtomicBool;

/// Which checkpoint a leg runs against.
#[derive(Clone, Copy)]
pub(super) enum CheckpointPin {
    /// Synthetic fixture: no checkpoint asset, download or network.
    Synthetic,
    /// Operator-supplied local checkpoint, opt-in via `HONKBOX_PARITY_MODEL`.
    /// `sha256` stays `None` until an operator records the asset digest.
    Real { sha256: Option<&'static str> },
}

impl CheckpointPin {
    /// Pinned checkpoint digest; `None` for a synthetic or unmeasured leg.
    pub(super) fn sha256(self) -> Option<&'static str> {
        match self {
            Self::Synthetic => None,
            Self::Real { sha256 } => sha256,
        }
    }
}

/// Expected SHA-256 digests for one leg; `None` marks an unmeasured value.
#[derive(Clone, Copy)]
pub(super) struct ExpectedHashes {
    /// Digest of the canonical structural summary (geometry, buffer length,
    /// opaque alpha, PNG magic); independent of the RNG mode.
    pub(super) structural: Option<&'static str>,
    /// Digest of the raw RGBA8 buffer; valid only inside the leg's RNG mode.
    pub(super) rgba: Option<&'static str>,
}

/// One backend leg of a recipe row.
#[derive(Clone, Copy)]
pub(super) struct Leg {
    pub(super) rng_mode: RngMode,
    pub(super) checkpoint: CheckpointPin,
    pub(super) expected: ExpectedHashes,
}

/// One recipe row: the generation-defining inputs every leg shares.
pub(super) struct ParityRecipe {
    family: &'static str,
    prompt: &'static str,
    seed: u64,
    sampler: Sampler,
    scheduler: Scheduler,
    steps: u32,
    cfg_scale: f32,
    width: u32,
    height: u32,
    /// CPU-only reference leg (`StubPipeline`): always runnable, digests pinned.
    pub(super) reference: Leg,
    /// Real-backend leg (`SdCppPipeline`): opt-in local checkpoint.
    pub(super) real: Leg,
}

impl ParityRecipe {
    /// The request every leg of the row runs.
    pub(super) fn to_request(&self) -> Txt2ImgRequest {
        Txt2ImgRequest {
            prompt: self.prompt.to_owned(),
            seed: self.seed,
            steps: self.steps,
            width: self.width,
            height: self.height,
            model_slug: format!("parity:{}/recipe", self.family),
            clip: None,
            vae: None,
            sampler: Some(self.sampler),
            scheduler: Some(self.scheduler),
            cfg_scale: Some(self.cfg_scale),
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
}

/// Structural digest of any valid 64x64 RGBA8 output with a PNG magic header.
const SD15_64_STRUCTURAL: &str = "6086692f41af15f5e9b0228671f487b3cbb16c8505b692f4784b65eb83b6da98";
/// Pixel digest of the stub at seed 42 on a 64x64 frame (`splitmix64` stream).
const SD15_64_STUB_RGBA: &str = "e311332bc8546ae6905b88ca71f03049bdaf92ff477e0d6e3acd90f0d843f613";

/// Canonical per-family recipe table; SD1.5 is first.
static PARITY_RECIPES: &[ParityRecipe] = &[ParityRecipe {
    family: "sd15",
    prompt: "a red cube on a blue table",
    seed: 42,
    sampler: SD15_RECIPE.sampler,
    scheduler: SD15_RECIPE.scheduler,
    steps: SD15_RECIPE.steps,
    cfg_scale: SD15_RECIPE.cfg_scale,
    width: 64,
    height: 64,
    reference: Leg {
        rng_mode: RngMode::HostSeeded,
        checkpoint: CheckpointPin::Synthetic,
        expected: ExpectedHashes {
            structural: Some(SD15_64_STRUCTURAL),
            rgba: Some(SD15_64_STUB_RGBA),
        },
    },
    real: Leg {
        rng_mode: RngMode::EngineDefault,
        checkpoint: CheckpointPin::Real { sha256: None },
        expected: ExpectedHashes {
            structural: Some(SD15_64_STRUCTURAL),
            rgba: None,
        },
    },
}];

/// The first row: SD1.5.
pub(super) fn sd15_recipe() -> &'static ParityRecipe {
    PARITY_RECIPES
        .first()
        .expect("recipe table holds the SD1.5 row")
}

/// SHA-256 of the canonical structural summary: geometry, buffer length,
/// opaque alpha and PNG magic.
pub(super) fn structural_hash(img: &GeneratedImage, png_bytes: &[u8]) -> String {
    let summary = format!(
        "{{\"width\":{},\"height\":{},\"rgba_len\":{},\"opaque_alpha\":{},\"png_magic\":{}}}",
        img.width,
        img.height,
        img.rgba.len(),
        img.rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 255),
        png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
    );
    sha256_hex(summary.as_bytes())
}

#[test]
fn recipe_table_starts_with_sd15_and_keeps_unmeasured_legs_honest() {
    let mut families = BTreeSet::new();
    for recipe in PARITY_RECIPES {
        let family = recipe.family;
        assert!(families.insert(family), "duplicate recipe row for {family}");
        assert!(!recipe.prompt.is_empty(), "{family}: empty prompt");
        assert!(recipe.steps > 0, "{family}: empty schedule");
        assert!(
            recipe.width.max(recipe.height) <= MAX_EDGE,
            "{family}: geometry exceeds MAX_EDGE"
        );
        // A pixel digest may only be pinned next to the checkpoint it was
        // measured on.
        assert_eq!(
            recipe.real.expected.rgba.is_some(),
            recipe.real.checkpoint.sha256().is_some(),
            "{family}: real pixel digest and checkpoint pin are measured together"
        );
        // The legs of a row never share an RNG mode, so cross-leg byte
        // comparison stays refused.
        assert_ne!(recipe.reference.rng_mode, recipe.real.rng_mode, "{family}");
    }
    assert_eq!(
        PARITY_RECIPES.first().map(|recipe| recipe.family),
        Some("sd15"),
        "SD1.5 must be the first recipe row"
    );
}

#[test]
fn sd15_recipe_row_runs_green_on_stub() {
    let recipe = sd15_recipe();
    let stub = StubPipeline;
    let req = recipe.to_request();
    let img = stub
        .generate(&req, &AtomicBool::new(false))
        .expect("stub recipe generate failed");
    structural_checks(&stub, &img, &req);
    let png_bytes = encode_image(img.clone(), OutputFormat::Png).expect("stub PNG encode failed");
    assert_eq!(
        recipe.reference.expected.structural,
        Some(structural_hash(&img, &png_bytes).as_str()),
        "SD1.5 stub structural digest drifted"
    );
    assert_eq!(
        recipe.reference.expected.rgba,
        Some(sha256_hex(&img.rgba).as_str()),
        "SD1.5 stub pixel digest drifted"
    );
}

#[test]
fn same_mode_stub_comparison_stays_byte_identical() {
    let recipe = sd15_recipe();
    let stub = StubPipeline;
    let run = || {
        let img = stub
            .generate(&recipe.to_request(), &AtomicBool::new(false))
            .expect("stub recipe generate failed");
        encode_image(img, OutputFormat::Png).expect("stub PNG encode failed")
    };
    compare_parity_bytes(
        output(&stub, recipe.reference.rng_mode, &run()),
        output(&stub, recipe.reference.rng_mode, &run()),
    )
    .expect("same-mode stub runs must compare byte-for-byte");
}
