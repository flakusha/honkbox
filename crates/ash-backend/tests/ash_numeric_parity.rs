//! Numeric parity for the direct-Vulkan SD 1.5 backend against the sd.cpp
//! reference: both engines run one fixed 8x8 single-step fixture and the
//! outputs are compared inside declared tolerance bands — never byte
//! equality, because each engine draws its own initial latent noise.
//!
//! Opt-in like `ash_parity.rs`: `HONKBOX_ASH_PARITY_MODEL` (local single-file
//! SD 1.5 checkpoint) and `HONKBOX_ASH_CLIP_VOCAB_DIR`; unset = clean skip.
//! The reference is `SdCppPipeline` as compiled into this test build: the
//! CPU engine, unless `honkbox-sd-core/vulkan` is unified in.
//!
//! Synthetic-first: the metrics and the band verdict are unit-tested on
//! synthetic buffers with no GPU or checkpoint, and the real comparison
//! FAILS while any band bound is unset — a band is set only from a recorded
//! run, and only a deliberate edit of the named constant loosens it.

#![cfg(feature = "ash-sd")]

mod common;

#[path = "common/sd_parity.rs"]
mod sd_parity;

use honkbox_ash_backend::device::VulkanDevice;
use honkbox_ash_backend::sd::AshSdPipeline;
use honkbox_residency::{ResourceKind, global};
use honkbox_sd_core::{GeneratedImage, OutputFormat, SdCppPipeline, SdPipeline, encode_image};
use sd_parity::{parity_model, request, same_seed_repeats, structural_checks};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

/// Fixture edge: one 8x8 image, the smallest latent both engines accept.
const FIXTURE_EDGE: u32 = 8;

/// Tolerance band for one (family, scope) comparison: the relative-L2 /
/// max-abs form of the `FEAT-ash-qwen35-dense` precedent plus the two
/// distances this harness adds. Every bound is an `Option`; `None` = not
/// yet measured against the pinned reference.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Band {
    /// `||ash - sd_cpp||_2 / ||sd_cpp||_2` over normalized RGB samples.
    rel_l2_max: Option<f64>,
    /// `max |ash - sd_cpp|` over normalized RGB samples.
    max_abs_max: Option<f64>,
    /// Mean squared error over normalized RGB samples.
    mse_max: Option<f64>,
    /// `KLD(ash || sd_cpp)` over smoothed 256-bin RGB intensity histograms,
    /// in nats.
    kld_max: Option<f64>,
}

/// Family SD 1.5, scope ash-GPU vs sd.cpp-CPU, fixture 8x8 / one step.
/// UNSET until fixed against the pinned reference: the first recorded run
/// prints the measured metrics each bound is set from.
const SD15_GPU_VS_CPP_CPU: Band = Band {
    rel_l2_max: None,
    max_abs_max: None,
    mse_max: None,
    kld_max: None,
};

/// Measured distances between the ash output and the sd.cpp reference.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Metrics {
    rel_l2: f64,
    max_abs: f64,
    mse: f64,
    kld: f64,
}

/// Exact sample count as `f64`: a generated image never exceeds `u32::MAX`
/// samples and every `u32` is exact in `f64`.
fn count(len: usize) -> f64 {
    f64::from(u32::try_from(len).expect("sample count fits u32"))
}

/// Normalized RGB samples of an opaque image (`u8` levels mapped to
/// `[0, 1]`); alpha is covered by the structural contract, not compared.
fn rgb_samples(image: &GeneratedImage) -> Vec<f64> {
    image
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|pixel| pixel[..3].iter().map(|&channel| f64::from(channel) / 255.0))
        .collect()
}

/// Relative L2 distance, max-abs distance and mean squared error between
/// `actual` and `reference` (normalized samples of equal length). A
/// zero-norm reference falls back to the absolute L2 distance so the ratio
/// stays defined for a black reference.
fn distances(actual: &[f64], reference: &[f64]) -> (f64, f64, f64) {
    assert_eq!(
        actual.len(),
        reference.len(),
        "distances need equal lengths"
    );
    let (sum_squares, max_abs) = actual.iter().zip(reference).fold(
        (0.0_f64, 0.0_f64),
        |(sum_squares, max_abs), (&sample, &expected)| {
            let delta = sample - expected;
            (sum_squares + delta * delta, max_abs.max(delta.abs()))
        },
    );
    let expected_norm = reference
        .iter()
        .map(|&value| value * value)
        .sum::<f64>()
        .sqrt();
    let l2 = sum_squares.sqrt();
    let rel_l2 = if expected_norm > 0.0 {
        l2 / expected_norm
    } else {
        l2
    };
    let mse = sum_squares / count(actual.len());
    (rel_l2, max_abs, mse)
}

/// KLD(actual || reference) in nats over 256-bin RGB intensity histograms
/// pooled across channels. Laplace smoothing (one extra count per bin on
/// both sides) keeps the value finite for disjoint histograms, where the raw
/// ratio would be infinite and hide the size of a drift.
fn kld(actual: &GeneratedImage, reference: &GeneratedImage) -> f64 {
    let mut histograms = [[0.0_f64; 256]; 2];
    for (rgba, histogram) in [&actual.rgba, &reference.rgba]
        .into_iter()
        .zip(histograms.iter_mut())
    {
        for pixel in rgba.as_chunks::<4>().0 {
            for &channel in &pixel[..3] {
                histogram[usize::from(channel)] += 1.0;
            }
        }
    }
    let [sampled_hist, expected_hist] = histograms;
    let sampled_total = sampled_hist.iter().sum::<f64>() + 256.0;
    let expected_total = expected_hist.iter().sum::<f64>() + 256.0;
    sampled_hist
        .iter()
        .zip(expected_hist)
        .map(|(&sampled_count, expected_count)| {
            let sampled_prob = (sampled_count + 1.0) / sampled_total;
            let expected_prob = (expected_count + 1.0) / expected_total;
            sampled_prob * (sampled_prob / expected_prob).ln()
        })
        .sum()
}

/// Every metric of `actual` against `reference` (same geometry).
fn measure(actual: &GeneratedImage, reference: &GeneratedImage) -> Metrics {
    assert_eq!(
        (actual.width, actual.height),
        (reference.width, reference.height),
        "metrics need equal geometry"
    );
    let (rel_l2, max_abs, mse) = distances(&rgb_samples(actual), &rgb_samples(reference));
    Metrics {
        rel_l2,
        max_abs,
        mse,
        kld: kld(actual, reference),
    }
}

/// Verdict of measured metrics against a band. `Err` names the first unset
/// bound (with the measured value to set it from) or the first breached one,
/// always by its constant, so loosening is a deliberate edit of that band.
fn check(metrics: &Metrics, band: Band, band_name: &str) -> Result<(), String> {
    let bounds = [
        ("rel_l2_max", band.rel_l2_max, metrics.rel_l2),
        ("max_abs_max", band.max_abs_max, metrics.max_abs),
        ("mse_max", band.mse_max, metrics.mse),
        ("kld_max", band.kld_max, metrics.kld),
    ];
    for (bound, limit, value) in bounds {
        let Some(limit) = limit else {
            return Err(format!(
                "{band_name}.{bound} is UNSET: measured {value:.6e}; fix the band from this recorded run before claiming parity"
            ));
        };
        if !value.is_finite() || value > limit {
            return Err(format!(
                "{band_name}.{bound} = {limit:.6e} BREACHED: measured {value:.6e}"
            ));
        }
    }
    Ok(())
}

/// A level reduced to `u8` for synthetic fixtures.
fn level(value: u32) -> u8 {
    u8::try_from(value % 256).expect("reduced level fits u8")
}

/// An opaque image whose pixels come from `pixel` (synthetic fixtures).
fn synthetic(width: u32, height: u32, pixel: impl Fn(u32, u32) -> [u8; 3]) -> GeneratedImage {
    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    for y in 0..height {
        for x in 0..width {
            let [red, green, blue] = pixel(x, y);
            rgba.extend_from_slice(&[red, green, blue, 255]);
        }
    }
    GeneratedImage {
        width,
        height,
        rgba,
    }
}

/// Per-test output directory under the system temp dir, removed on drop —
/// deterministic cleanup, also when an assertion fails.
struct OutputDir(PathBuf);

impl OutputDir {
    /// A fresh directory private to this test process.
    fn fresh() -> Self {
        let dir =
            std::env::temp_dir().join(format!("honkbox-ash-numeric-parity-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create output dir");
        Self(dir)
    }

    /// Write `image` as a PNG for operator inspection.
    fn write_png(&self, name: &str, image: &GeneratedImage) {
        let bytes = encode_image(image.clone(), OutputFormat::Png).expect("png encode");
        std::fs::write(self.0.join(name), bytes).expect("write png");
    }
}

impl Drop for OutputDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Run `body`, printing its wall time to stderr (operator timing, never
/// asserted).
fn timed<T>(label: &str, body: impl FnOnce() -> T) -> T {
    let started = Instant::now();
    let value = body();
    eprintln!("ash numeric parity: {label} took {:?}", started.elapsed());
    value
}

/// Every metric is exactly zero against the same image.
#[test]
fn identical_images_are_at_zero_distance() {
    let image = synthetic(8, 8, |x, y| {
        [level(x * 31), level(y * 17), level(x * 7 + y * 3)]
    });
    assert_eq!(
        measure(&image, &image),
        Metrics {
            rel_l2: 0.0,
            max_abs: 0.0,
            mse: 0.0,
            kld: 0.0,
        }
    );
}

/// Pixel distances grow with the drift: a one-level lift is farther than
/// none, a large lift farther than the small one.
#[test]
fn pixel_distances_grow_with_drift() {
    let base = synthetic(8, 8, |x, y| {
        [level(x * 31), level(y * 17), level(x * 7 + y * 3)]
    });
    let lifted = |amount: u32| {
        synthetic(8, 8, |x, y| {
            [
                level(x * 31 + amount),
                level(y * 17 + amount),
                level(x * 7 + y * 3 + amount),
            ]
        })
    };
    let (small, large) = (measure(&lifted(1), &base), measure(&lifted(64), &base));
    assert!(small.rel_l2 < large.rel_l2, "rel_l2 {small:?} vs {large:?}");
    assert!(
        small.max_abs < large.max_abs,
        "max_abs {small:?} vs {large:?}"
    );
    assert!(small.mse < large.mse, "mse {small:?} vs {large:?}");
}

/// KLD stays finite for disjoint histograms (where the raw ratio is
/// infinite) and grows as the overlap shrinks.
#[test]
fn kld_is_finite_and_ordered_by_overlap() {
    let flat = synthetic(8, 8, |_, _| [100, 100, 100]);
    let partly_moved = synthetic(8, 8, |x, _| {
        if x < 4 {
            [100, 100, 100]
        } else {
            [101, 101, 101]
        }
    });
    let fully_moved = synthetic(8, 8, |_, _| [255, 255, 255]);
    let partial = kld(&partly_moved, &flat);
    let disjoint = kld(&fully_moved, &flat);
    assert!(partial.is_finite() && partial > 0.0, "partial {partial:e}");
    assert!(
        disjoint.is_finite() && disjoint > partial,
        "disjoint {disjoint:e} vs partial {partial:e}"
    );
}

/// Inside the band passes; outside it the verdict names the breached bound,
/// and a non-finite metric is a breach, never a pass.
#[test]
fn band_verdict_names_the_breached_bound() {
    let metrics = Metrics {
        rel_l2: 0.5,
        max_abs: 0.25,
        mse: 0.01,
        kld: 0.1,
    };
    let open = Band {
        rel_l2_max: Some(1.0),
        max_abs_max: Some(0.5),
        mse_max: Some(0.02),
        kld_max: Some(0.2),
    };
    assert_eq!(check(&metrics, open, "BAND"), Ok(()));
    let tight = Band {
        mse_max: Some(0.005),
        ..open
    };
    let verdict = check(&metrics, tight, "BAND").expect_err("breach");
    assert!(
        verdict.contains("BAND.mse_max") && verdict.contains("BREACHED"),
        "{verdict}"
    );
    let broken = Metrics {
        mse: f64::NAN,
        ..metrics
    };
    let verdict = check(&broken, open, "BAND").expect_err("non-finite");
    assert!(
        verdict.contains("BAND.mse_max") && verdict.contains("BREACHED"),
        "{verdict}"
    );
}

/// An unset band never passes, even at zero distance: the verdict names the
/// first unset bound and moves on to the next one as bounds get set.
#[test]
fn unset_band_never_passes() {
    let metrics = Metrics {
        rel_l2: 0.0,
        max_abs: 0.0,
        mse: 0.0,
        kld: 0.0,
    };
    let verdict =
        check(&metrics, SD15_GPU_VS_CPP_CPU, "SD15_GPU_VS_CPP_CPU").expect_err("unset band");
    assert!(
        verdict.contains("SD15_GPU_VS_CPP_CPU.rel_l2_max is UNSET"),
        "{verdict}"
    );
    let partly = Band {
        rel_l2_max: Some(1.0),
        ..SD15_GPU_VS_CPP_CPU
    };
    let verdict = check(&metrics, partly, "PARTLY").expect_err("still unset");
    assert!(verdict.contains("PARTLY.max_abs_max is UNSET"), "{verdict}");
}

/// Opt-in real comparison: skips cleanly without `HONKBOX_ASH_PARITY_MODEL`,
/// otherwise runs both engines on the fixture and fails while the band is
/// unset or breached. Operator timing goes to stderr, never asserted.
#[test]
#[ignore = "opt-in: needs a local SD 1.5 checkpoint and CLIP vocab assets"]
fn ash_sd_numeric_parity_against_sd_cpp() {
    let Some(model) = parity_model() else {
        eprintln!(
            "skipping ash numeric parity: set {}=<checkpoint>",
            sd_parity::PARITY_MODEL_ENV
        );
        return;
    };
    assert!(model.is_file(), "parity model is not a file");
    let vocab = std::env::var_os("HONKBOX_ASH_CLIP_VOCAB_DIR").map(PathBuf::from);
    let req = request(FIXTURE_EDGE, FIXTURE_EDGE);
    // Exclusive single-device lease: nothing else in this process shares it.
    let _serial = common::sd_lease_guard();
    let _lease = global()
        .try_acquire(ResourceKind::Sd)
        .expect("ash numeric parity requires the exclusive SD lease");
    let out_dir = OutputDir::fresh();

    let reference_pipeline = SdCppPipeline::new(model.clone());
    let reference = timed("sd.cpp reference generate", || {
        reference_pipeline
            .generate(&req, &AtomicBool::new(false))
            .expect("sd.cpp reference generate failed")
    });
    let device = Arc::new(
        VulkanDevice::headless().expect("ash numeric parity needs a headless Vulkan device"),
    );
    let pipeline = AshSdPipeline::new_with_vocab_dir(device, model, vocab);
    let (actual, spans) = timed("ash generate", || {
        pipeline
            .generate_with_timings(&req, &AtomicBool::new(false))
            .expect("ash generate failed")
    });

    structural_checks(&reference_pipeline, &reference, &req);
    structural_checks(&pipeline, &actual, &req);
    same_seed_repeats(&pipeline, &req, &actual);
    out_dir.write_png("ash.png", &actual);
    out_dir.write_png("sd-cpp.png", &reference);

    let metrics = measure(&actual, &reference);
    let Metrics {
        rel_l2,
        max_abs,
        mse,
        kld,
    } = metrics;
    eprintln!(
        "ash numeric parity: fixture {}x{} steps={} seed={} prompt={:?}",
        req.width, req.height, req.steps, req.seed, req.prompt
    );
    eprintln!(
        "ash numeric parity: spans text-encoder={:?} unet={:?} vae-decode={:?}",
        spans.text_encoder, spans.unet, spans.vae_decode
    );
    eprintln!(
        "ash numeric parity: vs sd.cpp rel_l2={rel_l2:.6e} max_abs={max_abs:.6e} mse={mse:.6e} kld={kld:.6e}"
    );
    eprintln!("ash numeric parity: outputs under {}", out_dir.0.display());
    check(&metrics, SD15_GPU_VS_CPP_CPU, "SD15_GPU_VS_CPP_CPU")
        .expect("ash SD 1.5 numeric parity against sd.cpp");
}
