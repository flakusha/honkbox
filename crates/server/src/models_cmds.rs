//! Split out of the parent module.

#[allow(clippy::wildcard_imports)] // split-out module shares the parent imports
use super::*;

/// `models show`: load config (loud exit-1 on error), scan, print table/`--json`.
pub(crate) fn models_show(config: Option<PathBuf>, data_dir: Option<PathBuf>, json: bool) {
    let loaded = or_exit(config::load(config, data_dir));
    // No subscriber here (stdout is the product); warnings go to stderr.
    for warning in &loaded.warnings {
        eprintln!("warn: {warning}");
    }
    let cfg = loaded.models;
    let mut found = honkbox_registry::scan_roots(&honkbox_registry::ModelRoots {
        llm_dirs: cfg.llm_dirs,
        comfyui_dirs: cfg.comfyui_dirs,
        stt_dirs: cfg.stt_dirs,
        tts_dirs: cfg.tts_dirs,
        ocr_dirs: cfg.ocr_dirs,
    });
    found.sort_by(|a, b| a.slug.cmp(&b.slug));
    if json {
        // Same shape as `GET /v1/models` (P0 exit of the parity plan) with
        // the operator bindings applied (REQ-2); a binding conflict is the
        // same hard error the server exits on.
        let bindings = or_exit(routes::bind_entries(&cfg.entries, &found));
        println!(
            "{}",
            serde_json::to_string_pretty(&routes::build_catalog(&found, &bindings))
                .expect("serialize models")
        );
    } else {
        println!(
            "{:<64} {:<6} {:>10} {:<30} PATH",
            "SLUG", "KIND", "SIZE", "KV GUIDANCE (24G / 12G)"
        );
        for m in &found {
            let kind = match m.root {
                honkbox_registry::RootKind::Llm => "llm",
                honkbox_registry::RootKind::Comfy => "comfy",
                honkbox_registry::RootKind::Stt => "stt",
                honkbox_registry::RootKind::Tts => "tts",
                honkbox_registry::RootKind::Ocr => "ocr",
            };
            let metadata = honkbox_registry::probe_model_file(&m.path);
            let guidance = format!(
                "24G:{} 12G:{}",
                kv_hint(metadata.as_ref(), m.bytes, 24),
                kv_hint(metadata.as_ref(), m.bytes, 12)
            );
            println!(
                "{:<64} {:<6} {:>10} {:<30} {}",
                m.slug,
                kind,
                human_size(m.bytes),
                guidance,
                m.path.display()
            );
        }
    }
}

/// One guidance cell: a context bound and KV type that fit this VRAM tier,
/// or `none` when the header lacks geometry or the weights leave no room.
/// Pure advice only — no request is clamped.
fn kv_hint(
    metadata: Option<&honkbox_registry::ModelFileMetadata>,
    weight_bytes: u64,
    budget_gib: u64,
) -> String {
    match honkbox_registry::kv_guidance_for(
        metadata,
        weight_bytes,
        budget_gib.saturating_mul(1 << 30),
    ) {
        Some(guidance) => format!("ctx<={} {}", guidance.context, guidance.kv_quant),
        None => "none".to_owned(),
    }
}

/// `models inspect-ash`: validate a checkpoint, print inferred stage widths and
/// a graceful device/capability report. No GPU slot is reserved.
#[cfg(feature = "ash-sd")]
pub(crate) fn models_inspect_ash(
    config: Option<PathBuf>,
    data_dir: Option<PathBuf>,
    slug: &str,
    all_missing: bool,
) {
    let loaded = or_exit(config::load(config, data_dir));
    for warning in &loaded.warnings {
        eprintln!("warn: {warning}");
    }
    let cfg = loaded.models;
    let found = honkbox_registry::scan_roots(&honkbox_registry::ModelRoots {
        llm_dirs: cfg.llm_dirs,
        comfyui_dirs: cfg.comfyui_dirs,
        stt_dirs: cfg.stt_dirs,
        tts_dirs: cfg.tts_dirs,
        ocr_dirs: cfg.ocr_dirs,
    });
    let path = resolve_model(&found, slug);
    let map = or_exit(
        honkbox_ash_backend::checkpoint::CheckpointMap::read(&path).map_err(|e| e.to_string()),
    );
    let family = honkbox_ash_backend::checkpoint_family::detect(&map);
    if family == honkbox_ash_backend::checkpoint_family::CheckpointFamily::Sdxl {
        let (shapes, keys) = or_exit(honkbox_ash_backend::sdxl::inspect_sdxl_checkpoint(&path));
        let marker = or_exit(readiness_markers(
            family.label(),
            keys.unet_ready && keys.clip_ready,
        ));
        println!("family: sdxl");
        println!("{marker}");
        print_ash_capabilities();
        println!("latent_channels: {}", shapes.latent_channels);
        println!("entry_kernel: {}", shapes.entry_kernel);
        println!(
            "timestep: dim={} hidden={} channels={}",
            shapes.timestep_dim, shapes.timestep_hidden, shapes.timestep_channels
        );
        println!("label_emb_in: {}", shapes.label_emb_in);
        println!("context_dim: {}", shapes.context_dim);
        println!("vae_entry_in: {}", shapes.vae_entry_in);
        println!("vae_entry_out: {}", shapes.vae_entry_out);
        println!("vae_exit_in: {}", shapes.vae_exit_in);
        println!("vae_exit_out: {}", shapes.vae_exit_out);
        println!(
            "unet_keys: subset_audit ready={} missing={}",
            keys.unet_ready,
            keys.unet_missing.len()
        );
        println!(
            "clip_keys: subset_audit ready={} missing={}",
            keys.clip_ready,
            keys.clip_missing.len()
        );
        print_missing("unet", &keys.unet_missing, all_missing);
        print_missing("clip", &keys.clip_missing, all_missing);
        return;
    }
    let family_label = family.label();
    if family == honkbox_ash_backend::checkpoint_family::CheckpointFamily::Sd2 {
        println!("family: {family_label}");
        println!("{}", or_exit(readiness_markers(family_label, false)));
        print_ash_capabilities();
        return;
    }
    // Compute the subset audits first: the marker precedes all detail output,
    // and an unrecognised family is rejected by name before any SD1.5 audit.
    let unet = honkbox_ash_backend::sd15_keys::audit(&map);
    let clip = honkbox_ash_backend::clip_checkpoint::audit(
        &map,
        honkbox_ash_backend::clip_checkpoint::SD15_CLIP,
    );
    let marker = or_exit(readiness_markers(
        family_label,
        unet.is_ready() && clip.is_ready(),
    ));
    let shapes = or_exit(honkbox_ash_backend::sd::inspect_checkpoint(&path));
    println!("family: {family_label}");
    println!("{marker}");
    print_ash_capabilities();
    println!("latent_channels: {}", shapes.latent_channels);
    println!("entry_kernel: {}", shapes.entry_kernel);
    println!("downsamples: {:?}", shapes.downsamples);
    println!("mid_channels: {}", shapes.mid_channels);
    println!("projections: {:?}", shapes.projections);
    println!("output_channels: {}", shapes.output_channels);
    println!(
        "timestep: dim={} hidden={} channels={}",
        shapes.timestep_dim, shapes.timestep_hidden, shapes.timestep_channels
    );
    println!("vae_entry: {:?}", shapes.vae_entry);
    println!("vae_exit: {:?}", shapes.vae_exit);
    println!(
        "unet_keys: subset_audit ready={} missing={}",
        unet.is_ready(),
        unet.missing.len()
    );
    print_missing("unet", &unet.missing, all_missing);
    println!(
        "clip_keys: subset_audit ready={} missing={} wrong_shape={}",
        clip.is_ready(),
        clip.missing.len(),
        clip.wrong_shape.len()
    );
    print_missing("clip", &clip.missing, all_missing);
}

/// Stable one-line marker: accepted header, subset-only key audit and actual
/// execution scope. Never a whole-family availability boolean.
#[cfg(feature = "ash-sd")]
pub(crate) fn readiness_markers(
    family: &str,
    subset_keys_pass: bool,
) -> Result<&'static str, &'static str> {
    match (family, subset_keys_pass) {
        ("sd15", true) => Ok(
            "readiness: family=sd15 header=accepted keys=subset-audit-pass execution=reduced-sd15-path",
        ),
        ("sd15", false) => Ok(
            "readiness: family=sd15 header=accepted keys=subset-audit-incomplete execution=reduced-sd15-path",
        ),
        ("sd2", _) => Ok(
            "readiness: family=sd2 header=accepted keys=family-spec-required execution=blocked-spec-only",
        ),
        ("sdxl", true) => Ok(
            "readiness: family=sdxl header=accepted keys=subset-audit-pass execution=inspection-only",
        ),
        ("sdxl", false) => Ok(
            "readiness: family=sdxl header=accepted keys=subset-audit-incomplete execution=inspection-only",
        ),
        _ => Err("unsupported checkpoint family"),
    }
}
/// Print missing keys, or nothing when the inventory is complete.
/// Limits to the first three unless `all` is set.
#[cfg(feature = "ash-sd")]
pub(crate) fn print_missing(label: &str, missing: &[impl AsRef<str>], all: bool) {
    let shown = if all {
        missing
    } else {
        &missing[..missing.len().min(3)]
    };
    for key in shown {
        println!("{label}_missing: {}", key.as_ref());
    }
}

/// Probe the selected Vulkan device and report op/capability readiness.
/// A missing device is a diagnostic line, not a CLI failure.
#[cfg(feature = "ash-sd")]
pub(crate) fn print_ash_capabilities() {
    use honkbox_ash_backend::device::VulkanDevice;

    match VulkanDevice::headless() {
        Ok(device) => {
            let info = &device.info;
            let ops = honkbox_ash_backend::sd::SD_OPS;
            let ready = ops
                .iter()
                .filter(|op| info.admit(&(*op).requirements()).is_ok())
                .count();
            println!("device: {}", info.name);
            println!("ops: ready={ready} total={}", ops.len());
        }
        Err(err) => println!("vulkan: unavailable: {err}"),
    }
}
/// `bytes` as B/KB/MB/GB with one decimal (bare bytes stay integral; integer math, no float).
pub(crate) fn human_size(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = 1024 * KB;
    const GB: u64 = 1024 * MB;
    let (div, unit) = if bytes < KB {
        return format!("{bytes}B");
    } else if bytes < MB {
        (KB, "KB")
    } else if bytes < GB {
        (MB, "MB")
    } else {
        (GB, "GB")
    };
    format!("{}.{}{}", bytes / div, (bytes % div) * 10 / div, unit)
}
/// Registry slug → model path; unknown slug is a loud exit-1.
pub(crate) fn resolve_model(found: &[honkbox_registry::FoundModel], slug: &str) -> PathBuf {
    if let Some(m) = found.iter().find(|m| m.slug == slug) {
        m.path.clone()
    } else {
        eprintln!("error: unknown model {slug:?}; see `honkbox models show`");
        std::process::exit(1);
    }
}

/// Unwrap a fallible CLI step; `Err` is a loud exit-1 naming the cause.
pub(crate) fn or_exit<T, E: std::fmt::Display>(result: Result<T, E>) -> T {
    result.unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    })
}
