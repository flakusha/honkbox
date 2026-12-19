//! Split out of the parent module.

#[allow(clippy::wildcard_imports)] // split-out module shares the parent imports
use super::*;

/// `models show`: load config (loud exit-1 on error), scan, print table/`--json`.
/// The `--json` branch is the `GET /v1/models` catalog, byte-identical;
/// the human branch renders the adaptive table (`models_table`) from
/// one-probe catalog entries (classified kind, arch/quant labels).
pub(crate) fn models_show(
    config: Option<PathBuf>,
    data_dir: Option<PathBuf>,
    json: bool,
    width: Option<u16>,
) {
    let loaded = or_exit(config::load(config, data_dir));
    // No subscriber here (stdout is the product); warnings go to stderr.
    for warning in &loaded.warnings {
        eprintln!("warn: {warning}");
    }
    let cfg = loaded.models;
    let roots = honkbox_registry::ModelRoots {
        llm_dirs: cfg.llm_dirs,
        comfyui_dirs: cfg.comfyui_dirs,
        stt_dirs: cfg.stt_dirs,
        tts_dirs: cfg.tts_dirs,
        ocr_dirs: cfg.ocr_dirs,
    };
    if json {
        let mut found = honkbox_registry::scan_roots(&roots);
        found.sort_by(|a, b| a.slug.cmp(&b.slug));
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
        let entries = honkbox_registry::catalog(&roots);
        let rows: Vec<crate::models_table::TableRow> =
            entries.iter().map(table_row).collect();
        let total = human_size(entries.iter().map(|entry| entry.bytes).sum());
        let mode = crate::models_table::detect_mode();
        let width = crate::models_table::probe_width(width);
        println!("{}", crate::models_table::render_list(&rows, width, &mode, &total));
    }
}

/// Catalog entry → printable table row: classified kind (not the root
/// kind), canonical arch family when known (raw header value when the
/// family is unlisted), header quant label, fit at a fixed 8 GiB budget.
fn table_row(entry: &honkbox_registry::CatalogEntry) -> crate::models_table::TableRow {
    let (arch, quant) = match &entry.metadata {
        Some(metadata) => (
            metadata
                .family_id()
                .map(str::to_owned)
                .or_else(|| metadata.arch_raw().map(str::to_owned)),
            metadata.quant_label(),
        ),
        None => (None, None),
    };
    let verdict = crate::support::verdict_for(entry);
    crate::models_table::TableRow {
        name: entry.slug.clone(),
        kind: kind_label(entry.kind),
        arch,
        quant,
        size: human_size(entry.bytes),
        fit: fit_label(entry),
        backend: (!verdict.backends.is_empty())
            .then(|| verdict.backends.join(",")),
        support_state: verdict.state,
        support_measured: verdict.measured,
        path: entry.path.display().to_string(),
    }
}

/// Modality label matching `ModelKind` wire serialization.
fn kind_label(kind: honkbox_registry::ModelKind) -> String {
    serde_json::to_value(kind)
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_else(|| "unknown".to_owned())
}

/// Fit band against a fixed 8 GiB VRAM budget (comparable across
/// machines; the budget is stated in the table as `fit@8GiB`).
/// `None` when the analysis cannot assert a band.
fn fit_label(entry: &honkbox_registry::CatalogEntry) -> Option<String> {
    let profile = honkbox_registry::MachineProfile {
        total_ram_bytes: None,
        available_ram_bytes: None,
        vram_bytes: Some(8 << 30),
        cpu_cores: None,
        cpu_arch: std::env::consts::ARCH.to_owned(),
        accelerator: honkbox_registry::AcceleratorKind::Vulkan,
        unified_memory: false,
    };
    let report = honkbox_registry::analyze_fit(
        &profile,
        &honkbox_registry::ModelFitInput::from_catalog_entry(entry),
    );
    match report.fit_level {
        honkbox_registry::FitLevel::Perfect => Some("Perfect".to_owned()),
        honkbox_registry::FitLevel::Good => Some("Good".to_owned()),
        honkbox_registry::FitLevel::Marginal => Some("Marginal".to_owned()),
        honkbox_registry::FitLevel::TooTight => Some("TooTight".to_owned()),
        honkbox_registry::FitLevel::Unknown => None,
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
        let marker = honkbox_ash_backend::readiness::sdxl_marker(&keys);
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
    if family == honkbox_ash_backend::checkpoint_family::CheckpointFamily::Sd2 {
        println!("family: {}", family.label());
        println!("{}", honkbox_ash_backend::readiness::sd2_marker());
        print_ash_capabilities();
        return;
    }
    // An unrecognised family is rejected by name before any SD 1.5 audit.
    if family == honkbox_ash_backend::checkpoint_family::CheckpointFamily::Unknown {
        eprintln!(
            "error: {}",
            honkbox_ash_backend::readiness::unsupported_family(family)
        );
        std::process::exit(1);
    }
    // The backend owns the subset audits and derives the marker from them.
    let ready = honkbox_ash_backend::readiness::sd15_readiness(&map);
    let unet = &ready.unet;
    let clip = &ready.clip;
    let marker = ready.marker;
    let shapes = or_exit(honkbox_ash_backend::sd::inspect_checkpoint(&path));
    println!("family: {}", family.label());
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
