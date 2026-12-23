//! Split out of the parent module.

#[allow(clippy::wildcard_imports)] // split-out module shares the parent imports
use super::*;

/// Print one line to stdout, ignoring a closed pipe (`honkbox ... | head`)
/// instead of panicking like [`println!`]. The `BrokenPipe` is swallowed by
/// [`write_line`]; any other IO error is dropped here because this is CLI
/// product output with no recovery path left for the caller.
macro_rules! outln {
    ($($arg:tt)*) => {{
        let _ = write_line(&mut std::io::stdout().lock(), format_args!($($arg)*));
    }};
}

/// Write one formatted line to `out`: a `BrokenPipe` (the reader of a pipe
/// such as `| head` is gone) is ignored, every other IO error is returned.
fn write_line(out: &mut impl std::io::Write, args: std::fmt::Arguments<'_>) -> std::io::Result<()> {
    match writeln!(out, "{args}") {
        Err(err) if err.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        other => other,
    }
}

/// `models show`: load config (loud exit-1 on error), scan, print table/`--json`.
/// The `--json` branch is the `GET /v1/models` catalog, byte-identical;
/// the human branch renders the adaptive table (`models_table`) from
/// one-probe catalog entries (classified kind, arch/quant labels).
pub(crate) fn models_show(
    config: Option<PathBuf>,
    data_dir: Option<PathBuf>,
    slug: Option<&str>,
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
    let root_infos = root_infos(&roots);
    if json {
        let mut found = honkbox_registry::scan_roots(&roots);
        found.sort_by(|a, b| a.slug.cmp(&b.slug));
        // Same shape as `GET /v1/models` (P0 exit of the parity plan) with
        // the operator bindings applied (REQ-2); a binding conflict is the
        // same hard error the server exits on.
        let bindings = or_exit(routes::bind_entries(&cfg.entries, &found));
        if let Some(slug) = slug {
            // Unknown slug: same loud exit-1 as `resolve_model`; known slug
            // prints the single catalog entry object (no list envelope).
            resolve_model(&found, slug);
            let one: Vec<honkbox_registry::FoundModel> =
                found.into_iter().filter(|m| m.slug == slug).collect();
            let catalog = routes::build_catalog(&one, &bindings);
            outln!(
                "{}",
                serde_json::to_string_pretty(&catalog.data[0]).expect("serialize models")
            );
        } else {
            outln!(
                "{}",
                serde_json::to_string_pretty(&routes::build_catalog(&found, &bindings))
                    .expect("serialize models")
            );
        }
    } else {
        let entries = honkbox_registry::catalog(&roots);
        let mode = crate::models_table::detect_mode();
        let width = crate::models_table::probe_width(width);
        if let Some(slug) = slug {
            let entry = entry_by_slug(&entries, slug).unwrap_or_else(|| {
                eprintln!("error: unknown model {slug:?}; see `honkbox models show`");
                std::process::exit(1);
            });
            outln!(
                "{}",
                crate::models_table::render_show(&show_detail(entry, &entries), width, mode)
            );
        } else {
            let rows: Vec<crate::models_table::TableRow> = entries.iter().map(table_row).collect();
            let total = human_size(entries.iter().map(|entry| entry.bytes).sum());
            outln!(
                "{}",
                crate::models_table::render_list_with_roots(
                    &rows,
                    width,
                    mode,
                    &total,
                    &root_infos
                )
            );
        }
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
        arch: arch.or_else(|| probe_unknown(entry)),
        quant,
        size: human_size(entry.bytes),
        fit: fit_label(entry),
        backend: (!verdict.backends.is_empty()).then(|| verdict.backends.join(",")),
        support_state: verdict.state,
        support_measured: verdict.measured,
        path: entry.path.display().to_string(),
    }
}
/// Explicit arch placeholder for entries whose header could not be read:
/// corrupt/unsupported files stay listed with an honest state instead of a
/// blank cell. `None` when the probe was complete (or never ran).
fn probe_unknown(entry: &honkbox_registry::CatalogEntry) -> Option<String> {
    let label = match entry.detection.as_ref()?.probe_state {
        honkbox_registry::ProbeState::Ok => return None,
        honkbox_registry::ProbeState::Partial => "partial header",
        honkbox_registry::ProbeState::Failed => "probe failed",
        honkbox_registry::ProbeState::UnsupportedContainer => "unsupported container",
    };
    Some(format!("unknown ({label})"))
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
    fit_band(&fit_report(entry))
}

fn fit_report(entry: &honkbox_registry::CatalogEntry) -> honkbox_registry::FitReport {
    let profile = honkbox_registry::MachineProfile {
        total_ram_bytes: None,
        available_ram_bytes: None,
        vram_bytes: Some(8 << 30),
        cpu_cores: None,
        cpu_arch: std::env::consts::ARCH.to_owned(),
        accelerator: honkbox_registry::AcceleratorKind::Vulkan,
        unified_memory: false,
    };
    honkbox_registry::analyze_fit(
        &profile,
        &honkbox_registry::ModelFitInput::from_catalog_entry(entry),
    )
}

fn fit_band(report: &honkbox_registry::FitReport) -> Option<String> {
    match report.fit_level {
        honkbox_registry::FitLevel::Perfect => Some("Perfect".to_owned()),
        honkbox_registry::FitLevel::Good => Some("Good".to_owned()),
        honkbox_registry::FitLevel::Marginal => Some("Marginal".to_owned()),
        honkbox_registry::FitLevel::TooTight => Some("TooTight".to_owned()),
        honkbox_registry::FitLevel::Unknown => None,
    }
}

/// Exact-slug lookup for the single-model show view; `None` = unknown slug
/// (caller exits 1, mirroring `resolve_model`).
fn entry_by_slug<'a>(
    entries: &'a [honkbox_registry::CatalogEntry],
    slug: &str,
) -> Option<&'a honkbox_registry::CatalogEntry> {
    entries.iter().find(|entry| entry.slug == slug)
}

/// Configured roots as printable lines, for the WIDE roots line and the
/// empty-dir block (existence from the dirs config already loaded).
fn root_infos(roots: &honkbox_registry::ModelRoots) -> Vec<crate::models_table::RootInfo> {
    let mut out = Vec::new();
    for (label, dirs) in [
        ("llm", &roots.llm_dirs),
        ("comfy", &roots.comfyui_dirs),
        ("stt", &roots.stt_dirs),
        ("tts", &roots.tts_dirs),
        ("ocr", &roots.ocr_dirs),
    ] {
        if dirs.is_empty() {
            out.push(crate::models_table::RootInfo {
                label: label.to_owned(),
                path: None,
                missing: false,
            });
        } else {
            for dir in dirs {
                out.push(crate::models_table::RootInfo {
                    label: label.to_owned(),
                    path: Some(dir.display().to_string()),
                    missing: !dir.is_dir(),
                });
            }
        }
    }
    out
}

/// Same-arch siblings (other quants of this model) for the show view;
/// `None` when the arch is unknown or no sibling shares it.
fn siblings(
    entry: &honkbox_registry::CatalogEntry,
    entries: &[honkbox_registry::CatalogEntry],
) -> Option<String> {
    fn arch_of(entry: &honkbox_registry::CatalogEntry) -> Option<String> {
        entry.metadata.as_ref().and_then(|meta| {
            meta.family_id()
                .map(str::to_owned)
                .or_else(|| meta.arch_raw().map(str::to_owned))
        })
    }
    let arch = arch_of(entry)?;
    let mut sibs: Vec<String> = Vec::new();
    for other in entries {
        if other.slug == entry.slug || arch_of(other).as_deref() != Some(arch.as_str()) {
            continue;
        }
        let tail = other.slug.rsplit('/').next().unwrap_or(&other.slug);
        let quant = other
            .metadata
            .as_ref()
            .and_then(honkbox_registry::ModelFileMetadata::quant_label)
            .unwrap_or_else(|| "unknown".to_owned());
        sibs.push(format!("{tail} ({quant}, {})", human_size(other.bytes)));
    }
    if sibs.is_empty() {
        return None;
    }
    sibs.sort();
    let shown = sibs.iter().take(3).cloned().collect::<Vec<_>>().join("; ");
    let more = if sibs.len() > 3 {
        format!("; +{} more", sibs.len() - 3)
    } else {
        String::new()
    };
    Some(format!("{shown}{more} \u{2014} same arch, other quants"))
}

/// Catalog entry -> single-model detail values (show plan §4.2): raw arch
/// plus canonical family when known, header quant (+ `file_type`), fit at
/// 8 GiB with the analysis' context recommendation when it gives one
/// (the removed 24G/12G `kv_hint` tiers are not resurrected), checksum
/// state + sidecar digest when cheaply available, split parts.
fn show_detail(
    entry: &honkbox_registry::CatalogEntry,
    entries: &[honkbox_registry::CatalogEntry],
) -> crate::models_table::ShowDetail {
    use honkbox_registry::ModelFileMetadata;
    let verdict = crate::support::verdict_for(entry);
    let arch = entry
        .metadata
        .as_ref()
        .and_then(|meta| match (meta.arch_raw(), meta.family_id()) {
            (Some(raw), Some(family)) if raw != family => Some(format!("{raw} (family {family})")),
            (Some(raw), _) => Some(raw.to_owned()),
            (_, Some(family)) => Some(family.to_owned()),
            _ => None,
        })
        .or_else(|| probe_unknown(entry));
    let quant = entry.metadata.as_ref().and_then(|meta| {
        meta.quant_label().map(|label| match meta {
            ModelFileMetadata::Gguf(gguf) => match gguf.file_type {
                Some(file_type) => format!("{label} (file_type {file_type})"),
                None => label,
            },
            ModelFileMetadata::Safetensors(_) => label,
        })
    });
    let (context, tensors, geometry) = match &entry.metadata {
        Some(ModelFileMetadata::Gguf(gguf)) => {
            let geometry = gguf.geometry.as_ref().and_then(|g| {
                let mut parts: Vec<String> = Vec::new();
                if let Some(v) = g.embedding_length {
                    parts.push(format!("emb={v}"));
                }
                if let Some(v) = g.head_count {
                    parts.push(format!("heads={v}"));
                }
                if let Some(v) = g.head_count_kv {
                    parts.push(format!("kv_heads={v}"));
                }
                if let Some(v) = g.key_length {
                    parts.push(format!("k={v}"));
                }
                if let Some(v) = g.value_length {
                    parts.push(format!("v={v}"));
                }
                (!parts.is_empty()).then(|| parts.join(", "))
            });
            (
                gguf.context_length.map(|n| format!("{n} (trained)")),
                Some(gguf.tensor_count.to_string()),
                geometry,
            )
        }
        Some(ModelFileMetadata::Safetensors(st)) => (None, Some(st.tensor_count.to_string()), None),
        None => (None, None, None),
    };
    let report = fit_report(entry);
    let fit = fit_band(&report).map(|band| match report.recommended_context {
        Some(ctx) => format!("{band} (try ctx<={ctx})"),
        None => band,
    });
    let components = (!entry.components.is_empty()).then(|| {
        let parts: Vec<String> = entry
            .components
            .iter()
            .map(|part| {
                let tail = part.slug.rsplit('/').next().unwrap_or(&part.slug);
                format!("{} {tail} ({})", part.part_index, human_size(part.bytes))
            })
            .collect();
        format!("{} parts: {}", parts.len(), parts.join("; "))
    });
    let sha256 = entry.sha256().map(|digest| {
        let prefix: String = digest.chars().take(12).collect();
        if digest.chars().count() > 12 {
            format!("{prefix}\u{2026}")
        } else {
            prefix
        }
    });
    crate::models_table::ShowDetail {
        name: entry.slug.clone(),
        support_state: verdict.state,
        support_measured: verdict.measured,
        support_reason: verdict.reason.map(str::to_owned),
        kind: kind_label(entry.kind),
        arch,
        quant,
        size: format!("{} ({} bytes)", human_size(entry.bytes), entry.bytes),
        fit,
        backend: (!verdict.backends.is_empty()).then(|| verdict.backends.join(", ")),
        context,
        tensors,
        geometry,
        components,
        path: entry.path.display().to_string(),
        checksum: format!("{:?}", entry.checksum_state()).to_ascii_lowercase(),
        sha256,
        siblings: siblings(entry, entries),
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
        outln!("family: sdxl");
        outln!("{marker}");
        print_ash_capabilities();
        outln!("latent_channels: {}", shapes.latent_channels);
        outln!("entry_kernel: {}", shapes.entry_kernel);
        outln!(
            "timestep: dim={} hidden={} channels={}",
            shapes.timestep_dim,
            shapes.timestep_hidden,
            shapes.timestep_channels
        );
        outln!("label_emb_in: {}", shapes.label_emb_in);
        outln!("context_dim: {}", shapes.context_dim);
        outln!("vae_entry_in: {}", shapes.vae_entry_in);
        outln!("vae_entry_out: {}", shapes.vae_entry_out);
        outln!("vae_exit_in: {}", shapes.vae_exit_in);
        outln!("vae_exit_out: {}", shapes.vae_exit_out);
        outln!(
            "unet_keys: subset_audit ready={} missing={}",
            keys.unet_ready,
            keys.unet_missing.len()
        );
        outln!(
            "clip_keys: subset_audit ready={} missing={}",
            keys.clip_ready,
            keys.clip_missing.len()
        );
        print_missing("unet", &keys.unet_missing, all_missing);
        print_missing("clip", &keys.clip_missing, all_missing);
        return;
    }
    if family == honkbox_ash_backend::checkpoint_family::CheckpointFamily::Sd2 {
        outln!("family: {}", family.label());
        outln!("{}", honkbox_ash_backend::readiness::sd2_marker());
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
    outln!("family: {}", family.label());
    outln!("{marker}");
    print_ash_capabilities();
    outln!("latent_channels: {}", shapes.latent_channels);
    outln!("entry_kernel: {}", shapes.entry_kernel);
    outln!("downsamples: {:?}", shapes.downsamples);
    outln!("mid_channels: {}", shapes.mid_channels);
    outln!("projections: {:?}", shapes.projections);
    outln!("output_channels: {}", shapes.output_channels);
    outln!(
        "timestep: dim={} hidden={} channels={}",
        shapes.timestep_dim,
        shapes.timestep_hidden,
        shapes.timestep_channels
    );
    outln!("vae_entry: {:?}", shapes.vae_entry);
    outln!("vae_exit: {:?}", shapes.vae_exit);
    outln!(
        "unet_keys: subset_audit ready={} missing={}",
        unet.is_ready(),
        unet.missing.len()
    );
    print_missing("unet", &unet.missing, all_missing);
    outln!(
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
        outln!("{label}_missing: {}", key.as_ref());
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
            outln!("device: {}", info.name);
            outln!("ops: ready={ready} total={}", ops.len());
        }
        Err(err) => outln!("vulkan: unavailable: {err}"),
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

#[cfg(test)]
mod tests {
    use super::*;

    fn gguf_entry(slug: &str, file_type: u64, bytes: u64) -> honkbox_registry::CatalogEntry {
        honkbox_registry::CatalogEntry {
            slug: slug.to_owned(),
            kind: honkbox_registry::ModelKind::Llm,
            category: "root".to_owned(),
            path: PathBuf::from("/nonexistent-lp1-test")
                .join(slug.rsplit('/').next().unwrap_or(slug)),
            bytes,
            metadata: Some(honkbox_registry::ModelFileMetadata::Gguf(
                honkbox_registry::GgufMetadata {
                    version: 3,
                    tensor_count: 501,
                    name: None,
                    architecture: Some("qwen35".to_owned()),
                    context_length: Some(262_144),
                    general_type: None,
                    file_type: Some(file_type),
                    quantization_version: None,
                    arch: None,
                    geometry: None,
                    tensor_dtypes: Vec::new(),
                },
            )),
            detection: None,
            components: Vec::new(),
        }
    }

    #[test]
    fn entry_by_slug_exact_match_only() {
        let entries = vec![gguf_entry("llm:a.gguf", 15, 100)];
        assert!(entry_by_slug(&entries, "llm:a.gguf").is_some());
        assert!(entry_by_slug(&entries, "llm:missing.gguf").is_none());
        assert!(entry_by_slug(&entries, "a.gguf").is_none());
    }

    #[test]
    fn show_detail_p0_and_p2_fields() {
        let entry = gguf_entry("llm:qwen3.5-9b-q4_k_m.gguf", 15, 5_800_000_000);
        let sibling = gguf_entry("llm:qwen3.5-9b-q8_0.gguf", 7, 9_600_000_000);
        let entries = vec![entry.clone(), sibling];
        let detail = show_detail(&entry, &entries);
        assert_eq!(detail.arch.as_deref(), Some("qwen35"));
        assert_eq!(detail.quant.as_deref(), Some("Q4_K_M (file_type 15)"));
        assert_eq!(detail.context.as_deref(), Some("262144 (trained)"));
        assert_eq!(detail.tensors.as_deref(), Some("501"));
        assert_eq!(detail.checksum, "unknown");
        assert!(
            !detail.support_measured,
            "state {:?} reason {:?}",
            detail.support_state, detail.support_reason
        );
        assert!(
            detail
                .siblings
                .as_deref()
                .is_some_and(|s| s.contains("q8_0")),
            "{:?}",
            detail.siblings
        );
        assert!(detail.components.is_none());
    }

    #[test]
    fn write_line_ignores_broken_pipe() {
        struct ClosedPipe;
        impl std::io::Write for ClosedPipe {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::ErrorKind::BrokenPipe.into())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        assert!(write_line(&mut ClosedPipe, format_args!("line")).is_ok());
    }

    #[test]
    fn write_line_propagates_other_errors() {
        struct FullDisk;
        impl std::io::Write for FullDisk {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("disk full"))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let err = write_line(&mut FullDisk, format_args!("line")).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::Other);
        assert_eq!(err.to_string(), "disk full");
    }

    #[test]
    fn write_line_writes_a_line() {
        let mut buf = Vec::new();
        write_line(&mut buf, format_args!("a={}", 1)).unwrap();
        assert_eq!(buf, b"a=1\n");
    }
}
