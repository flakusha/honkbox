use super::*;

/// The global `--config` flag must be parsed for the four subcommands
/// that load model config (the ones that used to hard-code `None`).
#[test]
fn global_config_flag_is_parsed_by_config_loading_subcommands() {
    let path = "/tmp/honkbox-cli-test.toml";
    let cases: [Vec<&str>; 4] = [
        vec![
            "honkbox", "--config", path, "generate", "--model", "m", "--prompt", "p",
        ],
        vec![
            "honkbox", "chat", "--config", path, "--model", "m", "--prompt", "p",
        ],
        vec![
            "honkbox",
            "--config",
            path,
            "transcribe",
            "--model",
            "m",
            "--input",
            "in.wav",
        ],
        vec![
            "honkbox",
            "synthesize",
            "--config",
            path,
            "--model",
            "m",
            "--text",
            "hi",
        ],
    ];
    for args in cases {
        let cli = Cli::try_parse_from(args.clone()).expect("parse CLI");
        assert_eq!(
            cli.config.as_deref(),
            Some(std::path::Path::new(path)),
            "{args:?}"
        );
    }
}

#[cfg(feature = "ash-sd")]
#[test]
fn readiness_markers_sd15_reports_subset_audit_and_reduced_execution() {
    assert_eq!(
        readiness_markers("sd15", true).expect("marker"),
        "readiness: family=sd15 header=accepted keys=subset-audit-pass execution=reduced-sd15-path"
    );
    assert_eq!(
        readiness_markers("sd15", false).expect("marker"),
        "readiness: family=sd15 header=accepted keys=subset-audit-incomplete execution=reduced-sd15-path"
    );
}

#[cfg(feature = "ash-sd")]
#[test]
fn readiness_markers_sd2_requires_family_spec_and_blocks_execution() {
    assert_eq!(
        readiness_markers("sd2", true).expect("marker"),
        "readiness: family=sd2 header=accepted keys=family-spec-required execution=blocked-spec-only"
    );
}

#[cfg(feature = "ash-sd")]
#[test]
fn readiness_markers_sdxl_is_inspection_only() {
    assert_eq!(
        readiness_markers("sdxl", true).expect("marker"),
        "readiness: family=sdxl header=accepted keys=subset-audit-pass execution=inspection-only"
    );
    assert_eq!(
        readiness_markers("sdxl", false).expect("marker"),
        "readiness: family=sdxl header=accepted keys=subset-audit-incomplete execution=inspection-only"
    );
}

#[cfg(feature = "ash-sd")]
#[test]
fn readiness_markers_reject_wrong_family() {
    assert_eq!(
        readiness_markers("sd35", true),
        Err("unsupported checkpoint family")
    );
    assert_eq!(
        readiness_markers("unknown", false),
        Err("unsupported checkpoint family")
    );
}

/// The eager pipeline is seeded only when its post-load identity still
/// matches the pre-load snapshot; a stable replacement across startup
/// construction must not publish the old pipeline under the new key.
#[tokio::test]
async fn startup_seed_requires_unchanged_identity() {
    for changed in [false, true] {
        let catalog = Arc::new(RwLock::new(Arc::new(honkbox_api_types::ModelCatalog {
            object: "list".to_owned(),
            data: Vec::new(),
        })));
        let after_key = if changed { "k-b" } else { "k-a" };
        let identity: swap::IdentityResolver =
            Arc::new(move |_: &str, _: Option<honkbox_llm_worker::KvQuant>| {
                Ok(swap::ResolvedIdentity {
                    key: after_key.to_owned(),
                    slug: "llm:m".to_owned(),
                })
            });
        let before = swap::ResolvedIdentity {
            key: "k-a".to_owned(),
            slug: "llm:m".to_owned(),
        };
        let llm: Arc<dyn honkbox_llm_worker::LlmPipeline> =
            Arc::new(honkbox_llm_worker::StubLlm::default());
        let manager = build_swap_manager(
            &config::SwapConfig::default(),
            backends::LlmBackend::LlamaCpp,
            &catalog,
            &llm,
            Some("llm:m"),
            swap::CachePolicy::default(),
            swap::StartupSeed {
                resolver: identity,
                startup_identity: Some(before),
            },
        )
        .expect("swap manager");
        assert_eq!(manager.residency().is_empty(), changed);
    }
}

#[test]
fn logits_cli_defaults_to_llama_cpp_and_accepts_llm_backend() {
    let default_cli = Cli::try_parse_from([
        "honkbox",
        "logits",
        "--model",
        "/tmp/m.gguf",
        "--prompt",
        "hi",
        "--out",
        "/tmp/out.json",
    ])
    .expect("parse default logits");
    let Command::Logits(args) = default_cli.command else {
        panic!("expected Command::Logits");
    };
    assert!(matches!(args.llm_backend, backends::LlmBackend::LlamaCpp));

    let stub_cli = Cli::try_parse_from([
        "honkbox",
        "logits",
        "--model",
        "/tmp/m.gguf",
        "--prompt",
        "hi",
        "--out",
        "/tmp/out.json",
        "--llm-backend",
        "stub",
    ])
    .expect("parse stub logits");
    let Command::Logits(args) = stub_cli.command else {
        panic!("expected Command::Logits");
    };
    assert!(matches!(args.llm_backend, backends::LlmBackend::Stub));

    let ash_cli = Cli::try_parse_from([
        "honkbox",
        "logits",
        "--model",
        "/tmp/m.gguf",
        "--prompt",
        "hi",
        "--out",
        "/tmp/out.json",
        "--llm-backend",
        "ash",
    ])
    .expect("parse ash logits");
    let Command::Logits(args) = ash_cli.command else {
        panic!("expected Command::Logits");
    };
    assert!(matches!(args.llm_backend, backends::LlmBackend::Ash));
    assert_eq!(backends::ASH_LLM_COMPILED, cfg!(feature = "ash-llm"));
}

/// The quantize CLI exposes the upstream flag vocabulary and refuses an
/// incomplete invocation before any subprocess work.
#[test]
fn quantize_cli_help_and_validation() {
    let help =
        Cli::try_parse_from(["honkbox", "quantize", "--help"]).expect_err("help is displayed");
    let text = help.to_string();
    for flag in [
        "--imatrix",
        "--allow-requantize",
        "--tensor-type",
        "--keep-split",
        "--override-kv",
        "--leave-output-tensor",
        "--pure",
    ] {
        assert!(text.contains(flag), "missing {flag} in help: {text}");
    }
    assert!(Cli::try_parse_from(["honkbox", "quantize", "--imatrix", "i.dat"]).is_err());
    let parsed = Cli::try_parse_from([
        "honkbox",
        "quantize",
        "in.gguf",
        "out.gguf",
        "Q4_K_M",
        "--imatrix",
        "i.dat",
        "--tensor-type",
        "attn=Q8_0",
        "--pure",
    ])
    .expect("parse quantize");
    assert!(matches!(parsed.command, Command::Quantize(_)));
}

/// export-lora accepts both short and long forms, requires an adapter, and
/// stays a conversion-only subcommand (no runtime flags).
#[test]
fn export_lora_cli_help_and_validation() {
    let help =
        Cli::try_parse_from(["honkbox", "export-lora", "--help"]).expect_err("help is displayed");
    let text = help.to_string();
    for flag in ["--model", "--lora", "--lora-scaled", "--output"] {
        assert!(text.contains(flag), "missing {flag} in help: {text}");
    }
    assert!(Cli::try_parse_from(["honkbox", "export-lora", "-m", "base.gguf"]).is_err());
    let parsed = Cli::try_parse_from([
        "honkbox",
        "export-lora",
        "-m",
        "base.gguf",
        "--lora-scaled",
        "adapter.gguf:0.5",
        "-o",
        "merged.gguf",
    ])
    .expect("parse export-lora");
    assert!(matches!(parsed.command, Command::ExportLora(_)));
}
