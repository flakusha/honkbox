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

#[test]
fn top_level_help_groups_subcommands_by_topic() {
    let mut cmd = top_level_command();
    let help = cmd.render_help().to_string();
    assert!(!help.contains("\nCommands:\n"), "flat list remains: {help}");
    let mut grouped_names = Vec::new();
    for (heading, names) in COMMAND_GROUPS {
        assert!(
            help.contains(&format!("{heading}:\n")),
            "missing heading {heading} in help: {help}"
        );
        for &name in *names {
            assert!(
                cmd.find_subcommand(name).is_some(),
                "unknown grouped command {name}"
            );
            assert!(
                help.contains(&format!("  {name} ")),
                "command {name} missing from help: {help}"
            );
            assert!(
                !grouped_names.contains(&name),
                "duplicate group entry for {name}"
            );
            grouped_names.push(name);
        }
    }
    for sub in cmd.get_subcommands() {
        let name = sub.get_name();
        assert!(
            grouped_names.contains(&name),
            "subcommand {name} missing from COMMAND_GROUPS"
        );
    }
    let help = top_level_command()
        .try_get_matches_from(["honkbox", "help", "quantize"])
        .expect_err("help is displayed")
        .to_string();
    assert!(help.contains("--imatrix"), "subcommand help lost: {help}");
    assert!(
        !help.contains("Server & API"),
        "subcommand help got top-level groups: {help}"
    );
}

#[test]
fn gc_cli_flags_are_optional_and_explicit() {
    let default_cli = Cli::try_parse_from(["honkbox", "gc"]).expect("parse gc with no flags");
    let Command::Gc {
        max_age_secs,
        max_bytes,
    } = default_cli.command
    else {
        panic!("expected Command::Gc");
    };
    assert_eq!(max_age_secs, None);
    assert_eq!(max_bytes, None);

    let explicit = Cli::try_parse_from([
        "honkbox",
        "gc",
        "--max-age-secs",
        "60",
        "--max-bytes",
        "1024",
    ])
    .expect("parse gc with explicit flags");
    let Command::Gc {
        max_age_secs,
        max_bytes,
    } = explicit.command
    else {
        panic!("expected Command::Gc");
    };
    assert_eq!(max_age_secs, Some(60));
    assert_eq!(max_bytes, Some(1024));
}

#[test]
fn gc_settings_prefer_explicit_flags_over_config() {
    let jobs = crate::config::JobsConfig {
        gc_ttl: Duration::from_secs(11),
        gc_max_bytes: 22,
    };
    let (ttl, bytes) = super::resolve_gc_settings(None, None, &jobs);
    assert_eq!(ttl, Duration::from_secs(11));
    assert_eq!(bytes, 22);

    let (ttl, bytes) = super::resolve_gc_settings(Some(99), Some(77), &jobs);
    assert_eq!(ttl, Duration::from_secs(99));
    assert_eq!(bytes, 77);

    let (ttl, bytes) = super::resolve_gc_settings(Some(5), None, &jobs);
    assert_eq!(ttl, Duration::from_secs(5));
    assert_eq!(bytes, 22);
}

/// SIGTERM must exit inside the dogfood harness's 10s SIGKILL window:
/// the drain+apps budgets sum below it, and a never-completing teardown
/// phase is abandoned at its budget instead of lingering (pre-fix the
/// 30s drain plus unbounded `apps.shutdown()` plus runtime drop hung
/// an idle serve >45s after `server stopped`).
#[tokio::test]
async fn shutdown_phases_are_bounded_within_harness_window() {
    assert!(GRACEFUL_DRAIN_BUDGET + APPS_SHUTDOWN_BUDGET < Duration::from_secs(10));
    let started = std::time::Instant::now();
    assert!(!bound_within(std::future::pending::<()>(), Duration::from_millis(50)).await);
    assert!(started.elapsed() < Duration::from_secs(2));
    assert!(bound_within(async {}, Duration::from_secs(1)).await);
}
