use super::*;
use honkbox_registry::{CatalogEntry, GgufMetadata, ModelFileMetadata, ModelKind};

fn compiled() -> CompiledSet {
    CompiledSet {
        ash_llm: true,
        ash_llm_arches: &["qwen35", "qwen4exp"],
        ash_dtypes: &[0, 1, 3, 8, 12, 13, 14, 20, 23, 30],
        llama_cpp: true,
        ash_sd: true,
        sd_cpp: true,
        whisper: true,
        kokoro: true,
        audio_cpp: false,
        ocr_ocrs: false,
    }
}

fn input<'a>(
    kind: ModelKind,
    family_id: Option<&'static str>,
    file_type: Option<u64>,
    quant_known: bool,
    tensor_dtypes: &'a [u32],
) -> VerdictInput<'a> {
    VerdictInput {
        kind,
        family_id,
        file_type,
        quant_known,
        tensor_dtypes,
    }
}

fn check(v: &SupportVerdict, state: SupportState, backends: &[&'static str]) {
    assert_eq!(v.state, state, "reason: {:?}", v.reason);
    assert_eq!(v.backends, backends);
    // No evidence registry exists yet: nothing may claim measured.
    assert!(!v.measured);
}

#[test]
fn llm_known_arch_and_quant_is_supported_by_both_backends() {
    let dtypes = [0, 8, 12];
    let v = verdict(
        &input(ModelKind::Llm, Some("qwen35"), Some(15), true, &dtypes),
        &compiled(),
    );
    check(&v, SupportState::Supported, &["ash-llm", "llama-cpp"]);
}

#[test]
fn llm_quant_unsupported_by_ash_but_supported_by_llama() {
    // dtype 6 (Q6_K) is llama-decodable but outside ash coverage.
    let dtypes = [0, 6];
    let v = verdict(
        &input(ModelKind::Llm, Some("qwen35"), Some(16), true, &dtypes),
        &compiled(),
    );
    check(&v, SupportState::Supported, &["llama-cpp"]);
}

#[test]
fn llm_ash_only_build_with_unsupported_quant_refuses() {
    let dtypes = [6];
    let mut set = compiled();
    set.llama_cpp = false;
    let v = verdict(
        &input(ModelKind::Llm, Some("qwen35"), Some(16), true, &dtypes),
        &set,
    );
    check(&v, SupportState::UnsupportedQuant, &[]);
}

#[test]
fn llm_incomplete_tensor_walk_leaves_ash_quant_unknown() {
    let mut set = compiled();
    set.llama_cpp = false;
    let v = verdict(
        &input(ModelKind::Llm, Some("qwen35"), Some(15), true, &[]),
        &set,
    );
    check(&v, SupportState::UnknownQuant, &[]);
}

#[test]
fn llm_unknown_and_unsupported_arch() {
    let dtypes = [0];
    let no_arch = verdict(&input(ModelKind::Llm, None, None, false, &[]), &compiled());
    check(&no_arch, SupportState::UnknownArch, &[]);
    let mistral = verdict(
        &input(ModelKind::Llm, Some("mistral3"), Some(15), true, &dtypes),
        &compiled(),
    );
    check(&mistral, SupportState::Supported, &["llama-cpp"]);
}

#[test]
fn llm_untranscribed_file_type_refuses_llama_but_not_ash() {
    // Nominal label unknown to the vendored enum: llama leg refuses, but
    // ash judges the complete tensor walk (F32 covered) and serves.
    let dtypes = [0];
    let v = verdict(
        &input(ModelKind::Llm, Some("qwen35"), Some(999), false, &dtypes),
        &compiled(),
    );
    check(&v, SupportState::Supported, &["ash-llm"]);
    // Without a complete walk the unknown nominal quant refuses outright.
    let bare = verdict(
        &input(ModelKind::Llm, Some("qwen35"), Some(999), false, &[]),
        &compiled(),
    );
    check(&bare, SupportState::UnsupportedQuant, &[]);
}

#[test]
fn llm_no_compiled_backend_is_stub_only() {
    let dtypes = [0];
    let mut set = compiled();
    set.llama_cpp = false;
    set.ash_llm = false;
    let v = verdict(
        &input(ModelKind::Llm, Some("gemma3"), Some(15), true, &dtypes),
        &set,
    );
    check(&v, SupportState::StubOnly, &["stub"]);
}

#[test]
fn sd_families_track_implemented_and_kind_level_backends() {
    let sd15 = verdict(
        &input(ModelKind::Sd, Some("sd15"), None, true, &[]),
        &compiled(),
    );
    check(&sd15, SupportState::Supported, &["ash-sd", "sd-cpp"]);
    let sdxl = verdict(
        &input(ModelKind::Sd, Some("sdxl"), None, true, &[]),
        &compiled(),
    );
    check(&sdxl, SupportState::Supported, &["sd-cpp"]);
    let mut set = compiled();
    set.sd_cpp = false;
    let ash_only = verdict(&input(ModelKind::Sd, Some("sdxl"), None, true, &[]), &set);
    check(&ash_only, SupportState::UnsupportedArch, &[]);
    let unknown = verdict(&input(ModelKind::Sd, None, None, false, &[]), &set);
    check(&unknown, SupportState::UnknownArch, &[]);
    set.ash_sd = false;
    let stub = verdict(&input(ModelKind::Sd, Some("sd15"), None, true, &[]), &set);
    check(&stub, SupportState::StubOnly, &["stub"]);
}

#[test]
fn kind_level_and_component_verdicts() {
    let set = compiled();
    check(
        &verdict(&input(ModelKind::Stt, None, None, false, &[]), &set),
        SupportState::Supported,
        &["whisper"],
    );
    check(
        &verdict(&input(ModelKind::Tts, None, None, false, &[]), &set),
        SupportState::Supported,
        &["kokoro"],
    );
    check(
        &verdict(&input(ModelKind::Ocr, None, None, false, &[]), &set),
        SupportState::StubOnly,
        &["stub"],
    );
    check(
        &verdict(&input(ModelKind::Lora, None, None, false, &[]), &set),
        SupportState::NotApplicable,
        &[],
    );
    check(
        &verdict(
            &input(ModelKind::Unknown, Some("qwen35"), Some(15), true, &[]),
            &set,
        ),
        SupportState::UnsupportedKind,
        &[],
    );
    check(
        &verdict(&input(ModelKind::Unknown, None, None, false, &[]), &set),
        SupportState::UnknownArch,
        &[],
    );
}

#[test]
fn input_of_and_verdict_for_read_catalog_entry() {
    let entry = CatalogEntry {
        slug: "llm:test.gguf".to_owned(),
        kind: ModelKind::Llm,
        category: "test".to_owned(),
        path: std::path::PathBuf::from("test.gguf"),
        bytes: 42,
        metadata: Some(ModelFileMetadata::Gguf(GgufMetadata {
            version: 3,
            tensor_count: 1,
            name: None,
            architecture: Some("qwen35".to_owned()),
            context_length: None,
            general_type: None,
            file_type: Some(24),
            quantization_version: None,
            arch: None,
            geometry: None,
            tensor_dtypes: vec![0, 8],
        })),
        detection: None,
        components: Vec::new(),
    };
    let input = input_of(&entry);
    assert_eq!(input.family_id, Some("qwen35"));
    assert_eq!(input.file_type, Some(24));
    assert!(input.quant_known);
    assert_eq!(input.tensor_dtypes, [0, 8]);
    let v = verdict_for(&entry);
    assert_eq!(v.state, SupportState::Supported);
    assert!(!v.measured);
}

/// Vendor spellings the canonical table claims to cover (plan App. B):
/// every one must exist in the vendored `LLM_ARCH_NAMES` table, and the
/// table's size is pinned so a vendor bump fails here, not silently.
const EXPECTED_VENDOR_SPELLINGS: &[&str] = &[
    "llama",
    "llama4",
    "qwen",
    "qwen2",
    "qwen2moe",
    "qwen2vl",
    "qwen3",
    "qwen3moe",
    "qwen3next",
    "qwen3vl",
    "qwen35",
    "qwen35moe",
    "qwen4exp",
    "gemma3",
    "gemma4",
    "gemma-embedding",
    "mistral3",
    "mistral4",
    "granite",
    "lfm2",
    "lfm2moe",
    "lfm3",
    "muse-glimmer",
    "inkling2",
    "inkling2_loop",
    "deepseek2",
    "phi3",
    "bert",
    "nomic-bert",
];

#[test]
fn canonical_families_exist_in_vendored_llama_arch_names() {
    let path = format!(
        "{}/../../vendor/llama-cpp-sys-4-0.12.0/llama.cpp/src/llama-arch.cpp",
        env!("CARGO_MANIFEST_DIR")
    );
    // Absent in packaged builds (vendor/ is sync-generated scratch).
    let Ok(text) = std::fs::read_to_string(&path) else {
        return;
    };
    let mut names: Vec<&str> = Vec::new();
    for line in text.lines() {
        let Some(start) = line.find("{ LLM_ARCH_") else {
            continue;
        };
        let Some(open) = line[start..].find('"') else {
            continue;
        };
        let rest = &line[start + open + 1..];
        let Some(close) = rest.find('"') else {
            continue;
        };
        names.push(&rest[..close]);
    }
    assert_eq!(
        names.len(),
        187,
        "vendored LLM_ARCH_NAMES drifted; reconcile"
    );
    for expected in EXPECTED_VENDOR_SPELLINGS {
        assert!(names.contains(expected), "vendor lacks {expected}");
        assert!(
            honkbox_registry::canonical_family_id(expected).is_some(),
            "canonical table lacks {expected}"
        );
    }
}

#[test]
fn from_cfg_ash_tables_match_compiled_facts() {
    let set = CompiledSet::from_cfg();
    assert_eq!(set.ash_llm, cfg!(feature = "ash-llm"));
    #[cfg(feature = "ash-llm")]
    {
        assert_eq!(set.ash_llm_arches, honkbox_ash_backend::llm::ASH_LLM_ARCHES);
        assert_eq!(
            set.ash_dtypes,
            honkbox_ash_backend::checkpoint::SUPPORTED_GGML_DTYPES
        );
    }
}

/// Regression: vendor/canonical Inkling arch spellings must canonicalize to
/// the Ash dispatch architecture so `input_of`/`verdict` (and CLI readiness)
/// advertises `ash-llm` without claiming `measured`.
#[cfg(feature = "ash-llm")]
#[test]
fn inkling_vendor_spellings_admit_ash_llm_in_verdict() {
    let compiled = CompiledSet::from_cfg();
    let dtypes = [0, 8, 30, 40];
    for raw in ["inkling2_loop", "inkling2-loop"] {
        let family = honkbox_registry::canonical_family_id(raw).expect("known arch");
        assert_eq!(family, "inkling2_loop", "{raw}");
        assert!(compiled.ash_llm_arches.contains(&family), "{raw}");
        let verdict = verdict(
            &input(ModelKind::Llm, Some(family), Some(8), true, &dtypes),
            &compiled,
        );
        check(&verdict, SupportState::Supported, &["ash-llm", "llama-cpp"]);
    }
}
