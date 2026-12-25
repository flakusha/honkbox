//! Classification over synthetic fixtures (`crate::fixtures`): real published
//! header shapes of the Qwen4 and 2026-H2 landscape families, no weights.

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use super::*;
use crate::fixtures::{
    GgufHeader, Kv, draft_arch, gemma4_26b_a4b, gemma4_31b, gemma4_e2b, gemma4_e4b, granite_30b,
    inkling2, lfm2moe_8b_a1b, lfm3_1_7b, lfm3_omni_2b, mistral3_24b, mmproj, muse_glimmer,
    qwen4_35b_a3b, qwen4_35b_a3b_mtp_sidecar, qwen35_27b, qwen35moe_35b_a3b,
};

/// A scratch path under the temp dir, unique per call.
fn scratch(label: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-landscape-{label}-{}-{stamp}",
            std::process::id()
        ))
}

/// A scratch LLM root holding one file per `(name, bytes)`; removed on drop.
struct LlmRoot(PathBuf);

impl LlmRoot {
    fn new(label: &str, files: &[(&str, &[u8])]) -> Self {
        let dir = scratch(label);
        for (name, bytes) in files {
            let path = dir.join(name);
            std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
            std::fs::write(&path, bytes).expect("write fixture");
        }
        Self(dir)
    }

    /// The catalog over this root alone.
    fn catalog(&self) -> Vec<CatalogEntry> {
        catalog(&ModelRoots {
            llm_dirs: vec![self.0.clone()],
            comfyui_dirs: Vec::new(),
            stt_dirs: Vec::new(),
            tts_dirs: Vec::new(),
            ocr_dirs: Vec::new(),
        })
    }
}

impl Drop for LlmRoot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The GGUF metadata of a header probed through the public entry point.
fn probe(label: &str, header: &GgufHeader) -> GgufMetadata {
    let path = scratch(&format!("probe-{label}")).with_extension("gguf");
    std::fs::write(&path, header.bytes()).expect("write fixture");
    let metadata = probe_model_file(&path);
    std::fs::remove_file(&path).ok();
    match metadata {
        Some(ModelFileMetadata::Gguf(metadata)) => metadata,
        other => panic!("expected gguf metadata, got {other:?}"),
    }
}

/// The fixture is a deterministic, header-only GGUF whose architecture keys
/// are all `u32`.
#[test]
fn qwen4exp_fixture_builds_deterministically() {
    let first = qwen4_35b_a3b();
    assert_eq!(first, qwen4_35b_a3b());
    assert!(first.bytes().starts_with(b"GGUF"));
    assert_eq!(first.tensors.len(), 0);
    assert!(
        first
            .kvs
            .iter()
            .filter(|(key, _)| key.starts_with("qwen4exp."))
            .all(|(_, value)| matches!(value, Kv::U32(_)))
    );
}

/// The 40-layer file classifies as `Llm`, its architecture string is passed
/// through verbatim, and its context length is the header's.
#[test]
fn qwen4exp_40_layer_fixture_classifies_as_llm() {
    let name = "Qwen4-35B-A3B-Q4_K_M.gguf";
    let root = LlmRoot::new("qwen4exp", &[(name, &qwen4_35b_a3b().bytes())]);
    let entries = root.catalog();
    assert_eq!(entries.len(), 1, "{entries:?}");
    let entry = &entries[0];
    assert_eq!(entry.kind, ModelKind::Llm);
    let Some(ModelFileMetadata::Gguf(meta)) = entry.metadata.as_ref() else {
        panic!("expected gguf metadata, got {:?}", entry.metadata);
    };
    assert_eq!(meta.context_length, Some(1_048_576));
    assert_eq!(meta.quant_label(), Some("Q4_K_M"));
    assert_eq!(
        meta.arch,
        Some(ArchMetadata {
            block_count: Some(40),
            nextn_predict_layers: None,
            first_tensor_block: None,
        })
    );
    // `models show` prints what the catalog serializes.
    let json = serde_json::to_value(entry).expect("serialize entry");
    assert_eq!(json["metadata"]["architecture"], "qwen4exp");
    assert_eq!(json["metadata"]["context_length"], 1_048_576u64);
}

/// The published MTP sidecar shape, as the probe reports it: the target's
/// architecture id, one block beyond the trunk, tensors in that block only.
#[test]
fn mtp_sidecar_fixture_reports_the_published_header_shape() {
    let meta = probe("sidecar", &qwen4_35b_a3b_mtp_sidecar());
    assert_eq!(meta.architecture.as_deref(), Some("qwen4exp"));
    assert_eq!(meta.quant_label(), Some("Q4_0"));
    assert_eq!(
        meta.arch,
        Some(ArchMetadata {
            block_count: Some(41),
            nextn_predict_layers: Some(1),
            first_tensor_block: Some(40),
        })
    );
}

/// A model that keeps its trunk tensors reports block 0 as its first tensor
/// block, whatever sits in the top block.
#[test]
fn trunk_tensors_report_block_zero() {
    let header = qwen4_35b_a3b()
        .tensor("token_embd.weight", &[2048, 100])
        .tensor("blk.39.attn_norm.weight", &[2048])
        .tensor("blk.0.attn_norm.weight", &[2048]);
    assert_eq!(
        probe("trunk", &header)
            .arch
            .map(|arch| arch.first_tensor_block),
        Some(Some(0))
    );
}

/// Headers with no captured block fact serialize exactly as before.
#[test]
fn absent_block_facts_are_omitted_from_serialization() {
    let meta = probe(
        "plain",
        &GgufHeader::new().str("general.architecture", "llama"),
    );
    assert_eq!(meta.arch, None);
    let json = serde_json::to_string(&meta).expect("serialize metadata");
    assert!(!json.contains("\"arch\""), "{json}");
}

/// A KV walk that stops early is not on the tensor infos, so a block index
/// read from there would be a guess.
#[test]
fn interrupted_kv_walk_leaves_the_first_tensor_block_unknown() {
    // One KV more than the probe walks.
    let mut header = GgufHeader::new()
        .str("general.architecture", "qwen4exp")
        .u32("qwen4exp.block_count", 40);
    for i in 0..4096 {
        header = header.u32(&format!("tokenizer.dummy.{i}"), 0);
    }
    let meta = probe("capped", &header.tensor("blk.0.attn_norm.weight", &[2048]));
    assert_eq!(
        meta.arch,
        Some(ArchMetadata {
            block_count: Some(40),
            nextn_predict_layers: None,
            first_tensor_block: None,
        })
    );
}

/// Each shortlist family keeps its header identity and geometry through the
/// catalog probe. `granite` is the published arch id, not `granitehybrid`.
#[test]
fn shortlist_fixtures_classify_and_report_geometry() {
    let cases: Vec<(&str, GgufHeader, &str, u32, u64)> = vec![
        ("qwen35-27b.gguf", qwen35_27b(), "qwen35", 64, 262_144),
        (
            "qwen35moe-35b.gguf",
            qwen35moe_35b_a3b(),
            "qwen35moe",
            40,
            262_144,
        ),
        ("gemma4-e2b.gguf", gemma4_e2b(), "gemma4", 35, 131_072),
        ("gemma4-e4b.gguf", gemma4_e4b(), "gemma4", 42, 131_072),
        ("gemma4-26b.gguf", gemma4_26b_a4b(), "gemma4", 30, 262_144),
        ("gemma4-31b.gguf", gemma4_31b(), "gemma4", 60, 262_144),
        ("lfm3.gguf", lfm3_1_7b(), "lfm3", 24, 262_144),
        ("lfm2moe.gguf", lfm2moe_8b_a1b(), "lfm2moe", 24, 128_000),
        ("mistral3.gguf", mistral3_24b(), "mistral3", 40, 393_216),
        ("granite.gguf", granite_30b(), "granite", 64, 131_072),
    ];
    for (name, header, arch, blocks, context) in cases {
        let bytes = header.bytes();
        let root = LlmRoot::new("shortlist", &[(name, bytes.as_slice())]);
        let entries = root.catalog();
        assert_eq!(entries.len(), 1, "{name}: {entries:?}");
        let entry = &entries[0];
        assert_eq!(entry.kind, ModelKind::Llm, "{name}");
        let Some(ModelFileMetadata::Gguf(meta)) = entry.metadata.as_ref() else {
            panic!("{name}: expected gguf metadata, got {:?}", entry.metadata);
        };
        assert_eq!(meta.architecture.as_deref(), Some(arch), "{name}");
        assert_eq!(meta.context_length, Some(context), "{name}");
        assert_eq!(
            meta.arch.as_ref().and_then(|arch| arch.block_count),
            Some(blocks),
            "{name}"
        );
    }
}

/// `Muse-Glimmer-1.5-30B` header facts from the local GGUF
/// (sha256 `858bb9a45458b1e81eb45352596f79bca67a1d6d27cd64717c951260ee70365d`,
/// `.tmp/intercom/INTAKE-step0-headers-2026-12-25.md:37-39`): both spellings
/// classify as an LLM through the generic GGUF path, preserving the raw
/// architecture while `family_id` normalizes to `muse_glimmer`.
#[test]
fn muse_glimmer_fixture_classifies_as_llm_with_canonical_family() {
    for arch in ["muse-glimmer", "muse_glimmer"] {
        // Rewrite the captured `muse-glimmer.*` prefix so each spelling is
        // genuinely probed with matching `<arch>.*` keys.
        let header = GgufHeader {
            kvs: muse_glimmer()
                .kvs
                .into_iter()
                .map(|(key, value)| {
                    let value = match value {
                        Kv::Str(s) if s == "muse-glimmer" => Kv::Str(arch.to_owned()),
                        other => other,
                    };
                    (key.replace("muse-glimmer", arch), value)
                })
                .collect(),
            tensors: Vec::new(),
        };
        let has = |key: &str, value: Kv| {
            assert!(
                header.kvs.iter().any(|(k, v)| k == key && *v == value),
                "{arch}: missing {key} = {value:?}"
            );
        };
        has("tokenizer.ggml.model", Kv::Str("gpt2".into()));
        has("tokenizer.ggml.pre", Kv::Str("llama4".into()));
        has("general.license", Kv::Str("apache-2.0".into()));
        has(&format!("{arch}.embedding_length"), Kv::U32(6656));
        has(&format!("{arch}.feed_forward_length"), Kv::U32(19968));
        has(&format!("{arch}.attention.head_count"), Kv::U32(32));
        has(&format!("{arch}.attention.head_count_kv"), Kv::U32(2));
        has(&format!("{arch}.attention.sliding_window"), Kv::U32(2048));
        has(
            &format!("{arch}.attention.sliding_window_pattern"),
            Kv::U32Array([1, 1, 1, 0].repeat(13)),
        );
        let bytes = header.bytes();
        let root = LlmRoot::new(
            "muse-glimmer",
            &[("Muse-Glimmer-1.5-30B.gguf", bytes.as_slice())],
        );
        let entries = root.catalog();
        assert_eq!(entries.len(), 1, "{arch}: {entries:?}");
        let entry = &entries[0];
        assert_eq!(entry.kind, ModelKind::Llm, "{arch}");
        let Some(ModelFileMetadata::Gguf(meta)) = entry.metadata.as_ref() else {
            panic!("{arch}: expected gguf metadata, got {:?}", entry.metadata);
        };
        assert_eq!(meta.architecture.as_deref(), Some(arch), "{arch}");
        assert_eq!(
            entry.metadata.as_ref().map(ModelFileMetadata::family_id),
            Some(Some("muse_glimmer")),
            "{arch}"
        );
        assert_eq!(meta.name.as_deref(), Some("Muse-Glimmer-1.5-30B"), "{arch}");
        assert_eq!(meta.context_length, Some(1_048_576), "{arch}");
        assert_eq!(meta.file_type, Some(30), "{arch}");
        assert_eq!(meta.quant_label(), Some("IQ4_XS"), "{arch}");
        assert_eq!(meta.quantization_version, Some(2), "{arch}");
        assert_eq!(
            meta.arch.as_ref().and_then(|arch| arch.block_count),
            Some(52),
            "{arch}"
        );
        let geometry = meta.geometry.as_ref().expect("geometry");
        assert_eq!(geometry.embedding_length, Some(6656), "{arch}");
        assert_eq!(geometry.head_count, Some(32), "{arch}");
        assert_eq!(geometry.head_count_kv, Some(2), "{arch}");
        assert_eq!(geometry.key_length, Some(128), "{arch}");
        assert_eq!(geometry.value_length, Some(128), "{arch}");
    }
}

fn assert_inkling2_header_keys(header: &GgufHeader, arch: &str) {
    let has = |key: &str, value: Kv| {
        assert!(
            header.kvs.iter().any(|(k, v)| k == key && *v == value),
            "{arch}: missing {key} = {value:?}"
        );
    };
    assert_eq!(
        header
            .kvs
            .iter()
            .filter(|(key, _)| key.starts_with(&format!("{arch}.")))
            .count(),
        36,
        "{arch}: all 36 <arch>.* keys must be represented"
    );
    has("tokenizer.ggml.model", Kv::Str("gpt2".into()));
    has("tokenizer.ggml.pre", Kv::Str("inkling2".into()));
    for (suffix, value) in [
        ("block_count", Kv::U32(24)),
        ("context_length", Kv::U32(1_048_576)),
        ("embedding_length", Kv::U32(2304)),
        ("feed_forward_length", Kv::U32(1152)),
        ("attention.head_count", Kv::U32Array(vec![24; 24])),
        ("attention.head_count_kv", Kv::U32Array(vec![8; 24])),
        ("attention.layer_norm_rms_epsilon", Kv::F32(1e-6)),
        ("expert_count", Kv::U32(128)),
        ("expert_used_count", Kv::U32(8)),
        ("attention.key_length", Kv::U32(128)),
        ("attention.value_length", Kv::U32(128)),
        ("loop.count", Kv::U32(3)),
        ("loop.start", Kv::U32(6)),
        ("loop.end", Kv::U32(18)),
        ("loop.gate_rank", Kv::U32(64)),
        ("vocab_size", Kv::U32(201_024)),
        ("vocab_size_unpadded", Kv::U32(200_058)),
        ("expert_feed_forward_length", Kv::U32(1152)),
        ("attention.key_length_swa", Kv::U32(128)),
        ("attention.value_length_swa", Kv::U32(128)),
        ("rope.dimension_count", Kv::U32(0)),
        ("attention.sliding_window", Kv::U32(1024)),
        (
            "attention.sliding_window_pattern",
            Kv::U32Array([1, 1, 1, 1, 1, 0].repeat(4)),
        ),
        ("shortconv.l_cache", Kv::U32(4)),
        ("expert_weights_scale", Kv::F32(8.0)),
        ("activation.situ_beta", Kv::F32(4.0)),
        ("activation.situ_linear_beta", Kv::F32(25.0)),
        ("attn_res.block_size", Kv::U32(6)),
        ("final_logit_softcapping", Kv::F32(30.0)),
        ("attention.relative_length", Kv::U32(16)),
        ("attention.relative_extent", Kv::U32(1024)),
        ("attention.qk_clip", Kv::F32(22.627_417)),
        ("attention.relative_clip", Kv::F32(8.0)),
        ("attention.log_scale_floor", Kv::U32(8192)),
        ("attention.log_scale_alpha", Kv::F32(0.1)),
        ("loop.varying", Kv::U32(0)),
    ] {
        has(&format!("{arch}.{suffix}"), value);
    }
}

/// `Inkling-2-Mini` header facts from the local GGUF
/// (sha256 `e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3`,
/// `.tmp/intercom/SPEC-step1-i-l1-nano-2026-12-25.md`): all three vendor /
/// canonical spellings classify as an LLM through the generic GGUF path,
/// with `family_id` normalizing to `inkling2` or `inkling2_loop`
/// (`metadata.rs:373-374`). Array-valued `<arch>.*` keys stay uncaptured by
/// the scalar-only geometry probe.
#[test]
fn inkling2_fixture_classifies_as_llm_with_canonical_family() {
    for arch in ["inkling2", "inkling2-loop", "inkling2_loop"] {
        // Rewrite both the architecture string and `<arch>.*` prefix so
        // every spelling is genuinely probed with matching keys.
        let header = GgufHeader {
            kvs: inkling2()
                .kvs
                .into_iter()
                .map(|(key, value)| {
                    let value = match value {
                        Kv::Str(s) if s == "inkling2_loop" => Kv::Str(arch.to_owned()),
                        other => other,
                    };
                    (key.replace("inkling2_loop", arch), value)
                })
                .collect(),
            tensors: Vec::new(),
        };
        assert_inkling2_header_keys(&header, arch);
        let bytes = header.bytes();
        let root = LlmRoot::new(
            "inkling2",
            &[("Inkling-2-Mini-UD-Q4_K_XL.gguf", bytes.as_slice())],
        );
        let entries = root.catalog();
        assert_eq!(entries.len(), 1, "{arch}: {entries:?}");
        let entry = &entries[0];
        assert_eq!(entry.kind, ModelKind::Llm, "{arch}");
        let Some(ModelFileMetadata::Gguf(meta)) = entry.metadata.as_ref() else {
            panic!("{arch}: expected gguf metadata, got {:?}", entry.metadata);
        };
        assert_eq!(meta.architecture.as_deref(), Some(arch), "{arch}");
        let expected_family = if arch == "inkling2" {
            Some("inkling2")
        } else {
            Some("inkling2_loop")
        };
        assert_eq!(
            entry.metadata.as_ref().map(ModelFileMetadata::family_id),
            Some(expected_family),
            "{arch}"
        );
        assert_eq!(meta.name.as_deref(), Some("Inkling-2-Mini"), "{arch}");
        assert_eq!(meta.context_length, Some(1_048_576), "{arch}");
        assert_eq!(meta.file_type, Some(7), "{arch}");
        assert_eq!(meta.quant_label(), Some("Q8_0"), "{arch}");
        assert_eq!(meta.quantization_version, Some(2), "{arch}");
        assert_eq!(
            meta.arch.as_ref().and_then(|arch| arch.block_count),
            Some(24),
            "{arch}"
        );
        let geometry = meta.geometry.as_ref().expect("geometry");
        assert_eq!(geometry.embedding_length, Some(2304), "{arch}");
        assert_eq!(geometry.key_length, Some(128), "{arch}");
        assert_eq!(geometry.value_length, Some(128), "{arch}");
        // Array-valued per-layer head counts are skipped by the scalar-only probe.
        assert_eq!(geometry.head_count, None, "{arch}");
        assert_eq!(geometry.head_count_kv, None, "{arch}");
    }
}

/// Draft fixtures cover both classification paths: an architecture that
/// names the draft mechanism and a target architecture with a sidecar
/// file-name token. Neither path depends on a per-family allowlist.
#[test]
fn shortlist_draft_fixtures_classify_as_speculative_decoders() {
    let cases: Vec<(&str, GgufHeader)> = vec![
        ("eagle3.gguf", draft_arch("eagle3")),
        ("medusa.gguf", draft_arch("medusa")),
        ("dflash-gemma.gguf", draft_arch("dflash")),
        // No declared architecture: the file-name token is the only signal.
        (
            "mtp-qwen.gguf",
            GgufHeader::new().u32("general.file_type", 2),
        ),
    ];
    for (name, header) in cases {
        let bytes = header.bytes();
        let root = LlmRoot::new("drafts", &[(name, bytes.as_slice())]);
        let entries = root.catalog();
        assert_eq!(entries.len(), 1, "{name}: {entries:?}");
        assert_eq!(entries[0].kind, ModelKind::SpeculativeDecoder, "{name}");
    }
}

/// Published Qwen4 MTP sidecars reuse the target's `qwen4exp` arch id. The
/// reserved top block is the header evidence that separates them from the
/// 40-layer chat model, even when the HF file name carries `mtp`.
#[test]
fn qwen4_mtp_sidecar_reusing_the_target_arch_is_a_draft() {
    let name = "mtp-Qwen4-35B-A3B-Q4_0.gguf";
    let header = qwen4_35b_a3b_mtp_sidecar();
    let bytes = header.bytes();
    let root = LlmRoot::new("mtp-sidecar", &[(name, bytes.as_slice())]);
    let entries = root.catalog();
    assert_eq!(entries.len(), 1, "{entries:?}");
    assert_eq!(entries[0].kind, ModelKind::SpeculativeDecoder);
    let Some(ModelFileMetadata::Gguf(meta)) = entries[0].metadata.as_ref() else {
        panic!("expected gguf metadata, got {:?}", entries[0].metadata);
    };
    assert_eq!(meta.architecture.as_deref(), Some("qwen4exp"));
    assert_eq!(
        meta.arch,
        Some(ArchMetadata {
            block_count: Some(41),
            nextn_predict_layers: Some(1),
            first_tensor_block: Some(40),
        })
    );
}

/// A built-in MTP head on a full model keeps its trunk tensors at block 0;
/// it is still the chat model, not a separate draft sidecar.
#[test]
fn nextn_layers_on_a_full_model_do_not_make_it_a_draft() {
    let header = qwen4_35b_a3b()
        .u32("qwen4exp.nextn_predict_layers", 1)
        .tensor("blk.0.attn_norm.weight", &[2048]);
    let bytes = header.bytes();
    let root = LlmRoot::new(
        "mtp-main",
        &[("Qwen4-35B-A3B-Q4_K_M.gguf", bytes.as_slice())],
    );
    let entries = root.catalog();
    assert_eq!(entries.len(), 1, "{entries:?}");
    assert_eq!(entries[0].kind, ModelKind::Llm);
}

/// The `nextn_predict_layers = 0` key carried by ordinary qwen35 chat
/// headers must not trip the sidecar rule.
#[test]
fn zero_nextn_layers_on_a_chat_model_is_not_a_draft() {
    let header = qwen35_27b()
        .u32("qwen35.nextn_predict_layers", 0)
        .tensor("blk.0.attn_norm.weight", &[2048]);
    let bytes = header.bytes();
    let root = LlmRoot::new("zero-nextn", &[("Qwen3.8-27B.gguf", bytes.as_slice())]);
    let entries = root.catalog();
    assert_eq!(entries.len(), 1, "{entries:?}");
    assert_eq!(entries[0].kind, ModelKind::Llm);
}

/// Published `DFlash2` sidecars declare `dflash` in the header; the `2` is
/// only in the file name, so the file-name token is the path under test.
#[test]
fn dflash2_file_name_token_classifies_as_draft() {
    let name = "Qwen3.8-27B-DFlash2-Q4_K_M.gguf";
    let bytes = GgufHeader::new().u32("general.file_type", 15).bytes();
    let root = LlmRoot::new("dflash2-name", &[(name, bytes.as_slice())]);
    let entries = root.catalog();
    assert_eq!(entries.len(), 1, "{entries:?}");
    assert_eq!(entries[0].kind, ModelKind::SpeculativeDecoder);
}

/// A header that actually declares `dflash2` is already covered by the
/// existing `dflash` architecture substring; pin that contract too.
#[test]
fn dflash2_architecture_classifies_as_draft() {
    let bytes = draft_arch("dflash2").bytes();
    let root = LlmRoot::new("dflash2-arch", &[("ordinary-name.gguf", bytes.as_slice())]);
    let entries = root.catalog();
    assert_eq!(entries.len(), 1, "{entries:?}");
    assert_eq!(entries[0].kind, ModelKind::SpeculativeDecoder);
}

/// Adding `dflash2` must not loosen the exact-token rule for the existing
/// five draft tokens, nor match a longer ordinary token containing them.
#[test]
fn draft_file_name_tokens_remain_exact() {
    for token in ["eagle", "eagle3", "medusa", "mtp", "dflash"] {
        let name = format!("model-{token}-draft.gguf");
        let bytes = GgufHeader::new().u32("general.file_type", 2).bytes();
        let root = LlmRoot::new("exact-draft", &[(&name, bytes.as_slice())]);
        let entries = root.catalog();
        assert_eq!(entries.len(), 1, "{name}: {entries:?}");
        assert_eq!(entries[0].kind, ModelKind::SpeculativeDecoder, "{name}");
    }
    let name = "qwen-dflash2ish-checkpoint.gguf";
    let bytes = GgufHeader::new().u32("general.file_type", 15).bytes();
    let root = LlmRoot::new("not-a-draft", &[(name, bytes.as_slice())]);
    let entries = root.catalog();
    assert_eq!(entries.len(), 1, "{entries:?}");
    assert_eq!(entries[0].kind, ModelKind::Llm);
}

/// LFM3-Omni's mmproj sidecar is discovered by name and directory alone:
/// no per-family allowlist is involved, and the chat entry keeps its own
/// kind and 128000-token context.
#[test]
fn omni_mmproj_sibling_is_discovered_without_an_allowlist() {
    let target = lfm3_omni_2b().bytes();
    let projector = mmproj("LFM3 Omni 2B", 7).bytes();
    let target_name = "LFM3-Omni-2B-Q4_K_M.gguf";
    let root = LlmRoot::new(
        "omni",
        &[
            (target_name, target.as_slice()),
            ("mmproj-LFM3-Omni-2B-Q8_0.gguf", projector.as_slice()),
        ],
    );
    let entries = root.catalog();
    assert_eq!(entries.len(), 2, "{entries:?}");
    let sibling = sibling_mmproj(&root.0.join(target_name)).expect("mmproj sibling");
    assert_eq!(
        sibling.file_name().and_then(|n| n.to_str()),
        Some("mmproj-LFM3-Omni-2B-Q8_0.gguf")
    );
    let chat = entries
        .iter()
        .find(|entry| entry.kind == ModelKind::Llm)
        .expect("chat entry");
    assert_eq!(
        chat.metadata.as_ref().and_then(|meta| match meta {
            ModelFileMetadata::Gguf(meta) => meta.context_length,
            ModelFileMetadata::Safetensors(_) => None,
        }),
        Some(128_000)
    );
    assert!(
        entries
            .iter()
            .any(|entry| entry.kind == ModelKind::VisionProjector)
    );
}

/// The four draft families in the spec-decode matrix all reach the worker
/// as `SpeculativeDecoder` entries: Qwen4 sidecar by header evidence,
/// Mistral/NVIDIA by arch id, `DFlash2` by file-name token.
#[test]
fn spec_decode_matrix_fixtures_all_classify_as_drafts() {
    let qwen4_mtp = qwen4_35b_a3b_mtp_sidecar().bytes();
    let mistral_eagle = draft_arch("eagle3").bytes();
    let dflash2 = GgufHeader::new().u32("general.file_type", 15).bytes();
    let nvidia_draft = draft_arch("eagle3").bytes();
    let root = LlmRoot::new(
        "spec-matrix",
        &[
            ("mtp-Qwen4-35B-A3B-Q4_0.gguf", qwen4_mtp.as_slice()),
            (
                "Mistral-Small-4-eagle3-draft.gguf",
                mistral_eagle.as_slice(),
            ),
            ("Qwen3.8-27B-DFlash2-Q4_K_M.gguf", dflash2.as_slice()),
            ("Qwen3.5-4B-eagle3-tiny-draft.gguf", nvidia_draft.as_slice()),
        ],
    );
    let entries = root.catalog();
    assert_eq!(entries.len(), 4, "{entries:?}");
    assert!(
        entries
            .iter()
            .all(|entry| entry.kind == ModelKind::SpeculativeDecoder),
        "{entries:?}"
    );
}
