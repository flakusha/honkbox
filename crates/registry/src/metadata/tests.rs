use super::*;

/// Test-only single-probe shim: most probe tests assert metadata only.
fn probe(path: &Path, ext: &str) -> Option<ModelFileMetadata> {
    super::probe_with_tensors(path, ext, false).0
}

/// Per-test scratch file (tests run in parallel within one process).
fn write_scratch(name: &str, bytes: &[u8]) -> std::path::PathBuf {
    let path = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-meta-{}-{name}", std::process::id()));
    std::fs::write(&path, bytes).expect("write scratch file");
    path
}

/// Test-only GGUF metadata value.
enum TestKv {
    Str(&'static str),
    U32(u32),
    U64(u64),
    StrArray(&'static [&'static str]),
}

/// Append one GGUF string: u64 length + bytes.
fn push_str(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

/// GGUF fixture: magic, version 3, one tensor, then the given KVs.
fn gguf_fixture(kvs: &[(&str, TestKv)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (key, kv) in kvs {
        push_str(&mut out, key);
        match kv {
            TestKv::Str(value) => {
                out.extend_from_slice(&8u32.to_le_bytes()); // string
                push_str(&mut out, value);
            }
            TestKv::U32(value) => {
                out.extend_from_slice(&4u32.to_le_bytes()); // u32
                out.extend_from_slice(&value.to_le_bytes());
            }
            TestKv::U64(value) => {
                out.extend_from_slice(&10u32.to_le_bytes()); // u64
                out.extend_from_slice(&value.to_le_bytes());
            }
            TestKv::StrArray(values) => {
                out.extend_from_slice(&9u32.to_le_bytes()); // array
                out.extend_from_slice(&8u32.to_le_bytes()); // of strings
                out.extend_from_slice(&(values.len() as u64).to_le_bytes());
                for value in *values {
                    push_str(&mut out, value);
                }
            }
        }
    }
    out
}

#[test]
fn gguf_parses_name_arch_and_skips_arrays() {
    let path = write_scratch(
        "gguf-ok.gguf",
        &gguf_fixture(&[
            ("general.architecture", TestKv::Str("llama")),
            ("tokenizer.ggml.tokens", TestKv::StrArray(&["<s>", "</s>"])),
            ("general.name", TestKv::Str("TestModel")),
            ("general.quantization_version", TestKv::U64(2)),
        ]),
    );
    let metadata = probe(&path, "gguf");
    std::fs::remove_file(&path).ok();
    assert_eq!(
        metadata,
        Some(ModelFileMetadata::Gguf(GgufMetadata {
            version: 3,
            tensor_count: 1,
            name: Some("TestModel".to_owned()),
            architecture: Some("llama".to_owned()),
            context_length: None,
            general_type: None,
            file_type: None,
            quantization_version: Some(2),
            arch: None,
            geometry: None,
            tensor_dtypes: Vec::new(),
        }))
    );
}

#[test]
fn sniff_format_reads_magic_not_extension() {
    let gguf = write_scratch(
        "sniff-me.bak",
        &gguf_fixture(&[("general.architecture", TestKv::Str("llama"))]),
    );
    assert_eq!(sniff_format(&gguf), Some("gguf"));
    std::fs::remove_file(&gguf).ok();
    let text = write_scratch("sniff-me.txt", b"not a weight file at all");
    assert_eq!(sniff_format(&text), None);
    std::fs::remove_file(&text).ok();
    let mut st = Vec::new();
    st.extend_from_slice(&2u64.to_le_bytes());
    st.extend_from_slice(b"{}");
    let st = write_scratch("sniff-me.bin", &st);
    assert_eq!(sniff_format(&st), Some("safetensors"));
    std::fs::remove_file(&st).ok();
}

#[test]
fn gguf_file_type_15_reports_q4_k_m_identity() {
    let path = write_scratch(
        "gguf-q4km.gguf",
        &gguf_fixture(&[
            ("general.architecture", TestKv::Str("llama")),
            ("general.file_type", TestKv::U32(15)),
            ("general.quantization_version", TestKv::U32(2)),
        ]),
    );
    let meta = gguf_meta(probe(&path, "gguf"));
    std::fs::remove_file(&path).ok();
    assert_eq!(meta.file_type, Some(15));
    assert_eq!(meta.quant_label(), Some("Q4_K_M"));
    assert_eq!(meta.quantization_version, Some(2));

    // An unknown file type stays unknown; the filename never supplies a label.
    let path = write_scratch(
        "gguf-q4km-unknown.gguf",
        &gguf_fixture(&[("general.file_type", TestKv::U32(999))]),
    );
    let meta = gguf_meta(probe(&path, "gguf"));
    std::fs::remove_file(&path).ok();
    assert_eq!(meta.file_type, Some(999));
    assert_eq!(meta.quant_label(), None);
}

#[test]
fn gguf_quant_probe_reports_unknown_without_identity() {
    let absent = write_scratch(
        "gguf-probe-absent.gguf",
        &gguf_fixture(&[("general.name", TestKv::Str("x"))]),
    );
    assert_eq!(probe_quant_label(&absent), None);
    std::fs::remove_file(absent).ok();

    let unknown = write_scratch(
        "gguf-probe-unknown.gguf",
        &gguf_fixture(&[("general.file_type", TestKv::U32(999))]),
    );
    assert_eq!(probe_quant_label(&unknown), None);
    std::fs::remove_file(unknown).ok();

    let known = write_scratch(
        "gguf-probe-known.gguf",
        &gguf_fixture(&[("general.file_type", TestKv::U32(15))]),
    );
    assert_eq!(probe_quant_label(&known), Some("Q4_K_M"));
    std::fs::remove_file(known).ok();
}

#[test]
fn model_file_probe_reads_the_container_from_the_extension() {
    let header = br#"{"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(&[0, 0, 0, 0]);
    let safetensors = write_scratch("probe-file.safetensors", &bytes);
    assert_eq!(
        probe_model_file(&safetensors),
        probe(&safetensors, "safetensors")
    );
    std::fs::remove_file(safetensors).ok();

    // The same bytes under a container honkbox does not read stay unknown.
    let checkpoint = write_scratch("probe-file.ckpt", &bytes);
    assert_eq!(probe_model_file(&checkpoint), None);
    std::fs::remove_file(checkpoint).ok();
}

#[test]
fn gguf_absent_quant_fields_serialize_byte_identically() {
    let meta = GgufMetadata {
        version: 3,
        tensor_count: 1,
        name: None,
        architecture: None,
        context_length: None,
        general_type: None,
        file_type: None,
        quantization_version: None,
        arch: None,
        geometry: None,
        tensor_dtypes: Vec::new(),
    };
    assert_eq!(
        serde_json::to_string(&meta).expect("serialize gguf metadata"),
        r#"{"version":3,"tensor_count":1,"name":null,"architecture":null,"context_length":null}"#
    );
}

#[test]
fn gguf_captures_context_length_for_architecture() {
    // Real-world shapes: `<arch>.context_length` is u32 for llama-family,
    // u64 elsewhere; the architecture key pairs the value.
    let path = write_scratch(
        "gguf-ctx-u32.gguf",
        &gguf_fixture(&[
            ("general.architecture", TestKv::Str("qwen3")),
            ("qwen3.context_length", TestKv::U32(40_960)),
            ("qwen3.embedding_length", TestKv::U32(4096)),
            ("general.name", TestKv::Str("Qwen3")),
        ]),
    );
    let meta = gguf_meta(probe(&path, "gguf"));
    std::fs::remove_file(&path).ok();
    assert_eq!(meta.name.as_deref(), Some("Qwen3"));
    assert_eq!(meta.architecture.as_deref(), Some("qwen3"));
    assert_eq!(meta.context_length, Some(40_960));

    let path = write_scratch(
        "gguf-ctx-u64.gguf",
        &gguf_fixture(&[
            ("general.architecture", TestKv::Str("llama")),
            ("llama.context_length", TestKv::U64(131_072)),
        ]),
    );
    let meta = gguf_meta(probe(&path, "gguf"));
    std::fs::remove_file(&path).ok();
    assert_eq!(meta.context_length, Some(131_072));
}

/// Unwrap a probed GGUF summary (panics with the value on mismatch).
fn gguf_meta(metadata: Option<ModelFileMetadata>) -> GgufMetadata {
    match metadata {
        Some(ModelFileMetadata::Gguf(meta)) => meta,
        other => panic!("expected gguf metadata, got {other:?}"),
    }
}

#[test]
fn gguf_context_length_pairing_rules() {
    // Architecture named after the candidate: mismatched prefixes unused.
    let path = write_scratch(
        "gguf-ctx-mismatch.gguf",
        &gguf_fixture(&[
            ("general.architecture", TestKv::Str("llama")),
            ("bert.context_length", TestKv::U32(512)),
        ]),
    );
    let meta = gguf_meta(probe(&path, "gguf"));
    std::fs::remove_file(&path).ok();
    assert_eq!(meta.context_length, None);

    // No architecture: a single candidate is unambiguous, several are not.
    let path = write_scratch(
        "gguf-ctx-single.gguf",
        &gguf_fixture(&[("bert.context_length", TestKv::U32(512))]),
    );
    let meta = gguf_meta(probe(&path, "gguf"));
    std::fs::remove_file(&path).ok();
    assert_eq!(meta.context_length, Some(512));

    let path = write_scratch(
        "gguf-ctx-ambiguous.gguf",
        &gguf_fixture(&[
            ("bert.context_length", TestKv::U32(512)),
            ("gpt.context_length", TestKv::U32(1024)),
        ]),
    );
    let meta = gguf_meta(probe(&path, "gguf"));
    std::fs::remove_file(&path).ok();
    assert_eq!(meta.context_length, None);
}

#[test]
fn gguf_bad_magic_and_truncation_are_none() {
    let mut bytes = gguf_fixture(&[("general.name", TestKv::Str("x"))]);
    bytes[0] = b'X';
    let path = write_scratch("gguf-magic.gguf", &bytes);
    let metadata = probe(&path, "gguf");
    std::fs::remove_file(&path).ok();
    assert_eq!(metadata, None);

    // Cut inside the prologue (tensor_count).
    let bytes = gguf_fixture(&[]);
    let path = write_scratch("gguf-trunc.gguf", &bytes[..9]);
    let metadata = probe(&path, "gguf");
    std::fs::remove_file(&path).ok();
    assert_eq!(metadata, None);
}

#[test]
fn safetensors_counts_tensors_and_dtypes() {
    let header = br#"{"__metadata__":{"format":"pt","ss_base_model":"SDXL 1.0"},"emb":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"blk.0.w":{"dtype":"F16","shape":[2],"data_offsets":[16,20]},"blk.1.w":{"dtype":"F32","shape":[2],"data_offsets":[20,24]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    let path = write_scratch("st-ok.safetensors", &bytes);
    let metadata = probe(&path, "safetensors");
    std::fs::remove_file(&path).ok();
    assert_eq!(
        metadata,
        Some(ModelFileMetadata::Safetensors(SafetensorsMetadata {
            tensor_count: 3,
            dtypes: vec!["F16".to_owned(), "F32".to_owned()],
            dtype_counts: vec![("F16".to_owned(), 1), ("F32".to_owned(), 2)],
            base_model: Some("sdxl".to_owned()),
            identity_name: None,
            identity_model_name: None,
            identity_model_id: None,
            raw_identity: Vec::new(),
        }))
    );
}

#[test]
fn safetensors_dtype_distribution_comes_from_header_not_filename() {
    let header = br#"{"w1":{"dtype":"F16","shape":[1],"data_offsets":[0,2]},"w2":{"dtype":"Q8_0","shape":[1],"data_offsets":[2,4]},"w3":{"dtype":"F16","shape":[1],"data_offsets":[4,6]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    let path = write_scratch("misleading-f32-only.safetensors", &bytes);
    let metadata = probe(&path, "safetensors");
    std::fs::remove_file(&path).ok();
    let Some(ModelFileMetadata::Safetensors(meta)) = metadata else {
        panic!("expected safetensors metadata, got {metadata:?}");
    };
    assert_eq!(meta.dtypes, vec!["F16".to_owned(), "Q8_0".to_owned()]);
    assert_eq!(
        meta.dtype_counts,
        vec![("F16".to_owned(), 2), ("Q8_0".to_owned(), 1)]
    );
}

#[test]
fn safetensors_unknown_base_model_tag_is_preserved() {
    let header = br#"{"__metadata__":{"base_model":"flux-dev"},"w":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    let path = write_scratch("st-unknown.safetensors", &bytes);
    let metadata = probe(&path, "safetensors");
    std::fs::remove_file(&path).ok();
    assert_eq!(
        metadata,
        Some(ModelFileMetadata::Safetensors(SafetensorsMetadata {
            tensor_count: 1,
            dtypes: vec!["F16".to_owned()],
            dtype_counts: vec![("F16".to_owned(), 1)],
            base_model: Some("flux-dev".to_owned()),
            identity_name: None,
            identity_model_name: None,
            identity_model_id: None,
            raw_identity: Vec::new(),
        }))
    );
}

#[test]
fn safetensors_raw_identity_is_preserved_separately_from_base_model() {
    let header = br#"{"__metadata__":{"general.name":"Weird Name","model_name":"ModelX","model_id":"org/repo","base_model":"SDXL 1.0"},"w":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    let path = write_scratch("st-identity.safetensors", &bytes);
    let metadata = probe(&path, "safetensors");
    std::fs::remove_file(&path).ok();
    let Some(ModelFileMetadata::Safetensors(meta)) = metadata else {
        panic!("expected safetensors metadata, got {metadata:?}");
    };
    assert_eq!(meta.identity_name.as_deref(), Some("Weird Name"));
    assert_eq!(meta.identity_model_name.as_deref(), Some("ModelX"));
    assert_eq!(meta.identity_model_id.as_deref(), Some("org/repo"));
    assert_eq!(meta.base_model.as_deref(), Some("sdxl"));
    assert_eq!(
        meta.raw_identity,
        vec![
            ("general.name".to_owned(), "Weird Name".to_owned()),
            ("model_id".to_owned(), "org/repo".to_owned()),
            ("model_name".to_owned(), "ModelX".to_owned()),
        ]
    );
}

#[test]
fn safetensors_bad_prefix_is_none() {
    // Zero length prefix (invalid) and one over the size cap.
    for bad in [0u64, SAFETENSORS_MAX_HEADER + 1] {
        let path = write_scratch("st-bad.safetensors", &bad.to_le_bytes());
        let metadata = probe(&path, "safetensors");
        std::fs::remove_file(&path).ok();
        assert_eq!(metadata, None);
    }
}

#[test]
fn other_extensions_and_missing_files_are_none() {
    assert_eq!(probe(Path::new("/nonexistent"), "ckpt"), None);
    assert_eq!(probe(Path::new("/nonexistent"), "gguf"), None);
}

fn gguf_file_meta(architecture: Option<&str>, file_type: Option<u64>) -> ModelFileMetadata {
    ModelFileMetadata::Gguf(GgufMetadata {
        version: 3,
        tensor_count: 1,
        name: None,
        architecture: architecture.map(str::to_owned),
        context_length: None,
        general_type: None,
        file_type,
        quantization_version: None,
        arch: None,
        geometry: None,
        tensor_dtypes: Vec::new(),
    })
}

#[test]
fn family_normalization_case_whitespace_and_unknown() {
    assert_eq!(
        gguf_file_meta(Some(" Qwen35 "), Some(15)).family_id(),
        Some("qwen35")
    );
    assert_eq!(
        gguf_file_meta(Some("qwen35moe"), None).family_id(),
        Some("qwen35moe")
    );
    assert_eq!(
        gguf_file_meta(Some("muse_glimmer"), None).family_id(),
        Some("muse_glimmer")
    );
    // Vendor spellings map to the Ash dispatch architectures.
    assert_eq!(
        gguf_file_meta(Some("muse-glimmer"), None).family_id(),
        Some("muse_glimmer")
    );
    for spelling in ["inkling2-loop", "inkling2_loop"] {
        assert_eq!(
            gguf_file_meta(Some(spelling), None).family_id(),
            Some("inkling2_loop"),
            "{spelling}"
        );
    }
    let unknown = gguf_file_meta(Some("mistral5"), None);
    assert_eq!(unknown.family_id(), None);
    assert_eq!(unknown.arch_raw(), Some("mistral5"));
    assert_eq!(
        gguf_file_meta(Some("granitehybrid"), None).family_id(),
        None
    );
    assert_eq!(gguf_file_meta(None, None).family_id(), None);
}

#[test]
fn quant_label_transcription_and_unknown_file_types() {
    assert_eq!(
        gguf_file_meta(Some("qwen35"), Some(15))
            .quant_label()
            .as_deref(),
        Some("Q4_K_M")
    );
    // Transcribed from vendored `llama.h` LLAMA_FTYPE_* (20+ included).
    for (number, label) in [
        (19, "IQ2_XXS"),
        (20, "IQ2_XS"),
        (21, "Q2_K_S"),
        (24, "IQ1_S"),
        (25, "IQ4_NL"),
        (30, "IQ4_XS"),
        (32, "BF16"),
        (42, "F8_E4M3"),
    ] {
        assert_eq!(
            gguf_file_meta(Some("qwen35"), Some(number))
                .quant_label()
                .as_deref(),
            Some(label),
            "file_type {number}"
        );
    }
    // Removed (4-6, 33-35) and beyond-enum numbers stay honest None.
    assert_eq!(gguf_file_meta(Some("qwen35"), Some(4)).quant_label(), None);
    assert_eq!(gguf_file_meta(Some("qwen35"), Some(33)).quant_label(), None);
    assert_eq!(gguf_file_meta(Some("qwen35"), Some(43)).quant_label(), None);
    assert_eq!(gguf_file_meta(Some("qwen35"), None).quant_label(), None);
}

#[test]
fn quant_label_matches_vendored_llama_ftype_enum() {
    let path = format!(
        "{}/../../vendor/llama-cpp-sys-4-0.12.0/llama.cpp/include/llama.h",
        env!("CARGO_MANIFEST_DIR")
    );
    // Absent in packaged builds (vendor/ is sync-generated scratch).
    let Ok(text) = std::fs::read_to_string(&path) else {
        return;
    };
    let mut checked = 0u32;
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with("//") {
            continue;
        }
        let Some(rest) = line.strip_prefix("LLAMA_FTYPE_") else {
            continue;
        };
        let Some((name, value)) = rest.split_once('=') else {
            continue;
        };
        let name = name.trim();
        let token = value.split_whitespace().next().unwrap_or_default();
        let Ok(number) = token.trim_end_matches(',').parse::<u64>() else {
            continue;
        };
        if name == "GUESSED" {
            continue;
        }
        let label = name.strip_prefix("MOSTLY_").unwrap_or(name);
        let expected = if name == "ALL_F32" { "F32" } else { label };
        assert_eq!(
            gguf_file_meta(Some("qwen35"), Some(number))
                .quant_label()
                .as_deref(),
            Some(expected),
            "file_type {number}"
        );
        checked += 1;
    }
    assert!(
        checked >= 30,
        "vendored enum parse found only {checked} entries"
    );
}

#[test]
fn safetensors_dominant_dtype_and_tag_family() {
    let meta = ModelFileMetadata::Safetensors(SafetensorsMetadata {
        tensor_count: 3,
        dtypes: vec!["BF16".to_owned(), "F16".to_owned()],
        dtype_counts: vec![("BF16".to_owned(), 2), ("F16".to_owned(), 1)],
        base_model: Some("sdxl".to_owned()),
        identity_name: None,
        identity_model_name: None,
        identity_model_id: None,
        raw_identity: vec![],
    });
    assert_eq!(meta.family_id(), Some("sdxl"));
    assert_eq!(meta.arch_raw(), Some("sdxl"));
    assert_eq!(meta.quant_label().as_deref(), Some("BF16"));

    let tied = ModelFileMetadata::Safetensors(SafetensorsMetadata {
        dtype_counts: vec![("BF16".to_owned(), 1), ("F16".to_owned(), 1)],
        ..SafetensorsMetadata {
            tensor_count: 2,
            dtypes: vec!["BF16".to_owned(), "F16".to_owned()],
            dtype_counts: vec![],
            base_model: None,
            identity_name: None,
            identity_model_name: None,
            identity_model_id: None,
            raw_identity: vec![],
        }
    });
    assert_eq!(tied.quant_label(), None);
    assert_eq!(tied.family_id(), None);
}

#[test]
fn detection_records_truth_and_probe_state() {
    let ok = write_scratch(
        "det-ok.gguf",
        &gguf_fixture(&[
            ("general.architecture", TestKv::Str("qwen35")),
            ("general.file_type", TestKv::U32(15)),
            ("general.quantization_version", TestKv::U32(2)),
            ("qwen35.block_count", TestKv::U32(64)),
            ("qwen35.context_length", TestKv::U32(262_144)),
        ]),
    );
    let (metadata, _, state) = probe_with_tensors(&ok, "gguf", false);
    let detection = Detection::from_probe(metadata.as_ref(), state, "gguf");
    std::fs::remove_file(&ok).ok();
    assert_eq!(detection.probe_state, ProbeState::Ok);
    assert_eq!(detection.family_id, Some("qwen35"));
    assert_eq!(detection.family_source, Some(FamilySource::Header));
    assert_eq!(detection.arch_raw.as_deref(), Some("qwen35"));
    assert_eq!(detection.quant_label.as_deref(), Some("Q4_K_M"));
    assert_eq!(detection.quant_source, Some(QuantSource::FileType));
    assert_eq!(detection.block_count, Some(64));
    assert_eq!(detection.context_length, Some(262_144));
    // One declared tensor but no reachable tensor-info walk: no size claim.
    assert_eq!(detection.params_b, None);

    // Truncated in the second KV value: the walk broke but the arch already
    // read stays, and the state says the header was only partly read.
    let mut truncated = gguf_fixture(&[
        ("general.architecture", TestKv::Str("qwen35")),
        ("general.file_type", TestKv::U32(15)),
    ]);
    truncated.truncate(truncated.len() - 3);
    let partial = write_scratch("det-partial.gguf", &truncated);
    let (metadata, _, state) = probe_with_tensors(&partial, "gguf", false);
    let detection = Detection::from_probe(metadata.as_ref(), state, "gguf");
    std::fs::remove_file(&partial).ok();
    assert_eq!(detection.probe_state, ProbeState::Partial);
    assert_eq!(detection.family_id, Some("qwen35"));
    assert_eq!(detection.quant_label, None);

    // Bad magic: the file is still listed, as an explicit failed probe.
    let corrupt = write_scratch("det-bad.gguf", b"NOPE");
    let (metadata, _, state) = probe_with_tensors(&corrupt, "gguf", false);
    let detection = Detection::from_probe(metadata.as_ref(), state, "gguf");
    std::fs::remove_file(&corrupt).ok();
    assert_eq!(metadata, None);
    assert_eq!(detection.probe_state, ProbeState::Failed);
    assert_eq!(detection.family_id, None);
    assert_eq!(detection.quant_label, None);

    // A container this build cannot read is unsupported, not a failure.
    let (_, _, state) = probe_with_tensors(Path::new("/nonexistent"), "onnx", false);
    let detection = Detection::from_probe(None, state, "onnx");
    assert_eq!(detection.probe_state, ProbeState::UnsupportedContainer);
}
