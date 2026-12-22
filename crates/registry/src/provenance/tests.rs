use super::*;
use crate::metadata::{GgufMetadata, SafetensorsMetadata};

const REV: &str = "0123456789abcdef0123456789abcdef01234567";
const HF_PATH: &str = "/cache/huggingface/hub/models--acme--Widget-7B/snapshots/0123456789abcdef0123456789abcdef01234567/Widget-7B-Q4.gguf";
const DIGEST: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

fn entry(path: &str, kind: ModelKind, metadata: Option<ModelFileMetadata>) -> CatalogEntry {
    CatalogEntry {
        slug: "test-slug".to_owned(),
        kind,
        category: "test".to_owned(),
        path: std::path::PathBuf::from(path),
        bytes: 42,
        metadata,
        detection: None,
        components: Vec::new(),
    }
}

fn gguf(name: &str, arch: &str) -> ModelFileMetadata {
    ModelFileMetadata::Gguf(GgufMetadata {
        version: 3,
        tensor_count: 1,
        name: Some(name.to_owned()),
        architecture: Some(arch.to_owned()),
        context_length: None,
        general_type: None,
        file_type: None,
        quantization_version: None,
        arch: None,
        geometry: None,
        tensor_dtypes: Vec::new(),
    })
}

fn safetensors(name: Option<&str>, base: Option<&str>) -> ModelFileMetadata {
    ModelFileMetadata::Safetensors(SafetensorsMetadata {
        tensor_count: 1,
        dtypes: vec!["F16".to_owned()],
        dtype_counts: vec![("F16".to_owned(), 1)],
        base_model: base.map(str::to_owned),
        identity_name: name.map(str::to_owned),
        identity_model_name: None,
        identity_model_id: None,
        raw_identity: name.map_or_default(|n| vec![("general.name".to_owned(), n.to_owned())]),
    })
}

fn curated(digest: Option<&str>) -> CuratedIdentity {
    CuratedIdentity {
        kind: "llm".to_owned(),
        repo_id: "acme/Widget-7B".to_owned(),
        revision: REV.to_owned(),
        source_path: "Widget-7B-Q4.gguf".to_owned(),
        digest: digest.map(str::to_owned),
        name: Some("Widget-7B".to_owned()),
        architecture: Some("llama".to_owned()),
    }
}

fn hf_entry(metadata: Option<ModelFileMetadata>) -> CatalogEntry {
    entry(HF_PATH, ModelKind::Llm, metadata)
}

#[test]
fn curated_with_digest_is_high() {
    let record = evaluate(
        &hf_entry(Some(gguf("Widget-7B", "llama"))),
        &[curated(Some(DIGEST))],
        Some(DIGEST),
        7,
    );
    assert_eq!(record.slug, "test-slug");
    assert_eq!(record.identity_status, IdentityStatus::Identified);
    assert_eq!(record.confidence, Confidence::High);
    assert_eq!(record.reason_code, "exact_identity_digest_match");
    assert_eq!(record.file_sha256.as_deref(), Some(DIGEST));
    assert_eq!(record.provider, "hf");
    assert_eq!(record.repo_id.as_deref(), Some("acme/Widget-7B"));
    assert_eq!(record.revision.as_deref(), Some(REV));
    assert_eq!(
        record.evidence,
        vec!["curated", "gguf_header", "hf_cache_path", "verified_digest",]
    );
}

#[test]
fn curated_without_digest_is_medium() {
    let record = evaluate(
        &hf_entry(Some(gguf("Widget-7B", "llama"))),
        &[curated(None)],
        None,
        7,
    );
    assert_eq!(record.identity_status, IdentityStatus::Identified);
    assert_eq!(record.confidence, Confidence::Medium);
    assert_eq!(record.reason_code, "exact_identity_match");
    assert_eq!(record.file_sha256, None);
}

#[test]
fn header_only_is_medium() {
    let record = evaluate(
        &entry(
            "/models/Widget-7B-Q4.gguf",
            ModelKind::Llm,
            Some(gguf("Widget-7B", "llama")),
        ),
        &[],
        None,
        7,
    );
    assert_eq!(record.identity_status, IdentityStatus::Identified);
    assert_eq!(record.confidence, Confidence::Medium);
    assert_eq!(record.reason_code, "header_only");
    assert_eq!(record.provider, "user_supplied");
}

#[test]
fn base_model_only_is_ambiguous() {
    let record = evaluate(
        &entry(
            "/models/plain.safetensors",
            ModelKind::Sd,
            Some(safetensors(None, Some("sd15"))),
        ),
        &[],
        None,
        7,
    );
    assert_eq!(record.identity_status, IdentityStatus::Ambiguous);
    assert_eq!(record.confidence, Confidence::Low);
    assert_eq!(record.reason_code, "base_model_only");
    assert_eq!(record.declared_name, None);
    assert_eq!(record.base_model.as_deref(), Some("sd15"));
}

#[test]
fn hf_path_only_is_low() {
    let record = evaluate(&hf_entry(None), &[], None, 7);
    assert_eq!(record.identity_status, IdentityStatus::Ambiguous);
    assert_eq!(record.confidence, Confidence::Low);
    assert_eq!(record.reason_code, "hf_path_only");
    assert_eq!(record.provider, "hf");
    assert_eq!(record.source_path.as_deref(), Some("Widget-7B-Q4.gguf"));
    assert_eq!(record.evidence, vec!["hf_cache_path"]);
}

#[test]
fn header_path_conflict_is_ambiguous() {
    let record = evaluate(
        &hf_entry(Some(gguf("Totally-Other", "llama"))),
        &[],
        None,
        7,
    );
    assert_eq!(record.identity_status, IdentityStatus::Ambiguous);
    assert_eq!(record.confidence, Confidence::Unknown);
    assert_eq!(record.reason_code, "header_path_conflict");
}

#[test]
fn duplicate_curated_match_is_ambiguous() {
    let record = evaluate(
        &hf_entry(Some(gguf("Widget-7B", "llama"))),
        &[curated(None), curated(None)],
        None,
        7,
    );
    assert_eq!(record.identity_status, IdentityStatus::Ambiguous);
    assert_eq!(record.confidence, Confidence::Unknown);
    assert_eq!(record.reason_code, "duplicate_curated_match");
}

#[test]
fn header_curated_conflict_is_ambiguous() {
    let mut bad = curated(Some(DIGEST));
    bad.name = Some("Wrong-Name".to_owned());
    let record = evaluate(
        &hf_entry(Some(gguf("Widget-7B", "llama"))),
        &[bad],
        Some(DIGEST),
        7,
    );
    assert_eq!(record.reason_code, "header_curated_conflict");
    assert_eq!(record.identity_status, IdentityStatus::Ambiguous);
    assert_eq!(record.confidence, Confidence::Unknown);
}

#[test]
fn malformed_header_for_supported_formats() {
    for path in ["/models/x.gguf", "/models/x.safetensors"] {
        let record = evaluate(&entry(path, ModelKind::Llm, None), &[], None, 7);
        assert_eq!(record.reason_code, "malformed_header", "{path}");
        assert_eq!(record.identity_status, IdentityStatus::Unknown);
        assert_eq!(record.confidence, Confidence::Unknown);
    }
}

#[test]
fn unsupported_format_is_unknown() {
    let record = evaluate(&entry("/models/x.onnx", ModelKind::Llm, None), &[], None, 7);
    assert_eq!(record.reason_code, "unsupported_format");
    assert_eq!(record.identity_status, IdentityStatus::Unknown);
    assert_eq!(record.confidence, Confidence::Unknown);
}

#[test]
fn no_evidence_is_unknown() {
    let record = evaluate(
        &entry(
            "/models/x.safetensors",
            ModelKind::Sd,
            Some(safetensors(None, None)),
        ),
        &[],
        None,
        7,
    );
    assert_eq!(record.reason_code, "no_evidence");
    assert_eq!(record.identity_status, IdentityStatus::Unknown);
}

#[test]
fn canonical_json_ignores_probed_at() {
    let e = hf_entry(Some(gguf("Widget-7B", "llama")));
    let first = evaluate(&e, &[curated(Some(DIGEST))], Some(DIGEST), 1);
    let second = evaluate(&e, &[curated(Some(DIGEST))], Some(DIGEST), 2);
    assert_eq!(first.probed_at, 1);
    assert_eq!(second.probed_at, 2);
    assert_eq!(first.canonical_json(), second.canonical_json());
    assert!(!first.canonical_json().contains("probed_at"));
}

fn conversion() -> ConversionProvenance {
    ConversionProvenance {
        converter_revision: REV.into(),
        input_sha256: DIGEST.into(),
        outtype: "bf16".into(),
        imatrix_sha256: None,
    }
}

#[test]
fn converted_gguf_keeps_identity_and_attaches_conversion() {
    let record = evaluate_converted(
        &hf_entry(None),
        &[curated(Some(DIGEST))],
        Some(DIGEST),
        3,
        conversion(),
    );
    assert_eq!(record.file_sha256.as_deref(), Some(DIGEST));
    let conversion = record.conversion.expect("conversion block");
    assert_eq!(conversion.converter_revision, REV);
    assert_eq!(conversion.input_sha256, DIGEST);
    assert_eq!(conversion.outtype, "bf16");
    assert_eq!(conversion.imatrix_sha256, None);
}

#[test]
fn plain_record_omits_conversion_from_canonical_json() {
    let record = evaluate(&hf_entry(None), &[], None, 7);
    assert_eq!(record.conversion, None);
    assert!(!record.canonical_json().contains("conversion"));
}

#[test]
fn converter_revision_mismatch_has_named_error() {
    let conversion = conversion();
    assert_eq!(conversion.validate_converter_revision(REV), Ok(()));
    assert_eq!(
        conversion.validate_converter_revision("wrong"),
        Err(CONVERTER_REVISION_MISMATCH),
    );
}

#[test]
fn conversion_carries_imatrix_digest_through_serde() {
    let conversion = conversion().with_imatrix_sha256(Some(DIGEST.to_owned()));
    assert_eq!(conversion.imatrix_sha256.as_deref(), Some(DIGEST));
    let json = serde_json::to_string(&conversion).expect("serialize conversion");
    assert!(json.contains(DIGEST));
    let round_trip: ConversionProvenance = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(round_trip, conversion);
}

#[test]
fn conversion_json_without_imatrix_field_still_deserializes() {
    // Records persisted before the field existed keep loading.
    let json =
        format!(r#"{{"converter_revision":"{REV}","input_sha256":"{DIGEST}","outtype":"bf16"}}"#);
    let conversion: ConversionProvenance = serde_json::from_str(&json).expect("legacy json");
    assert_eq!(conversion.imatrix_sha256, None);
}
