//! The structural model-format gate corpus (TASK-model-format-validation).
//!
//! Every fixture is hand-built bytes in a `Vec` — no fixture files, no
//! temp dirs, no shared state — and every rejection asserts the NAMED
//! code (`unsupported_model_extension`, `model_external_only`,
//! `model_header_invalid`, `model_truncated`, `model_too_large`), not
//! just "something went wrong": a gate that reports a truncated GLB the
//! same way it reports an FBX claim has a drifted contract.
//!
//! The GLB fixtures reuse the container lane's builder shape (12-byte
//! header + JSON chunk + optional BIN chunk); the PLY/SPZ fixtures are
//! built from the real format specs (Stanford PLY header grammar;
//! nianticlabs/spz NGSP v4 header layout).

// No lib target on this binary crate, so include the modules directly.
// (model_formats carries its own module-level `#![allow(dead_code)]` for
// the unwired-binary state — no outer attr here, or clippy sees the
// duplication.)
#[allow(dead_code)]
#[path = "../src/container.rs"]
mod container;
#[allow(dead_code)]
#[path = "../src/formats.rs"]
mod formats;
#[path = "../src/model_formats.rs"]
mod model_formats;

use sha2::{Digest, Sha256};

use crate::formats::{exportable_model_names, model_row_for_extension, sniff};
use crate::model_formats::{
    ModelReject, SIDECAR_SUFFIX, VALIDATOR_VERSION, ValidatedModel, validate_model,
};

/// Lowercase-hex SHA-256 — the digest form the sidecar must record.
fn sha256_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Build a valid minimal GLB: 12-byte header (magic, version 2, total
/// length) + JSON chunk, plus an optional BIN chunk. Chunk payloads are
/// padded to the four-byte boundary, exactly as the spec requires.
fn glb(json: &[u8], bin: Option<&[u8]>) -> Vec<u8> {
    let pad = |len: usize| (4 - (len % 4)) % 4;
    let json_len = json.len() + pad(json.len());
    let bin_len = bin.map_or(0, |b| b.len() + pad(b.len()));
    let total = 12 + 8 + json_len + usize::from(bin.is_some()) * (8 + bin_len);
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(
        &u32::try_from(total)
            .expect("fixture fits u32")
            .to_le_bytes(),
    );
    out.extend_from_slice(
        &u32::try_from(json_len)
            .expect("fixture fits u32")
            .to_le_bytes(),
    );
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(json);
    out.extend(vec![0u8; pad(json.len())]);
    if let Some(bin) = bin {
        out.extend_from_slice(
            &u32::try_from(bin_len)
                .expect("fixture fits u32")
                .to_le_bytes(),
        );
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(bin);
        out.extend(vec![0u8; pad(bin.len())]);
    }
    out
}

const GLB_JSON: &[u8] = br#"{"asset":{"version":"2.0"}}"#;

/// A binary-PLY header (format line + element/property lines) plus raw
/// payload bytes.
fn ply(header_elements: &str, payload: &[u8]) -> Vec<u8> {
    let mut out =
        format!("ply\nformat binary_little_endian 1.0\n{header_elements}end_header\n").into_bytes();
    out.extend_from_slice(payload);
    out
}

/// Three float properties per vertex: a 12-byte fixed row.
const THREE_FLOATS: &str = "property float x\nproperty float y\nproperty float z\n";

/// An SPZ v4 plaintext NGSP header (32 bytes).
fn spz_ngsp(num_points: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(32);
    out.extend_from_slice(b"NGSP");
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&num_points.to_le_bytes());
    out.extend_from_slice(&[0u8; 4]); // shDegree, fractionalBits, flags, numStreams
    out.extend_from_slice(&0u32.to_le_bytes()); // tocByteOffset
    out.extend_from_slice(&[0u8; 12]); // reserved
    out
}

/// A legacy gzip envelope (v1–3 SPZ travel this way).
fn spz_gzip(total_len: usize) -> Vec<u8> {
    let mut out = vec![0x1f, 0x8b, 0x08];
    out.resize(total_len, 0u8);
    out
}

#[test]
fn minimal_glb_passes() {
    let bytes = glb(GLB_JSON, None);
    let validated = validate_model(&bytes, "glb").expect("the minimal GLB is valid");
    assert_eq!(validated.format, "glb");
    assert_eq!(validated.format_version, Some(2));
    assert_eq!(validated.sha256, sha256_hex(&bytes));
    assert_eq!(
        validated.size,
        u64::try_from(bytes.len()).expect("usize fits")
    );

    // The same bytes pass under an uppercase or dotted extension claim.
    let validated = validate_model(&bytes, ".GLB").expect("extension normalization");
    assert_eq!(validated.format, "glb");

    // A GLB with a binary chunk passes too.
    let bytes = glb(GLB_JSON, Some(b"\x00\x00\x80?"));
    validate_model(&bytes, "glb").expect("the GLB with a BIN chunk is valid");
}

#[test]
fn truncated_glb_fails_model_truncated() {
    // Declared length beyond the bytes present.
    let mut bytes = glb(GLB_JSON, None);
    bytes.truncate(bytes.len() - 4);
    let err = validate_model(&bytes, "glb").expect_err("the GLB is truncated");
    assert_eq!(err.code(), "model_truncated");
    assert!(err.detail().contains("declares"), "got {:?}", err.detail());

    // Header itself cut short.
    let err = validate_model(&b"glTF\x02\x00"[..], "glb").expect_err("the header is cut short");
    assert_eq!(err.code(), "model_truncated");

    // Empty bytes with a glb claim: no header at all is truncation.
    let err = validate_model(&[], "glb").expect_err("no bytes");
    assert_eq!(err.code(), "model_truncated");
}

#[test]
fn glb_bad_magic_fails() {
    let mut bytes = glb(GLB_JSON, None);
    bytes[0] = b'X';
    let err = validate_model(&bytes, "glb").expect_err("the magic is corrupt");
    assert_eq!(err.code(), "model_header_invalid");
    assert!(err.detail().contains("bad magic"), "got {:?}", err.detail());

    // Bytes that identify as a DIFFERENT registered format reject with the
    // sniffed name, never the claimed extension.
    let png_claimed_glb = b"\x89PNG\r\n\x1a\nnot really a png";
    let err = validate_model(png_claimed_glb, "glb").expect_err("the bytes are png");
    assert_eq!(err.code(), "model_header_invalid");
    assert_eq!(
        err.detail(),
        "the model container is invalid: the bytes are png"
    );
}

#[test]
fn glb_legacy_or_absurd_headers_fail() {
    let mut bytes = glb(GLB_JSON, None);
    bytes[4] = 1; // glTF 1.0 legacy version
    let err = validate_model(&bytes, "glb").expect_err("glTF 1.0 is not the export version");
    assert_eq!(err.code(), "model_header_invalid");
    assert!(err.detail().contains("version 1"), "got {:?}", err.detail());

    let mut bytes = glb(GLB_JSON, None);
    bytes[8..12].copy_from_slice(&3u32.to_le_bytes()); // absurd declared length
    let err = validate_model(&bytes, "glb").expect_err("no room for a chunk table");
    assert_eq!(err.code(), "model_header_invalid");

    // A chunk whose own length lies past the container end is an
    // inconsistency (all bytes are present): header_invalid, not truncated.
    let mut bytes = glb(GLB_JSON, None);
    bytes[12..16].copy_from_slice(&4096u32.to_le_bytes()); // JSON chunk lies
    let err = validate_model(&bytes, "glb").expect_err("the chunk length lies");
    assert_eq!(err.code(), "model_header_invalid");
}

#[test]
fn ply_ascii_passes() {
    let mut bytes = b"ply\nformat ascii 1.0\nelement vertex 3\n".to_vec();
    bytes.extend_from_slice(THREE_FLOATS.as_bytes());
    bytes.extend_from_slice(b"end_header\n0 0 0\n1 0 0\n0 1 0\n");
    let validated = validate_model(&bytes, "ply").expect("ascii PLY is valid");
    assert_eq!(validated.format, "ply");
    assert_eq!(validated.format_version, Some(1));
    assert_eq!(validated.sha256, sha256_hex(&bytes));
}

#[test]
fn ply_binary_declared_sizes_are_enforced() {
    let payload = [0u8; 36]; // 3 vertices × 12 bytes
    let bytes = ply(&format!("element vertex 3\n{THREE_FLOATS}"), &payload);
    let validated = validate_model(&bytes, "ply").expect("exact binary PLY is valid");
    assert_eq!(validated.format_version, Some(1));

    // Three bytes short: truncated.
    let bytes = ply(&format!("element vertex 3\n{THREE_FLOATS}"), &[0u8; 33]);
    let err = validate_model(&bytes, "ply").expect_err("payload is short");
    assert_eq!(err.code(), "model_truncated");
    assert!(
        err.detail().contains("36 payload bytes"),
        "got {:?}",
        err.detail()
    );

    // Trailing garbage beyond the declared payload: invalid, not accepted.
    let bytes = ply(&format!("element vertex 3\n{THREE_FLOATS}"), &[0u8; 40]);
    let err = validate_model(&bytes, "ply").expect_err("payload has extra bytes");
    assert_eq!(err.code(), "model_header_invalid");

    // List properties make rows variable-width: only the MINIMUM (the list
    // count field) is derivable, and it is still enforced.
    let elements = format!(
        "element vertex 3\n{THREE_FLOATS}element face 1\nproperty list uchar int vertex_indices\n"
    );
    let min_payload = [0u8; 37]; // 36 vertex bytes + 1 count byte
    let bytes = ply(&elements, &min_payload);
    validate_model(&bytes, "ply").expect("the list PLY meets its minimum");
    let bytes = ply(&elements, &[0u8; 36]);
    let err = validate_model(&bytes, "ply").expect_err("below the list minimum");
    assert_eq!(err.code(), "model_truncated");
}

#[test]
fn ply_header_grammar_is_strict() {
    // Big-endian is a named rejection.
    let mut bytes = b"ply\nformat binary_big_endian 1.0\nelement vertex 1\n".to_vec();
    bytes.extend_from_slice(THREE_FLOATS.as_bytes());
    bytes.extend_from_slice(b"end_header\n");
    let err = validate_model(&bytes, "ply").expect_err("big-endian is rejected");
    assert_eq!(err.code(), "model_header_invalid");
    assert!(
        err.detail().contains("binary_big_endian"),
        "got {:?}",
        err.detail()
    );

    // Unknown directive names itself.
    let bytes = b"ply\nformat ascii 1.0\nsurprise_element 5\nend_header\n".to_vec();
    let err = validate_model(&bytes, "ply").expect_err("unknown directive");
    assert_eq!(err.code(), "model_header_invalid");
    assert!(
        err.detail().contains("surprise_element"),
        "got {:?}",
        err.detail()
    );

    // Tab-separated tokens are legal header whitespace: they parse.
    let bytes = b"ply\nformat ascii 1.0\nelement\tvertex\t3\n".to_vec();
    let mut bytes = bytes;
    bytes.extend_from_slice(b"property\tfloat\tx\nend_header\n0\n1\n0\n");
    let validated = validate_model(&bytes, "ply").expect("tab-separated header parses");
    assert_eq!(validated.format, "ply");

    // Property before any element.
    let mut bytes = b"ply\nformat ascii 1.0\n".to_vec();
    bytes.extend_from_slice(THREE_FLOATS.as_bytes());
    bytes.extend_from_slice(b"end_header\n");
    let err = validate_model(&bytes, "ply").expect_err("property precedes element");
    assert_eq!(err.code(), "model_header_invalid");

    // A header that never completes is a truncated file.
    let bytes = b"ply\nformat ascii 1.0\nelement vertex 3\n".to_vec();
    let err = validate_model(&bytes, "ply").expect_err("no end_header");
    assert_eq!(err.code(), "model_truncated");

    // Declared counts beyond the registry budget: named too_large.
    let mut bytes = b"ply\nformat ascii 1.0\nelement vertex 99999999\n".to_vec();
    bytes.extend_from_slice(THREE_FLOATS.as_bytes());
    bytes.extend_from_slice(b"end_header\n");
    let err = validate_model(&bytes, "ply").expect_err("declared count is over budget");
    assert_eq!(err.code(), "model_too_large");
}

#[test]
fn fbx_usd_obj_are_external_only() {
    for (extension, format) in [
        ("fbx", "fbx"),
        ("usd", "usd"),
        ("usda", "usd"),
        ("usdc", "usd"),
        ("usdz", "usd"),
        ("obj", "obj"),
    ] {
        let err = validate_model(b"anything at all", extension)
            .expect_err("external-only formats never pass");
        match &err {
            ModelReject::ExternalOnly { format: named } => assert_eq!(*named, format),
            other => panic!("expected ExternalOnly for {extension}, got {other:?}"),
        }
        assert_eq!(err.code(), "model_external_only");
        assert!(
            err.detail().contains("external-only"),
            "got {:?}",
            err.detail()
        );
    }

    // Even bytes carrying the REAL Kaydara FBX binary magic are refused on
    // policy: the claim names an external-only format, so the bytes never
    // reach structural validation.
    let kaydara = b"Kaydara FBX Binary  \x00\x1a\x00\x00\x00";
    assert_eq!(sniff(kaydara).map(|row| row.name), Some("fbx"));
    let err = validate_model(kaydara, "fbx").expect_err("magic does not bypass policy");
    assert!(matches!(err, ModelReject::ExternalOnly { format: "fbx" }));
}

#[test]
fn unknown_and_non_model_claims_are_named() {
    let err = validate_model(b"whatever", "xyz").expect_err("unknown extension");
    assert!(matches!(err, ModelReject::UnsupportedExtension));
    assert_eq!(err.code(), "unsupported_model_extension");
    assert!(
        err.detail().contains("glb, ply, splat, spz"),
        "got {:?}",
        err.detail()
    );

    // A known NON-model container is unsupported here, not misvalidated.
    let err = validate_model(b"whatever", "png").expect_err("png is not a model format");
    assert_eq!(err.code(), "unsupported_model_extension");
}

#[test]
fn splat_stride_contract_is_enforced() {
    // Two records: 64 bytes, no header, no version.
    let bytes = vec![0u8; 64];
    let validated = validate_model(&bytes, "splat").expect("aligned splat records pass");
    assert_eq!(validated.format, "splat");
    assert_eq!(validated.format_version, None);

    // One byte off the 32-byte stride is a named rejection.
    let bytes = vec![0u8; 63];
    let err = validate_model(&bytes, "splat").expect_err("not stride-aligned");
    assert_eq!(err.code(), "model_header_invalid");
    assert!(err.detail().contains("32-byte"), "got {:?}", err.detail());

    // An empty container holds no records.
    let err = validate_model(&[], "splat").expect_err("empty splat");
    assert_eq!(err.code(), "model_header_invalid");

    // Bytes that identify as another format reject with the sniffed name.
    let err = validate_model(b"ply\nformat ascii 1.0\nend_header\n", "splat")
        .expect_err("the bytes are ply");
    assert!(
        err.detail().contains("the bytes are ply"),
        "got {:?}",
        err.detail()
    );
}

#[test]
fn spz_ngsp_headers_are_validated() {
    let bytes = spz_ngsp(2);
    let validated = validate_model(&bytes, "spz").expect("a sane NGSP v4 header passes");
    assert_eq!(validated.format, "spz");
    assert_eq!(validated.format_version, Some(4));

    // Legacy version on the plaintext path: named.
    let mut bytes = spz_ngsp(2);
    bytes[4..8].copy_from_slice(&3u32.to_le_bytes());
    let err = validate_model(&bytes, "spz").expect_err("v3 is not the plaintext version");
    assert_eq!(err.code(), "model_header_invalid");
    assert!(err.detail().contains("version 3"), "got {:?}", err.detail());

    // Header cut short.
    let bytes = spz_ngsp(2)[..20].to_vec();
    let err = validate_model(&bytes, "spz").expect_err("header truncated");
    assert_eq!(err.code(), "model_truncated");

    // Zero points and over-bound claims are named.
    let err = validate_model(&spz_ngsp(0), "spz").expect_err("zero points");
    assert_eq!(err.code(), "model_header_invalid");
    let mut bytes = spz_ngsp(2);
    bytes[8..12].copy_from_slice(&4_000_000_000u32.to_le_bytes());
    let err = validate_model(&bytes, "spz").expect_err("above the int32 bound");
    assert_eq!(err.code(), "model_header_invalid");
    let mut bytes = spz_ngsp(2);
    bytes[8..12].copy_from_slice(&1_000_000u32.to_le_bytes());
    let err = validate_model(&bytes, "spz").expect_err("above the file-size bound");
    assert_eq!(err.code(), "model_header_invalid");
    assert!(
        err.detail().contains("admit at most"),
        "got {:?}",
        err.detail()
    );

    // Over the REGISTRY point budget (big enough to pass the ratio bound):
    // named too_large. 16_777_217 points need ~147 KB to pass the
    // compression-ratio bound, so the fixture pads to 150 KB.
    let mut bytes = spz_ngsp(16_777_217);
    bytes.resize(150_000, 0);
    let err = validate_model(&bytes, "spz").expect_err("above the point budget");
    assert_eq!(err.code(), "model_too_large");
    assert_eq!(
        err.detail(),
        "the model declares or holds 16777217, exceeding the limit of 16777216"
    );
}

#[test]
fn spz_v4_ngsp_reports_facts_as_fields() {
    // A v4 NGSP header is accepted and reports point count, SH degree
    // and coordinate family as fields (no new reject codes).
    let mut bytes = spz_ngsp(2);
    bytes[12] = 3; // shDegree
    let validated = validate_model(&bytes, "spz").expect("a sane NGSP v4 header passes");
    assert_eq!(validated.format, "spz");
    assert_eq!(validated.format_version, Some(4));
    assert_eq!(validated.splat.point_count, Some(2));
    assert_eq!(validated.splat.sh_degree, Some(3));
    assert_eq!(validated.splat.coordinate_system, Some("rub"));
    assert_eq!(validated.splat.coordinate_family, Some("standard"));

    // A coordinate-system extension (Adobe 0xADBE0003) names the stored
    // system and its family; value 9 = LFD (1-based) which is in the
    // rotated family in the reference ordering.
    let mut ext = spz_ngsp(7);
    ext[12] = 2; // shDegree
    ext[14] = 0x02; // flags: FlagHasExtensions
    ext[16..20].copy_from_slice(&44u32.to_le_bytes()); // toc just past the extension record
    // extension record: type, length=4, value=9 (LFD, rotated)
    ext.extend_from_slice(&0xADBE_0003u32.to_le_bytes());
    ext.extend_from_slice(&4u32.to_le_bytes());
    ext.extend_from_slice(&9u32.to_le_bytes());
    let validated = validate_model(&ext, "spz").expect("v4 with coord extension passes");
    assert_eq!(validated.format_version, Some(4));
    assert_eq!(validated.splat.point_count, Some(7));
    assert_eq!(validated.splat.sh_degree, Some(2));
    assert_eq!(validated.splat.coordinate_system, Some("lfd"));
    assert_eq!(validated.splat.coordinate_family, Some("rotated"));

    // Without the header's extension flag the zone is not extension
    // records: the default coordinate system applies even though the bytes
    // would parse as one.
    let mut unannounced = ext.clone();
    unannounced[14] = 0; // no FlagHasExtensions
    let validated = validate_model(&unannounced, "spz").expect("v4 without the flag passes");
    assert_eq!(validated.splat.coordinate_system, Some("rub"));
}

#[test]
fn spz_legacy_gzip_envelope_matches_old_gate_parity() {
    // Legacy v1–v3 gzip-wrapped SPZ: the old header-only gate accepted
    // the envelope opaquely (no version, no facts) without decoding the
    // header inside the compressed stream.
    let bytes = spz_gzip(64);
    let validated = validate_model(&bytes, "spz").expect("legacy gzip envelope is accepted");
    assert_eq!(validated.format, "spz");
    assert_eq!(validated.format_version, None);
    assert_eq!(validated.splat.point_count, None);
    assert_eq!(validated.splat.sh_degree, None);
    assert_eq!(validated.splat.coordinate_system, None);
    assert_eq!(validated.splat.coordinate_family, None);

    // A shorter gzip-looking envelope is truncated, exactly as the old
    // gate reported it.
    let err = validate_model(&spz_gzip(12), "spz").expect_err("short gzip envelope is rejected");
    assert_eq!(err.code(), "model_truncated");
    assert!(matches!(err, ModelReject::Truncated { .. }), "got {err:?}");
    assert_eq!(
        err.detail(),
        "the model container is truncated: the gzip envelope is truncated (a gzip stream carries at least a 10-byte header and an 8-byte trailer)"
    );

    // Neither NGSP nor gzip: named invalid.
    let err = validate_model(b"not an spz container at all", "spz")
        .expect_err("no recognizable envelope");
    assert_eq!(err.code(), "model_header_invalid");
    assert!(err.detail().contains("gzip"), "got {:?}", err.detail());
}

#[test]
fn spz_legacy_gzip_envelope_minimum_length_boundary() {
    // Old gate threshold: SPZ_GZIP_MIN_BYTES = 18 (10-byte gzip header +
    // 8-byte trailer). Exactly 18 bytes is accepted; 17 is truncated.
    let validated =
        validate_model(&spz_gzip(18), "spz").expect("18-byte gzip envelope is accepted");
    assert_eq!(validated.format_version, None);
    assert_eq!(validated.splat.point_count, None);
    assert_eq!(validated.splat.sh_degree, None);
    assert_eq!(validated.splat.coordinate_system, None);
    assert_eq!(validated.splat.coordinate_family, None);

    let err = validate_model(&spz_gzip(17), "spz").expect_err("17-byte gzip envelope is short");
    assert_eq!(err.code(), "model_truncated");
    assert!(matches!(err, ModelReject::Truncated { .. }), "got {err:?}");
}

#[test]
fn allowlist_matches_the_registry_rows() {
    // The published constant, the derived names, and the registry rows
    // are ONE set (same lock style as the formats registry tests).
    assert_eq!(
        exportable_model_names().collect::<Vec<_>>(),
        ["glb", "ply", "splat", "spz"]
    );
    for name in exportable_model_names() {
        let row = model_row_for_extension(name).expect("allowlist row resolves");
        assert_eq!(row.name, name);
        assert!(row.model_export, "{name} is exportable");
        assert!(!row.external_only, "{name} is in-process");
    }
    // Every external-only extension resolves to its row, and none of them
    // is exportable or carries any other capability.
    for (extension, name) in [
        ("fbx", "fbx"),
        ("usd", "usd"),
        ("usda", "usd"),
        ("usdc", "usd"),
        ("usdz", "usd"),
        ("obj", "obj"),
    ] {
        let row = model_row_for_extension(extension).expect("external row resolves");
        assert_eq!(row.name, name);
        assert!(row.external_only, "{extension} is external-only");
        assert!(!row.model_export, "{extension} is not exportable");
        assert!(!row.sd_image_ingest && !row.image_ops_input && !row.output);
    }
}

#[test]
fn sidecar_records_provenance() {
    let bytes = glb(GLB_JSON, None);
    let validated: ValidatedModel = validate_model(&bytes, "glb").expect("valid");
    let sidecar = crate::model_formats::validation_sidecar(&validated);
    assert_eq!(sidecar["format"], "glb");
    assert_eq!(sidecar["format_version"], 2);
    assert_eq!(sidecar["validator_version"], VALIDATOR_VERSION);
    assert_eq!(sidecar["sha256"], sha256_hex(&bytes));
    assert_eq!(
        sidecar["size_bytes"],
        u64::try_from(bytes.len()).expect("usize fits")
    );
    assert_eq!(SIDECAR_SUFFIX, ".validation.json");

    // A headerless format records a null version, honestly.
    let splat = vec![0u8; 32];
    let validated = validate_model(&splat, "splat").expect("valid");
    let sidecar = crate::model_formats::validation_sidecar(&validated);
    assert!(sidecar["format_version"].is_null());
}

// ---------------------------------------------------------------------------
// The glTF JSON/accessor gate (FEAT-glb-native-reader-accessor-validator).
// ---------------------------------------------------------------------------

/// Build a GLB whose JSON chunk is a `serde_json` document, with an
/// optional BIN chunk.
#[allow(clippy::needless_pass_by_value)] // fixture ergonomics: json! by value
fn glb_doc(doc: serde_json::Value, bin: Option<&[u8]>) -> Vec<u8> {
    glb(doc.to_string().as_bytes(), bin)
}

/// The golden wire-code fixture: every ONE of the five named codes still
/// fires for the same class of bytes it fired for before the accessor
/// gate landed — the new accessor codes are pure additions. (The legacy
/// gzip envelope is now accepted opaquely for parity with the old gate,
/// so `model_unsupported_variant` no longer fires for it.)
#[test]
fn reject_wire_codes_golden_fixture() {
    let too_many_points = {
        let mut bytes = spz_ngsp(16_777_217);
        bytes.resize(150_000, 0);
        bytes
    };
    let codes = [
        (
            validate_model(b"whatever", "xyz").expect_err("unknown extension"),
            "unsupported_model_extension",
        ),
        (
            validate_model(b"anything at all", "fbx").expect_err("external-only"),
            "model_external_only",
        ),
        (
            validate_model(&[b'X', b'l', b'T', b'F', 2, 0, 0, 0, 20, 0, 0, 0], "glb")
                .expect_err("bad magic"),
            "model_header_invalid",
        ),
        (
            validate_model(&b"glTF\x02\x00"[..], "glb").expect_err("cut short"),
            "model_truncated",
        ),
        (
            validate_model(&too_many_points, "spz").expect_err("over the point budget"),
            "model_too_large",
        ),
    ];
    for (err, code) in codes {
        assert_eq!(err.code(), code, "expected {code}, got {err:?}");
        assert!(!err.detail().is_empty(), "{code} carries a detail");
    }
}

/// A GLB whose tables are structurally sound passes the accessor gate:
/// strides, matrix padding (MAT2/u8 = 8-byte elements) and primitive
/// references all line up.
#[test]
fn valid_glb_tables_pass() {
    let bin = [0u8; 64];
    let doc = serde_json::json!({
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 64}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 48, "byteStride": 12},
            {"buffer": 0, "byteOffset": 48, "byteLength": 8, "byteStride": 8},
            {"buffer": 0, "byteOffset": 56, "byteLength": 8}
        ],
        "accessors": [
            {"componentType": 5126, "type": "VEC3", "count": 2,
             "bufferView": 0, "byteOffset": 0},
            // MAT2 with 1-byte components: 8-byte elements (column
            // padding), riding an 8-byte stride.
            {"componentType": 5121, "type": "MAT2", "count": 1,
             "bufferView": 1, "byteOffset": 0},
            {"componentType": 5125, "type": "SCALAR", "count": 2,
             "bufferView": 2, "byteOffset": 0}
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1},
                                     "indices": 2}]}]
    });
    validate_model(&glb_doc(doc, Some(&bin)), "glb")
        .expect("a structurally sound glTF document passes");
}

/// Every OUT-OF-BOUNDS shape the accessor gate exists for: a bufferView
/// past the buffers table, a buffer past the buffers table, an accessor
/// span past its bufferView, a buffer claim past the BIN chunk, a
/// non-zero buffer with no BIN chunk, and a primitive accessor reference
/// past the accessors table — each with its OWN named code.
#[test]
fn glb_bounds_violations_are_named() {
    let bounds = |doc: serde_json::Value, bin: Option<&[u8]>| {
        validate_model(&glb_doc(doc, bin), "glb").expect_err("the fixture is out of bounds")
    };

    // bufferViews[0].buffer 3 with one buffer declared.
    let err = bounds(
        serde_json::json!({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 16}],
            "bufferViews": [{"buffer": 3, "byteLength": 4}]
        }),
        Some(&[0u8; 16]),
    );
    assert_eq!(err.code(), "model_accessor_out_of_bounds");
    assert!(
        err.detail().contains("bufferViews[0].buffer 3"),
        "got {:?}",
        err.detail()
    );

    // accessors[0].bufferView 5 with one bufferView declared.
    let err = bounds(
        serde_json::json!({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 16}],
            "bufferViews": [{"buffer": 0, "byteLength": 16}],
            "accessors": [{"componentType": 5126, "type": "SCALAR", "count": 1,
                           "bufferView": 5}]
        }),
        Some(&[0u8; 16]),
    );
    assert_eq!(err.code(), "model_accessor_out_of_bounds");

    // An accessor span past its bufferView (2 VEC3 f32 need 24 bytes).
    let err = bounds(
        serde_json::json!({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 16}],
            "bufferViews": [{"buffer": 0, "byteLength": 12}],
            "accessors": [{"componentType": 5126, "type": "VEC3", "count": 2,
                           "bufferView": 0}]
        }),
        Some(&[0u8; 16]),
    );
    assert_eq!(err.code(), "model_accessor_out_of_bounds");
    assert!(
        err.detail().contains("spans past"),
        "got {:?}",
        err.detail()
    );

    // Buffer 0 IS the BIN chunk: a byteLength past it is out of bounds.
    let err = bounds(
        serde_json::json!({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 999}]
        }),
        Some(&[0u8; 8]),
    );
    assert_eq!(err.code(), "model_accessor_out_of_bounds");
    assert!(err.detail().contains("BIN chunk"), "got {:?}", err.detail());

    // ... and a non-zero buffer 0 with NO BIN chunk at all.
    let err = bounds(
        serde_json::json!({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 4}]
        }),
        None,
    );
    assert_eq!(err.code(), "model_accessor_out_of_bounds");

    // A primitive attribute referencing accessor 7 with one declared.
    let err = bounds(
        serde_json::json!({
            "asset": {"version": "2.0"},
            "accessors": [{"componentType": 5126, "type": "SCALAR", "count": 1}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 7}}]}]
        }),
        None,
    );
    assert_eq!(err.code(), "model_accessor_out_of_bounds");
    assert!(
        err.detail().contains("attributes.POSITION"),
        "got {:?}",
        err.detail()
    );

    // A bufferView span past its buffer (32 > 16).
    let err = bounds(
        serde_json::json!({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 16}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 32}]
        }),
        Some(&[0u8; 16]),
    );
    assert_eq!(err.code(), "model_accessor_out_of_bounds");
}

/// The per-FIELD accessor rules: legal component types and element types,
/// count >= 1, component-aligned offsets, and stride rules — each
/// violation is `model_accessor_invalid`, never a bounds verdict.
#[test]
fn glb_accessor_field_rules_are_enforced() {
    let invalid = |accessor: serde_json::Value, view: serde_json::Value| {
        let doc = serde_json::json!({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 64}],
            "bufferViews": [view],
            "accessors": [accessor]
        });
        validate_model(&glb_doc(doc, Some(&[0u8; 64])), "glb").expect_err("the accessor is invalid")
    };
    let plain_view = serde_json::json!({"buffer": 0, "byteLength": 64});

    // Illegal componentType (5124 is not a glTF component type).
    let err = invalid(
        serde_json::json!({
            "componentType": 5124, "type": "SCALAR", "count": 1, "bufferView": 0
        }),
        plain_view.clone(),
    );
    assert_eq!(err.code(), "model_accessor_invalid");
    assert!(
        err.detail().contains("componentType"),
        "got {:?}",
        err.detail()
    );

    // Illegal element type.
    let err = invalid(
        serde_json::json!({
            "componentType": 5126, "type": "VEC5", "count": 1, "bufferView": 0
        }),
        plain_view.clone(),
    );
    assert_eq!(err.code(), "model_accessor_invalid");
    assert!(err.detail().contains("VEC5"), "got {:?}", err.detail());

    // count 0 (glTF 2.0 requires at least one element).
    let err = invalid(
        serde_json::json!({
            "componentType": 5126, "type": "SCALAR", "count": 0, "bufferView": 0
        }),
        plain_view.clone(),
    );
    assert_eq!(err.code(), "model_accessor_invalid");

    // Unaligned byteOffset (2 is not a multiple of the 4-byte component).
    let err = invalid(
        serde_json::json!({
            "componentType": 5126, "type": "VEC3", "count": 1, "bufferView": 0,
            "byteOffset": 2
        }),
        plain_view.clone(),
    );
    assert_eq!(err.code(), "model_accessor_invalid");

    // A stride smaller than the element (8 < 12-byte VEC3 f32).
    let err = invalid(
        serde_json::json!({
            "componentType": 5126, "type": "VEC3", "count": 2, "bufferView": 0
        }),
        serde_json::json!({"buffer": 0, "byteLength": 64, "byteStride": 8}),
    );
    assert_eq!(err.code(), "model_accessor_invalid");
    assert!(err.detail().contains("stride"), "got {:?}", err.detail());

    // An illegal stride (6 is not a multiple of 4 within 4..=252).
    let err = invalid(
        serde_json::json!({
            "componentType": 5126, "type": "SCALAR", "count": 1, "bufferView": 0
        }),
        serde_json::json!({"buffer": 0, "byteLength": 64, "byteStride": 6}),
    );
    assert_eq!(err.code(), "model_accessor_invalid");
    assert!(
        err.detail().contains("byteStride"),
        "got {:?}",
        err.detail()
    );
}

/// Sparse accessors: a valid overlay passes; an over-large substitute
/// count and a values slice past its bufferView are out-of-bounds.
#[test]
fn glb_sparse_accessors_are_validated() {
    let bin = [0u8; 16];
    let base = serde_json::json!({
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 16}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 16},
            {"buffer": 0, "byteOffset": 0, "byteLength": 4},
            {"buffer": 0, "byteOffset": 4, "byteLength": 8}
        ],
        "accessors": [{
            "componentType": 5126, "type": "SCALAR", "count": 4,
            "bufferView": 0,
            "sparse": {
                "count": 2,
                "indices": {"bufferView": 1, "componentType": 5123},
                "values": {"bufferView": 2}
            }
        }]
    });
    validate_model(&glb_doc(base.clone(), Some(&bin)), "glb")
        .expect("a sound sparse overlay passes");

    // sparse.count above the accessor count is out of bounds.
    let mut over = base.clone();
    over["accessors"][0]["sparse"]["count"] = serde_json::json!(5);
    let err = validate_model(&glb_doc(over, Some(&bin)), "glb")
        .expect_err("sparse.count 5 > accessor count 4");
    assert_eq!(err.code(), "model_accessor_out_of_bounds");

    // The values slice needing 8 bytes against a 4-byte bufferView.
    let mut short = base;
    short["bufferViews"][2]["byteLength"] = serde_json::json!(4);
    let err =
        validate_model(&glb_doc(short, Some(&bin)), "glb").expect_err("the values slice overruns");
    assert_eq!(err.code(), "model_accessor_out_of_bounds");
}

/// Compressed-geometry accessors are refused BY NAME, with an honest
/// `required` flag: listed in vs missing from `extensionsRequired`.
#[test]
fn compressed_accessors_are_refused_by_name() {
    let draco_required = serde_json::json!({
        "asset": {"version": "2.0"},
        "extensionsRequired": ["KHR_draco_mesh_compression"],
        "meshes": [{"primitives": [{"attributes": {},
                  "extensions": {"KHR_draco_mesh_compression": {}}}]}]
    });
    let err = validate_model(&glb_doc(draco_required, None), "glb").expect_err("Draco is refused");
    assert_eq!(err.code(), "model_compressed_accessor");
    match &err {
        ModelReject::CompressedAccessor {
            extension,
            required,
            detail,
        } => {
            assert_eq!(*extension, "KHR_draco_mesh_compression");
            assert!(*required, "listed in extensionsRequired");
            assert!(
                detail.contains("listed in extensionsRequired"),
                "got {detail:?}"
            );
            assert!(detail.contains("no decoder is linked"), "got {detail:?}");
        }
        other => panic!("expected CompressedAccessor, got {other:?}"),
    }

    // meshopt in `extensionsUsed` ONLY: refused, honestly NOT required.
    let meshopt_used = serde_json::json!({
        "asset": {"version": "2.0"},
        "extensionsUsed": ["EXT_meshopt_compression"],
        "meshes": [{"primitives": [{"attributes": {},
                  "extensions": {"EXT_meshopt_compression": {}}}]}]
    });
    let err = validate_model(&glb_doc(meshopt_used, None), "glb").expect_err("meshopt is refused");
    assert_eq!(err.code(), "model_compressed_accessor");
    match &err {
        ModelReject::CompressedAccessor {
            extension,
            required,
            detail,
        } => {
            assert_eq!(*extension, "EXT_meshopt_compression");
            assert!(!*required, "missing from extensionsRequired");
            assert!(
                detail.contains("missing from extensionsRequired"),
                "got {detail:?}"
            );
        }
        other => panic!("expected CompressedAccessor, got {other:?}"),
    }

    // A compressed bufferView (the meshopt compression home) is refused.
    let meshopt_view = serde_json::json!({
        "asset": {"version": "2.0"},
        "bufferViews": [{"buffer": 0, "byteLength": 4,
                         "extensions": {"EXT_meshopt_compression": {}}}]
    });
    let err = validate_model(&glb_doc(meshopt_view, None), "glb")
        .expect_err("a compressed bufferView is refused");
    assert_eq!(err.code(), "model_compressed_accessor");
    assert!(
        matches!(
            &err,
            ModelReject::CompressedAccessor {
                required: false,
                ..
            }
        ),
        "got {err:?}"
    );
}

/// The container budgets also cap the JSON tables: a table count past
/// `max_entries` and a buffer byteLength past `max_total_bytes` are
/// `model_too_large` (the glb row: 65536 entries, 536870912 bytes).
#[test]
fn glb_table_budgets_are_enforced() {
    // 65_537 buffers — one past the glb row entry ceiling.
    let rows = vec![r#"{"byteLength":1}"#; 65_537];
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"buffers":[{}]}}"#,
        rows.join(",")
    );
    let err = validate_model(&glb(json.as_bytes(), None), "glb")
        .expect_err("the buffers table is over budget");
    assert_eq!(err.code(), "model_too_large");
    assert_eq!(
        err.detail(),
        "the model declares or holds 65537, exceeding the limit of 65536"
    );

    // A single buffer byteLength over the 512 MiB total budget.
    let err = validate_model(
        &glb_doc(
            serde_json::json!({
                "asset": {"version": "2.0"},
                "buffers": [{"byteLength": 600_000_000}]
            }),
            None,
        ),
        "glb",
    )
    .expect_err("the buffer is over budget");
    assert_eq!(err.code(), "model_too_large");
    assert!(err.detail().contains("600000000"), "got {:?}", err.detail());
}

/// A JSON chunk that does not parse (or is not an object) stays in the
/// EXISTING header-invalid vocabulary, never a panic.
#[test]
fn malformed_glb_json_chunk_is_header_invalid() {
    for json in ["this is not json", "[1, 2, 3]"] {
        let err = validate_model(&glb(json.as_bytes(), None), "glb")
            .expect_err("malformed JSON is refused");
        assert_eq!(err.code(), "model_header_invalid");
        assert!(
            err.detail().contains("JSON chunk"),
            "got {:?}",
            err.detail()
        );
    }
}

/// glTF 2.0 `byteOffset` fields are OPTIONAL (default 0) on bufferViews,
/// accessors and sparse slices: a valid GLB omitting them all passes.
#[test]
fn omitted_byte_offsets_default_to_zero() {
    let bin = [0u8; 8];
    let doc = serde_json::json!({
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 8}],
        "bufferViews": [{"buffer": 0, "byteLength": 8}],
        "accessors": [{
            "componentType": 5126, "type": "SCALAR", "count": 2,
            "bufferView": 0,
            "sparse": {
                "count": 1,
                "indices": {"bufferView": 0, "componentType": 5125},
                "values": {"bufferView": 0}
            }
        }]
    });
    validate_model(&glb_doc(doc, Some(&bin)), "glb")
        .expect("omitted byteOffset fields default to 0");
}

/// Sparse indices componentType legality is by ID, not by size: 5125
/// (u32) is valid, while 5120/5122 (signed, same SIZES as 5121/5123) and
/// 5126 (float, same size as 5125) are invalid.
#[test]
fn sparse_indices_component_type_is_checked_by_id() {
    let base = |component: u64| {
        serde_json::json!({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 16}],
            "bufferViews": [
                {"buffer": 0, "byteLength": 16},
                {"buffer": 0, "byteOffset": 8, "byteLength": 8}
            ],
            "accessors": [{
                "componentType": 5126, "type": "SCALAR", "count": 1,
                "bufferView": 0,
                "sparse": {
                    "count": 1,
                    "indices": {"bufferView": 1, "componentType": component},
                    "values": {"bufferView": 0}
                }
            }]
        })
    };
    // 5125 (u32): valid.
    validate_model(&glb_doc(base(5125), Some(&[0u8; 16])), "glb")
        .expect("u32 sparse indices are valid");
    // 5120/5122 (signed i8/i16) and 5126 (f32): all invalid despite
    // sharing byte sizes with the legal types.
    for component in [5120, 5122, 5126] {
        let err = validate_model(&glb_doc(base(component), Some(&[0u8; 16])), "glb")
            .expect_err("illegal sparse index component type");
        assert_eq!(
            err.code(),
            "model_accessor_invalid",
            "component {component}"
        );
        assert!(
            err.detail().contains("sparse.indices.componentType"),
            "got {:?}",
            err.detail()
        );
    }
}

/// One valid and one truncated on-disk fixture per exportable registry row.
/// The truncated splat fixture is a partial record, so the splat gate names
/// it `model_header_invalid`; the other rows fail as `model_truncated`.
#[test]
fn fixture_corpus_has_valid_and_truncated_per_export_row() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/model_formats");
    let expected_truncated = [
        ("glb", "model_truncated"),
        ("ply", "model_truncated"),
        ("splat", "model_header_invalid"),
        ("spz", "model_truncated"),
    ];
    assert_eq!(
        exportable_model_names().collect::<Vec<_>>(),
        expected_truncated
            .iter()
            .map(|(row, _)| *row)
            .collect::<Vec<_>>()
    );
    for (row, truncated_code) in expected_truncated {
        let valid = std::fs::read(dir.join(format!("{row}.valid")))
            .unwrap_or_else(|err| panic!("read valid {row}: {err}"));
        let validated = validate_model(&valid, row)
            .unwrap_or_else(|err| panic!("valid {row} fixture rejected: {err}"));
        assert_eq!(validated.format, row);
        let truncated = std::fs::read(dir.join(format!("{row}.truncated")))
            .unwrap_or_else(|err| panic!("read truncated {row}: {err}"));
        let err = validate_model(&truncated, row).expect_err("truncated fixture accepted");
        assert_eq!(err.code(), truncated_code, "truncated {row}");
    }
}
// --- PLY bounded payload decode + canonical writer (TASK-ply-reader-writer-hardening) ---

use crate::formats::FormatInfo;
use crate::model_formats::{ply::decode_validated, ply_writer::write_ply};

/// The registry's static `ply` row (its budgets feed the gate).
fn ply_row() -> &'static FormatInfo {
    crate::formats::model_row_for_extension("ply").expect("ply is a registered format")
}

/// A tiny triangle mesh as ASCII PLY: three float32 vertices and one
/// triangle face (list property).
const PLY_TRIANGLE_ASCII: &[u8] = b"ply\nformat ascii 1.0\nelement vertex 3\n\
property float x\nproperty float y\nproperty float z\n\
element face 1\nproperty list uchar int vertex_indices\nend_header\n\
0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n";

#[test]
fn ply_writer_output_matches_the_golden_fixture_byte_for_byte() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/model_formats");
    let golden = std::fs::read(dir.join("ply.writer.golden"))
        .unwrap_or_else(|err| panic!("read golden ply writer fixture: {err}"));
    let validated = validate_model(&golden, "ply").expect("golden fixture is a valid ply");
    assert_eq!(validated.format, "ply");
    let data = decode_validated(&golden, ply_row()).expect("golden fixture decodes");
    assert_eq!(
        write_ply(&data),
        golden,
        "the canonical writer must reproduce the committed fixture byte-for-byte"
    );
}

#[test]
fn ply_ascii_round_trips_through_the_canonical_writer() {
    let data = decode_validated(PLY_TRIANGLE_ASCII, ply_row()).expect("ascii fixture decodes");
    let bytes = write_ply(&data);
    validate_model(&bytes, "ply").expect("writer output is a valid binary ply");
    let reparsed = decode_validated(&bytes, ply_row()).expect("writer output decodes");
    for (before, after) in data.elements.iter().zip(&reparsed.elements) {
        // Property TYPES may canonize (list counts become uint32); the
        // decoded VALUES must round-trip exactly.
        assert_eq!(before.name, after.name);
        assert_eq!(before.rows, after.rows, "ascii round trip is lossless");
    }
}

#[test]
fn ply_binary_round_trips_through_the_canonical_writer() {
    let mut bytes = Vec::from(
        &b"ply\nformat binary_little_endian 1.0\nelement vertex 2\n\
property float x\nproperty uint8 flag\nelement face 1\n\
property list ushort uint vertex_indices\nend_header\n"[..],
    );
    bytes.extend_from_slice(&1.5f32.to_le_bytes());
    bytes.push(7);
    bytes.extend_from_slice(&(-2.25f32).to_le_bytes());
    bytes.push(0);
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    bytes.extend_from_slice(&1u32.to_le_bytes());
    let data = decode_validated(&bytes, ply_row()).expect("binary fixture decodes");
    let out = write_ply(&data);
    validate_model(&out, "ply").expect("writer output is a valid binary ply");
    let reparsed = decode_validated(&out, ply_row()).expect("writer output decodes");
    for (before, after) in data.elements.iter().zip(&reparsed.elements) {
        assert_eq!(before.name, after.name);
        assert_eq!(before.rows, after.rows, "binary round trip is lossless");
    }
}

#[test]
fn ply_truncated_ascii_payload_is_a_named_truncation() {
    // ASCII has no derivable payload length, so the decode is the only
    // gate: it finds the payload ending before the declared rows.
    let bytes = b"ply\nformat ascii 1.0\nelement vertex 3\n\
property float x\nend_header\n1.0\n";
    let err = validate_model(bytes, "ply").expect_err("ascii payload is cut short");
    assert_eq!(err.code(), "model_truncated", "{err}");
    assert!(err.detail().contains("ends before the next"), "{err}");
}

#[test]
fn ply_list_length_overflow_is_named_too_large() {
    // A uint32 count of 0xFFFFFFFF cannot fit in the remaining bytes.
    let mut bytes = Vec::from(
        &b"ply\nformat binary_little_endian 1.0\nelement vertex 1\n\
property list uint float v\nend_header\n"[..],
    );
    bytes.extend_from_slice(&u32::MAX.to_le_bytes());
    let err = validate_model(&bytes, "ply").expect_err("over-declared list length");
    assert_eq!(err.code(), "model_too_large", "{err}");
}

#[test]
fn ply_ascii_list_length_overflow_is_named_too_large() {
    let bytes = b"ply\nformat ascii 1.0\nelement vertex 1\n\
property list uchar int v\nend_header\n99999999\n";
    let err = validate_model(bytes, "ply").expect_err("over-declared ascii list");
    assert_eq!(err.code(), "model_too_large", "{err}");
}

#[test]
fn ply_big_endian_reject_names_the_encoding() {
    let bytes = b"ply\nformat binary_big_endian 1.0\nelement vertex 1\n\
property float x\nend_header\n";
    let err = validate_model(bytes, "ply").expect_err("big-endian is rejected");
    assert_eq!(err.code(), "model_header_invalid");
    assert!(err.detail().contains("binary_big_endian"), "{err}");
}
