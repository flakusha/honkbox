//! Wire-contract tests for the `/v1/downloads` DTOs: the failure,
//! verification and refresh enums must keep their exact snake_case wire
//! strings, a legacy payload lacking the additive `DownloadState` fields
//! must still deserialize to the documented defaults, and every current
//! variant must round-trip. Each assertion pins a concrete JSON string so
//! a rename cannot pass silently.

use serde_json::json;

use crate::{
    DownloadDigestSource, DownloadFailureClass, DownloadProvider, DownloadRefreshOutcome,
    DownloadState, DownloadStatus, DownloadVerificationState,
};

#[test]
fn failure_class_wire_strings_are_pinned() {
    let cases: &[(DownloadFailureClass, &str)] = &[
        (DownloadFailureClass::ChecksumMismatch, "checksum_mismatch"),
        (DownloadFailureClass::DiskFull, "disk_full"),
        (DownloadFailureClass::NetworkTransient, "network_transient"),
        (DownloadFailureClass::Cancelled, "cancelled"),
        (
            DownloadFailureClass::ResumeNotPossible,
            "resume_not_possible",
        ),
        (DownloadFailureClass::TargetConflict, "target_conflict"),
        (DownloadFailureClass::AlreadyPresent, "already_present"),
        (DownloadFailureClass::InvalidRequest, "invalid_request"),
        (DownloadFailureClass::PolicyRefused, "policy_refused"),
        (DownloadFailureClass::Unknown, "unknown"),
    ];
    for (value, wire) in cases {
        let encoded = serde_json::to_string(value).expect("failure class serializes");
        assert_eq!(
            &encoded,
            &format!("\"{wire}\""),
            "serializing {value:?} changed its wire form"
        );
        let parsed: DownloadFailureClass =
            serde_json::from_str(&format!("\"{wire}\"")).expect("failure class deserializes");
        assert_eq!(&parsed, value, "parsing {wire} changed its meaning");
    }
}

#[test]
fn failure_class_unknown_wire_value_is_a_named_rejection() {
    // The taxonomy is closed (no `#[serde(other)]` fallback): an
    // unrecognized class must fail loudly, never map onto `Unknown`.
    let error = serde_json::from_str::<DownloadFailureClass>("\"alien_invaders\"")
        .expect_err("unknown failure class value must be rejected");
    assert!(error.is_data(), "{error}");
}

#[test]
fn verification_state_wire_strings_are_pinned() {
    let cases: &[(DownloadVerificationState, &str)] = &[
        (DownloadVerificationState::NotRequested, "not_requested"),
        (DownloadVerificationState::Pending, "pending"),
        (DownloadVerificationState::Verified, "verified"),
        (DownloadVerificationState::Failed, "failed"),
    ];
    for (value, wire) in cases {
        let encoded = serde_json::to_string(value).expect("verification state serializes");
        assert_eq!(
            &encoded,
            &format!("\"{wire}\""),
            "serializing {value:?} changed its wire form"
        );
        let parsed: DownloadVerificationState =
            serde_json::from_str(&format!("\"{wire}\"")).expect("verification state deserializes");
        assert_eq!(&parsed, value, "parsing {wire} changed its meaning");
    }
}

#[test]
fn refresh_outcome_wire_strings_are_pinned() {
    let cases: &[(DownloadRefreshOutcome, &str)] = &[
        (DownloadRefreshOutcome::NotApplicable, "not_applicable"),
        (DownloadRefreshOutcome::Queued, "queued"),
        (DownloadRefreshOutcome::Succeeded, "succeeded"),
        (DownloadRefreshOutcome::Failed, "failed"),
        (DownloadRefreshOutcome::Skipped, "skipped"),
    ];
    for (value, wire) in cases {
        let encoded = serde_json::to_string(value).expect("refresh outcome serializes");
        assert_eq!(
            &encoded,
            &format!("\"{wire}\""),
            "serializing {value:?} changed its wire form"
        );
        let parsed: DownloadRefreshOutcome =
            serde_json::from_str(&format!("\"{wire}\"")).expect("refresh outcome deserializes");
        assert_eq!(&parsed, value, "parsing {wire} changed its meaning");
    }
}

#[test]
fn digest_source_wire_strings_are_pinned() {
    let cases: &[(DownloadDigestSource, &str)] = &[
        (DownloadDigestSource::Request, "request"),
        (DownloadDigestSource::HfLfs, "hf_lfs"),
        (DownloadDigestSource::GithubRelease, "github_release"),
        (DownloadDigestSource::ModelScope, "model_scope"),
        (DownloadDigestSource::Both, "both"),
    ];
    for (value, wire) in cases {
        let encoded = serde_json::to_string(value).expect("digest source serializes");
        assert_eq!(
            &encoded,
            &format!("\"{wire}\""),
            "serializing {value:?} changed its wire form"
        );
        let parsed: DownloadDigestSource =
            serde_json::from_str(&format!("\"{wire}\"")).expect("digest source deserializes");
        assert_eq!(&parsed, value, "parsing {wire} changed its meaning");
    }
}

/// The minimal pre-enrichment payload shape: a client that recorded a
/// download before the additive fields shipped must still deserialize.
#[test]
fn legacy_payload_parses_with_documented_defaults() {
    let payload = json!({
        "id": "dl_legacy",
        "state": "failed",
        "bytes_done": 512,
        "source": "https://example.test/model.gguf",
        "resumable": false,
    });
    let parsed: DownloadState =
        serde_json::from_value(payload).expect("legacy payload still parses");
    let expected = DownloadState {
        id: "dl_legacy".to_owned(),
        state: DownloadStatus::Failed,
        bytes_done: 512,
        bytes_total: None,
        source: "https://example.test/model.gguf".to_owned(),
        target_path: None,
        error: None,
        resumable: false,
        already_present: false,
        provider: None,
        revision: None,
        failure_class: None,
        verification_state: None,
        digest_source: None,
        expected_sha256: None,
        resumable_reason: None,
        refresh_outcome: None,
        refresh_error: None,
        already_present_reason: None,
        auth_dropped: None,
    };
    assert_eq!(parsed, expected);
}

/// Re-serializing the legacy payload reproduces the exact legacy wire
/// bytes: `None` fields stay omitted, so nothing new leaks to old clients.
#[test]
fn legacy_state_reserializes_without_additive_fields() {
    let legacy = DownloadState {
        id: "dl_legacy".to_owned(),
        state: DownloadStatus::Done,
        bytes_done: 0,
        bytes_total: None,
        source: "https://example.test/asset.zip".to_owned(),
        target_path: Some("/models/asset/x.zip".to_owned()),
        error: None,
        resumable: true,
        already_present: false,
        provider: None,
        revision: None,
        failure_class: None,
        verification_state: None,
        digest_source: None,
        expected_sha256: None,
        resumable_reason: None,
        refresh_outcome: None,
        refresh_error: None,
        already_present_reason: None,
        auth_dropped: None,
    };
    let encoded = serde_json::to_string(&legacy).expect("state serializes");
    assert_eq!(
        encoded,
        r#"{"id":"dl_legacy","state":"done","bytes_done":0,"source":"https://example.test/asset.zip","target_path":"/models/asset/x.zip","resumable":true}"#
    );
}

/// A fully enriched state keeps the declared field order and the exact
/// `snake_case` strings for every populated optional field, and that same
/// string parses back to an equal value.
#[test]
fn enriched_state_round_trips_through_exact_wire_bytes() {
    let state = DownloadState {
        id: "dl_enriched".to_owned(),
        state: DownloadStatus::Failed,
        bytes_done: 1_048_576,
        bytes_total: Some(4_194_304),
        source: "https://example.test/model.gguf".to_owned(),
        target_path: Some("/models/llm/model.gguf".to_owned()),
        error: Some("no space left on device".to_owned()),
        resumable: false,
        already_present: false,
        provider: Some(DownloadProvider::GithubRelease),
        revision: Some("v1.2.3".to_owned()),
        failure_class: Some(DownloadFailureClass::DiskFull),
        verification_state: Some(DownloadVerificationState::Pending),
        digest_source: Some(DownloadDigestSource::Both),
        expected_sha256: Some(
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_owned(),
        ),
        resumable_reason: Some("no strong validator".to_owned()),
        refresh_outcome: Some(DownloadRefreshOutcome::Failed),
        refresh_error: Some("rescan refused".to_owned()),
        already_present_reason: None,
        auth_dropped: Some("cross_host_redirect".to_owned()),
    };
    let encoded = serde_json::to_string(&state).expect("state serializes");
    let expected = concat!(
        r#"{"id":"dl_enriched","state":"failed","bytes_done":1048576,"bytes_total":4194304,"#,
        r#""source":"https://example.test/model.gguf","target_path":"/models/llm/model.gguf","#,
        r#""error":"no space left on device","resumable":false,"provider":"github_release","#,
        r#""revision":"v1.2.3","failure_class":"disk_full","verification_state":"pending","#,
        r#""digest_source":"both","#,
        r#""expected_sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","#,
        r#""resumable_reason":"no strong validator","refresh_outcome":"failed","#,
        r#""refresh_error":"rescan refused","auth_dropped":"cross_host_redirect"}"#
    );
    assert_eq!(encoded, expected);
    let parsed: DownloadState = serde_json::from_str(&encoded).expect("enriched state parses back");
    assert_eq!(parsed, state);
}

/// `already_present` defaults to `false` on legacy payloads and serializes
/// only when set, and `done` remains the lowercase wire form.
#[test]
fn already_present_defaults_false_and_wire_stays_lowercase() {
    let payload = json!({
        "id": "dl_present",
        "state": "done",
        "bytes_done": 0,
        "source": "https://example.test/model.gguf",
        "resumable": false,
        "already_present": true,
        "already_present_reason": "digest verified",
        "failure_class": "already_present",
        "refresh_outcome": "skipped",
    });
    let parsed: DownloadState =
        serde_json::from_value(payload).expect("already-present payload parses");
    assert!(parsed.already_present);
    assert_eq!(
        parsed.already_present_reason.as_deref(),
        Some("digest verified")
    );
    assert_eq!(
        parsed.failure_class,
        Some(DownloadFailureClass::AlreadyPresent)
    );
    assert_eq!(
        parsed.refresh_outcome,
        Some(DownloadRefreshOutcome::Skipped)
    );
    let encoded = serde_json::to_string(&parsed).expect("state serializes");
    assert!(
        encoded.contains(r#""state":"done""#)
            && encoded.contains(r#""already_present":true"#)
            && encoded.contains(r#""failure_class":"already_present""#)
            && encoded.contains(r#""refresh_outcome":"skipped""#)
            && !encoded.contains("resumable_reason"),
        "{encoded}"
    );
}
