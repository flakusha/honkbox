//! Safety gates → audit trail (TASK-safety-audit-trail).
//!
//! The landed safety gates (minors prompt tripwire, NSFW score gate, face
//! consent) decide here and record the decision in the job's
//! `policy-decisions.jsonl` with the same fixed schema for allows and
//! denials. A refusal ALSO puts the trail on disk as a policy-only bundle,
//! names its reason to the caller, and pins the list / threshold version.
//! No prompt text is stored — only its sha256 and the matched rule.

use honkbox_api_types::NsfwAnnotation;
use salvo::http::StatusCode;
use salvo::prelude::Response;
use serde_json::json;

use super::AppConfig;
use super::nsfw::{JudgedRefusal, classify_for_image};
use super::openai_constraints::openai_error_response;
use crate::jobs::policy_decisions::{
    PolicyDecisionDraft, PolicyDecisionLog, UNADMITTED, sha256_hex, write_policy_only_bundle,
};

/// Version pin of the minors-facing phrase tripwire
/// (`images_inputs::MINORS_FACING_PHRASES`).
pub(super) const MINORS_LIST_VERSION: &str = "minors-facing-phrases-v1";

/// Put a refusal's trail on disk. Best-effort like every bundle write: a
/// missing data dir or a failed write is logged, never turned into a
/// different answer — the refusal itself already stands.
fn commit_denial(config: &AppConfig, log: &mut PolicyDecisionLog) {
    let Some(data_dir) = config.data_dir.clone() else {
        tracing::warn!(
            kind = "policy_decisions",
            "no data dir: refusal trail not persisted"
        );
        return;
    };
    let slug = config.sd_model.as_deref().unwrap_or_default();
    let backend = config.sd.backend_id();
    if let Err(err) = write_policy_only_bundle(&data_dir, slug, backend, log) {
        tracing::warn!(kind = "policy_decisions", error = %err, "cannot write policy-decision bundle");
    }
}

/// Evaluate the shared minors tripwire and record the decision (allow or
/// deny). `Err` carries the `(message, code)` the caller answers with.
pub(super) fn minors_decision(
    log: &mut PolicyDecisionLog,
    prompt: &str,
) -> Result<(), (String, &'static str)> {
    let mut draft = PolicyDecisionDraft::new("minors_prompt_gate", "allow", "prompt_clear");
    draft.list_version = Some(MINORS_LIST_VERSION.to_owned());
    draft.prompt_sha256 = Some(sha256_hex(prompt.as_bytes()));
    let Some(phrase) = super::images_inputs::minors_match(prompt) else {
        log.append(draft);
        return Ok(());
    };
    "deny".clone_into(&mut draft.action);
    "minors_facing_prompt_refused".clone_into(&mut draft.reason);
    draft.matched_rule = Some(phrase.to_owned());
    log.append(draft);
    Err((
        format!(
            "prompt refused: minors-facing content is not supported (tripwire list {MINORS_LIST_VERSION}: a blocklist, not a classifier)"
        ),
        "minors_facing_prompt_refused",
    ))
}

/// The response for a prompt refused before admission: the named reason
/// with the list version, and the denial trail persisted.
pub(super) fn minors_refusal(config: &AppConfig, prompt: &str) -> Response {
    let mut log = PolicyDecisionLog::new(UNADMITTED.to_owned());
    let (message, code) = minors_decision(&mut log, prompt)
        .expect_err("minors_refusal is only called for a refused prompt");
    commit_denial(config, &mut log);
    openai_error_response(StatusCode::BAD_REQUEST, message, Some(code))
}

/// Classify one rendered image and record the score decision (allow with
/// the score and threshold, or the named refusal). A refusal is persisted
/// before it is returned.
pub(super) fn nsfw_decision(
    config: &AppConfig,
    log: &mut PolicyDecisionLog,
    bytes: &[u8],
    extension: &str,
) -> Result<Vec<NsfwAnnotation>, (StatusCode, String, &'static str)> {
    let judged = classify_for_image(bytes, extension);
    let mut draft = PolicyDecisionDraft::new("nsfw_score_gate", "allow", "nsfw_allowed");
    draft.classifier = Some(format!("nsfw/{}", judged.gate.model_version));
    draft.threshold = Some(judged.gate.threshold);
    draft.policy = Some(judged.gate.policy.clone());
    draft.score = judged.gate.score;
    draft.capability_row = Some(json!({
        "available": judged.gate.available,
        "policy": judged.gate.policy.clone(),
        "threshold": judged.gate.threshold,
        "model_version": judged.gate.model_version,
    }));
    if judged.gate.score.is_none() {
        "nsfw_not_classified".clone_into(&mut draft.reason);
    }
    let Some(refusal) = judged.refusal else {
        log.append(draft);
        return Ok(judged.annotations);
    };
    "deny".clone_into(&mut draft.action);
    match &refusal {
        JudgedRefusal::Blocked => "nsfw_blocked".clone_into(&mut draft.reason),
        JudgedRefusal::Unavailable(_) => {
            "nsfw_classifier_unavailable".clone_into(&mut draft.reason);
            draft.score = None;
        }
    }
    log.append(draft);
    commit_denial(config, log);
    Err(refusal.response())
}

/// The face-path consent check. `None` = consent was asserted (recorded as
/// an allow and persisted); `Some(response)` = the named 403 with the
/// denial trail on disk.
pub(super) fn face_decision(config: &AppConfig, consent: bool) -> Option<Response> {
    let mut log = PolicyDecisionLog::new(UNADMITTED.to_owned());
    let mut draft = PolicyDecisionDraft::new("face_path", "allow", "face_consent_asserted");
    draft.consent_record = Some("request:consent".to_owned());
    if !consent {
        "deny".clone_into(&mut draft.action);
        "face_consent_required".clone_into(&mut draft.reason);
        draft.consent_record = None;
        log.append(draft);
        commit_denial(config, &mut log);
        return Some(openai_error_response(
            StatusCode::FORBIDDEN,
            "face detection requires an explicit per-subject consent assertion (consent: true); see GET /v1/capabilities recognition".to_owned(),
            Some("face_consent_required"),
        ));
    }
    log.append(draft);
    commit_denial(config, &mut log);
    None
}
