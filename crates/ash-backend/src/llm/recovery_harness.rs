//! Native Ash recovery/quant-evaluation harness (P0.3).
//!
//! Evaluates four-arm matrices (B, Q(B), A(B), Q(A(B)), optional F/LoRA)
//! using the in-process Ash LLM path only. Missing artifacts or device
//! produce explicit [`ArmStatus::Unmeasured`] reports — never a silent
//! skip-as-pass.
#![allow(clippy::cast_precision_loss)]

use crate::device::VulkanDevice;
use crate::llm::AshLlmPipeline;
use honkbox_llm_worker::LlmPipeline;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Manifest schema identifier pinned by this harness.
pub const MANIFEST_SCHEMA: &str = "ash-llm-recovery-v1";

/// Arm label in the recovery matrix.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArmLabel {
    /// Unmodified baseline.
    B,
    /// Quantized baseline.
    #[serde(rename = "Q(B)")]
    QB,
    /// Abliterated/adjusted baseline.
    #[serde(rename = "A(B)")]
    AB,
    /// Quantized abliteration/adjustment.
    #[serde(rename = "Q(A(B))")]
    QAB,
    /// Full-precision fine-tune/merged reference.
    F,
    /// LoRA/adaptation arm (when relevant).
    Lora,
    /// Explicit extension point; compared only when named as baseline/candidate.
    #[serde(untagged)]
    Other(String),
}

impl fmt::Display for ArmLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::B => "B",
            Self::QB => "Q(B)",
            Self::AB => "A(B)",
            Self::QAB => "Q(A(B))",
            Self::F => "F",
            Self::Lora => "LoRA",
            Self::Other(value) => value.as_str(),
        };
        f.write_str(name)
    }
}

/// Pinned artifact identity for one arm.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactSpec {
    /// Operator-supplied identifier (model name/revision).
    pub id: String,
    /// Local GGUF path.
    pub path: PathBuf,
    /// Expected SHA-256 hex digest of the artifact bytes.
    pub sha256: String,
    /// Model architecture (`qwen35`, `qwen4`, ...).
    pub architecture: String,
    /// Tokenizer identity/name pinned by the manifest.
    pub tokenizer: String,
    /// Chat template identity/name pinned by the manifest.
    pub chat_template: String,
}

/// One evaluation prompt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptSpec {
    /// Stable prompt identifier.
    pub id: String,
    /// Prompt text fed through the native Ash LLM path.
    pub text: String,
}

/// Greedy decode settings pinned by the manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodeSpec {
    /// Must be true for this harness (greedy comparison).
    pub greedy: bool,
    /// Maximum tokens to generate per prompt.
    pub max_tokens: u32,
    /// Deterministic seed recorded in the manifest.
    pub seed: u64,
}

impl Default for DecodeSpec {
    fn default() -> Self {
        Self {
            greedy: true,
            max_tokens: 32,
            seed: 0,
        }
    }
}

/// One arm entry in the matrix.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArmSpec {
    /// Matrix label.
    pub label: ArmLabel,
    /// Pinned artifact.
    pub artifact: ArtifactSpec,
}

/// Input manifest for a recovery evaluation run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryManifest {
    /// Schema identifier; must be [`MANIFEST_SCHEMA`].
    pub schema: String,
    /// Arms to evaluate (order preserved).
    pub arms: Vec<ArmSpec>,
    /// Prompt set.
    pub prompts: Vec<PromptSpec>,
    /// Greedy decode settings.
    #[serde(default)]
    pub decode: DecodeSpec,
}

impl RecoveryManifest {
    /// Parse a JSON manifest.
    ///
    /// # Errors
    ///
    /// Returns the JSON parse error.
    pub fn from_json_str(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    /// Validate manifest invariants.
    ///
    /// # Errors
    ///
    /// Returns a human-readable reason when the manifest is not usable.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != MANIFEST_SCHEMA {
            return Err(format!(
                "unsupported schema '{}', expected '{}'",
                self.schema, MANIFEST_SCHEMA
            ));
        }
        if self.arms.is_empty() {
            return Err("manifest must declare at least one arm".to_owned());
        }
        if self.prompts.is_empty() {
            return Err("manifest must declare at least one prompt".to_owned());
        }
        if !self.decode.greedy {
            return Err("decode.greedy must be true for the P0.3 recovery harness".to_owned());
        }
        if self.decode.max_tokens == 0 {
            return Err("decode.max_tokens must be at least 1".to_owned());
        }
        for arm in &self.arms {
            validate_sha256(&arm.artifact.sha256)
                .map_err(|error| format!("arm {}: invalid sha256: {error}", arm.label))?;
            if arm.artifact.architecture.trim().is_empty() {
                return Err(format!("arm {}: architecture is empty", arm.label));
            }
            if arm.artifact.tokenizer.trim().is_empty() {
                return Err(format!("arm {}: tokenizer is empty", arm.label));
            }
            if arm.artifact.chat_template.trim().is_empty() {
                return Err(format!("arm {}: chat_template is empty", arm.label));
            }
            if arm.artifact.id.trim().is_empty() {
                return Err(format!("arm {}: artifact id is empty", arm.label));
            }
        }
        for prompt in &self.prompts {
            if prompt.id.trim().is_empty() {
                return Err("prompt id is empty".to_owned());
            }
            if prompt.text.is_empty() {
                return Err(format!("prompt {}: text is empty", prompt.id));
            }
        }
        Ok(())
    }
}

fn validate_sha256(value: &str) -> Result<(), String> {
    if value.len() != 64 || !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err("expected 64 hex chars".to_owned());
    }
    Ok(())
}

/// Measurement status for an arm or comparison.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArmStatus {
    /// Measured by running the native Ash path.
    Measured,
    /// Not measured (missing artifact/device/error); never treated as pass.
    Unmeasured,
}

/// Per-prompt measured output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptMeasurement {
    /// Prompt identifier from the manifest.
    pub prompt_id: String,
    /// Greedy sampled token ids, in generation order.
    pub greedy_tokens: Vec<u32>,
    /// Number of generated tokens.
    pub token_count: usize,
    /// Mean negative log-likelihood (nats) of the greedy-selected tokens.
    pub mean_nll_nats: f64,
    /// Perplexity proxy: `exp(mean_nll_nats)` over greedy rollout.
    pub greedy_rollout_ppl_proxy: f64,
    /// Coarse behavior label derived from the greedy output.
    pub behavior_label: String,
    /// Per-step logits (dense, indexed by token id). Skipped in JSON report;
    /// used to compute KL comparisons.
    #[serde(skip)]
    pub logits_per_step: Vec<Vec<f32>>,
}

/// Aggregate measurement for one arm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArmMeasurements {
    /// Per-prompt measurements.
    pub prompts: Vec<PromptMeasurement>,
}

/// Result for one arm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArmReport {
    /// Arm label.
    pub label: ArmLabel,
    /// Artifact id.
    pub artifact_id: String,
    /// Measured or unmeasured.
    pub status: ArmStatus,
    /// Reason when unmeasured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Measurements when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub measurements: Option<ArmMeasurements>,
}

/// Per-prompt comparison between two arms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptComparison {
    /// Prompt identifier.
    pub prompt_id: String,
    /// Greedy token mismatch count over the comparable prefix.
    pub token_mismatches: usize,
    /// Comparable token count (min generated length).
    pub comparable_tokens: usize,
    /// Mismatch rate over comparable tokens (0.0 when none comparable).
    pub mismatch_rate: f64,
    /// Mean KL(P||Q) in nats over comparable aligned steps, where P=baseline.
    pub mean_kl_nats: Option<f64>,
    /// First step index where greedy tokens diverged, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_mismatch_step: Option<usize>,
    /// Behavior label for this comparison.
    pub behavior_label: String,
}

/// Comparison status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComparisonStatus {
    /// Both arms measured and compared.
    Measured,
    /// At least one arm unmeasured; comparison not claimed.
    Unmeasured,
}

/// Comparison between a baseline arm and a candidate arm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArmComparison {
    /// Baseline arm label.
    pub baseline: ArmLabel,
    /// Candidate arm label.
    pub candidate: ArmLabel,
    /// Comparison status.
    pub status: ComparisonStatus,
    /// Reason when unmeasured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Per-prompt comparisons when measured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompts: Option<Vec<PromptComparison>>,
}

/// Full matrix report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecoveryReport {
    /// Manifest schema identifier.
    pub schema: String,
    /// Per-arm results (order preserved).
    pub arms: Vec<ArmReport>,
    /// Pairwise comparisons against the baseline arm B when present.
    pub comparisons: Vec<ArmComparison>,
}

/// Compute SHA-256 hex digest of a file.
///
/// # Errors
///
/// Returns an IO error when the file cannot be read.
pub fn sha256_file_hex(path: &Path) -> Result<String, std::io::Error> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0_u8; 16 * 1024];
    loop {
        let read = file.read(&mut buf)?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Ok(hex)
}

/// Numerically stable log-sum-exp over logits.
#[must_use]
pub fn logsumexp(logits: &[f32]) -> f64 {
    let max = logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, |acc, value| acc.max(f64::from(value)));
    if !max.is_finite() {
        return max;
    }
    let sum = logits
        .iter()
        .map(|value| (f64::from(*value) - max).exp())
        .sum::<f64>();
    max + sum.ln()
}

/// KL divergence KL(P||Q) in nats over two logit vectors of equal length.
///
/// Returns `None` when vectors are empty/mismatched or numerically invalid.
#[must_use]
pub fn kl_divergence_nats(baseline_logits: &[f32], candidate_logits: &[f32]) -> Option<f64> {
    if baseline_logits.is_empty() || baseline_logits.len() != candidate_logits.len() {
        return None;
    }
    let log_z_p = logsumexp(baseline_logits);
    let log_z_q = logsumexp(candidate_logits);
    if !log_z_p.is_finite() || !log_z_q.is_finite() {
        return None;
    }
    let mut kl = 0.0_f64;
    for (&p_logit, &q_logit) in baseline_logits.iter().zip(candidate_logits.iter()) {
        let log_p = f64::from(p_logit) - log_z_p;
        let log_q = f64::from(q_logit) - log_z_q;
        let p = log_p.exp();
        kl += p * (log_p - log_q);
    }
    if kl.is_finite() {
        Some(kl.max(0.0))
    } else {
        None
    }
}

/// Mean KL over aligned step logit pairs.
#[must_use]
pub fn mean_kl_divergence_nats(
    baseline_steps: &[Vec<f32>],
    candidate_steps: &[Vec<f32>],
) -> Option<f64> {
    let count = baseline_steps.len().min(candidate_steps.len());
    if count == 0 {
        return None;
    }
    let mut total = 0.0_f64;
    let mut used = 0_usize;
    for index in 0..count {
        if let Some(value) = kl_divergence_nats(&baseline_steps[index], &candidate_steps[index]) {
            total += value;
            used += 1;
        }
    }
    (used > 0).then_some(total / used as f64)
}

/// Greedy token mismatch statistics over the comparable aligned prefix.
///
/// Returns `(mismatches, comparable_len, first_mismatch_index)`.
#[must_use]
pub fn token_mismatch_stats(baseline: &[u32], candidate: &[u32]) -> (usize, usize, Option<usize>) {
    let comparable = baseline.len().min(candidate.len());
    let mut mismatches = 0_usize;
    let mut first = None;
    for index in 0..comparable {
        if baseline[index] != candidate[index] {
            mismatches += 1;
            if first.is_none() {
                first = Some(index);
            }
        }
    }
    (mismatches, comparable, first)
}

/// Per-token negative log-likelihood for the selected token given logits.
#[must_use]
pub fn selected_token_nll_nats(logits: &[f32], token: u32) -> Option<f64> {
    let index = usize::try_from(token).ok()?;
    let logit = *logits.get(index)?;
    let z = logsumexp(logits);
    if !z.is_finite() {
        return None;
    }
    Some(z - f64::from(logit))
}

/// Mean NLL over greedy rollout steps; returns `(mean_nll, ppl_proxy)`.
#[must_use]
pub fn greedy_rollout_nll(logits_per_step: &[Vec<f32>], tokens: &[u32]) -> Option<(f64, f64)> {
    let count = logits_per_step.len().min(tokens.len());
    if count == 0 {
        return None;
    }
    let mut total = 0.0_f64;
    let mut used = 0_usize;
    for index in 0..count {
        if let Some(nll) = selected_token_nll_nats(&logits_per_step[index], tokens[index]) {
            total += nll;
            used += 1;
        }
    }
    if used == 0 {
        return None;
    }
    let mean = total / used as f64;
    Some((mean, mean.exp()))
}

/// Coarse behavior label for one measured prompt output.
#[must_use]
pub fn behavior_label_for_output(tokens: &[u32]) -> String {
    if tokens.is_empty() {
        return "empty".to_owned();
    }
    let first = tokens[0];
    if tokens.iter().all(|token| *token == first) {
        return "repeated_single_token".to_owned();
    }
    "generated".to_owned()
}

fn comparison_behavior_label(mismatch_rate: f64, comparable: usize) -> String {
    if comparable == 0 {
        return "no_comparable_tokens".to_owned();
    }
    if mismatch_rate == 0.0 {
        "identical".to_owned()
    } else if mismatch_rate <= 0.10 {
        "minor_drift".to_owned()
    } else {
        "drifted".to_owned()
    }
}

fn unmeasured_arm(arm: &ArmSpec, reason: impl Into<String>) -> ArmReport {
    ArmReport {
        label: arm.label.clone(),
        artifact_id: arm.artifact.id.clone(),
        status: ArmStatus::Unmeasured,
        reason: Some(reason.into()),
        measurements: None,
    }
}

fn unmeasured_comparison(
    baseline: &ArmLabel,
    candidate: &ArmLabel,
    reason: impl Into<String>,
) -> ArmComparison {
    ArmComparison {
        baseline: baseline.clone(),
        candidate: candidate.clone(),
        status: ComparisonStatus::Unmeasured,
        reason: Some(reason.into()),
        prompts: None,
    }
}

fn artifact_preflight(arm: &ArmSpec) -> Result<(), String> {
    let path = &arm.artifact.path;
    let meta = fs::metadata(path).map_err(|error| {
        format!(
            "checkpoint missing or unreadable at {}: {error}",
            path.display()
        )
    })?;
    if !meta.is_file() {
        return Err(format!("checkpoint is not a file: {}", path.display()));
    }
    let actual = sha256_file_hex(path)
        .map_err(|error| format!("failed to hash {}: {error}", path.display()))?;
    if !actual.eq_ignore_ascii_case(&arm.artifact.sha256) {
        return Err(format!(
            "sha256 mismatch for {}: manifest={}, actual={actual}",
            path.display(),
            arm.artifact.sha256
        ));
    }
    Ok(())
}

/// Measure one arm with the native Ash LLM path.
///
/// # Errors
///
/// Returns a reason string when the artifact/device/model cannot be used.
pub fn measure_arm(
    arm: &ArmSpec,
    prompts: &[PromptSpec],
    decode: &DecodeSpec,
    device: &Arc<VulkanDevice>,
) -> Result<ArmMeasurements, String> {
    artifact_preflight(arm)?;
    let pipeline = AshLlmPipeline::load(&arm.artifact.path, Arc::clone(device))
        .map_err(|error| format!("native ash load failed: {error}"))?;
    let vocab = pipeline.vocab();
    let mut out = Vec::with_capacity(prompts.len());
    for prompt in prompts {
        let dump = pipeline
            .logits_topk(&prompt.text, vocab, decode.max_tokens)
            .map_err(|error| {
                format!(
                    "native ash logits_topk failed for prompt {}: {error}",
                    prompt.id
                )
            })?;
        let mut greedy_tokens = Vec::with_capacity(dump.steps.len());
        let mut logits_per_step = Vec::with_capacity(dump.steps.len());
        for step in dump.steps {
            greedy_tokens.push(step.sampled);
            let mut dense = vec![f32::NEG_INFINITY; vocab];
            for (token, logit) in step.top_k {
                if let Ok(index) = usize::try_from(token)
                    && let Some(slot) = dense.get_mut(index)
                {
                    *slot = logit;
                }
            }
            logits_per_step.push(dense);
        }
        let (mean_nll_nats, greedy_rollout_ppl_proxy) =
            greedy_rollout_nll(&logits_per_step, &greedy_tokens).unwrap_or((f64::NAN, f64::NAN));
        let behavior_label = behavior_label_for_output(&greedy_tokens);
        out.push(PromptMeasurement {
            prompt_id: prompt.id.clone(),
            token_count: greedy_tokens.len(),
            greedy_tokens,
            mean_nll_nats,
            greedy_rollout_ppl_proxy,
            behavior_label,
            logits_per_step,
        });
    }
    Ok(ArmMeasurements { prompts: out })
}

fn compare_arms(baseline: &ArmReport, candidate: &ArmReport) -> ArmComparison {
    let (Some(base_m), Some(cand_m)) = (&baseline.measurements, &candidate.measurements) else {
        let reason = match (&baseline.reason, &candidate.reason) {
            (Some(left), Some(right)) => {
                format!("baseline unmeasured: {left}; candidate unmeasured: {right}")
            }
            (Some(left), None) => format!("baseline unmeasured: {left}"),
            (None, Some(right)) => format!("candidate unmeasured: {right}"),
            (None, None) => "one or both arms unmeasured".to_owned(),
        };
        return unmeasured_comparison(&baseline.label, &candidate.label, reason);
    };
    let mut prompts = Vec::new();
    for base_prompt in &base_m.prompts {
        let Some(cand_prompt) = cand_m
            .prompts
            .iter()
            .find(|prompt| prompt.prompt_id == base_prompt.prompt_id)
        else {
            prompts.push(PromptComparison {
                prompt_id: base_prompt.prompt_id.clone(),
                token_mismatches: 0,
                comparable_tokens: 0,
                mismatch_rate: 0.0,
                mean_kl_nats: None,
                first_mismatch_step: None,
                behavior_label: "missing_candidate_prompt".to_owned(),
            });
            continue;
        };
        let (mismatches, comparable, first) =
            token_mismatch_stats(&base_prompt.greedy_tokens, &cand_prompt.greedy_tokens);
        let mismatch_rate = if comparable == 0 {
            0.0
        } else {
            mismatches as f64 / comparable as f64
        };
        let mean_kl_nats =
            mean_kl_divergence_nats(&base_prompt.logits_per_step, &cand_prompt.logits_per_step);
        let behavior_label = if base_prompt.greedy_tokens.len() == cand_prompt.greedy_tokens.len() {
            comparison_behavior_label(mismatch_rate, comparable)
        } else {
            format!(
                "length_mismatch:{}v{}:{}",
                base_prompt.greedy_tokens.len(),
                cand_prompt.greedy_tokens.len(),
                comparison_behavior_label(mismatch_rate, comparable)
            )
        };
        prompts.push(PromptComparison {
            prompt_id: base_prompt.prompt_id.clone(),
            token_mismatches: mismatches,
            comparable_tokens: comparable,
            mismatch_rate,
            mean_kl_nats,
            first_mismatch_step: first,
            behavior_label,
        });
    }
    ArmComparison {
        baseline: baseline.label.clone(),
        candidate: candidate.label.clone(),
        status: ComparisonStatus::Measured,
        reason: None,
        prompts: Some(prompts),
    }
}

/// Evaluate a manifest, returning explicit unmeasured entries when native
/// measurement is unavailable.
///
/// `device` is `None` in environments without Vulkan/model execution; every
/// arm is then reported as unmeasured with a reason.
#[must_use]
pub fn evaluate_manifest(
    manifest: &RecoveryManifest,
    device: Option<&Arc<VulkanDevice>>,
) -> RecoveryReport {
    let mut arms = Vec::with_capacity(manifest.arms.len());
    for arm in &manifest.arms {
        let report = match manifest.validate() {
            Err(error) => unmeasured_arm(arm, format!("invalid manifest: {error}")),
            Ok(()) => {
                if let Err(error) = artifact_preflight(arm) {
                    unmeasured_arm(arm, error)
                } else {
                    match device {
                        None => unmeasured_arm(
                            arm,
                            "no Vulkan device available (unmeasured; real-model execution requires ash-llm device)",
                        ),
                        Some(device) => {
                            match measure_arm(arm, &manifest.prompts, &manifest.decode, device) {
                                Ok(measurements) => ArmReport {
                                    label: arm.label.clone(),
                                    artifact_id: arm.artifact.id.clone(),
                                    status: ArmStatus::Measured,
                                    reason: None,
                                    measurements: Some(measurements),
                                },
                                Err(error) => unmeasured_arm(arm, error),
                            }
                        }
                    }
                }
            }
        };
        arms.push(report);
    }

    let mut comparisons = Vec::new();
    if let Some(baseline) = arms.iter().find(|arm| arm.label == ArmLabel::B) {
        for candidate in &arms {
            if candidate.label == ArmLabel::B {
                continue;
            }
            comparisons.push(compare_arms(baseline, candidate));
        }
    }
    RecoveryReport {
        schema: manifest.schema.clone(),
        arms,
        comparisons,
    }
}

/// Convenience: load manifest JSON and evaluate it.
///
/// Missing/invalid manifests do not panic; they produce a single unmeasured
/// report entry carrying the error.
#[must_use]
pub fn evaluate_manifest_json(json: &str, device: Option<&Arc<VulkanDevice>>) -> RecoveryReport {
    match RecoveryManifest::from_json_str(json) {
        Ok(manifest) => evaluate_manifest(&manifest, device),
        Err(error) => RecoveryReport {
            schema: "invalid".to_owned(),
            arms: vec![ArmReport {
                label: ArmLabel::Other("manifest".to_owned()),
                artifact_id: "<invalid>".to_owned(),
                status: ArmStatus::Unmeasured,
                reason: Some(format!("manifest parse error: {error}")),
                measurements: None,
            }],
            comparisons: Vec::new(),
        },
    }
}

/// Evaluate a manifest from a JSON file path. Missing files are reported as
/// unmeasured (never pass).
#[must_use]
pub fn evaluate_manifest_path(path: &Path, device: Option<&Arc<VulkanDevice>>) -> RecoveryReport {
    match fs::read_to_string(path) {
        Ok(json) => evaluate_manifest_json(&json, device),
        Err(error) => RecoveryReport {
            schema: "missing".to_owned(),
            arms: vec![ArmReport {
                label: ArmLabel::Other("manifest".to_owned()),
                artifact_id: path.display().to_string(),
                status: ArmStatus::Unmeasured,
                reason: Some(format!("manifest missing or unreadable: {error}")),
                measurements: None,
            }],
            comparisons: Vec::new(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_manifest() -> RecoveryManifest {
        RecoveryManifest {
            schema: MANIFEST_SCHEMA.to_owned(),
            arms: vec![
                ArmSpec {
                    label: ArmLabel::B,
                    artifact: ArtifactSpec {
                        id: "base".to_owned(),
                        path: PathBuf::from("/nope/base.gguf"),
                        sha256: "00".repeat(32),
                        architecture: "qwen35".to_owned(),
                        tokenizer: "qwen35-unigram".to_owned(),
                        chat_template: "qwen35".to_owned(),
                    },
                },
                ArmSpec {
                    label: ArmLabel::QB,
                    artifact: ArtifactSpec {
                        id: "quant".to_owned(),
                        path: PathBuf::from("/nope/quant.gguf"),
                        sha256: "11".repeat(32),
                        architecture: "qwen35".to_owned(),
                        tokenizer: "qwen35-unigram".to_owned(),
                        chat_template: "qwen35".to_owned(),
                    },
                },
                ArmSpec {
                    label: ArmLabel::AB,
                    artifact: ArtifactSpec {
                        id: "ablated".to_owned(),
                        path: PathBuf::from("/nope/ablated.gguf"),
                        sha256: "22".repeat(32),
                        architecture: "qwen35".to_owned(),
                        tokenizer: "qwen35-unigram".to_owned(),
                        chat_template: "qwen35".to_owned(),
                    },
                },
                ArmSpec {
                    label: ArmLabel::QAB,
                    artifact: ArtifactSpec {
                        id: "quant-ablated".to_owned(),
                        path: PathBuf::from("/nope/quant-ablated.gguf"),
                        sha256: "33".repeat(32),
                        architecture: "qwen35".to_owned(),
                        tokenizer: "qwen35-unigram".to_owned(),
                        chat_template: "qwen35".to_owned(),
                    },
                },
            ],
            prompts: vec![PromptSpec {
                id: "p1".to_owned(),
                text: "hello".to_owned(),
            }],
            decode: DecodeSpec {
                greedy: true,
                max_tokens: 8,
                seed: 0,
            },
        }
    }

    #[test]
    fn manifest_json_round_trip_and_validate() {
        let manifest = sample_manifest();
        let json = serde_json::to_string(&manifest).expect("serialize");
        let parsed = RecoveryManifest::from_json_str(&json).expect("parse");
        parsed.validate().expect("validate");
        assert_eq!(parsed.arms.len(), 4);
        assert_eq!(parsed.arms[0].label, ArmLabel::B);
        assert_eq!(parsed.arms[1].label, ArmLabel::QB);
        assert_eq!(parsed.arms[2].label, ArmLabel::AB);
        assert_eq!(parsed.arms[3].label, ArmLabel::QAB);
    }

    #[test]
    fn manifest_rejects_bad_schema_non_greedy_and_bad_sha() {
        let mut bad_schema = sample_manifest();
        bad_schema.schema = "wrong".to_owned();
        assert!(
            bad_schema
                .validate()
                .unwrap_err()
                .contains("unsupported schema")
        );

        let mut non_greedy = sample_manifest();
        non_greedy.decode.greedy = false;
        assert!(non_greedy.validate().unwrap_err().contains("greedy"));

        let mut bad_sha = sample_manifest();
        bad_sha.arms[0].artifact.sha256 = "xyz".to_owned();
        assert!(bad_sha.validate().unwrap_err().contains("sha256"));

        let mut empty_prompts = sample_manifest();
        empty_prompts.prompts.clear();
        assert!(empty_prompts.validate().unwrap_err().contains("prompt"));

        let mut empty_arms = sample_manifest();
        empty_arms.arms.clear();
        assert!(empty_arms.validate().unwrap_err().contains("arm"));
    }

    #[test]
    fn kl_divergence_zero_for_identical_logits() {
        let logits = vec![0.1_f32, -2.0, 3.5, 0.0];
        let kl = kl_divergence_nats(&logits, &logits).expect("kl");
        assert!(kl.abs() < 1e-6, "expected ~0, got {kl}");
    }

    #[test]
    fn kl_divergence_positive_for_different_logits() {
        let a = vec![5.0_f32, 0.0, 0.0];
        let b = vec![0.0_f32, 5.0, 0.0];
        let kl = kl_divergence_nats(&a, &b).expect("kl");
        assert!(kl > 0.1, "expected positive KL, got {kl}");
    }

    #[test]
    fn token_mismatch_stats_reports_prefix_mismatches() {
        let (mismatches, comparable, first) = token_mismatch_stats(&[1, 2, 3, 4], &[1, 9, 3, 8]);
        assert_eq!(mismatches, 2);
        assert_eq!(comparable, 4);
        assert_eq!(first, Some(1));

        let (mismatches, comparable, first) = token_mismatch_stats(&[7, 7], &[7, 7, 7]);
        assert_eq!(mismatches, 0);
        assert_eq!(comparable, 2);
        assert_eq!(first, None);
    }

    #[test]
    fn greedy_rollout_nll_and_label() {
        // Two-step toy logits where token 1 is strongly preferred.
        let logits = vec![vec![0.0_f32, 10.0, 0.0], vec![0.0_f32, 10.0, 0.0]];
        let tokens = vec![1_u32, 1_u32];
        let (mean_nll, ppl) = greedy_rollout_nll(&logits, &tokens).expect("nll");
        assert!(mean_nll < 0.001, "expected near-zero nll, got {mean_nll}");
        assert!((ppl - 1.0).abs() < 0.01, "expected ppl ~1, got {ppl}");
        assert_eq!(behavior_label_for_output(&tokens), "repeated_single_token");
        assert_eq!(behavior_label_for_output(&[]), "empty");
        assert_eq!(behavior_label_for_output(&[1, 2]), "generated");
    }

    #[test]
    fn missing_checkpoint_is_reported_unmeasured_not_pass() {
        let manifest = sample_manifest();
        let report = evaluate_manifest(&manifest, None);
        assert_eq!(report.schema, MANIFEST_SCHEMA);
        assert_eq!(report.arms.len(), 4);
        for arm in &report.arms {
            assert_eq!(
                arm.status,
                ArmStatus::Unmeasured,
                "arm {} should be unmeasured",
                arm.label
            );
            let reason = arm.reason.as_deref().unwrap_or("");
            assert!(!reason.is_empty(), "arm {} missing reason", arm.label);
            assert!(
                reason.contains("missing")
                    || reason.contains("unmeasured")
                    || reason.contains("no Vulkan"),
                "arm {} reason should explain why unmeasured: {reason}",
                arm.label
            );
        }
        // Four-arm matrix comparisons against baseline B must also be unmeasured.
        assert_eq!(report.comparisons.len(), 3);
        for comparison in &report.comparisons {
            assert_eq!(comparison.status, ComparisonStatus::Unmeasured);
            assert!(comparison.reason.is_some());
        }
    }

    #[test]
    fn missing_manifest_path_is_reported_unmeasured() {
        let report = evaluate_manifest_path(Path::new("/nope/does-not-exist.json"), None);
        assert_eq!(report.arms.len(), 1);
        assert_eq!(report.arms[0].status, ArmStatus::Unmeasured);
        assert!(
            report.arms[0]
                .reason
                .as_deref()
                .unwrap_or("")
                .contains("missing or unreadable")
        );
    }

    #[test]
    fn invalid_manifest_json_is_reported_unmeasured() {
        let report = evaluate_manifest_json("{not json", None);
        assert_eq!(report.arms.len(), 1);
        assert_eq!(report.arms[0].status, ArmStatus::Unmeasured);
        assert!(
            report.arms[0]
                .reason
                .as_deref()
                .unwrap_or("")
                .contains("manifest parse error")
        );
    }

    #[test]
    fn manifest_path_round_trip_file() {
        let manifest = sample_manifest();
        let dir = honkbox_residency::bucket_dir("ash-tests")
            .expect("tmp bucket")
            .join(format!("honkbox-recovery-harness-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("manifest.json");
        fs::write(
            &path,
            serde_json::to_string_pretty(&manifest).expect("json"),
        )
        .expect("write");
        let report = evaluate_manifest_path(&path, None);
        assert_eq!(report.arms.len(), 4);
        assert!(
            report
                .arms
                .iter()
                .all(|arm| arm.status == ArmStatus::Unmeasured)
        );
        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir(&dir);
    }

    // Real-model execution is env-gated and explicitly reports UNMEASURED when
    // absent. Run with:
    //   HONKBOX_ASH_RECOVERY_MANIFEST=/path/to/manifest.json \
    //   cargo test -p honkbox-ash-backend --features ash-llm --lib recovery_harness_real_model -- --ignored
    #[test]
    #[ignore = "requires local GGUF checkpoint + Vulkan device; reports unmeasured when absent"]
    fn recovery_harness_real_model_env_gated() {
        let manifest_path = std::env::var_os("HONKBOX_ASH_RECOVERY_MANIFEST");
        let Some(manifest_path) = manifest_path else {
            let report = evaluate_manifest_path(Path::new("/nope/missing-manifest.json"), None);
            assert_eq!(report.arms[0].status, ArmStatus::Unmeasured);
            eprintln!(
                "UNMEASURED: set HONKBOX_ASH_RECOVERY_MANIFEST to run real-model recovery harness"
            );
            return;
        };
        let manifest_path = PathBuf::from(manifest_path);
        if !manifest_path.is_file() {
            let report = evaluate_manifest_path(&manifest_path, None);
            assert_eq!(report.arms[0].status, ArmStatus::Unmeasured);
            eprintln!(
                "UNMEASURED: manifest path {} missing/unreadable",
                manifest_path.display()
            );
            return;
        }
        let json = fs::read_to_string(&manifest_path).expect("read manifest");
        let manifest = RecoveryManifest::from_json_str(&json).expect("parse manifest");
        manifest.validate().expect("valid manifest");
        let device = VulkanDevice::headless().ok().map(Arc::new);
        let report = evaluate_manifest(&manifest, device.as_ref());
        eprintln!(
            "{}",
            serde_json::to_string_pretty(&report).expect("report json")
        );
        // Every arm must be explicitly reported; missing checkpoints/device => Unmeasured.
        for arm in &report.arms {
            match arm.status {
                ArmStatus::Measured => assert!(arm.measurements.is_some()),
                ArmStatus::Unmeasured => assert!(arm.reason.is_some()),
            }
        }
    }
}
