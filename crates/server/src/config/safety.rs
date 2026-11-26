use std::path::PathBuf;

use super::file::FileNsfw;
use super::util::expand_home;

/// Resolved `[safety.nsfw]` gate. Facts only — no model is loaded here.
#[derive(Debug, Clone, PartialEq)]
pub struct NsfwConfig {
    pub enabled: bool,
    pub policy: String,
    pub model_version: String,
    pub threshold: f64,
    /// Optional explicit classifier binary path; `None` uses discovery.
    pub classifier_bin: Option<PathBuf>,
}

impl Default for NsfwConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            policy: "flag".to_owned(),
            model_version: "stub-nsfw-v1".to_owned(),
            threshold: 0.8,
            classifier_bin: None,
        }
    }
}

/// Validate `[safety.nsfw] policy`: `flag`, `block` or `off`. Pure; a typo
/// must be a loud config error, never a silently disabled gate.
pub(super) fn parse_nsfw_policy(raw: &str, where_: &str) -> Result<String, String> {
    let policy = raw.trim();
    match policy {
        "flag" | "block" | "off" => Ok(policy.to_owned()),
        _ => Err(format!(
            "{where_}: [safety.nsfw] policy must be flag|block|off, got {policy:?}"
        )),
    }
}

/// Validate `[safety.nsfw] threshold`: a finite probability in `0..=1`. Pure.
pub(super) fn parse_nsfw_threshold(raw: f64, where_: &str) -> Result<f64, String> {
    if raw.is_finite() && (0.0..=1.0).contains(&raw) {
        Ok(raw)
    } else {
        Err(format!(
            "{where_}: [safety.nsfw] threshold must be between 0 and 1, got {raw}"
        ))
    }
}

/// Resolve `[safety.nsfw]` from the file stage. Pure.
pub(super) fn resolve_nsfw(file: &FileNsfw, where_: &str) -> Result<NsfwConfig, String> {
    let mut out = NsfwConfig::default();
    if let Some(enabled) = file.enabled {
        out.enabled = enabled;
    }
    if let Some(policy) = &file.policy {
        out.policy = parse_nsfw_policy(policy, where_)?;
    }
    if let Some(version) = &file.model_version {
        let version = version.trim();
        if version.is_empty() {
            return Err(format!(
                "{where_}: [safety.nsfw] model_version must not be empty"
            ));
        }
        version.clone_into(&mut out.model_version);
    }
    if let Some(threshold) = file.threshold {
        out.threshold = parse_nsfw_threshold(threshold, where_)?;
    }
    out.classifier_bin = match file.classifier_bin.as_deref() {
        Some(raw) if !raw.trim().is_empty() => Some(expand_home(raw.trim())),
        Some(_) => {
            return Err(format!(
                "{where_}: [safety.nsfw] classifier_bin must be a path"
            ));
        }
        None => None,
    };
    Ok(out)
}
