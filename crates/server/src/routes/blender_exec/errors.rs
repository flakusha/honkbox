use std::path::Path;

use honkbox_external_tools::{AssetError, AssetManifest};

use super::super::blender::JobPlan;

/// What one run produced.
#[allow(clippy::large_enum_variant)] // the manifest is the normal outcome
#[derive(Debug)]
pub(crate) enum Outcome {
    /// The recipe finished; the manifest describes what it wrote.
    Done(AssetManifest),
    /// The supervised process group was cancelled.
    Cancelled,
    /// The job failed; the message says why.
    Failed(String),
}
pub(super) fn asset_error_message(err: &AssetError) -> &'static str {
    match err {
        AssetError::NotInstalled => "blender is not installed",
        AssetError::InputMissing(_) => "the input mesh is missing",
        AssetError::InvalidJob(_) => "the blender job is invalid",
        AssetError::Timeout(_) => "the job exceeded its deadline",
        AssetError::Cancelled => "the job was cancelled",
        AssetError::Failed(_) => "the blender recipe failed",
        AssetError::NoResult(_) => "the blender recipe produced no usable result",
    }
}

/// Keep internal diagnostics in logs, never in the client-reachable
/// terminal record. The known roots are replaced by a visible placeholder
/// (never blanked: blanking can splice prefix-overlapping paths together
/// and merge unrelated words) before the record lands.
pub(super) fn public_error(error: &str, plan: &JobPlan, bundle: &Path) -> String {
    const DATA_DIR_PLACEHOLDER: &str = "<data-dir>";
    let mut public = error.to_owned();
    if let Some(data_dir) = bundle.parent().and_then(Path::parent) {
        public = public.replace(&data_dir.display().to_string(), DATA_DIR_PLACEHOLDER);
    }
    for path in [
        bundle.join(".staging"),
        bundle.to_path_buf(),
        plan.input.clone(),
    ] {
        let full = path.display().to_string();
        let leaf = path.file_name().unwrap_or_default().to_string_lossy();
        public = public
            .replace(&format!("{full}/"), "")
            .replace(&full, &leaf);
    }
    public
}
/// Preserve the recipe's named stage failure on a non-zero exit.
pub(super) fn structured_exit_outcome(
    result_path: &Path,
    code: i32,
    stderr: &str,
    truncated: bool,
) -> Outcome {
    if let Some(error) = honkbox_external_tools::structured_error(result_path) {
        return match error {
            AssetError::Cancelled => Outcome::Cancelled,
            AssetError::Failed(reason) => Outcome::Failed(reason),
            other => Outcome::Failed(other.to_string()),
        };
    }
    Outcome::Failed(format!(
        "blender exited with code {code}: {}{}",
        tail(stderr, 20),
        if truncated {
            " (the log was truncated)"
        } else {
            ""
        }
    ))
}

/// The last lines of Blender's own message.
fn tail(text: &str, lines: usize) -> String {
    let collected: Vec<&str> = text.lines().collect();
    let start = collected.len().saturating_sub(lines);
    collected[start..].join("\n")
}

/// Top-level recipe outputs that existed when a job failed. Internal
/// recipe files and staging temp files are never reported as artifacts.
#[allow(clippy::case_sensitive_file_extension_comparisons)] // `.part` temps are always lowercase
pub(super) fn partial_names(plan: &JobPlan, dir: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_file()))
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter(|name| {
            name.starts_with(&plan.prefix)
                && !name.ends_with(".part")
                && crate::routes::job_content::validate_content_name(name).is_ok()
        })
        .collect();
    names.sort();
    names.dedup();
    names.truncate(256);
    names
}
