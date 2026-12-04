//! `honkbox gguf-merge` (`TASK-split-gguf-group-merge`): offline delegation to
//! the vendored `llama-gguf-split --merge` binary, taking only the FIRST
//! split part's path. The merged file lands beside the parts and is re-probed
//! through the registry header reader (union tensor count). No HTTP surface.

use std::path::PathBuf;

use honkbox_registry::{SplitGgufError, probe_tensor_count};

/// Vendored `gguf-split` tool name (`--merge` mode).
const GGUF_SPLIT_BIN: &str = "llama-gguf-split";

/// `honkbox gguf-merge` flags: first split part in, optional tool override.
#[derive(Debug, clap::Args)]
pub(crate) struct GgufMergeArgs {
    /// First split part (`<stem>-00001-of-000NN.gguf`).
    first_part: PathBuf,
    /// Override the vendored tool path (default: `llama-gguf-split` on `PATH`).
    #[arg(long)]
    binary: Option<PathBuf>,
}

/// Summary line printed after a successful merge (stdout passthrough first).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub(crate) struct GgufMergeSummary {
    pub output: PathBuf,
    pub tensor_count: u64,
}

/// Build the delegation argument list: `--merge <first_part> <output>`.
#[must_use]
pub(crate) fn merge_tool_args(
    first_part: &std::path::Path,
    output: &std::path::Path,
) -> [std::ffi::OsString; 3] {
    [
        std::ffi::OsString::from("--merge"),
        first_part.as_os_str().to_owned(),
        output.as_os_str().to_owned(),
    ]
}

/// `honkbox gguf-merge`: delegate, then re-probe the merged file.
pub(crate) fn gguf_merge(args: GgufMergeArgs) -> Result<(), String> {
    gguf_merge_to(args, &mut std::io::stdout(), &mut std::io::stderr())
}

/// Testable core: tool output goes to `stdout`/`stderr`, the summary to `stdout`.
///
/// # Errors
/// Named error string when the part is not `-00001-of-`, the tool fails, or
/// the merged file does not re-probe as GGUF.
pub(crate) fn gguf_merge_to(
    args: GgufMergeArgs,
    stdout: &mut dyn std::io::Write,
    stderr: &mut dyn std::io::Write,
) -> Result<(), String> {
    let GgufMergeArgs { first_part, binary } = args;
    let output = honkbox_registry::merge_output_path(&first_part).map_err(|e| e.to_string())?;
    if !first_part.is_file() {
        return Err(format!(
            "first split part not found: {}",
            first_part.display()
        ));
    }
    let binary = binary.unwrap_or_else(|| PathBuf::from(GGUF_SPLIT_BIN));
    let tool_args = merge_tool_args(&first_part, &output);
    let outcome = std::process::Command::new(&binary)
        .args(&tool_args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .output()
        .map_err(|err| format!("cannot run {}: {err}", binary.display()))?;
    stdout
        .write_all(&outcome.stdout)
        .map_err(|err| format!("write stdout: {err}"))?;
    stderr
        .write_all(&outcome.stderr)
        .map_err(|err| format!("write stderr: {err}"))?;
    if !outcome.status.success() {
        return Err(format!(
            "{} exited with {}",
            binary.display(),
            outcome.status
        ));
    }
    let tensor_count = probe_tensor_count(&output)
        .ok_or_else(|| format!("merged file did not re-probe as GGUF: {}", output.display()))?;
    let summary = GgufMergeSummary {
        output: output.clone(),
        tensor_count,
    };
    let line = serde_json::to_string(&summary).map_err(|e| format!("serialize summary: {e}"))?;
    stdout
        .write_all(format!("{line}\n").as_bytes())
        .map_err(|err| format!("write stdout: {err}"))?;
    stdout
        .write_all(b"\n")
        .map_err(|err| format!("write stdout: {err}"))?;
    Ok(())
}

#[cfg(all(test, unix))]
#[path = "gguf_merge_cli/tests.rs"]
mod tests;
