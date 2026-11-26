//! `POST /v1/shader-validate` — headless shader compile-check hook
//! (TASK-shader-validate-hook).
//!
//! The validator is an opt-in external binary; the handler probes it per
//! request (one short process) so the answer always describes the binary that
//! would run. An absent binary is a named 501 carrying the probe status; there
//! is no silent skip. Shader text is staged in a unique temp directory for the
//! call and removed afterwards — honkbox never ships or executes shaders.

use std::path::PathBuf;
use std::time::Duration;

use honkbox_external_tools::ToolId;
use honkbox_external_tools::shader_validate::{self, SHADER_VALIDATOR_ENV};
use salvo::http::StatusCode;
use salvo::prelude::Response;
use serde::{Deserialize, Serialize};

use super::audio_multipart::{json_response, openai_error};

/// One bounded shader compile request. The shader is text, never a host path.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ShaderValidateRequest {
    /// `.gdshader` / GLSL source text.
    pub shader: String,
    /// Logical file name used in diagnostics (no path separators).
    pub filename: Option<String>,
}

/// One reported compile failure, named by the shader and (when known) line.
#[derive(Debug, Serialize)]
pub(crate) struct ShaderIssueDto {
    pub file: String,
    pub line: Option<u32>,
    pub message: String,
}

/// The validator's verdict plus the tool version that produced it.
#[derive(Debug, Serialize)]
pub(crate) struct ShaderValidateResult {
    pub valid: bool,
    pub tool: String,
    pub version: Option<String>,
    pub filename: String,
    pub issues: Vec<ShaderIssueDto>,
}

const VALIDATE_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_SHADER_BYTES: usize = 1024 * 1024;
const DEFAULT_FILENAME: &str = "shader.gdshader";

fn binary() -> PathBuf {
    super::middleware::env_var(SHADER_VALIDATOR_ENV)
        .map_or_else(shader_validate::binary, PathBuf::from)
}

fn unavailable(reason: &str) -> Response {
    openai_error(
        StatusCode::NOT_IMPLEMENTED,
        format!("shader validator unavailable: {reason}"),
        Some("shader_validator_unavailable"),
    )
}

fn invalid(reason: String) -> Response {
    openai_error(
        StatusCode::BAD_REQUEST,
        reason,
        Some("invalid_shader_validate_request"),
    )
}

/// Validate one shader before it ships in a bundle. The tool status is
/// checked first; a missing tool gets a named 501 even for a bad request.
#[utoipa::path(
    post,
    path = "/v1/shader-validate",
    request_body = serde_json::Value,
    responses(
        (status = 200, description = "Compile verdict with named issues", body = serde_json::Value),
        (status = 400, description = "Invalid shader request", body = honkbox_api_types::OpenAiError),
        (status = 500, description = "Staging or validator failure", body = honkbox_api_types::OpenAiError),
        (status = 501, description = "Validator absent or broken", body = honkbox_api_types::OpenAiError)
    )
)]
pub(crate) async fn post_shader_validate(body: Result<ShaderValidateRequest, String>) -> Response {
    let bin = binary();
    let tool = shader_validate::status(&bin, VALIDATE_TIMEOUT);
    if let Some(reason) = &tool.unavailable {
        return unavailable(&reason.to_string());
    }
    let req = match body {
        Ok(req) => req,
        Err(detail) => {
            return invalid(format!("invalid shader validate request: {detail}"));
        }
    };
    if req.shader.trim().is_empty() || req.shader.len() > MAX_SHADER_BYTES {
        return invalid(format!(
            "shader text must be non-empty and at most {MAX_SHADER_BYTES} bytes"
        ));
    }
    let filename = req
        .filename
        .as_deref()
        .unwrap_or(DEFAULT_FILENAME)
        .to_owned();
    if filename.len() > 128
        || filename.is_empty()
        || !filename
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
        || filename == "."
        || filename == ".."
    {
        return invalid("filename must be a plain file name without path separators".to_owned());
    }

    let dir = std::env::temp_dir().join(format!(
        "honkbox-shader-validate-{}-{}",
        std::process::id(),
        ulid::Ulid::new()
    ));
    let shader_path = dir.join(&filename);
    let shader = req.shader;
    let staged = tokio::task::spawn_blocking(move || {
        let result = match std::fs::create_dir_all(&dir)
            .and_then(|()| std::fs::write(&shader_path, shader))
        {
            Ok(()) => Ok(shader_validate::validate(
                &bin,
                &shader_path,
                VALIDATE_TIMEOUT,
            )),
            Err(err) => Err(err.to_string()),
        };
        let _ = std::fs::remove_dir_all(&dir);
        result
    })
    .await;
    let report = match staged {
        Ok(Ok(report)) => report,
        Ok(Err(io)) => {
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("cannot stage shader: {io}"),
                Some("shader_validate_stage_failed"),
            );
        }
        Err(join) => {
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("shader validation task failed: {join}"),
                Some("shader_validate_failed"),
            );
        }
    };
    match report {
        Ok(report) => {
            let valid = report.is_valid();
            // The validator may echo the staged host path; publish only the
            // logical name the caller supplied.
            let issues = report
                .issues
                .into_iter()
                .map(|issue| ShaderIssueDto {
                    file: filename.clone(),
                    line: issue.line,
                    message: issue.message,
                })
                .collect();
            json_response(
                StatusCode::OK,
                &ShaderValidateResult {
                    valid,
                    tool: ToolId::ShaderValidator.as_str().to_owned(),
                    version: tool.version,
                    filename,
                    issues,
                },
            )
        }
        Err(reason) => unavailable(&reason.to_string()),
    }
}

#[cfg(test)]
#[path = "shader_validate/tests.rs"]
mod tests;
