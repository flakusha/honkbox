//! `llama-server` attach probe (TASK-llama-server-attach).
//!
//! Discovers a user-installed `llama-server` on `PATH` (or at the path named by
//! `HONKBOX_LLAMA_SERVER`) and, when an endpoint is configured, proves an
//! `OpenAI`-compatible server is actually answering there. Nothing here starts,
//! stops, or restarts a process: the operator owns the app's lifecycle in this
//! slice. A passing version probe alone claims no serving capability.
//!
//! The endpoint probe uses the registry's shared async client, so it can run
//! alongside the other startup probes without blocking a runtime worker.

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::{Capability, Status, ToolId, Unavailable, probe_version};

/// Environment variable naming the operator's binary (an absolute path or a
/// name resolved on `PATH`).
pub const LLAMA_SERVER_ENV: &str = "HONKBOX_LLAMA_SERVER";

/// Binary used when [`LLAMA_SERVER_ENV`] is unset.
pub const DEFAULT_LLAMA_SERVER: &str = "llama-server";

/// The configured binary. Never a value from an HTTP request.
#[must_use]
pub fn binary() -> PathBuf {
    std::env::var_os(LLAMA_SERVER_ENV)
        .map_or_else(|| PathBuf::from(DEFAULT_LLAMA_SERVER), PathBuf::from)
}

/// Largest `/v1/models` body the probe will buffer before parsing JSON.
const MAX_MODELS_BYTES: usize = 1024 * 1024;

/// Validate an operator-supplied base URL and return a concatenation-safe
/// base: credential-free loopback HTTP, optional path prefix, no query or
/// fragment — the same rules the attached client enforces.
fn validated_base(url: &str) -> Result<String, Unavailable> {
    let parsed = reqwest::Url::parse(url)
        .map_err(|err| Unavailable::ProbeFailed(format!("invalid llama-server URL: {err}")))?;
    let loopback = matches!(parsed.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"));
    if parsed.scheme() != "http"
        || !loopback
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
    {
        return Err(Unavailable::ProbeFailed(
            "llama-server URL must be credential-free loopback HTTP without query or fragment"
                .to_owned(),
        ));
    }
    Ok(parsed.to_string().trim_end_matches('/').to_owned())
}

/// Prove the executable can answer a version request. No server capability is
/// claimed until [`probe_endpoint`] proves an endpoint is answering too.
pub(crate) fn probe(
    binary: &Path,
    timeout: Duration,
) -> Result<(String, Vec<Capability>), Unavailable> {
    let version = probe_version(binary, timeout)?;
    Ok((version, Vec::new()))
}

/// Prove an attached server is ready (`/health` 200) and exposes the
/// `OpenAI`-compatible model list (`/v1/models` with a `data` array).
pub(crate) async fn probe_endpoint(
    client: &reqwest::Client,
    url: &str,
) -> Result<Vec<Capability>, Unavailable> {
    let base = validated_base(url)?;

    let health = format!("{base}/health");
    let response = client
        .get(&health)
        .send()
        .await
        .map_err(|err| Unavailable::ProbeFailed(format!("{health}: {err}")))?;
    if response.status().as_u16() != 200 {
        return Err(Unavailable::ProbeFailed(format!(
            "{health}: HTTP {}",
            response.status()
        )));
    }

    let models = format!("{base}/v1/models");
    let mut response = client
        .get(&models)
        .send()
        .await
        .map_err(|err| Unavailable::ProbeFailed(format!("{models}: {err}")))?;
    if response.status().as_u16() != 200 {
        return Err(Unavailable::ProbeFailed(format!(
            "{models}: HTTP {}",
            response.status()
        )));
    }
    let mut body = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|err| Unavailable::ProbeFailed(format!("{models}: {err}")))?
    {
        if body.len().saturating_add(chunk.len()) > MAX_MODELS_BYTES {
            return Err(Unavailable::ProbeFailed(format!(
                "{models}: response body exceeds {MAX_MODELS_BYTES} bytes"
            )));
        }
        body.extend_from_slice(&chunk);
    }
    let body: serde_json::Value = serde_json::from_slice(&body)
        .map_err(|err| Unavailable::ProbeFailed(format!("{models}: invalid JSON body ({err})")))?;
    if !body.get("data").is_some_and(serde_json::Value::is_array) {
        return Err(Unavailable::ProbeFailed(format!(
            "{models}: no models array in the payload"
        )));
    }

    Ok(vec![Capability::OpenAiCompat])
}

/// Combine the binary and endpoint probes into one cacheable status.
pub(crate) fn status(
    version: Result<(String, Vec<Capability>), Unavailable>,
    endpoint: Option<Result<Vec<Capability>, Unavailable>>,
) -> Status {
    let (version, mut capabilities) = match version {
        Ok(ok) => ok,
        Err(unavailable) => {
            return Status {
                id: ToolId::LlamaServer,
                version: None,
                capabilities: Vec::new(),
                devices: Vec::new(),
                unavailable: Some(unavailable),
            };
        }
    };
    match endpoint {
        Some(Ok(mut proved)) => capabilities.append(&mut proved),
        Some(Err(unavailable)) => {
            return Status {
                id: ToolId::LlamaServer,
                version: None,
                capabilities: Vec::new(),
                devices: Vec::new(),
                unavailable: Some(unavailable),
            };
        }
        None => {}
    }
    Status {
        id: ToolId::LlamaServer,
        version: Some(version),
        capabilities,
        devices: Vec::new(),
        unavailable: None,
    }
}

#[cfg(test)]
#[path = "llama_server/tests.rs"]
mod tests;
