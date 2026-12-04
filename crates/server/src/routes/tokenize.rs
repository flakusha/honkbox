//! `POST /v1/tokenize`: exact token ids/count for a prompt against the
//! resident chat model. No inference, sampler, KV lease, or job is involved;
//! the only worker call is the tokenizer seam shared with the `n_ctx` guard.

use honkbox_api_types::{KeepAlive, OpenAiError, TokenizeRequest, TokenizeResponse};
use honkbox_llm_worker::{LlmError, TokenizeRequest as WorkerTokenizeRequest};
use salvo::http::StatusCode;
use salvo::prelude::Response;

use super::chat_prep::{chat_pipeline, worker_messages};
use super::openai_constraints::{json_response, openai_error_response};
use super::{AppConfig, validate_model};

/// One named rejection carrying the existing `OpenAI` error envelope fields.
#[derive(Debug)]
pub(super) struct TokenizeRejection {
    status: StatusCode,
    message: String,
    code: &'static str,
}

fn reject(status: StatusCode, code: &'static str, message: impl Into<String>) -> TokenizeRejection {
    TokenizeRejection {
        status,
        message: message.into(),
        code,
    }
}

/// Map a worker tokenizer failure onto the chat error vocabulary: empty and
/// over-context prompts are client errors, never a 500 or a silent clamp.
fn worker_rejection(err: &LlmError) -> TokenizeRejection {
    match &err {
        LlmError::InvalidRequest(_) | LlmError::Tokenizer(_) => reject(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            format!("tokenize failed: {err}"),
        ),
        LlmError::Context(_) => reject(
            StatusCode::BAD_REQUEST,
            "context_length_exceeded",
            format!("tokenize failed: {err}"),
        ),
        _ => reject(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            format!("tokenize failed: {err}"),
        ),
    }
}

/// Wire DTO → worker seam input. Image parts would need network/vision work,
/// which this route deliberately never does.
fn worker_request(request: &TokenizeRequest) -> Result<WorkerTokenizeRequest, TokenizeRejection> {
    if request.prompt.is_some() == request.messages.is_some() {
        return Err(reject(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "provide exactly one of `prompt` or `messages`",
        ));
    }
    let messages = request
        .messages
        .as_ref()
        .map(|messages| {
            if messages.iter().any(|message| message.content.has_image) {
                return Err(reject(
                    StatusCode::BAD_REQUEST,
                    "vision_unsupported",
                    "image parts are not supported by /v1/tokenize",
                ));
            }
            worker_messages(messages)
                .map_err(|message| reject(StatusCode::BAD_REQUEST, "invalid_request", message))
        })
        .transpose()?
        .unwrap_or_default();
    Ok(WorkerTokenizeRequest {
        model: request.model.clone(),
        prompt: request.prompt.clone(),
        messages,
    })
}

/// Pure request handling, separate from the Salvo adapter so tests can pin
/// the status/code without parsing an HTTP response.
pub(super) async fn tokenize(
    config: &AppConfig,
    body: &[u8],
) -> Result<TokenizeResponse, TokenizeRejection> {
    let request: TokenizeRequest = serde_json::from_slice(body).map_err(|err| {
        reject(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            format!("bad JSON body: {err}"),
        )
    })?;
    validate_model(
        Some(&request.model),
        config.llm_model.as_deref(),
        &config.catalog_snapshot(),
    )
    .map_err(|message| reject(StatusCode::BAD_REQUEST, "invalid_request", message))?;
    let worker_request = worker_request(&request)?;
    let pipeline = chat_pipeline(config, &request.model, KeepAlive::Default, None)
        .await
        .map_err(|(status, message)| reject(status, "invalid_request", message))?;
    let result = tokio::task::spawn_blocking(move || pipeline.pipe.tokenize(&worker_request))
        .await
        .map_err(|err| {
            reject(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal",
                format!("tokenize task failed: {err}"),
            )
        })?
        .map_err(|err| worker_rejection(&err))?;
    Ok(TokenizeResponse {
        tokens: result.tokens,
        count: result.count,
    })
}

/// `POST /v1/tokenize` (FEAT-tokenize-count-endpoint).
#[utoipa::path(
    post,
    path = "/v1/tokenize",
    request_body = TokenizeRequest,
    responses(
        (status = 200, description = "Exact token ids and count", body = TokenizeResponse),
        (status = 400, description = "Empty, oversize, or malformed prompt", body = OpenAiError),
        (status = 500, description = "Tokenizer backend failure", body = OpenAiError)
    )
)]
pub(crate) async fn post_tokenize(config: AppConfig, body: Vec<u8>) -> Response {
    match tokenize(&config, &body).await {
        Ok(response) => json_response(StatusCode::OK, response),
        Err(rejection) => {
            openai_error_response(rejection.status, rejection.message, Some(rejection.code))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{AuthConfig, DEFAULT_ARTIFACT_MAX_BYTES};
    use honkbox_api_types::ModelCatalog;
    use honkbox_llm_worker::{LlmPipeline, StubLlm};
    use std::path::PathBuf;
    use std::sync::{Arc, RwLock};
    use utoipa::OpenApi;

    fn test_config() -> AppConfig {
        AppConfig {
            recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
            auth: AuthConfig::default(),
            dev: false,
            web_dist_dir: PathBuf::from("web-dist"),
            catalog: Arc::new(RwLock::new(Arc::new(ModelCatalog {
                object: "list".to_owned(),
                data: Vec::new(),
            }))),
            roots: honkbox_registry::ModelRoots {
                llm_dirs: Vec::new(),
                comfyui_dirs: Vec::new(),
                stt_dirs: Vec::new(),
                tts_dirs: Vec::new(),
                ocr_dirs: Vec::new(),
            },
            llm_model: Some("stub".to_owned()),
            stt_model: None,
            tts_model: None,
            sd_model: None,
            llm: Arc::new(StubLlm::default()),
            stt: Arc::new(honkbox_audio_worker::StubStt),
            tts: Arc::new(honkbox_audio_worker::StubTts),
            sd: Arc::new(honkbox_sd_core::StubPipeline),
            swap: None,
            embed: Arc::new(crate::swap::stub_embed_cache()),
            swap_max_ttl: std::time::Duration::from_hours(24),
            data_dir: None,
            artifacts: Arc::new(crate::artifacts::Registry::new(
                None,
                DEFAULT_ARTIFACT_MAX_BYTES,
            )),
            vram_budget: None,
            model_entries: Vec::new(),
            downloads: Arc::new(
                crate::downloads::DownloadManager::new(None).expect("download manager"),
            ),
        }
    }

    fn worker_prompt(prompt: &str) -> WorkerTokenizeRequest {
        WorkerTokenizeRequest {
            model: "stub".to_owned(),
            prompt: Some(prompt.to_owned()),
            messages: Vec::new(),
        }
    }

    /// The stub's deterministic ids are the fixture: one id per byte, exactly
    /// as the shared seam returns them (the real backend uses the `n_ctx`
    /// tokenizer helper instead).
    #[test]
    fn fixture_ids_match_the_shared_seam() {
        let result = StubLlm::default()
            .tokenize(&worker_prompt("hello world"))
            .expect("fixture tokenizes");
        assert_eq!(
            result.tokens,
            b"hello world"
                .iter()
                .map(|byte| u32::from(*byte))
                .collect::<Vec<_>>()
        );
        assert_eq!(result.count, 11);
    }

    #[tokio::test]
    async fn route_returns_the_seam_ids_without_inference() {
        let config = test_config();
        let response = tokenize(&config, br#"{"model":"stub","prompt":"hello world"}"#)
            .await
            .expect("tokenize succeeds");
        let seam = StubLlm::default()
            .tokenize(&worker_prompt("hello world"))
            .expect("seam");
        assert_eq!(response.tokens, seam.tokens);
        assert_eq!(response.count, seam.count);
    }

    #[tokio::test]
    async fn empty_and_oversize_prompts_are_400() {
        let config = test_config();
        let empty = tokenize(&config, br#"{"model":"stub","prompt":""}"#)
            .await
            .expect_err("empty prompt must be refused");
        assert_eq!(empty.status, StatusCode::BAD_REQUEST);
        assert_eq!(empty.code, "invalid_request");

        let oversize = serde_json::json!({
            "model": "stub",
            "prompt": "x".repeat(4097),
        });
        let oversize = tokenize(&config, oversize.to_string().as_bytes())
            .await
            .expect_err("oversize prompt must be refused");
        assert_eq!(oversize.status, StatusCode::BAD_REQUEST);
        assert_eq!(oversize.code, "context_length_exceeded");
    }

    #[test]
    fn openapi_and_capabilities_advertise_the_route() {
        let doc = serde_json::to_value(crate::routes::ApiDoc::openapi()).expect("openapi json");
        assert!(doc["paths"]["/v1/tokenize"].is_object());
        let schemas = doc["components"]["schemas"].as_object().expect("schemas");
        for name in ["TokenizeRequest", "TokenizeResponse", "TokenizeCapability"] {
            assert!(schemas.contains_key(name), "missing schema {name}");
        }
        let caps = super::super::capabilities::capabilities_document(&test_config());
        let advertised = caps.tokenize.expect("tokenize capability");
        assert!(advertised.enabled);
        assert_eq!(advertised.path, "/v1/tokenize");
    }
}
