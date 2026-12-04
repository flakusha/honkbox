//! Attached `llama-server` LLM backend (FEAT-llama-server-client-backend).
//!
//! The operator owns the process: this backend only talks to an already
//! running, health-proved server over loopback HTTP. It implements the sync
//! `LlmPipeline` seam with reqwest's blocking client (which runs on its own
//! runtime thread, so construction inside a handler is safe).
//!
//! A generated per-app API key lives only in the client's default headers;
//! honkbox's bearer never crosses this boundary.

use std::io::Read;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use honkbox_llm_worker::{
    ChatRequest, ChatResponse, LlmError, LlmPipeline, RequestCancel, Role, ToolCallOut,
};
use serde_json::{Value, json};

/// Backend id reported to callers and capabilities.
pub const BACKEND_ID: &str = "llama-server-http";

const MAX_RESPONSE_BYTES: u64 = 1 << 20;
const MAX_SSE_LINE: usize = 64 * 1024;
const TIMEOUT: Duration = Duration::from_secs(300);
/// How often a stalled SSE read yields to the per-request cancel check.
const CANCEL_POLL: Duration = Duration::from_millis(25);

#[path = "llm_attached/sse.rs"]
mod sse;
#[path = "llm_attached/tools.rs"]
mod tools;

use sse::{StreamMsg, stream_sse};

/// A proved, loopback-only `llama-server` endpoint.
pub struct AttachedLlm {
    base: String,
    model: String,
    client: reqwest::blocking::Client,
    /// Async twin used only for SSE: its read future can be dropped on
    /// cancellation, which closes the upstream socket immediately.
    async_client: reqwest::Client,
}

impl std::fmt::Debug for AttachedLlm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AttachedLlm")
            .field("base", &self.base)
            .field("model", &self.model)
            .finish_non_exhaustive()
    }
}

impl AttachedLlm {
    /// Probe `/health` and `/v1/models`, then build the client.
    ///
    /// A failing probe is a loud `Upstream` error so startup can exit before
    /// advertising a backend that cannot serve. Non-loopback URLs are refused:
    /// the app key must never travel over an untrusted network.
    pub fn new(base: &str, model: Option<&str>) -> Result<Self, LlmError> {
        let parsed = reqwest::Url::parse(base)
            .map_err(|err| upstream(502, format!("invalid llama-server URL: {err}")))?;
        let loopback = matches!(parsed.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"));
        if parsed.scheme() != "http"
            || !loopback
            || !parsed.username().is_empty()
            || parsed.password().is_some()
            || parsed.query().is_some_and(|query| !query.is_empty())
            || parsed
                .fragment()
                .is_some_and(|fragment| !fragment.is_empty())
        {
            return Err(upstream(
                502,
                "attached llama-server URL must be credential-free loopback HTTP without query or fragment",
            ));
        }
        let base = parsed.to_string().trim_end_matches('/').to_owned();
        let mut headers = reqwest::header::HeaderMap::new();
        if let Ok(key) = std::env::var("LLAMA_API_KEY")
            && !key.is_empty()
        {
            let value = reqwest::header::HeaderValue::from_str(&format!("Bearer {key}"))
                .map_err(|err| upstream(502, err.to_string()))?;
            headers.insert(reqwest::header::AUTHORIZATION, value);
        }
        // No redirects: a loopback 3xx must never move a probe or a prompt
        // to another host, and readiness must answer from this listener.
        let client = reqwest::blocking::Client::builder()
            .timeout(TIMEOUT)
            .connect_timeout(Duration::from_secs(3))
            .redirect(reqwest::redirect::Policy::none())
            .default_headers(headers.clone())
            .build()
            .map_err(|err| upstream(502, err.to_string()))?;
        let async_client = reqwest::Client::builder()
            .timeout(TIMEOUT)
            .connect_timeout(Duration::from_secs(3))
            .redirect(reqwest::redirect::Policy::none())
            .default_headers(headers)
            .build()
            .map_err(|err| upstream(502, err.to_string()))?;
        let ready = client
            .get(format!("{base}/health"))
            .send()
            .map_err(|err| upstream(503, err.to_string()))?;
        if ready.status().as_u16() != 200 {
            return Err(upstream(503, "attached llama-server is not ready"));
        }
        let listed = client
            .get(format!("{base}/v1/models"))
            .send()
            .map_err(|err| upstream(503, err.to_string()))?;
        if listed.status().as_u16() != 200 {
            return Err(upstream(
                503,
                "attached llama-server returned no model list",
            ));
        }
        let bytes = bounded_body(listed).map_err(|err| upstream(503, err.to_string()))?;
        let models: Value =
            serde_json::from_slice(&bytes).map_err(|err| upstream(503, err.to_string()))?;
        if !models.get("data").is_some_and(Value::is_array) {
            return Err(upstream(
                503,
                "attached llama-server returned no model list",
            ));
        }
        Ok(Self {
            base,
            model: model.unwrap_or_default().to_owned(),
            client,
            async_client,
        })
    }

    /// Map the worker request onto the upstream OpenAI-compatible body.
    fn body(&self, req: &ChatRequest, stream: bool) -> Result<Value, LlmError> {
        if req.sampler.top_p.is_some() {
            return Err(LlmError::InvalidRequest(
                "top_p is not supported by the attached llama-server backend".to_owned(),
            ));
        }
        let mut messages = Vec::with_capacity(req.messages.len());
        for message in &req.messages {
            // Marker-based vision is llama.cpp-native; this backend has no
            // way to carry decoded attachments, so refuse instead of dropping.
            if !message.images.is_empty() {
                return Err(LlmError::Vision(
                    "image parts cannot cross the attached llama-server backend".to_owned(),
                ));
            }
            let mut entry = json!({
                "role": match message.role {
                    Role::User => "user",
                    Role::Assistant => "assistant",
                    Role::System => "system",
                    Role::Tool => "tool",
                },
                "content": message.content,
            });
            if let Some(id) = &message.tool_call_id {
                entry["tool_call_id"] = json!(id);
            }
            if !message.tool_calls.is_empty() {
                entry["tool_calls"] = Value::Array(
                    message
                        .tool_calls
                        .iter()
                        .map(|call| {
                            json!({
                                "id": call.id,
                                "type": "function",
                                "function": {
                                    "name": call.name,
                                    "arguments": call.arguments,
                                },
                            })
                        })
                        .collect(),
                );
            }
            messages.push(entry);
        }
        let model = if req.model.is_empty() {
            &self.model
        } else {
            &req.model
        };
        let mut body = json!({
            "model": model,
            "messages": messages,
            "stream": stream,
        });
        set(&mut body, "max_tokens", req.max_tokens);
        set(&mut body, "temperature", req.temperature);
        set(&mut body, "seed", req.seed);
        set(&mut body, "grammar", req.grammar.as_deref());
        let s = &req.sampler;
        set(&mut body, "top_k", s.top_k);
        set(&mut body, "min_p", s.min_p);
        set(&mut body, "typical_p", s.typical_p);
        set(&mut body, "repeat_penalty", s.repeat_penalty);
        set(&mut body, "xtc_probability", s.xtc_probability);
        set(&mut body, "dry_multiplier", s.dry_multiplier);
        set(&mut body, "dry_base", s.dry_base);
        set(&mut body, "dry_allowed_length", s.dry_allowed_length);
        set(&mut body, "dynatemp_range", s.dynatemp_range);
        set(&mut body, "dynatemp_exponent", s.dynatemp_exponent);
        if req.json_object {
            body["response_format"] = json!({"type": "json_object"});
        } else if let Some(schema) = &req.json_schema {
            let schema: Value = serde_json::from_str(schema)
                .map_err(|err| LlmError::InvalidRequest(format!("invalid JSON schema: {err}")))?;
            tools::validate_schema(&schema)?;
            body["response_format"] = json!({"type": "json_schema", "json_schema": schema});
        }
        if let Some(tools) = &req.tools_json {
            let tools: Value = serde_json::from_str(tools)
                .map_err(|err| LlmError::InvalidRequest(format!("invalid tools JSON: {err}")))?;
            tools::validate_tool_calls(req, &tools)?;
            body["tools"] = tools;
            if req.tool_choice_none {
                body["tool_choice"] = json!("none");
            }
        }
        Ok(body)
    }

    /// One POST, with the upstream status classified before the caller reads.
    fn post(&self, body: &Value) -> Result<reqwest::blocking::Response, LlmError> {
        let response = self
            .client
            .post(format!("{}/v1/chat/completions", self.base))
            .json(body)
            .send()
            .map_err(|err| upstream(502, err.to_string()))?;
        classify(response)
    }
}

impl LlmPipeline for AttachedLlm {
    fn complete(&self, req: &ChatRequest) -> Result<ChatResponse, LlmError> {
        let started = Instant::now();
        let mut body = self.body(req, false)?;
        body.as_object_mut().and_then(|body| body.remove("stream"));
        let bytes = bounded_body(self.post(&body)?)?;
        let value: Value =
            serde_json::from_slice(&bytes).map_err(|err| upstream(502, err.to_string()))?;
        reply(BACKEND_ID, &value, String::new(), &[], started)
    }

    fn complete_stream(
        &self,
        req: &ChatRequest,
        sink: &mut dyn FnMut(&str),
    ) -> Result<ChatResponse, LlmError> {
        self.complete_stream_cancellable(req, sink, &RequestCancel::default())
    }

    fn complete_stream_cancellable(
        &self,
        req: &ChatRequest,
        sink: &mut dyn FnMut(&str),
        cancel: &RequestCancel,
    ) -> Result<ChatResponse, LlmError> {
        if cancel.is_cancelled() {
            return Err(LlmError::Cancelled);
        }
        let started = Instant::now();
        let body = self.body(req, true)?;
        let url = format!("{}/v1/chat/completions", self.base);
        let client = self.async_client.clone();
        let task_cancel = cancel.clone();
        let (tx, rx) = mpsc::channel::<StreamMsg>();
        let done_tx = tx.clone();
        // One short-lived runtime per stream: dropping the async read future
        // on cancel closes the upstream socket instead of parking in a
        // blocking `read_line` until the 300 s client timeout. Built here,
        // never stored, so it is always dropped from a sync context
        // (spawn_blocking worker or CLI) without a runtime drop panic.
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .map_err(|err| upstream(502, format!("stream runtime: {err}")))?;
        runtime.spawn(async move {
            let result = stream_sse(client, url, body, task_cancel, tx, started).await;
            let _ = done_tx.send(StreamMsg::Done(result));
        });
        loop {
            match rx.recv_timeout(CANCEL_POLL) {
                Ok(StreamMsg::Token(token)) => sink(&token),
                Ok(StreamMsg::Done(result)) => return result,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if cancel.is_cancelled() {
                        return Err(LlmError::Cancelled);
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(upstream(502, "upstream stream stopped"));
                }
            }
        }
    }

    fn backend_id(&self) -> &'static str {
        BACKEND_ID
    }
}

fn set<T: serde::Serialize>(body: &mut Value, key: &str, value: Option<T>) {
    if let Some(value) = value
        && let Some(object) = body.as_object_mut()
    {
        object.insert(key.to_owned(), json!(value));
    }
}

fn classify_status(status: u16, message: String) -> LlmError {
    if status == 400 {
        LlmError::InvalidRequest(message)
    } else if status == 503 {
        upstream(503, message)
    } else {
        upstream(502, message)
    }
}

fn classify(
    response: reqwest::blocking::Response,
) -> Result<reqwest::blocking::Response, LlmError> {
    let status = response.status().as_u16();
    if status == 200 {
        return Ok(response);
    }
    let bytes = bounded_body(response).unwrap_or_default();
    let message = bounded_text(&String::from_utf8_lossy(&bytes));
    Err(classify_status(status, message))
}

/// Read at most `MAX_RESPONSE_BYTES` from an upstream body: no raw
/// `.text()`/`.json()` on a local server we do not control.
fn bounded_body(response: reqwest::blocking::Response) -> Result<Vec<u8>, LlmError> {
    let mut bytes = Vec::new();
    response
        .take(MAX_RESPONSE_BYTES)
        .read_to_end(&mut bytes)
        .map_err(|err| upstream(502, err.to_string()))?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) >= MAX_RESPONSE_BYTES {
        return Err(upstream(502, "upstream response too large"));
    }
    Ok(bytes)
}

async fn bounded_async_body(mut response: reqwest::Response) -> Result<Vec<u8>, LlmError> {
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|err| upstream(502, err.to_string()))?
    {
        bytes.extend_from_slice(&chunk);
        if u64::try_from(bytes.len()).unwrap_or(u64::MAX) >= MAX_RESPONSE_BYTES {
            return Err(upstream(502, "upstream response too large"));
        }
    }
    Ok(bytes)
}

fn bounded_message(value: &Value) -> String {
    let text = value
        .get("error")
        .and_then(|error| error.get("message"))
        .and_then(Value::as_str)
        .unwrap_or_else(|| value.as_str().unwrap_or("upstream error"));
    bounded_text(text)
}

fn bounded_text(text: &str) -> String {
    text.chars().take(512).collect()
}

fn upstream(status: u16, message: impl Into<String>) -> LlmError {
    LlmError::Upstream {
        status,
        message: message.into().chars().take(512).collect(),
    }
}

fn reply(
    backend_id: &str,
    value: &Value,
    text: String,
    tool_calls: &[ToolCallOut],
    started: Instant,
) -> Result<ChatResponse, LlmError> {
    let mut text = text;
    let mut tools = tool_calls.to_vec();
    let usage = value.get("usage");
    if text.is_empty() && tools.is_empty() {
        let choice = value
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|choices| choices.first())
            .ok_or_else(|| upstream(502, "upstream returned no choices"))?;
        let message = choice
            .get("message")
            .ok_or_else(|| upstream(502, "upstream returned no message"))?;
        message
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .clone_into(&mut text);
        if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
            tools = calls
                .iter()
                .filter_map(|call| {
                    let function = call.get("function")?;
                    Some(ToolCallOut {
                        name: function.get("name")?.as_str()?.to_owned(),
                        arguments: function
                            .get("arguments")
                            .and_then(Value::as_str)
                            .unwrap_or("{}")
                            .to_owned(),
                    })
                })
                .collect();
        }
    }
    let count = |key: &str| {
        usage
            .and_then(|usage| usage.get(key))
            .and_then(Value::as_u64)
            .map_or(0, |n| u32::try_from(n).unwrap_or(u32::MAX))
    };
    Ok(ChatResponse {
        backend_id: backend_id.to_owned(),
        text,
        tokens: count("completion_tokens"),
        prompt_tokens: count("prompt_tokens"),
        tool_calls: tools,
        millis: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        prefill_ms: 0,
        decode_ms: 0,
        sampler_ms: 0,
        projector_ms: None,
        drafted: 0,
        accepted: 0,
    })
}

#[cfg(test)]
#[path = "llm_attached/tests.rs"]
mod tests;
