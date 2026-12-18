//! `OpenAI`-compatible chat completion route, extracted from `routes.rs`.
//!
//! The router registration and the `OpenAPI` path stay in `routes.rs`; only
//! the handler and its helpers live here.

use std::sync::Arc;

use honkbox_api_types::{
    ChatContent, ChatMessage, ChatRole, FinishReason, FunctionCall, ModelCatalog,
    ModelCatalogEntry, OpenAiChatCompletion, OpenAiChatRequest, OpenAiChoice, OpenAiError,
    OpenAiUsage, ToolCall, ToolCallType,
};
use honkbox_llm_worker::{ChatRequest as WorkerChatRequest, LlmPipeline};
use salvo::http::StatusCode;
use salvo::prelude::Response;

use super::AppConfig;
use super::chat_prep::{
    admit_then_register, completions_request_gates, with_job_id, worker_messages,
};
use super::openai_constraints::{
    json_response, llm_error_class, openai_error_param_response, openai_error_response,
    resolve_constraints,
};
use super::openai_stream::{completions_stream, id_frame};
use crate::catalog::license_gate::LicenseRefusal;
use crate::swap::{advice_from, clamp_keep_alive};

/// Admission journal for one OpenAI-compatible completion. The plan hashes
/// the canonical request (turn digests, sampling knobs) without storing any
/// prompt text.
fn admit_journal(
    config: &AppConfig,
    job_id: &str,
    served_id: &str,
    req: &OpenAiChatRequest,
) -> Option<crate::job_journal::Guard> {
    let turns = serde_json::to_vec(&req.messages).unwrap_or_default();
    let plan = serde_json::json!({
        "kind": "chat",
        "route": "openai",
        "model": served_id,
        "messages_sha256": crate::job_journal::hash_parts(&[&turns]),
        "max_tokens": req.max_tokens,
        "temperature": req.temperature,
        "seed": req.seed,
        "stream": false,
        "code_version": env!("CARGO_PKG_VERSION"),
    });
    let hash = match crate::job_journal::hash_json(&plan) {
        Ok(hash) => hash,
        Err(err) => {
            tracing::warn!(error = %err, "cannot hash chat journal plan");
            return None;
        }
    };
    match crate::job_journal::admit(
        config.data_dir.as_deref(),
        job_id,
        &hash,
        crate::job_journal::stages::CHAT,
    ) {
        Ok(guard) => guard,
        Err(err) => {
            tracing::warn!(error = %err, "cannot create chat job journal");
            None
        }
    }
}

/// Owning catalog entry for a request `model` value: the served `id`, the
/// registry `slug`, or any declared name in `aliases`; [`super::resolve_model_slug`]
/// reads the slug off it. No implicit fallback — an unknown name resolves to
/// nothing and is the route's named 4xx.
pub(super) fn resolve_model_entry<'a>(
    model: &str,
    catalog: &'a ModelCatalog,
) -> Option<&'a ModelCatalogEntry> {
    catalog.data.iter().find(|e| e.matches_name(model))
}

/// Refuse inference when a model's checksum sidecar is marked mismatch
/// (a trusted declared digest disagreed with the bytes). The bytes are kept;
/// repair is never automatic.
pub(super) fn refuse_checksum_mismatch(entry: &ModelCatalogEntry) -> Option<Response> {
    if honkbox_registry::artifact_meta::checksum_state(std::path::Path::new(&entry.path))
        == honkbox_registry::artifact_meta::ChecksumState::Mismatch
    {
        return Some(openai_error_response(
            StatusCode::CONFLICT,
            format!(
                "model checksum mismatch for {:?}: sha256 sidecar disagrees with bytes; inference refused, bytes kept",
                entry.slug
            ),
            Some(honkbox_registry::artifact_meta::PUBLISHER_DIGEST_MISMATCH),
        ));
    }
    None
}

/// Unix seconds (the `OpenAI` `created` field).
pub(super) fn epoch_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// `finish_reason` for a completed reply. The worker does not surface a
/// native stop cause, so `length` is the documented heuristic: reported
/// generated tokens reached the requested `max_tokens` cap.
pub(super) fn finish_reason(tokens: u32, max_tokens: Option<u32>) -> FinishReason {
    if max_tokens.is_some_and(|max| tokens >= max) {
        FinishReason::Length
    } else {
        FinishReason::Stop
    }
}

/// Token accounting from a worker reply.
pub(super) fn usage_of(reply: &honkbox_llm_worker::ChatResponse) -> OpenAiUsage {
    OpenAiUsage {
        prompt_tokens: reply.prompt_tokens,
        completion_tokens: reply.tokens,
        total_tokens: u64::from(reply.prompt_tokens) + u64::from(reply.tokens),
    }
}

/// `POST /v1/chat/completions`: the `OpenAI`-compatible translation surface
/// (REQ-1) over the SAME pipeline, GPU lease, and swap decision as
/// `/v1/chat` — never an HTTP proxy. JSON body or `OpenAI` SSE
/// (`stream: true`). Errors are `OpenAI` envelopes; statuses: 400 bad
/// request, 404 unknown model, 429 busy (+`Retry-After` via the shared
/// middleware), 500 inference failure. Undeclared request keys (`stop`, …)
/// are accepted and ignored by serde.
///
/// An omitted/empty `model` is a 400 naming the requirement — the native
/// route's empty-means-server-default fallback stays native-only.
#[utoipa::path(
    post,
    path = "/v1/chat/completions",
    request_body = OpenAiChatRequest,
    responses(
        (status = 200, description = "Chat completion (JSON or SSE)", body = OpenAiChatCompletion),
        (status = 400, description = "Bad request", body = OpenAiError),
        (status = 404, description = "Unknown model", body = OpenAiError),
        (status = 429, description = "GPU slot busy", body = OpenAiError),
        (status = 500, description = "Inference failed", body = OpenAiError)
    )
)]
// ~105 lines: validation gates, constraint resolution, the swap decision,
// and the two wire shapes (JSON + SSE) share one handler; splitting the
// dispatch would break the REQ-6/NEW-3 ordering story (register, queue,
// branch on the stream flag) across two functions.
#[allow(clippy::too_many_lines)]
pub(crate) async fn post_chat_completions(config: AppConfig, body: Vec<u8>) -> Response {
    let req: OpenAiChatRequest = match serde_json::from_slice(&body) {
        Ok(req) => req,
        Err(err) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                format!("invalid JSON body: {err}"),
                None,
            );
        }
    };
    let Some(model) = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|m| !m.is_empty())
    else {
        return openai_error_response(
            StatusCode::BAD_REQUEST,
            "model is required: pass an operator alias or registry slug from GET /v1/models"
                .to_owned(),
            Some("model_required"),
        );
    };
    let catalog = config.catalog_snapshot();
    // Prepare gate on the RAW model string: an in-flight download refuses
    // 503 `deps_downloading` before resolution, lease or job record
    // (TASK-model-component-prepare-gate); a merely-missing slug falls
    // through to the unknown-model 404 below.
    if let Err((status, message)) = super::chat_prep::deps_ready(&config, &[model]) {
        return openai_error_response(status, message, Some("deps_downloading"));
    }
    let Some(entry) = resolve_model_entry(model, &catalog) else {
        return openai_error_response(
            StatusCode::NOT_FOUND,
            format!("unknown model {model:?}: not an alias or registry slug (see GET /v1/models)"),
            Some("model_not_found"),
        );
    };
    let served_id = entry.id.clone();
    let slug = entry.slug.clone();
    if let Some(response) = refuse_checksum_mismatch(entry) {
        return response;
    }
    // License gate before swap load / GPU admission: a refusal leaves no job.
    if let Err(refusal) =
        crate::catalog::license_gate::gate(&slug, &catalog, crate::config::licenses())
    {
        return openai_error_response(
            LicenseRefusal::status(),
            refusal.message(),
            Some(refusal.code()),
        );
    }
    // REQ-4 + REQ-8 request gates (see [`completions_request_gates`]).
    if let Some(response) = completions_request_gates(
        entry,
        model,
        &req.messages,
        crate::config::vision().remote_image_urls,
    ) {
        return response;
    }
    // Opt-in remote images (same rewrite as the native routes; the envelope
    // carries the named `image_url_*` code).
    let mut req = req;
    let messages = std::mem::take(&mut req.messages);
    req.messages =
        match super::remote_images::fetch_remote_images(crate::config::vision(), &messages).await {
            Ok(fetched) => fetched,
            Err(err) => return openai_error_response(err.status, err.message, Some(err.code)),
        };
    // `REQ-3` request surface: resolve tools + output constraints + sampler
    // knobs into the worker protocol (clamps and 400s are inside; nothing
    // is silently dropped).
    let constraints = match resolve_constraints(&req) {
        Ok(constraints) => constraints,
        Err((code, message)) => {
            return openai_error_response(StatusCode::BAD_REQUEST, message, Some(code));
        }
    };
    let worker_messages = match worker_messages(&req.messages) {
        Ok(messages) => messages,
        Err(message) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                message,
                Some("invalid_image_data"),
            );
        }
    };
    // `features.*` admission (the named `OpenAI` 400 envelope, with the
    // offending `param`): validated against the same derived advertisement
    // `/v1/capabilities` serves — before the worker request is built, so
    // the validated speculative knob rides it.
    let validated = match super::chat_prep::validate_features(
        req.features.as_ref(),
        &super::capabilities::llm_feature_advertisement(&config),
    ) {
        Ok(validated) => validated,
        Err((param, message)) => {
            return openai_error_param_response(StatusCode::BAD_REQUEST, message, param);
        }
    };
    let kv_override = validated.kv_override;
    // Same swap path as `/v1/chat`: load-on-demand through the swap manager
    // when active, else the startup pipeline. Unknown/non-LLM slugs are the
    // route's 404; construction failures 500.
    let (pipe, identity) = match &config.swap {
        Some(swap) => {
            // The verified identity (digest-memoized) keys the worker-side
            // prefix/KV reuse store; same verification contract as the
            // prefix-layout admission path.
            let verified = match swap.resolve(&slug, kv_override).await {
                Ok(identity) => Some(identity.key),
                Err(err) if err.is_checksum_mismatch() => {
                    return openai_error_response(
                        StatusCode::CONFLICT,
                        err.to_string(),
                        Some(honkbox_registry::artifact_meta::PUBLISHER_DIGEST_MISMATCH),
                    );
                }
                Err(crate::swap::SwapError::UnknownSlug(message)) => {
                    return openai_error_response(StatusCode::NOT_FOUND, message, None);
                }
                Err(crate::swap::SwapError::Load(message)) => {
                    return openai_error_response(StatusCode::INTERNAL_SERVER_ERROR, message, None);
                }
                Err(crate::swap::SwapError::Busy) => {
                    return openai_error_response(
                        StatusCode::TOO_MANY_REQUESTS,
                        "gpu slot busy: another load or inference is running; retry later"
                            .to_owned(),
                        None,
                    );
                }
                Err(crate::swap::SwapError::OverBudget(message)) => {
                    return openai_error_response(StatusCode::SERVICE_UNAVAILABLE, message, None);
                }
            };
            let pipe = match swap
                .get_for(
                    &slug,
                    None,
                    clamp_keep_alive(
                        config.swap_max_ttl,
                        advice_from(req.ttl_seconds, req.keep_alive.clone()),
                    ),
                    kv_override,
                )
                .await
            {
                Ok(pipe) => pipe,
                Err(err) if err.is_checksum_mismatch() => {
                    return openai_error_response(
                        StatusCode::CONFLICT,
                        err.to_string(),
                        Some(honkbox_registry::artifact_meta::PUBLISHER_DIGEST_MISMATCH),
                    );
                }
                Err(crate::swap::SwapError::UnknownSlug(message)) => {
                    return openai_error_response(StatusCode::NOT_FOUND, message, None);
                }
                Err(crate::swap::SwapError::Load(message)) => {
                    return openai_error_response(StatusCode::INTERNAL_SERVER_ERROR, message, None);
                }
                Err(crate::swap::SwapError::Busy) => {
                    return openai_error_response(
                        StatusCode::TOO_MANY_REQUESTS,
                        "gpu slot busy: another load or inference is running; retry later"
                            .to_owned(),
                        None,
                    );
                }
                Err(crate::swap::SwapError::OverBudget(message)) => {
                    return openai_error_response(StatusCode::SERVICE_UNAVAILABLE, message, None);
                }
            };
            (pipe, verified)
        }
        // No swap manager: the startup pipeline is already built with its
        // configured KV type; a disagreeing override is an explicit 409.
        None if kv_override.is_some() => {
            return openai_error_param_response(
                StatusCode::CONFLICT,
                "features.kv_cache_quant requires the swap manager (no hot-swap of the \
                 startup pipeline); enable [swap] or drop the override"
                    .to_owned(),
                "features.kv_cache_quant",
            );
        }
        None => (config.llm.clone(), None),
    };
    // Opt-in rendered-prefix layout diagnostics (TASK-llm-prefix-layout-
    // diagnostics): capture runs AFTER the pipeline is resolved and BEFORE
    // admission/generation. Purely observational - the capture tokenizes
    // and hashes the rendered blocks through the pipeline's own seam and
    // never alters the request, the cache keys, or the response bytes.
    let diag = config
        .swap
        .as_ref()
        .filter(|swap| swap.prefix_layout_diagnostics_enabled())
        .and_then(|_| {
            super::prompt_layout_diag::capture(&req.messages, identity.as_deref(), &*pipe)
        });
    let worker_req = WorkerChatRequest {
        model: slug.clone(),
        messages: worker_messages,
        max_tokens: req.max_tokens,
        temperature: req.temperature,
        seed: req.seed,
        grammar: constraints.grammar,
        json_schema: constraints.json_schema,
        json_object: constraints.json_object,
        tools_json: constraints.tools_json,
        tool_choice_none: constraints.tool_choice_none,
        sampler: constraints.sampler,
        spec_decoding: validated.spec,
        prefix_kv_identity: identity,
    };
    // NEW-3 + REQ-6: take the GPU slot ONCE through the admission queue for
    // either shape, then register the job (interruptible only on the
    // streaming path — the sync completion is one blocking FFI call). A
    // rejection keeps the OpenAI envelope + shared `Retry-After` hint but
    // creates no job, events or X-Job-Id.
    let streaming = req.stream.is_some_and(|stream| stream);
    let (lease, job) = match admit_then_register(
        crate::jobs_registry::global(),
        crate::admission::acquire(honkbox_residency::ResourceKind::Llm).await,
        crate::jobs_registry::JobKind::Chat,
        Some(slug.clone()),
        streaming,
    ) {
        Ok(pair) => pair,
        Err((status, message)) => {
            // Only the transient 429 rejections are rate-limit shaped; the
            // 503 hard-capacity refusal carries no code (same line the audio
            // routes draw).
            let code = (status == StatusCode::TOO_MANY_REQUESTS).then_some("gpu_slot_busy");
            return openai_error_response(status, message, code);
        }
    };
    if streaming {
        // REQ-6 (Option B): the slot is held BEFORE the SSE body is
        // returned, so a busy slot is a real 429 — never a 200 whose only
        // content is an error frame (loop-lore's `data:`-only parser would
        // read that as a clean empty completion).
        completions_stream(
            lease,
            job,
            pipe,
            worker_req,
            &served_id,
            id_frame(),
            req.max_tokens,
            diag,
        )
    } else {
        let journal = admit_journal(&config, job.id(), &served_id, &req);
        completions_json(
            lease,
            job,
            pipe,
            worker_req,
            &served_id,
            req.max_tokens,
            journal,
            diag,
        )
        .await
    }
}

/// Non-streaming completion: one blocking worker call inside the GPU lease,
/// mapped onto the exact `OpenAI` JSON shape.
#[allow(clippy::too_many_arguments)] // diag capture rides the existing seam
pub(super) async fn completions_json(
    lease: crate::admission::GpuLease,
    job: crate::jobs_registry::JobGuard,
    pipe: Arc<dyn LlmPipeline>,
    worker_req: WorkerChatRequest,
    served_id: &str,
    max_tokens: Option<u32>,
    journal: Option<crate::job_journal::Guard>,
    diag: Option<super::prompt_layout_diag::DiagCapture>,
) -> Response {
    let mut journal = journal;
    if let Some(journal) = journal.as_mut()
        && let Err(err) = journal.start(crate::job_journal::stages::INFER)
    {
        tracing::warn!(error = %err, "cannot start chat journal stage");
    }
    let reply = tokio::task::spawn_blocking(move || {
        let _lease = lease;
        pipe.complete(&worker_req)
            .map_err(|err| llm_error_class(&err))
    })
    .await
    .map_err(|err| format!("chat task failed: {err}"));
    let reply = match reply {
        Ok(Ok(reply)) => reply,
        Ok(Err((status, code, message))) => {
            return openai_error_response(status, message, Some(code));
        }
        Err(message) => {
            return openai_error_response(StatusCode::INTERNAL_SERVER_ERROR, message, None);
        }
    };
    if let Some(capture) = diag {
        capture.finish(reply.prefill_ms);
    }
    let usage = usage_of(&reply);
    let reply_text = reply.text.clone();
    let tool_calls = reply
        .tool_calls
        .iter()
        .map(|call| ToolCall {
            // Unique per response (REQ-3 acceptance); echoed back via
            // `tool_call_id` on the follow-up `role: "tool"` message.
            id: format!("call_{}", ulid::Ulid::new()),
            call_type: ToolCallType::Function,
            function: FunctionCall {
                name: call.name.clone(),
                arguments: call.arguments.clone(),
            },
        })
        .collect::<Vec<_>>();
    let finish = if tool_calls.is_empty() {
        finish_reason(reply.tokens, max_tokens)
    } else {
        FinishReason::ToolCalls
    };
    let content = if tool_calls.is_empty() || !reply.text.is_empty() {
        ChatContent::text(reply.text)
    } else {
        // Tool-call-only reply: `OpenAI` sends `content: null` there.
        ChatContent::default()
    };
    if let Some(journal) = journal.as_mut()
        && let Err(err) =
            journal.succeed(crate::job_journal::stages::INFER, &[reply_text.as_bytes()])
    {
        tracing::warn!(error = %err, "cannot settle chat job journal");
    }
    with_job_id(
        json_response(
            StatusCode::OK,
            OpenAiChatCompletion {
                id: format!("chatcmpl-{}", ulid::Ulid::new()),
                object: "chat.completion".to_owned(),
                created: epoch_secs(),
                model: served_id.to_owned(),
                choices: vec![OpenAiChoice {
                    index: 0,
                    message: ChatMessage {
                        role: ChatRole::Assistant,
                        content,
                        tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
                        tool_call_id: None,
                    },
                    finish_reason: finish,
                }],
                usage,
            },
        ),
        job.id(),
    )
}
