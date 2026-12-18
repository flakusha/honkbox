//! Native chat routes: `POST /v1/chat` and `POST /v1/chat/stream`.
//!
//! Extracted from `routes.rs`; the router registrations and the `OpenAPI`
//! coverage gate stay there.

use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use honkbox_api_types::{ChatRequest, ChatResponse};
use honkbox_llm_worker::{LlmPipeline, RequestCancel};
use salvo::http::{HeaderValue, ResBody, StatusCode, header};
use salvo::prelude::Response;
use tokio::sync::mpsc;
use tokio_stream::{Stream, wrappers::UnboundedReceiverStream};

use super::AppConfig;
use super::chat_prep::{
    admit_then_register, chat_pipeline_with_prefix, chat_unsupported_message,
    prefix_layout_from_dto, vision_rejection, with_job_id, worker_messages, worker_request_base,
};
use super::openai_constraints::json_response;
use crate::swap::{advice_from, clamp_keep_alive};

/// Admission journal for one native chat job. Only the request shape and a
/// digest of the turns are recorded — prompt text never enters the record.
fn admit_journal(
    config: &AppConfig,
    job_id: &str,
    slug: &str,
    req: &ChatRequest,
) -> Option<crate::job_journal::Guard> {
    let turns = serde_json::to_vec(&req.messages).unwrap_or_default();
    let plan = serde_json::json!({
        "kind": "chat",
        "route": "native",
        "model": slug,
        "messages_sha256": crate::job_journal::hash_parts(&[&turns]),
        "max_tokens": req.max_tokens,
        "temperature": req.temperature,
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

/// Checksum mismatch refuses inference (bytes kept, no auto-repair): the
/// named 409 shared by `/v1/chat` and `/v1/chat/stream`.
pub(super) fn checksum_refusal(
    entry: &honkbox_api_types::ModelCatalogEntry,
) -> Option<(StatusCode, String)> {
    if honkbox_registry::artifact_meta::checksum_state(std::path::Path::new(&entry.path))
        != honkbox_registry::artifact_meta::ChecksumState::Mismatch
    {
        return None;
    }
    Some((
        StatusCode::CONFLICT,
        format!(
            "model checksum mismatch for {:?}: sha256 sidecar disagrees with bytes; inference refused, bytes kept (code: {})",
            entry.slug,
            honkbox_registry::artifact_meta::PUBLISHER_DIGEST_MISMATCH,
        ),
    ))
}

/// Curated-license parity with `/v1/chat/completions`: a model whose catalog
/// row fails the opt-in license policy is refused 412 with the same message
/// the `OpenAI` envelope carries (the named code is envelope-only; native
/// routes render plain text, so the message stands alone). Called only for a
/// catalog-resolved model — the raw startup-configured model (no catalog
/// entry) passes, exactly like the `OpenAI` route, where the gate sits after
/// the entry resolution.
pub(super) fn license_refusal(
    slug: &str,
    catalog: &honkbox_api_types::ModelCatalog,
) -> Option<(StatusCode, String)> {
    crate::catalog::license_gate::gate(slug, catalog, crate::config::licenses())
        .err()
        .map(|refusal| {
            (
                crate::catalog::license_gate::LicenseRefusal::status(),
                refusal.message(),
            )
        })
}
/// `POST /v1/chat`: sync worker call inside `spawn_blocking`; the residency
/// lease is held across the call. Only the server edge is async.
#[utoipa::path(
    post,
    path = "/v1/chat",
    request_body = ChatRequest,
    responses(
        (status = 200, description = "Chat completion", body = ChatResponse),
        (status = 400, description = "Unknown model slug"),
        (status = 412, description = "License-policy refusal for a curated model"),
        (status = 429, description = "GPU slot busy"),
        (status = 500, description = "Inference failed")
    )
)]
#[allow(clippy::too_many_lines)]
pub(crate) async fn post_chat(
    config: AppConfig,
    req: ChatRequest,
) -> Result<Response, (StatusCode, String)> {
    let catalog = config.catalog_snapshot();
    super::validate_model(Some(&req.model), config.llm_model.as_deref(), &catalog)
        .map_err(|msg| (StatusCode::BAD_REQUEST, msg))?;
    // Aliases resolve to their owning registry slug; the swap manager and
    // the worker both key on the slug (an unresolved value is the
    // startup-configured model, same as before aliases existed).
    // Prepare gate on the RAW model string: a slug with an in-flight
    // download is refused 503 before resolution, lease or job record
    // (TASK-model-component-prepare-gate).
    super::chat_prep::deps_ready(&config, &[req.model.as_str()])?;
    let slug = super::resolve_model_slug(&req.model, &catalog)
        .map_or_else(|| req.model.clone(), str::to_owned);
    // Checksum mismatch refuses inference (bytes kept, no auto-repair).
    if let Some(entry) = super::resolve_model_entry(&slug, &catalog) {
        if let Some(refusal) = checksum_refusal(entry) {
            return Err(refusal);
        }
        // License-gate parity with `/v1/chat/completions`: checksum first,
        // then the opt-in license refusal, then the capability gate (the
        // completions order).
        if let Some(refusal) = license_refusal(&slug, &catalog) {
            return Err(refusal);
        }
        // Chat-capability parity with the completions gate: a catalog entry
        // declaring `chat = false` (a projector `mmproj*.gguf`, a declared
        // embedding) is refused by name; the raw startup-configured model (no
        // catalog entry) passes — the operator declared it by hand.
        if !entry.capabilities.chat {
            return Err((StatusCode::BAD_REQUEST, chat_unsupported_message(&slug)));
        }
    }
    // REQ-8 parity with `/v1/chat/completions`: image content is gated on
    // model vision capability (sibling mmproj or operator override) and
    // `data:` URI payloads — a plain-text 400 on the native route, never a
    // silently flattened image. With `[vision] remote_image_urls`, `http(s)`
    // URLs pass the gate; the fetch below authorizes and downloads them.
    if let Some((message, _)) = vision_rejection(
        super::resolve_model_entry(&slug, &catalog),
        &req.messages,
        crate::config::vision().remote_image_urls,
    ) {
        return Err((StatusCode::BAD_REQUEST, message));
    }
    // Opt-in remote images: allowlisted `http(s)` URLs become `data:` URIs
    // in `req.messages`, so the admission journal hashes turns embedding the
    // fetched bytes (the job sidecar record) with no journal change.
    let mut req = req;
    req.messages = super::remote_images::fetch_chat_images(
        crate::config::vision(),
        std::mem::take(&mut req.messages),
    )
    .await?;
    let prefix_layout = req
        .prefix_layout
        .as_ref()
        .map(prefix_layout_from_dto)
        .transpose()?;
    let validated = super::chat_prep::validate_features(
        req.features.as_ref(),
        &super::capabilities::llm_feature_advertisement(&config),
    )
    .map_err(|(param, message)| (StatusCode::BAD_REQUEST, format!("{param}: {message}")))?;
    let resolved = chat_pipeline_with_prefix(
        &config,
        &slug,
        prefix_layout,
        clamp_keep_alive(
            config.swap_max_ttl,
            advice_from(req.ttl_seconds, req.keep_alive.clone()),
        ),
        validated.kv_override,
    )
    .await?;
    // NEW-3: take the GPU slot first, then register the in-flight job. A
    // rejected request never enters the registry (no lifecycle events, no
    // X-Job-Id), and the admission error is returned explicitly rather
    // than with `?`. The blocking FFI call itself is not interruptible —
    // the cancel token is marked but never checked here.
    let (lease, job) = match admit_then_register(
        crate::jobs_registry::global(),
        crate::admission::acquire(honkbox_residency::ResourceKind::Llm).await,
        crate::jobs_registry::JobKind::Chat,
        Some(slug.clone()),
        false,
    ) {
        Ok(pair) => pair,
        Err(error) => return Err(error),
    };
    let mut journal = admit_journal(&config, job.id(), &slug, &req);
    if let Some(journal) = journal.as_mut()
        && let Err(err) = journal.start(crate::job_journal::stages::INFER)
    {
        tracing::warn!(error = %err, "cannot start chat journal stage");
    }
    let worker_req = worker_request_base(
        slug,
        worker_messages(&req.messages),
        req.max_tokens,
        req.temperature,
        validated.spec,
        resolved.identity,
    )
    .map_err(|message| (StatusCode::BAD_REQUEST, message))?;
    let reply = tokio::task::spawn_blocking(move || {
        let _lease = lease;
        resolved.pipe.complete(&worker_req).map_err(|err| {
            let (status, _, message) = super::openai_constraints::llm_error_class(&err);
            (status, message)
        })
    })
    .await
    .map_err(|err| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("chat task failed: {err}"),
        )
    })??;
    if let Some(journal) = journal.as_mut()
        && let Err(err) =
            journal.succeed(crate::job_journal::stages::INFER, &[reply.text.as_bytes()])
    {
        tracing::warn!(error = %err, "cannot settle chat job journal");
    }
    Ok(with_job_id(
        json_response(StatusCode::OK, chat_response_dto(reply)),
        job.id(),
    ))
}

pub(super) fn chat_response_dto(reply: honkbox_llm_worker::ChatResponse) -> ChatResponse {
    ChatResponse {
        backend_id: reply.backend_id,
        text: reply.text,
        tokens: reply.tokens,
        millis: reply.millis,
        prefill_ms: reply.prefill_ms,
        decode_ms: reply.decode_ms,
        sampler_ms: reply.sampler_ms,
        projector_ms: reply.projector_ms,
        drafted: reply.drafted,
        accepted: reply.accepted,
    }
}

/// Drop the GPU residency lease immediately (the disconnect path): the slot
/// frees at the token boundary while `abort()` stops the FFI loop one token
/// later. Taking the [`crate::admission::GpuLease`] out of the slot drops
/// it, which releases residency AND pokes the admission queue so a queued
/// waiter wakes now instead of at its deadline.
pub(super) fn free_gpu_lease(slot: &Mutex<Option<crate::admission::GpuLease>>) {
    slot.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take();
}

/// Bridge a registry job cancel into the per-request `RequestCancel` flag.
/// Without this watcher the downstream reader only notices a cancel at the
/// next token boundary, so a stalled upstream keeps the socket and GPU lease
/// until its own timeout. The watcher is aborted when the SSE body drops.
pub(super) fn watch_job_cancel(
    token: tokio_util::sync::CancellationToken,
    cancel: RequestCancel,
) -> tokio::task::AbortHandle {
    tokio::spawn(async move {
        token.cancelled().await;
        cancel.cancel();
    })
    .abort_handle()
}

/// Render a live SSE stream into a Salvo response, keeping the original
/// `text/event-stream` + `no-cache` headers. Frames carry `data: ...\n\n`.
pub(super) fn sse_response<S>(stream: S, job_id: &str) -> Response
where
    S: Stream<Item = Result<String, std::io::Error>> + Send + Unpin + 'static,
{
    let mut response = Response::new();
    response.status_code(StatusCode::OK);
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    response.body = ResBody::stream(stream);
    with_job_id(response, job_id)
}

/// One SSE data frame (payloads are single-line JSON or `[DONE]`).
#[allow(
    clippy::needless_pass_by_value,
    clippy::unnecessary_wraps,
    reason = "SSE stream item type and owned caller payloads are fixed"
)]
pub(super) fn sse_data(data: String) -> Result<String, std::io::Error> {
    Ok(format!("data: {data}\n\n"))
}

/// SSE body wrapper: dropping the body (client disconnect, or the stream
/// ending normally) marks the request cancelled and calls the pipeline's
/// `abort` hook so the synchronous FFI generation stops at its next token
/// step; the worker `JoinHandle` lives exactly as long as the body it feeds.
pub(super) struct CancelOnDrop<S> {
    /// Wrapped token stream.
    pub(super) inner: S,
    /// Set on drop; checked by the worker at each token boundary.
    pub(super) cancelled: Arc<AtomicBool>,
    /// Set when the worker emitted its terminal frame.
    pub(super) done: Arc<AtomicBool>,
    /// Pipeline `abort` hook (atomics-only state: cannot deadlock with the
    /// blocking worker, which holds no lock across `complete_stream`).
    pub(super) pipe: Arc<dyn LlmPipeline>,
    /// Per-request cancel token: only this stream's reader is interrupted.
    pub(super) cancel: RequestCancel,
    /// Registry cancel watcher; aborted when the body ends for any reason.
    pub(super) job_cancel_watcher: Option<tokio::task::AbortHandle>,
    /// Blocking worker task feeding `inner`.
    pub(super) _worker: tokio::task::JoinHandle<()>,
}

impl<S: Stream + Unpin> Stream for CancelOnDrop<S> {
    type Item = S::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<S::Item>> {
        Pin::new(&mut self.inner).poll_next(cx)
    }
}

impl<S> Drop for CancelOnDrop<S> {
    fn drop(&mut self) {
        if let Some(watcher) = &self.job_cancel_watcher {
            watcher.abort();
        }
        if self.done.load(Ordering::Relaxed) {
            return;
        }
        self.cancelled.store(true, Ordering::Relaxed);
        self.cancel.cancel();
        self.pipe.abort();
    }
}

/// `POST /v1/chat/stream`: same blocking call, tokens forwarded as SSE
/// (`data: {"token":"..."}` + `data: [DONE]`) over an unbounded channel so
/// the sink never blocks the worker thread.
///
/// Disconnect handling: dropping the SSE body sets a cancel flag and calls
/// the pipeline `abort` hook; the worker notices at its **next token
/// boundary** — token delivery stops, the GPU residency lease is freed, and
/// the synchronous FFI loop exits at its next internal checkpoint (per-token
/// decode returns to our loop, so early return needs no FFI-level abort).
#[utoipa::path(
    post,
    path = "/v1/chat/stream",
    request_body = ChatRequest,
    responses(
        (status = 200, description = "SSE token stream"),
        (status = 400, description = "Unknown model slug"),
        (status = 412, description = "License-policy refusal for a curated model"),
        (status = 429, description = "GPU slot busy"),
        (status = 500, description = "Inference failed")
    )
)]
#[allow(
    clippy::too_many_lines,
    reason = "handler shape keeps lease/cancel ordering together"
)]
pub(crate) async fn post_chat_stream(
    config: AppConfig,
    req: ChatRequest,
) -> Result<Response, (StatusCode, String)> {
    let catalog = config.catalog_snapshot();
    super::validate_model(Some(&req.model), config.llm_model.as_deref(), &catalog)
        .map_err(|msg| (StatusCode::BAD_REQUEST, msg))?;
    // Alias → owning slug (same contract as `post_chat`).
    // Prepare gate on the RAW model string: a slug with an in-flight
    // download is refused 503 before resolution, lease or job record
    // (TASK-model-component-prepare-gate).
    super::chat_prep::deps_ready(&config, &[req.model.as_str()])?;
    let slug = super::resolve_model_slug(&req.model, &catalog)
        .map_or_else(|| req.model.clone(), str::to_owned);
    // Checksum-mismatch parity with `post_chat` (bytes kept, no auto-repair).
    if let Some(entry) = super::resolve_model_entry(&slug, &catalog)
        && let Some(refusal) = checksum_refusal(entry)
    {
        return Err(refusal);
    }
    // License-gate parity with `post_chat` (checksum, then license, then
    // capability — the completions order).
    if let Some(refusal) = license_refusal(&slug, &catalog) {
        return Err(refusal);
    }
    // Chat-capability parity with the completions gate (see `post_chat`).
    if let Some(entry) = super::resolve_model_entry(&slug, &catalog)
        && !entry.capabilities.chat
    {
        return Err((StatusCode::BAD_REQUEST, chat_unsupported_message(&slug)));
    }
    // REQ-8 parity with `/v1/chat/completions` (see `post_chat`).
    if let Some((message, _)) = vision_rejection(
        super::resolve_model_entry(&slug, &catalog),
        &req.messages,
        crate::config::vision().remote_image_urls,
    ) {
        return Err((StatusCode::BAD_REQUEST, message));
    }
    let mut req = req;
    req.messages = super::remote_images::fetch_chat_images(
        crate::config::vision(),
        std::mem::take(&mut req.messages),
    )
    .await?;
    let prefix_layout = req
        .prefix_layout
        .as_ref()
        .map(prefix_layout_from_dto)
        .transpose()?;
    let validated = super::chat_prep::validate_features(
        req.features.as_ref(),
        &super::capabilities::llm_feature_advertisement(&config),
    )
    .map_err(|(param, message)| (StatusCode::BAD_REQUEST, format!("{param}: {message}")))?;
    let resolved = chat_pipeline_with_prefix(
        &config,
        &slug,
        prefix_layout,
        clamp_keep_alive(
            config.swap_max_ttl,
            advice_from(req.ttl_seconds, req.keep_alive.clone()),
        ),
        validated.kv_override,
    )
    .await?;
    let worker_req = worker_request_base(
        slug.clone(),
        worker_messages(&req.messages),
        req.max_tokens,
        req.temperature,
        validated.spec,
        resolved.identity,
    )
    .map_err(|message| (StatusCode::BAD_REQUEST, message))?;
    let (tx, rx) = mpsc::unbounded_channel::<Result<String, std::io::Error>>();
    let cancelled = Arc::new(AtomicBool::new(false));
    let cancel = RequestCancel::new();
    // Set by the worker after the terminal frame: a normal end must not
    // abort the shared pipeline when the SSE body is dropped.
    let done = Arc::new(AtomicBool::new(false));
    // REQ-6 (Option B): the busy condition must be an HTTP 429, never a 200
    // with an error frame - so the slot is taken HERE through the admission
    // queue (REQ-6 Option A on top: a busy slot grants one bounded wait),
    // before the handler returns the SSE body. A rejection short-circuits
    // as a plain 429 with no registered job and no X-Job-Id.
    let (lease, job) = match admit_then_register(
        crate::jobs_registry::global(),
        crate::admission::acquire(honkbox_residency::ResourceKind::Llm).await,
        crate::jobs_registry::JobKind::Chat,
        Some(slug.clone()),
        true,
    ) {
        Ok(pair) => pair,
        Err(error) => return Err(error),
    };
    let journal = admit_journal(&config, job.id(), &slug, &req);
    // NEW-3: only an admitted stream is registry-visible and
    // interruptible — its cancel token is checked at every token boundary
    // below (the same abort-at-next-boundary path an SSE disconnect takes).
    // The lease sits in a slot the token sink can drain: once the client is
    // gone, the next token boundary frees the slot right away. The handler
    // returns the SSE body without awaiting the worker, so tokens stream as
    // they are produced.
    let lease_slot = Arc::new(Mutex::new(None::<crate::admission::GpuLease>));
    // Separate handle for the SSE body: the worker closure consumes its own
    // clone, the drop path calls `abort` through this one.
    let abort_pipe = Arc::clone(&resolved.pipe);
    let worker_cancel = cancel.clone();
    let body_cancel = cancel.clone();
    let worker_cancelled = cancelled.clone();
    let job_token = job.token().clone();
    let job_cancel_watcher = watch_job_cancel(job_token.clone(), cancel.clone());
    let worker_done = done.clone();
    let job_id = job.id().to_owned();
    let worker = tokio::task::spawn_blocking(move || {
        let mut journal = journal;
        let mut output = Vec::new();
        if let Some(journal) = journal.as_mut()
            && let Err(err) = journal.start(crate::job_journal::stages::INFER)
        {
            tracing::warn!(error = %err, "cannot start chat stream journal stage");
        }
        // The job guard rides with the worker: the registry entry lives
        // exactly as long as the stream (the JoinHandle is dropped/detached
        // when the SSE body goes away, the task still unwinds and
        // unregisters).
        let _job = job;
        *lease_slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(lease);
        let result = resolved.pipe.complete_stream_cancellable(
            &worker_req,
            &mut |token: &str| {
                if worker_cancelled.load(Ordering::Relaxed) || job_token.is_cancelled() {
                    // Also abort the FFI loop itself, not just delivery
                    // (disconnect, or `POST /v1/jobs/{id}/cancel`).
                    worker_cancel.cancel();
                    resolved.pipe.abort();
                    free_gpu_lease(&lease_slot);
                    return;
                }
                output.extend_from_slice(token.as_bytes());
                let data = serde_json::json!({ "token": token }).to_string();
                if tx.send(sse_data(data)).is_err() {
                    // Receiver gone without the drop guard (drop raced the send).
                    worker_cancelled.store(true, Ordering::Relaxed);
                    worker_cancel.cancel();
                    resolved.pipe.abort();
                    free_gpu_lease(&lease_slot);
                }
            },
            &worker_cancel,
        );
        // Set before terminal frames: the body can drop as `[DONE]` is read.
        worker_done.store(true, Ordering::Relaxed);
        // A disconnect between the last token and completion frees here.
        let cancelled = worker_cancelled.load(Ordering::Relaxed) || job_token.is_cancelled();
        if let Some(journal) = journal.as_mut() {
            if cancelled {
                journal.cancel();
            } else if result.is_err() {
                journal.fail("chat stream inference failed");
            } else if let Err(err) =
                journal.succeed(crate::job_journal::stages::INFER, &[output.as_slice()])
            {
                tracing::warn!(error = %err, "cannot settle chat stream journal");
            }
        }
        free_gpu_lease(&lease_slot);
        if let Err(err) = result {
            // loop-lore's parser reads `data:` only: a terminal error must
            // be a JSON data frame with no `[DONE]` after it.
            let payload = serde_json::json!({ "error": format!("chat failed: {err}") }).to_string();
            let _ = tx.send(sse_data(payload));
        } else {
            let _ = tx.send(sse_data("[DONE]".to_owned()));
        }
    });
    Ok(sse_response(
        CancelOnDrop {
            inner: UnboundedReceiverStream::new(rx),
            cancelled,
            done,
            pipe: abort_pipe,
            cancel: body_cancel,
            job_cancel_watcher: Some(job_cancel_watcher),
            _worker: worker,
        },
        &job_id,
    ))
}

#[cfg(test)]
#[path = "chat/tests.rs"]
mod tests;
