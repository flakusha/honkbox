//! Salvo endpoints for the job/SSE/chat/multipart/streamed-body route batch.
//!
//! Handlers take plain values and produce Salvo responses; this module only
//! extracts request parts and copies the rendered response. Streaming
//! responses stay live because handlers own their stream bodies.

use std::collections::HashMap;

use bytes::Bytes;
use honkbox_api_types::{ChatRequest, SystemOneRequest};
use salvo::http::{Method, ParseError, StatusCode};
use salvo::prelude::{Depot, Request, Response, Router, Text};
use salvo::websocket::{Message, WebSocket, WebSocketUpgrade};
use tokio_stream::StreamExt as _;

use crate::routes::audio_transcriptions::AudioSampleRateQuery;
use crate::routes::{ARTIFACT_BODY_SLACK_BYTES, CHAT_BODY_LIMIT_BYTES};
use crate::salvo_support::{body_too_large, config, path, query, respond};

#[path = "../routes/ws_chat.rs"]
mod ws_chat;

/// Plain-text response with the original `(StatusCode, String)` wire shape.
fn text_response(status: StatusCode, message: String) -> Response {
    let mut response = Response::new();
    response.status_code(status);
    response.render(Text::Plain(message));
    response
}

fn bad_request(res: &mut Response, message: String) {
    respond(res, text_response(StatusCode::BAD_REQUEST, message));
}

#[salvo::handler]
async fn jobs(_req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    respond(res, crate::routes::jobs::get_jobs().await);
}

#[salvo::handler]
async fn job_cancel(req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    let id = match path::<String>(req, "id") {
        Ok(id) => id,
        Err(err) => return bad_request(res, err.to_string()),
    };
    respond(res, crate::routes::jobs::post_job_cancel(id).await);
}

#[salvo::handler]
async fn job_delete(req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    let id = match path::<String>(req, "id") {
        Ok(id) => id,
        Err(err) => return bad_request(res, err.to_string()),
    };
    respond(res, crate::routes::jobs::delete_job(id).await);
}

#[salvo::handler]
async fn events(req: &mut Request, _depot: &mut Depot, res: &mut Response) {
    // Cursor replay: forward `?since=` and `Last-Event-ID` so the reconnect
    // contract stays identical to the original route.
    let params = query::<HashMap<String, String>>(req).unwrap_or_default();
    let last_event_id = req
        .headers()
        .get("last-event-id")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    respond(
        res,
        crate::routes::jobs::get_events(params, last_event_id).await,
    );
}

#[salvo::handler]
async fn chat(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let request = match req
        .parse_json_with_max_size::<ChatRequest>(CHAT_BODY_LIMIT_BYTES)
        .await
    {
        Ok(request) => request,
        Err(ParseError::PayloadTooLarge) => {
            return respond(res, body_too_large(CHAT_BODY_LIMIT_BYTES));
        }
        Err(err) => return bad_request(res, err.to_string()),
    };
    match crate::routes::chat::post_chat(config(depot), request).await {
        Ok(response) => respond(res, response),
        Err((status, message)) => respond(res, text_response(status, message)),
    }
}

#[salvo::handler]
async fn chat_stream(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let request = match req
        .parse_json_with_max_size::<ChatRequest>(CHAT_BODY_LIMIT_BYTES)
        .await
    {
        Ok(request) => request,
        Err(ParseError::PayloadTooLarge) => {
            return respond(res, body_too_large(CHAT_BODY_LIMIT_BYTES));
        }
        Err(err) => return bad_request(res, err.to_string()),
    };
    match crate::routes::chat::post_chat_stream(config(depot), request).await {
        Ok(response) => respond(res, response),
        Err((status, message)) => respond(res, text_response(status, message)),
    }
}

#[salvo::handler]
async fn systemone(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let request = match req
        .parse_json_with_max_size::<SystemOneRequest>(CHAT_BODY_LIMIT_BYTES)
        .await
    {
        Ok(request) => request,
        Err(ParseError::PayloadTooLarge) => {
            return respond(res, body_too_large(CHAT_BODY_LIMIT_BYTES));
        }
        Err(err) => {
            return bad_request(res, format!("systemone_invalid_request: {err}"));
        }
    };
    match crate::routes::systemone::post_systemone(config(depot), request).await {
        Ok(response) => respond(res, response),
        Err((status, message)) => respond(res, text_response(status, message)),
    }
}

#[salvo::handler]
async fn chat_completions(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let bytes = match req.payload_with_max_size(CHAT_BODY_LIMIT_BYTES).await {
        Ok(payload) => payload.to_vec(),
        Err(ParseError::PayloadTooLarge) => {
            return respond(res, body_too_large(CHAT_BODY_LIMIT_BYTES));
        }
        Err(err) => return bad_request(res, format!("unreadable request body: {err}")),
    };
    respond(
        res,
        crate::routes::openai_chat::post_chat_completions(config(depot), bytes).await,
    );
}

#[salvo::handler]
async fn audio_transcriptions(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let query = match query::<AudioSampleRateQuery>(req) {
        Ok(query) => query,
        Err(err) => return bad_request(res, err.to_string()),
    };
    respond(
        res,
        crate::routes::audio_transcriptions::post_audio_transcriptions(config(depot), query, req)
            .await,
    );
}

#[salvo::handler]
async fn audio_translations(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let query = match query::<AudioSampleRateQuery>(req) {
        Ok(query) => query,
        Err(err) => return bad_request(res, err.to_string()),
    };
    respond(
        res,
        crate::routes::audio_transcriptions::post_audio_translations(config(depot), query, req)
            .await,
    );
}

#[salvo::handler]
async fn audio_diarize(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let query = match query::<AudioSampleRateQuery>(req) {
        Ok(query) => query,
        Err(err) => return bad_request(res, err.to_string()),
    };
    respond(
        res,
        crate::routes::audio_diarize::post_audio_diarize(config(depot), query, req).await,
    );
}

#[salvo::handler]
async fn job_bundle(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let id = match path::<String>(req, "id") {
        Ok(id) => id,
        Err(err) => return bad_request(res, err.to_string()),
    };
    let signed = match query::<crate::routes::signed_urls::SignedQuery>(req) {
        Ok(signed) => signed,
        Err(err) => return bad_request(res, err.to_string()),
    };
    respond(
        res,
        crate::routes::job_content::get_job_bundle(config(depot), id, signed).await,
    );
}

#[salvo::handler]
async fn job_content(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let id = match path::<String>(req, "id") {
        Ok(id) => id,
        Err(err) => return bad_request(res, err.to_string()),
    };
    let name = match path::<String>(req, "name") {
        Ok(name) => name,
        Err(err) => return bad_request(res, err.to_string()),
    };
    let signed = match query::<crate::routes::signed_urls::SignedQuery>(req) {
        Ok(signed) => signed,
        Err(err) => return bad_request(res, err.to_string()),
    };
    respond(
        res,
        crate::routes::job_content::get_job_content(config(depot), id, name, signed).await,
    );
}

#[salvo::handler]
async fn artifact_post(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let max = usize::try_from(
        config(depot)
            .artifacts
            .max_artifact_bytes()
            .saturating_add(ARTIFACT_BODY_SLACK_BYTES),
    )
    .unwrap_or(usize::MAX);
    let bytes = match req.payload_with_max_size(max).await {
        Ok(payload) => Bytes::from(payload.to_vec()),
        Err(ParseError::PayloadTooLarge) => return respond(res, body_too_large(max)),
        Err(err) => return bad_request(res, format!("unreadable request body: {err}")),
    };
    let headers = req.headers().clone();
    respond(
        res,
        crate::artifacts::post_artifact(config(depot), headers, bytes).await,
    );
}

#[salvo::handler]
async fn artifact_bytes(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let id = match path::<String>(req, "id") {
        Ok(id) => id,
        Err(err) => return bad_request(res, err.to_string()),
    };
    let headers = req.headers().clone();
    let method = if *req.method() == Method::HEAD {
        Method::HEAD
    } else {
        Method::GET
    };
    respond(
        res,
        crate::artifacts::get_artifact_bytes(config(depot), method, headers, id).await,
    );
}

struct SalvoWsSink {
    ws: WebSocket,
    open: bool,
}

impl SalvoWsSink {
    async fn send_text(&mut self, frame: &str) -> Result<(), ()> {
        if !self.open {
            return Err(());
        }
        if self.ws.send(Message::text(frame)).await.is_err() {
            self.open = false;
            return Err(());
        }
        Ok(())
    }
}

/// Upgrade to a WebSocket chat stream; the first frame carries a `ChatRequest`.
#[salvo::oapi::endpoint]
async fn chat_websocket(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let cfg = config(depot);
    if let Err(err) = WebSocketUpgrade::new()
        .upgrade(req, res, move |mut ws| async move {
            // First client message carries the ChatRequest JSON.
            let request: ChatRequest = loop {
                match ws.recv().await {
                    Some(Ok(msg)) if msg.is_text() => {
                        let text = msg.as_str().ok().unwrap_or_default();
                        let Ok(r) = serde_json::from_str::<ChatRequest>(text) else {
                            let _ = ws
                                .send(Message::text(
                                    serde_json::json!({"error":"invalid chat request"}).to_string(),
                                ))
                                .await;
                            let _ = ws.close().await;
                            return;
                        };
                        break r;
                    }
                    Some(Ok(msg)) if msg.is_close() => return,
                    Some(Ok(_)) => {}
                    Some(Err(_)) | None => return,
                }
            };

            match crate::routes::chat::post_chat_stream(cfg, request).await {
                Ok(mut response) => {
                    let mut body = response.take_body();
                    let mut sink = SalvoWsSink { ws, open: true };
                    let mut done = false;
                    while sink.open {
                        let Some(frame) = body.next().await else {
                            break;
                        };
                        let Ok(frame) = frame else { break };
                        let Ok(bytes) = frame.into_data() else {
                            continue;
                        };
                        let Ok(text) = String::from_utf8(bytes.to_vec()) else {
                            break;
                        };
                        let Some(payload) = ws_chat::ws_payload(&text) else {
                            continue;
                        };
                        let is_done = payload == ws_chat::DONE_MARKER;
                        let is_error = payload.contains(ws_chat::ERROR_MARKER);
                        if sink.send_text(payload).await.is_err() {
                            break;
                        }
                        if is_done {
                            done = true;
                            break;
                        }
                        if is_error {
                            break;
                        }
                    }
                    // Drop the SSE body: CancelOnDrop cancels on non-done exits.
                    drop(body);
                    let _ = done;
                }
                Err((status, message)) => {
                    let payload = serde_json::json!({
                        "error": {"message": message, "type": "chat_error", "code": status.as_u16()}
                    })
                    .to_string();
                    let _ = ws.send(Message::text(payload)).await;
                    let _ = ws.close().await;
                }
            }
        })
        .await
    {
        respond(res, text_response(StatusCode::BAD_REQUEST, err.to_string()));
    }
}

/// All paths use salvo's native router with the same `{param}` templates.
pub fn router() -> Router {
    Router::new()
        .push(Router::with_path("v1/jobs").get(jobs))
        .push(Router::with_path("v1/jobs/{id}/cancel").post(job_cancel))
        .push(Router::with_path("v1/jobs/{id}").delete(job_delete))
        .push(Router::with_path("v1/events").get(events))
        .push(Router::with_path("v1/chat").post(chat))
        .push(Router::with_path("v1/chat/stream").post(chat_stream))
        .push(Router::with_path("v1/chat/completions").post(chat_completions))
        .push(Router::with_path("v1/chat/websocket").get(chat_websocket))
        .push(Router::with_path("v1/systemone").post(systemone))
        .push(Router::with_path("v1/audio/transcriptions").post(audio_transcriptions))
        .push(Router::with_path("v1/audio/translations").post(audio_translations))
        .push(Router::with_path("v1/audio/diarize").post(audio_diarize))
        .push(
            Router::with_path("v1/images/edits")
                .post(crate::routes::images_edit::post_images_edits_endpoint),
        )
        .push(Router::with_path("v1/jobs/{id}/bundle.zip").get(job_bundle))
        .push(Router::with_path("v1/jobs/{id}/content/{name}").get(job_content))
        .push(Router::with_path("v1/artifacts").post(artifact_post))
        .push(Router::with_path("v1/artifacts/{id}/bytes").get(artifact_bytes))
        .push(Router::with_path("v1/artifacts/{id}/bytes").head(artifact_bytes))
}
