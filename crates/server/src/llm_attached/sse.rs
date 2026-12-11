use super::tools::{Usage, apply_tool_call};
use super::{
    CANCEL_POLL, ChatResponse, Instant, LlmError, MAX_RESPONSE_BYTES, MAX_SSE_LINE, RequestCancel,
    ToolCallOut, Value, bounded_async_body, bounded_message, bounded_text, classify_status, json,
    mpsc, reply, upstream,
};

/// One message from the async SSE reader to the sync caller.
/// Tokens are forwarded through the caller's `sink` on its own thread.
pub(super) enum StreamMsg {
    Token(String),
    Done(Result<ChatResponse, LlmError>),
}

/// Turn the per-request atomic flag into a one-shot signal `select!` can
/// await without polling (and cancelling) the in-flight network future.
fn cancel_signal(cancel: &RequestCancel) -> tokio::sync::oneshot::Receiver<()> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    let watch = cancel.clone();
    tokio::spawn(async move {
        loop {
            if watch.is_cancelled() {
                let _ = tx.send(());
                return;
            }
            tokio::time::sleep(CANCEL_POLL).await;
        }
    });
    rx
}

/// Bounded async SSE read. Cancellation drops both the request/body future
/// and the response, closing the upstream socket immediately.
pub(super) async fn stream_sse(
    client: reqwest::Client,
    url: String,
    body: Value,
    cancel: RequestCancel,
    tx: mpsc::Sender<StreamMsg>,
    started: Instant,
    backend_id: &'static str,
) -> Result<ChatResponse, LlmError> {
    let mut cancel_rx = cancel_signal(&cancel);
    let response = tokio::select! {
        _ = &mut cancel_rx => return Err(LlmError::Cancelled),
        sent = client.post(url).json(&body).send() => {
            sent.map_err(|err| upstream(502, err.to_string()))?
        }
    };
    let status = response.status().as_u16();
    if status != 200 {
        let bytes = tokio::select! {
            _ = &mut cancel_rx => return Err(LlmError::Cancelled),
            bytes = bounded_async_body(response) => bytes.unwrap_or_default(),
        };
        let message = bounded_text(&String::from_utf8_lossy(&bytes));
        return Err(classify_status(status, message));
    }
    let mut response = response;
    let mut text = String::new();
    let mut tool_deltas: Vec<(usize, String, String, String)> = Vec::new();
    let mut usage = Usage::default();
    let mut pending: Vec<u8> = Vec::new();
    let mut total = 0usize;
    let mut sink = |token: &str| {
        let _ = tx.send(StreamMsg::Token(token.to_owned()));
    };
    let mut stopped = false;
    loop {
        if cancel.is_cancelled() {
            return Err(LlmError::Cancelled);
        }
        tokio::select! {
            _ = &mut cancel_rx => return Err(LlmError::Cancelled),
            chunk = response.chunk() => {
                let Some(chunk) = chunk.map_err(|err| upstream(502, err.to_string()))? else {
                    break;
                };
                total = total.saturating_add(chunk.len());
                if u64::try_from(total).unwrap_or(u64::MAX) > MAX_RESPONSE_BYTES {
                    return Err(upstream(502, "upstream response too large"));
                }
                pending.extend_from_slice(&chunk);
                while let Some(pos) = pending.iter().position(|byte| *byte == b'\n') {
                    let bytes: Vec<u8> = pending.drain(..=pos).collect();
                    let line = String::from_utf8(bytes)
                        .map_err(|err| upstream(502, format!("invalid upstream SSE: {err}")))?;
                    if !sse_line(&line, &mut text, &mut tool_deltas, &mut usage, &mut sink)? {
                        stopped = true;
                        break;
                    }
                }
                if stopped {
                    break;
                }
            }
        }
    }
    if !stopped && !pending.is_empty() {
        let line = String::from_utf8(pending)
            .map_err(|err| upstream(502, format!("invalid upstream SSE: {err}")))?;
        let _ = sse_line(&line, &mut text, &mut tool_deltas, &mut usage, &mut sink)?;
    }
    let tools: Vec<ToolCallOut> = tool_deltas
        .into_iter()
        .filter(|call| !call.2.is_empty())
        .map(|(_, _, name, arguments)| ToolCallOut { name, arguments })
        .collect();
    reply(
        backend_id,
        &json!({
            "usage": usage.to_json(),
            "choices": [{"message": {"content": text}}],
        }),
        String::new(),
        &tools,
        started,
    )
}

/// Decode one complete SSE line. Returns `false` on `[DONE]`.
fn sse_line(
    line: &str,
    text: &mut String,
    tool_deltas: &mut Vec<(usize, String, String, String)>,
    usage: &mut Usage,
    sink: &mut dyn FnMut(&str),
) -> Result<bool, LlmError> {
    if line.len() > MAX_SSE_LINE {
        return Err(upstream(502, "upstream SSE line too long"));
    }
    let Some(data) = line.strip_prefix("data:") else {
        return Ok(true);
    };
    let data = data.trim();
    if data == "[DONE]" {
        return Ok(false);
    }
    let event: Value = serde_json::from_str(data)
        .map_err(|err| upstream(502, format!("invalid upstream SSE: {err}")))?;
    if let Some(error) = event.get("error") {
        return Err(upstream(502, bounded_message(error)));
    }
    usage.read(&event);
    let Some(choice) = event
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
    else {
        return Ok(true);
    };
    let delta = choice.get("delta").or_else(|| choice.get("message"));
    if let Some(content) = delta.and_then(|d| d.get("content")).and_then(Value::as_str) {
        text.push_str(content);
        sink(content);
    }
    if let Some(calls) = delta
        .and_then(|d| d.get("tool_calls"))
        .and_then(Value::as_array)
    {
        for call in calls {
            apply_tool_call(call, tool_deltas)?;
        }
    }
    Ok(true)
}
