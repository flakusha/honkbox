use super::*;
use honkbox_llm_worker::{ChatMessage, ToolCallSpec};
use std::io::Write;
use std::net::TcpListener;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;

fn fake_server(body: &'static str, sse: bool) -> (String, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind fake");
    let port = listener.local_addr().expect("addr").port();
    let handle = std::thread::spawn(move || {
        for stream in listener.incoming().take(3) {
            let Ok(mut stream) = stream else { return };
            let mut request = Vec::new();
            let mut chunk = [0u8; 4096];
            while let Ok(n) = stream.read(&mut chunk) {
                request.extend_from_slice(&chunk[..n]);
                if request.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            let text = String::from_utf8_lossy(&request);
            let (status, payload, content_type) = if text.contains("/health") {
                ("200 OK", r#"{"status":"ok"}"#, "application/json")
            } else if text.contains("/v1/models") {
                ("200 OK", r#"{"data":[{"id":"local"}]}"#, "application/json")
            } else if sse && text.contains("\"stream\":true") {
                ("200 OK", body, "text/event-stream")
            } else {
                ("200 OK", body, "application/json")
            };
            let reply = format!(
                "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            );
            let _ = stream.write_all(reply.as_bytes());
        }
    });
    (format!("http://127.0.0.1:{port}"), handle)
}

#[test]
fn stream_emits_deltas_and_usage() {
    const SSE: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"!\"}}],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2}}\n\ndata: [DONE]\n\n";
    let (url, server) = fake_server(SSE, true);
    let llm = AttachedLlm::new(&url, Some("local")).expect("probe");
    let mut tokens = Vec::new();
    let reply = llm
        .complete_stream(&ChatRequest::default(), &mut |token| {
            tokens.push(token.to_owned());
        })
        .expect("stream");
    assert_eq!(tokens, ["hi", "!"]);
    assert_eq!(reply.text, "hi!");
    assert_eq!(reply.tokens, 2);
    assert_eq!(reply.prompt_tokens, 3);
    assert_eq!(reply.backend_id, BACKEND_ID);
    server.join().expect("server");
}

#[test]
fn non_loopback_url_refused() {
    let err = AttachedLlm::new("https://example.invalid", None).expect_err("refused");
    assert!(matches!(err, LlmError::Upstream { status: 502, .. }));
}

#[test]
fn ipv6_loopback_is_accepted_credential_free_only() {
    assert_eq!(
        loopback_base("http://[::1]:8080").expect("ipv6 loopback"),
        "http://[::1]:8080"
    );
    for url in [
        "http://user@[::1]:8080",
        "http://[::1]:8080?x=1",
        "http://[::1]:8080#frag",
        "https://[::1]:8080",
    ] {
        assert!(loopback_base(url).is_err(), "{url} was accepted");
    }
}

#[test]
fn ipv6_loopback_normalizes_and_non_loopback_refused() {
    assert_eq!(
        loopback_base("http://[::1]:8080/").expect("ipv6 loopback"),
        "http://[::1]:8080"
    );
    assert!(loopback_base("http://[2001:db8::1]:8080").is_err());
    let err = AttachedLlm::new("http://[2001:db8::1]:8080", None).expect_err("refused");
    assert!(matches!(err, LlmError::Upstream { status: 502, .. }));
}

#[test]
fn userinfo_cannot_spoof_loopback() {
    for url in [
        "http://127.0.0.1:80@evil.invalid",
        "http://[::1]:80@evil.invalid",
        "http://user@127.0.0.1:1",
    ] {
        let err = AttachedLlm::new(url, None).expect_err("refused");
        assert!(
            matches!(err, LlmError::Upstream { status: 502, .. }),
            "{url} was accepted"
        );
    }
}

#[test]
fn probe_failure_is_named_503() {
    let err = AttachedLlm::new("http://127.0.0.1:1", None).expect_err("refused");
    assert!(matches!(err, LlmError::Upstream { status: 503, .. }));
}

/// One-shot `/health` responder for the startup preference probe.
fn health_server(status: &'static str) -> (String, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind health");
    let port = listener.local_addr().expect("addr").port();
    let handle = std::thread::spawn(move || {
        let Ok((mut stream, _)) = listener.accept() else {
            return;
        };
        let mut request = Vec::new();
        let mut chunk = [0u8; 1024];
        while let Ok(n) = stream.read(&mut chunk) {
            request.extend_from_slice(&chunk[..n]);
            if request.windows(4).any(|w| w == b"\r\n\r\n") {
                break;
            }
        }
        let _ = stream.write_all(
            format!("HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .as_bytes(),
        );
    });
    (format!("http://127.0.0.1:{port}"), handle)
}

#[test]
fn probe_health_accepts_ready_loopback() {
    let (url, server) = health_server("200 OK");
    probe_health(&url).expect("healthy");
    server.join().expect("server");
}

#[test]
fn probe_health_names_unready_and_offline() {
    let (url, server) = health_server("503 Service Unavailable");
    let err = probe_health(&url).expect_err("503");
    assert!(err.contains("503"), "{err}");
    server.join().expect("server");
    let err = probe_health("http://127.0.0.1:1").expect_err("offline");
    assert!(err.contains("probe failed"), "{err}");
}

#[test]
fn probe_health_refuses_non_loopback() {
    let err = probe_health("https://example.invalid").expect_err("refused");
    assert!(err.contains("loopback"), "{err}");
}

fn offline() -> AttachedLlm {
    AttachedLlm {
        base: "http://127.0.0.1:1".to_owned(),
        model: "local".to_owned(),
        backend_id: BACKEND_ID,
        supports_vision: false,
        client: reqwest::blocking::Client::new(),
        async_client: reqwest::Client::new(),
    }
}

/// SSE server: health + models, then `chats` streams that emit one
/// token, pause long enough for a cancel to be observed, then `[DONE]`.
fn stalling_server(chats: usize) -> (String, std::thread::JoinHandle<()>, Arc<AtomicBool>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind fake");
    let port = listener.local_addr().expect("addr").port();
    let closed = Arc::new(AtomicBool::new(false));
    let closed_flag = Arc::clone(&closed);
    let handle = std::thread::spawn(move || {
        for stream in listener.incoming().take(2 + chats) {
            let Ok(mut stream) = stream else { return };
            let mut request = Vec::new();
            let mut chunk = [0u8; 4096];
            while let Ok(n) = stream.read(&mut chunk) {
                request.extend_from_slice(&chunk[..n]);
                if request.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            let text = String::from_utf8_lossy(&request);
            if text.contains("/health") {
                let payload = r#"{"status":"ok"}"#;
                let reply = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                );
                let _ = stream.write_all(reply.as_bytes());
            } else if text.contains("/v1/models") {
                let payload = r#"{"data":[{"id":"local"}]}"#;
                let reply = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                );
                let _ = stream.write_all(reply.as_bytes());
            } else {
                let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
                let _ = stream.write_all(headers.as_bytes());
                let _ = stream.flush();
                std::thread::sleep(Duration::from_millis(100));
                let _ =
                    stream.write_all(b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n");
                let _ = stream.flush();
                stream
                    .set_read_timeout(Some(Duration::from_millis(20)))
                    .expect("read timeout");
                let deadline = Instant::now() + Duration::from_secs(2);
                let mut probe = [0u8; 1];
                while Instant::now() < deadline {
                    match stream.read(&mut probe) {
                        Ok(0) => {
                            closed_flag.store(true, Ordering::Release);
                            break;
                        }
                        Ok(_) => {}
                        Err(err)
                            if matches!(
                                err.kind(),
                                std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                            ) => {}
                        Err(_) => break,
                    }
                }
                if !closed_flag.load(Ordering::Acquire) {
                    let _ = stream.write_all(b"data: [DONE]\n\n");
                }
            }
        }
    });
    (format!("http://127.0.0.1:{port}"), handle, closed)
}

#[test]
fn cancel_is_request_scoped() {
    let (url, server, _closed) = stalling_server(2);
    let llm = Arc::new(AttachedLlm::new(&url, Some("local")).expect("probe"));
    let token_a = RequestCancel::new();
    let token_b = RequestCancel::new();
    let (tx, rx) = mpsc::channel::<String>();
    let a = {
        let llm = Arc::clone(&llm);
        let token = token_a.clone();
        std::thread::spawn(move || {
            llm.complete_stream_cancellable(
                &ChatRequest::default(),
                &mut |piece| {
                    let _ = tx.send(piece.to_owned());
                },
                &token,
            )
        })
    };
    let b = {
        let llm = Arc::clone(&llm);
        let token = token_b.clone();
        std::thread::spawn(move || {
            llm.complete_stream_cancellable(&ChatRequest::default(), &mut |_| {}, &token)
        })
    };
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(3)).expect("token a"),
        "hi"
    );
    token_a.cancel();
    let err = a.join().expect("thread a").expect_err("cancelled a");
    assert!(matches!(err, LlmError::Cancelled), "{err:?}");
    assert!(!token_b.is_cancelled(), "sibling request was cancelled");
    let reply = b.join().expect("thread b").expect("b completes");
    assert_eq!(reply.text, "hi");
    server.join().expect("server");
}

#[test]
fn cancel_interrupts_stalled_stream() {
    let (url, server, closed) = stalling_server(1);
    let llm = AttachedLlm::new(&url, Some("local")).expect("probe");
    let token = RequestCancel::new();
    let (tx, rx) = mpsc::channel::<String>();
    let started = Instant::now();
    let worker = {
        let token = token.clone();
        std::thread::spawn(move || {
            llm.complete_stream_cancellable(
                &ChatRequest::default(),
                &mut |piece| {
                    let _ = tx.send(piece.to_owned());
                },
                &token,
            )
        })
    };
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(3))
            .expect("first token"),
        "hi"
    );
    token.cancel();
    let err = worker.join().expect("worker").expect_err("cancelled");
    let cancel_elapsed = started.elapsed();
    assert!(matches!(err, LlmError::Cancelled), "{err:?}");
    assert!(
        cancel_elapsed < Duration::from_secs(1),
        "cancel took {cancel_elapsed:?}"
    );
    let deadline = Instant::now() + Duration::from_secs(1);
    while !closed.load(Ordering::Acquire) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        closed.load(Ordering::Acquire),
        "upstream socket stayed open after cancel"
    );
    server.join().expect("server");
}

#[test]
fn query_and_fragment_refused() {
    for url in [
        "http://127.0.0.1:8080/?x=1",
        "http://127.0.0.1:8080/#part",
        "http://127.0.0.1:8080/prefix?x=1",
    ] {
        let err = AttachedLlm::new(url, None).expect_err("refused");
        assert!(
            matches!(err, LlmError::Upstream { status: 502, .. }),
            "{url} was accepted: {err:?}"
        );
    }
}

#[test]
fn probe_does_not_follow_redirects() {
    let target = TcpListener::bind("127.0.0.1:0").expect("bind target");
    target.set_nonblocking(true).expect("nonblocking");
    let target_port = target.local_addr().expect("addr").port();
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind fake");
    let port = listener.local_addr().expect("addr").port();
    let server = std::thread::spawn(move || {
        for stream in listener.incoming().take(1) {
            let Ok(mut stream) = stream else { return };
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let reply = format!(
                "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{target_port}/health\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            let _ = stream.write_all(reply.as_bytes());
        }
    });
    let err = AttachedLlm::new(&format!("http://127.0.0.1:{port}"), None).expect_err("refused");
    assert!(
        matches!(err, LlmError::Upstream { status: 503, .. }),
        "{err:?}"
    );
    match target.accept() {
        Ok((_, _)) => panic!("redirect was followed"),
        Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {}
        Err(err) => panic!("unexpected target accept error: {err}"),
    }
    server.join().expect("server");
}

#[test]
fn managed_not_ready_is_honest_503() {
    let manager = Arc::new(
        crate::routes::ManagedAppManager::new(
            crate::config::ManagedAppsConfig::default(),
            None,
            "http://127.0.0.1:8188",
        )
        .unwrap(),
    );
    let pipe = ManagedLlm::new(manager, Some("slug"));
    assert_eq!(pipe.backend_id(), MANAGED_BACKEND_ID);
    let req = ChatRequest {
        model: "slug".into(),
        messages: vec![ChatMessage {
            role: Role::User,
            content: "hi".into(),
            ..Default::default()
        }],
        ..Default::default()
    };
    match pipe.complete(&req) {
        Err(LlmError::Upstream { status: 503, .. }) => {}
        other => panic!("expected honest 503, got {other:?}"),
    }
    // logits stay honest Unsupported naming the managed id.
    match pipe.logits_topk("hi", 1, 1) {
        Err(LlmError::Unsupported(msg)) => assert!(msg.contains(MANAGED_BACKEND_ID), "{msg}"),
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn managed_vision_body_carries_data_uri_parts() {
    let mut llm = offline();
    llm.backend_id = MANAGED_BACKEND_ID;
    llm.supports_vision = true;
    let png = [0x89, b'P', b'N', b'G', 1, 2, 3];
    let req = ChatRequest {
        messages: vec![ChatMessage {
            role: Role::User,
            content: "look".into(),
            images: vec![honkbox_llm_worker::ChatImage::new(png.to_vec())],
            ..Default::default()
        }],
        ..Default::default()
    };
    let body = llm.body(&req, false).unwrap();
    let content = &body["messages"][0]["content"];
    let parts = content.as_array().expect("parts array");
    assert_eq!(parts[1]["type"], "image_url");
    let url = parts[1]["image_url"]["url"].as_str().unwrap();
    assert!(url.starts_with("data:image/png;base64,"), "{url}");
}

#[test]
fn top_p_is_rejected_locally() {
    let llm = offline();
    let req = ChatRequest {
        sampler: honkbox_llm_worker::SamplerParams {
            top_p: Some(0.9),
            ..honkbox_llm_worker::SamplerParams::default()
        },
        ..ChatRequest::default()
    };
    let error = llm.body(&req, false).expect_err("top_p must be refused");
    assert!(matches!(error, LlmError::InvalidRequest(message) if message.contains("top_p")));
}

#[test]
fn constraints_are_mapped_not_dropped() {
    let llm = offline();
    let req = ChatRequest {
        model: String::new(),
        messages: vec![ChatMessage {
            content: "hi".to_owned(),
            ..ChatMessage::default()
        }],
        json_schema: Some(r#"{"type":"object"}"#.to_owned()),
        tools_json: Some(r#"[{"type":"function"}]"#.to_owned()),
        tool_choice_none: true,
        ..ChatRequest::default()
    };
    let body = llm.body(&req, false).expect("body");
    assert_eq!(body["model"], "local");
    assert_eq!(body["response_format"]["type"], "json_schema");
    assert_eq!(body["tools"][0]["type"], "function");
    assert_eq!(body["tool_choice"], "none");
    assert_eq!(body["messages"][0]["role"], "user");
}

#[test]
fn images_refused_with_named_vision_error() {
    let llm = offline();
    let req = ChatRequest {
        messages: vec![ChatMessage {
            images: vec![honkbox_llm_worker::ChatImage::new(vec![1])],
            ..ChatMessage::default()
        }],
        ..ChatRequest::default()
    };
    assert!(matches!(llm.body(&req, false), Err(LlmError::Vision(_))));
}

#[test]
fn malformed_constraints_are_named_400() {
    let llm = offline();
    let req = ChatRequest {
        tools_json: Some("not-json".to_owned()),
        ..ChatRequest::default()
    };
    assert!(matches!(
        llm.body(&req, false),
        Err(LlmError::InvalidRequest(_))
    ));
}

const SCHEMA: &str = r#"{"type":"object","properties":{"city":{"type":"string"},"temp":{"type":"number"}},"required":["city","temp"]}"#;
const SCHEMA_REPLY: &str = r#"{"choices":[{"message":{"role":"assistant","content":"{\"city\":\"Reykjavik\",\"temp\":4.5}"}}],"usage":{"prompt_tokens":5,"completion_tokens":9}}"#;

#[test]
fn attached_json_schema_reply_conforms_to_schema() {
    let (url, server) = fake_server(SCHEMA_REPLY, false);
    let llm = AttachedLlm::new(&url, Some("local")).expect("probe");
    let request = ChatRequest {
        messages: vec![ChatMessage {
            content: "weather?".to_owned(),
            ..ChatMessage::default()
        }],
        json_schema: Some(SCHEMA.to_owned()),
        ..ChatRequest::default()
    };
    let reply = llm.complete(&request).expect("schema reply");
    let value: serde_json::Value = serde_json::from_str(&reply.text).expect("schema-shaped JSON");
    assert_eq!(value["city"], "Reykjavik");
    assert!(value["temp"].is_number());
    server.join().expect("server");
}

#[test]
fn attached_unknown_tool_is_refused_before_upstream() {
    let llm = offline();
    let request = ChatRequest {
        tools_json: Some(
            r#"[{"type":"function","function":{"name":"lookup_weather"}}]"#.to_owned(),
        ),
        messages: vec![ChatMessage {
            role: Role::Assistant,
            tool_calls: vec![ToolCallSpec {
                id: "c1".to_owned(),
                name: "missing_tool".to_owned(),
                arguments: "{}".to_owned(),
            }],
            ..ChatMessage::default()
        }],
        ..ChatRequest::default()
    };
    let error = llm
        .complete(&request)
        .expect_err("unknown tool must be refused");
    assert!(
        matches!(&error, LlmError::InvalidRequest(message) if message.contains("missing_tool"))
    );
    let stream_error = llm
        .complete_stream(&request, &mut |_| {})
        .expect_err("stream must refuse too");
    assert!(format!("{stream_error}").contains("missing_tool"));
}

#[test]
fn attached_unmappable_schema_is_named_error() {
    let llm = offline();
    let request = ChatRequest {
        json_schema: Some(r#"{"type":"unmappable"}"#.to_owned()),
        ..ChatRequest::default()
    };
    let error = llm
        .complete(&request)
        .expect_err("unmappable schema must be refused");
    assert!(
        matches!(&error, LlmError::InvalidRequest(message) if message.contains("unmappable")),
        "{error}"
    );
}
