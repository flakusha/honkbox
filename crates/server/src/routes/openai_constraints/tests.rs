use super::*;

#[test]
fn upstream_status_maps_to_gateway_errors() {
    let loading = LlmError::Upstream {
        status: 503,
        message: "loading".to_owned(),
    };
    assert_eq!(llm_error_class(&loading).0, StatusCode::SERVICE_UNAVAILABLE);
    let gone = LlmError::Upstream {
        status: 404,
        message: "gone".to_owned(),
    };
    assert_eq!(llm_error_class(&gone).0, StatusCode::BAD_GATEWAY);
}

#[test]
fn top_p_is_forwarded_to_worker_sampler() {
    let req: OpenAiChatRequest = serde_json::from_value(serde_json::json!({
        "model": "llm:fake.gguf",
        "messages": [{"role": "user", "content": "hi"}],
        "top_p": 0.8
    }))
    .expect("request");
    let constraints = resolve_constraints(&req).expect("constraints");
    assert_eq!(constraints.sampler.top_p, Some(0.8));
}

#[test]
fn cancellation_is_an_explicit_marker() {
    let (status, code, message) = llm_error_class(&LlmError::Cancelled);
    assert_eq!(status, StatusCode::REQUEST_TIMEOUT);
    assert_eq!(code, "cancelled");
    assert_eq!(message, "chat cancelled");
}
