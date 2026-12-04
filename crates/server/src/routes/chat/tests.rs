use super::*;
use tokio_util::sync::CancellationToken;

#[tokio::test]
async fn job_cancel_watcher_sets_only_its_request_cancel() {
    let token = CancellationToken::new();
    let request_cancel = RequestCancel::new();
    let sibling = RequestCancel::new();
    let handle = watch_job_cancel(token.clone(), request_cancel.clone());

    token.cancel();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
    while !request_cancel.is_cancelled() && std::time::Instant::now() < deadline {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    assert!(
        request_cancel.is_cancelled(),
        "job cancel did not reach the reader"
    );
    assert!(!sibling.is_cancelled(), "sibling request was cancelled");
    handle.abort();
}

#[test]
fn chat_response_dto_forwards_phase_timings_and_speculative_counts() {
    let text_only = chat_response_dto(honkbox_llm_worker::ChatResponse {
        backend_id: "stub-llm".to_owned(),
        text: "hello".to_owned(),
        tokens: 1,
        prompt_tokens: 4,
        tool_calls: Vec::new(),
        millis: 15,
        prefill_ms: 6,
        decode_ms: 8,
        sampler_ms: 2,
        projector_ms: None,
        drafted: 0,
        accepted: 0,
    });
    let json = serde_json::to_value(&text_only).expect("serialize text-only dto");
    assert_eq!(json["millis"], 15);
    assert_eq!(json["prefill_ms"], 6);
    assert_eq!(json["decode_ms"], 8);
    assert_eq!(json["sampler_ms"], 2);
    assert!(json.get("projector_ms").is_none());
    assert_eq!(json["drafted"], 0);
    assert_eq!(json["accepted"], 0);

    let vision = chat_response_dto(honkbox_llm_worker::ChatResponse {
        backend_id: "llama-cpp-vulkan".to_owned(),
        text: "cat".to_owned(),
        tokens: 1,
        prompt_tokens: 20,
        tool_calls: Vec::new(),
        millis: 40,
        prefill_ms: 25,
        decode_ms: 14,
        sampler_ms: 3,
        projector_ms: Some(18),
        drafted: 5,
        accepted: 4,
    });
    let vision_json = serde_json::to_value(&vision).expect("serialize vision dto");
    assert_eq!(vision_json["projector_ms"], 18);
    assert_eq!(vision_json["drafted"], 5);
    assert_eq!(vision_json["accepted"], 4);
}
