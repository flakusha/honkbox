use super::*;
use honkbox_llm_worker::{ChatImage, ChatMessage, Role, SamplerParams, ToolCallSpec};

fn request() -> ChatRequest {
    ChatRequest {
        messages: vec![ChatMessage {
            content: "hello".to_owned(),
            ..ChatMessage::default()
        }],
        ..ChatRequest::default()
    }
}

#[test]
fn ash_sampling_greedy_ties_choose_lowest_id() {
    let mut req = request();
    req.temperature = Some(0.0);
    req.seed = Some(7);
    let mut sampler = TokenSampler::from_request(&req).expect("sampler");
    assert_eq!(sampler.sample(&[2.0, 2.0, -1.0]).expect("sample"), 0);
}

#[test]
fn ash_sampling_seeded_golden() {
    let mut req = request();
    req.temperature = Some(0.7);
    req.seed = Some(42);
    req.sampler = SamplerParams {
        top_k: Some(4),
        top_p: Some(0.8),
        ..SamplerParams::default()
    };
    let mut sampler = TokenSampler::from_request(&req).expect("sampler");
    let logits = [0.0, 1.0, 2.0, 3.0, f32::NEG_INFINITY];
    let tokens = (0..12)
        .map(|_| sampler.sample(&logits).expect("sample"))
        .collect::<Vec<_>>();
    assert_eq!(tokens, [3, 3, 3, 3, 3, 2, 3, 3, 3, 3, 3, 3]);
}

#[test]
fn ash_sampling_top_k_and_nucleus_boundaries() {
    let mut req = request();
    req.temperature = Some(1.0);
    req.seed = Some(9);
    req.sampler = SamplerParams {
        top_k: Some(1),
        top_p: Some(1.0),
        ..SamplerParams::default()
    };
    let mut sampler = TokenSampler::from_request(&req).expect("sampler");
    assert_eq!(sampler.sample(&[0.0, 5.0, 4.0]).expect("sample"), 1);

    req.sampler.top_k = Some(0);
    req.sampler.top_p = Some(f32::MIN_POSITIVE);
    let mut sampler = TokenSampler::from_request(&req).expect("sampler");
    assert_eq!(sampler.sample(&[0.0, 5.0, 4.0]).expect("sample"), 1);
}

#[test]
fn ash_sampling_rejects_invalid_parameters_and_logits() {
    for temperature in [Some(-1.0), Some(f32::NAN), Some(f32::INFINITY)] {
        let mut req = request();
        req.temperature = temperature;
        assert!(matches!(
            TokenSampler::from_request(&req),
            Err(LlmError::InvalidRequest(message)) if message.contains("temperature")
        ));
    }
    for top_p in [Some(0.0), Some(-0.1), Some(1.1), Some(f32::NAN)] {
        let mut req = request();
        req.sampler.top_p = top_p;
        assert!(matches!(
            TokenSampler::from_request(&req),
            Err(LlmError::InvalidRequest(message)) if message.contains("top_p")
        ));
    }
    let mut sampler = TokenSampler::from_request(&request()).expect("sampler");
    for logits in [
        vec![],
        vec![f32::NAN],
        vec![f32::INFINITY],
        vec![f32::NEG_INFINITY],
    ] {
        assert!(matches!(sampler.sample(&logits), Err(LlmError::Decode(_))));
    }
}

#[test]
fn ash_sampling_rejects_unsupported_fields_by_name() {
    let mut req = request();
    req.sampler.min_p = Some(0.1);
    let error = validate_request(&req).expect_err("unsupported");
    assert!(error.to_string().contains("min_p"));
    req = request();
    req.tools_json = Some("[]".to_owned());
    let error = validate_request(&req).expect_err("unsupported");
    assert!(error.to_string().contains("tools_json"));
}

#[test]
fn ash_sampling_rejects_unsupported_message_fields_by_name() {
    let mut req = request();
    req.messages[0].role = Role::Tool;
    assert!(
        validate_request(&req)
            .expect_err("tool role")
            .to_string()
            .contains("messages[0].role=tool")
    );

    req = request();
    req.messages[0].tool_calls.push(ToolCallSpec {
        id: String::new(),
        name: "lookup".to_owned(),
        arguments: "{}".to_owned(),
    });
    assert!(
        validate_request(&req)
            .expect_err("tool calls")
            .to_string()
            .contains("messages[0].tool_calls")
    );

    req = request();
    req.messages[0].tool_call_id = Some("call-1".to_owned());
    assert!(
        validate_request(&req)
            .expect_err("tool call id")
            .to_string()
            .contains("messages[0].tool_call_id")
    );

    req = request();
    req.messages[0].images.push(ChatImage::new(vec![1, 2, 3]));
    assert!(
        validate_request(&req)
            .expect_err("images")
            .to_string()
            .contains("messages[0].images")
    );

    req = request();
    req.max_tokens = Some(0);
    assert!(
        validate_request(&req)
            .expect_err("zero max tokens")
            .to_string()
            .contains("max_tokens")
    );
}

#[test]
fn ash_sampling_stops_on_eos_without_counting_it() {
    let mut req = request();
    req.temperature = Some(0.0);
    req.max_tokens = Some(4);
    let mut sampler = TokenSampler::from_request(&req).expect("sampler");
    let result = sampler
        .generate(
            2,
            StopRules {
                context_limit: 8,
                eos: &[2],
            },
            &RequestCancel::new(),
            |step| {
                Ok(vec![
                    if step == 1 { 0.0 } else { 1.0 },
                    0.0,
                    if step == 1 { 2.0 } else { -1.0 },
                ])
            },
            |token| Ok(char::from(b'a' + u8::try_from(token).expect("tiny fixture")).to_string()),
            None,
        )
        .expect("generate");
    assert_eq!(result.text, "a");
    assert_eq!(result.tokens, 1);
    assert_eq!(result.stop, StopCause::Eos);
}

#[test]
fn ash_sampling_context_overflow_fails_before_logits() {
    let mut req = request();
    req.max_tokens = Some(3);
    let mut sampler = TokenSampler::from_request(&req).expect("sampler");
    let result = sampler.generate(
        6,
        StopRules {
            context_limit: 8,
            eos: &[],
        },
        &RequestCancel::new(),
        |_| panic!("logits must not be requested"),
        |_| Ok(String::new()),
        None,
    );
    assert!(matches!(result, Err(LlmError::Context(_))));
}

#[test]
fn ash_sampling_stream_and_nonstream_are_token_identical() {
    let mut req = request();
    req.temperature = Some(0.7);
    req.seed = Some(11);
    req.max_tokens = Some(3);
    let run = |stream: bool| {
        let mut sampler = TokenSampler::from_request(&req).expect("sampler");
        let mut emitted = Vec::new();
        let mut sink = |piece: &str| emitted.push(piece.to_owned());
        let result = sampler
            .generate(
                1,
                StopRules {
                    context_limit: 8,
                    eos: &[],
                },
                &RequestCancel::new(),
                |step| {
                    Ok(vec![
                        f32::from(u16::try_from(step).expect("tiny fixture")),
                        1.0,
                        0.0,
                    ])
                },
                |token| {
                    Ok(char::from(b'a' + u8::try_from(token).expect("tiny fixture")).to_string())
                },
                stream.then_some(&mut sink as &mut dyn FnMut(&str)),
            )
            .expect("generate");
        (result, emitted)
    };
    let (plain, _) = run(false);
    let (streamed, emitted) = run(true);
    assert_eq!(plain, streamed);
    assert_eq!(emitted.concat(), plain.text);
}

#[test]
fn ash_sampling_cancellation_never_returns_partial_success() {
    let mut req = request();
    req.temperature = Some(0.0);
    req.max_tokens = Some(3);
    let mut sampler = TokenSampler::from_request(&req).expect("sampler");
    let cancel = RequestCancel::new();
    cancel.cancel();
    let mut emitted = Vec::new();
    let result = sampler.generate(
        1,
        StopRules {
            context_limit: 8,
            eos: &[],
        },
        &cancel,
        |_| panic!("cancelled before prefill"),
        |_| Ok(String::new()),
        Some(&mut |piece| emitted.push(piece.to_owned())),
    );
    assert!(matches!(result, Err(LlmError::Cancelled)));
    assert_eq!(emitted.len(), 0);

    let cancel = RequestCancel::new();
    let result = sampler.generate(
        1,
        StopRules {
            context_limit: 8,
            eos: &[],
        },
        &cancel,
        |_| Ok(vec![1.0, 0.0]),
        |_| Ok("x".to_owned()),
        Some(&mut |_| cancel.cancel()),
    );
    assert!(matches!(result, Err(LlmError::Cancelled)));
}
