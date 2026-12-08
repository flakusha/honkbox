//! Qwen4 chat-template parity at the DTO passthrough seam
//! (TASK-qwen4-chat-template-parity).
//!
//! llama.cpp owns template rendering; honkbox must neither reject Qwen4's
//! extra request field nor mangle its marker strings on the way to the
//! worker. The field is deliberately NOT echoed or forwarded: none of our
//! chat DTOs models it, and adding a per-model allowlist would be a lie.
//! The byte-parity delta against raw llama-server is documented in the
//! ticket Outcome, not claimed here.

use super::{ChatContent, ChatRequest, ContentPart};

/// Qwen4 analysis-channel marker set as rendered by the bumped llama.cpp
/// chat template (research §1, PR #33626).
const MARKER: &str = "<|im_start|>assistant<|channel|>analysis<|constrain|>json\n";
/// All four `reasoning_effort` levels carried by the Qwen4 template.
const LEVELS: [&str; 4] = ["xhigh", "high", "low", "off"];

fn qwen4_body(level: &str) -> serde_json::Value {
    serde_json::json!({
        "model": "llm:Qwen4-35B-A3B-Q4_K_M.gguf",
        "reasoning_effort": level,
        "messages": [
            {"role": "system", "content": "You are Qwen4. vocab_size = 248320"},
            {"role": "user", "content": [
                {"type": "text", "text": MARKER},
                {"type": "text", "text": "explain the trace<|im_end|>"}
            ]}
        ]
    })
}

/// Qwen4's extra top-level field never breaks admission, and the marker
/// text reaches the flattened wire form unchanged for every effort level.
#[test]
fn reasoning_effort_levels_pass_the_chat_dto_without_an_allowlist() {
    for level in LEVELS {
        let body = qwen4_body(level);
        let request: ChatRequest = serde_json::from_value(body).unwrap_or_else(|err| {
            panic!("Qwen4 request with reasoning_effort={level} was refused: {err}")
        });
        assert_eq!(request.messages.len(), 2, "{level}");
        assert_eq!(
            request.messages[1].content.text.as_deref(),
            Some(concat!(
                "<|im_start|>assistant<|channel|>analysis<|constrain|>json\n",
                "explain the trace<|im_end|>"
            )),
            "{level}"
        );
        let wire = serde_json::to_value(&request).expect("serialize chat request");
        assert_eq!(
            wire["messages"].as_array().map_or(0, Vec::len),
            2,
            "{level}"
        );
        assert_eq!(
            wire["messages"][1]["content"],
            concat!(
                "<|im_start|>assistant<|channel|>analysis<|constrain|>json\n",
                "explain the trace<|im_end|>"
            ),
            "{level}"
        );
        assert!(
            wire.get("reasoning_effort").is_none(),
            "honkbox does not echo or forward this llama.cpp-side field"
        );
    }
}

/// String and parts forms flatten to the same Qwen4 marker text; the
/// worker's message conversion copies `content.text` verbatim, so this is
/// the passthrough contract the route relies on.
#[test]
fn qwen4_markers_survive_string_and_parts_content_forms() {
    let expected = concat!(
        "<|im_start|>assistant<|channel|>analysis<|constrain|>json\n",
        "token id 248320<|im_end|>"
    );
    let string_form = ChatContent::text(expected);
    let parts_form = ChatContent::from_parts(vec![
        ContentPart::Text {
            text: MARKER.to_owned(),
        },
        ContentPart::Text {
            text: "token id 248320<|im_end|>".to_owned(),
        },
    ]);
    assert_eq!(string_form.text.as_deref(), Some(expected));
    assert_eq!(parts_form.text.as_deref(), Some(expected));
    assert_eq!(
        serde_json::to_string(&parts_form).expect("serialize content"),
        serde_json::to_string(&string_form).expect("serialize content")
    );
}
