//! `POST /v1/systemone` DTOs: typed choice/score/noul questions over one
//! shared state, answered with zero generated text.
//!
//! The wire shape mirrors llama.cpp's systemone contract (decision models
//! answer from a projection head, never from a sampler): `state` is the
//! shared context (raw text, a free-form object, or a chat-message array),
//! `questions` maps caller-chosen ids to one typed question each, and the
//! response maps the same ids to one typed answer each with `usage` whose
//! `output_tokens` is always `0` (a consumption assertion, not a sampler
//! counter).

use super::{ChatMessage, Deserialize, Serialize, TS, ToSchema};
use std::collections::BTreeMap;

/// GGUF `general.architecture` value marking a decision-model checkpoint
/// (llama.cpp `LLM_ARCH_VLLM_DECISION2`). The only family the route treats
/// as decision-capable; everything else is the named 501.
pub const DECISION_MODEL_ARCHITECTURE: &str = "vllm-decision2";

/// Largest option map the route accepts: the 255 laya-style ceiling per
/// llama.cpp. Smaller family caps (52 openjev-style) belong to the model,
/// not the server — the server never upscales a cap.
pub const SYSTEMONE_MAX_OPTIONS: usize = 255;

/// Shared decision state: raw text, a free-form object, or chat messages.
/// A message array carrying image parts needs a projector (the named 501);
/// unknown/video part types fail request parsing (the named 400).
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
#[serde(untagged)]
pub enum SystemOneState {
    /// Raw text state, shared by every question.
    Text(String),
    /// Free-form object state (feature dicts, structured context).
    Object(BTreeMap<String, serde_json::Value>),
    /// Chat-message array state (same `ChatMessage` shape as `/v1/chat`).
    Messages(Vec<ChatMessage>),
}

/// One typed question, keyed by caller-chosen id.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SystemOneQuestion {
    /// Pick exactly one of the named criteria (`option id` → criterion).
    Choice {
        /// What is being decided.
        instructions: String,
        /// Option id → criterion text (`2..=255` entries).
        criteria: BTreeMap<String, String>,
    },
    /// Pick exactly one level (`level` → description, laid out low→high).
    Score {
        /// What is being scored.
        instructions: String,
        /// Level → description (`2..=255` entries).
        levels: BTreeMap<String, String>,
    },
    /// Abstention gate: the model may decline instead of answering.
    Noul {
        /// When abstention is the honest answer.
        instructions: String,
    },
}

/// `POST /v1/systemone` request.
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct SystemOneRequest {
    /// Registry slug/alias or startup model; absent keeps the configured
    /// model. Unknown values are the route's 400, unchanged from chat.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Shared context for every question.
    pub state: SystemOneState,
    /// Caller-chosen id → question (at least one; ids echo in the answers).
    pub questions: BTreeMap<String, SystemOneQuestion>,
}

/// One typed answer, keyed by the question id it answers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SystemOneAnswer {
    /// The chosen option id, the full distribution, and the top confidence.
    /// Probabilities are temperature-scaled and uncalibrated — cutoffs
    /// belong per model, never in this server.
    Choice {
        /// Winning option id.
        choice: String,
        /// Option id → probability (sums to 1).
        probabilities: BTreeMap<String, f64>,
        /// Top probability (mirrors the winning entry).
        confidence: f64,
    },
    /// The chosen level and its confidence.
    Score {
        /// Winning level.
        score: String,
        /// Confidence in the winning level.
        confidence: f64,
    },
    /// Whether the model abstained, and its confidence in that call.
    Noul {
        /// `true` = declined to answer.
        abstain: bool,
        /// Confidence in the abstention call.
        confidence: f64,
    },
}

/// Token accounting for one systemone call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct SystemOneUsage {
    /// Tokens read (0 on the stub: no tokenizer runs there).
    pub input_tokens: u64,
    /// Always 0: decisions consume, they never generate.
    pub output_tokens: u64,
}

/// `POST /v1/systemone` response: same ids, typed answers, zero text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
pub struct SystemOneResponse {
    /// Question id → answer (exactly the request's ids).
    pub answers: BTreeMap<String, SystemOneAnswer>,
    /// Consumption accounting (`output_tokens` is always 0).
    pub usage: SystemOneUsage,
}

#[cfg(test)]
mod dto_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn state_accepts_text_object_and_messages() {
        let text: SystemOneState =
            serde_json::from_value(json!("shared context")).expect("text state parses");
        assert!(matches!(text, SystemOneState::Text(_)));
        let object: SystemOneState =
            serde_json::from_value(json!({"feature": 1})).expect("object state parses");
        assert!(matches!(object, SystemOneState::Object(_)));
        let messages: SystemOneState = serde_json::from_value(json!([
            {"role": "user", "content": "hi"}
        ]))
        .expect("message-array state parses");
        assert!(matches!(messages, SystemOneState::Messages(_)));
    }

    #[test]
    fn unknown_question_variant_is_rejected() {
        let request = json!({
            "state": "x",
            "questions": {"q": {"type": "video", "instructions": "watch"}}
        });
        assert!(serde_json::from_value::<SystemOneRequest>(request).is_err());
    }

    #[test]
    fn unknown_fields_are_rejected() {
        let request = json!({
            "state": "x",
            "questions": {},
            "temperature": 0.5
        });
        assert!(serde_json::from_value::<SystemOneRequest>(request).is_err());
    }

    #[test]
    fn answers_round_trip_tagged() {
        let response = SystemOneResponse {
            answers: BTreeMap::from([
                (
                    "q".to_owned(),
                    SystemOneAnswer::Choice {
                        choice: "a".to_owned(),
                        probabilities: BTreeMap::from([
                            ("a".to_owned(), 1.0),
                            ("b".to_owned(), 0.0),
                        ]),
                        confidence: 1.0,
                    },
                ),
                (
                    "r".to_owned(),
                    SystemOneAnswer::Noul {
                        abstain: true,
                        confidence: 0.5,
                    },
                ),
            ]),
            usage: SystemOneUsage {
                input_tokens: 3,
                output_tokens: 0,
            },
        };
        let value = serde_json::to_value(&response).expect("serialize");
        assert_eq!(value["answers"]["q"]["type"], "choice");
        assert_eq!(value["answers"]["r"]["type"], "noul");
        let back: SystemOneResponse = serde_json::from_value(value).expect("round trip");
        assert_eq!(back, response);
    }

    /// Non-parity guard (TASK-systemone-wire-nonparity-guard): the response
    /// carries exactly `answers` and `usage` — no `model` key. loop-lore
    /// discards any decision response it cannot validate, so adding a
    /// `model` field here would be a wire-contract change, not an
    /// additive field.
    #[test]
    fn response_keys_are_exactly_answers_and_usage() {
        let response = SystemOneResponse {
            answers: BTreeMap::from([(
                "q".to_owned(),
                SystemOneAnswer::Noul {
                    abstain: false,
                    confidence: 0.25,
                },
            )]),
            usage: SystemOneUsage {
                input_tokens: 1,
                output_tokens: 0,
            },
        };
        let value = serde_json::to_value(&response).expect("serialize");
        let keys: Vec<&str> = value
            .as_object()
            .expect("top-level JSON object")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(keys, vec!["answers", "usage"]);
        assert!(
            value.get("model").is_none(),
            "response must not carry `model`"
        );
    }

    /// `deny_unknown_fields` is active on `SystemOneRequest`: a consumer
    /// sending extra fields (e.g. `temperature`) fails deserialization —
    /// the route answers 400, it never silently ignores them.
    #[test]
    fn unknown_request_field_fails_deserialization() {
        let request = json!({
            "state": "x",
            "questions": {"q": {"type": "noul", "instructions": "gate"}},
            "temperature": 0.5
        });
        assert!(serde_json::from_value::<SystemOneRequest>(request).is_err());
    }

    /// Typed answer shapes stay string/bool as documented: `score` carries
    /// a string level plus numeric confidence (never a numeric score), and
    /// `noul` carries `abstain: bool` (never a 0..=1 numeric).
    #[test]
    fn score_and_noul_answer_shapes_stay_string_and_bool() {
        let score = SystemOneAnswer::Score {
            score: "high".to_owned(),
            confidence: 0.9,
        };
        let value = serde_json::to_value(&score).expect("serialize score");
        assert_eq!(value["type"], "score");
        assert!(value["score"].is_string(), "score level must stay a string");
        assert!(value["confidence"].is_number());
        serde_json::from_value::<SystemOneAnswer>(value).expect("score round trip");

        let noul = SystemOneAnswer::Noul {
            abstain: true,
            confidence: 0.4,
        };
        let value = serde_json::to_value(&noul).expect("serialize noul");
        assert_eq!(value["type"], "noul");
        assert!(value["abstain"].is_boolean(), "abstain must stay a bool");
        assert!(value["confidence"].is_number());
        serde_json::from_value::<SystemOneAnswer>(value).expect("noul round trip");
    }

    /// Choice `criteria` is `String`-only: a consumer payload with `null`
    /// criterion values (the loop-lore builder shape) fails
    /// deserialization instead of being coerced.
    #[test]
    fn choice_criteria_is_string_only() {
        let request = json!({
            "state": "x",
            "questions": {"q": {
                "type": "choice",
                "instructions": "pick",
                "criteria": {"a": null}
            }}
        });
        assert!(serde_json::from_value::<SystemOneRequest>(request).is_err());
    }
}
