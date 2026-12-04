//! Native chat DTOs: the per-request residency override plus the honkbox
//! chat request/response pair.

use super::{ChatMessage, Deserialize, Serialize, TS, ToSchema};

/// Per-request residency override accepted as `keep_alive` on chat and
/// embeddings requests. Absent (the default) keeps the entry's configured
/// window; `-1`/`null` pins for the session; `0` unloads after the request;
/// a positive integer or duration string extends the window up to the
/// configured cap. Malformed values are a deserialization 400.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum KeepAlive {
    /// Field absent: keep the configured/default window.
    #[default]
    Default,
    /// `-1` or JSON `null`: pin for this session (no idle eviction).
    Pin,
    /// `0`: use for this request, then unload once holders drain.
    Unload,
    /// Positive seconds, from an integer or a duration string.
    Seconds(u64),
}

impl KeepAlive {
    /// `true` only for the absent-field case.
    #[must_use]
    pub fn is_default(&self) -> bool {
        matches!(self, Self::Default)
    }

    /// Canonical value echoed in the residency readout.
    #[must_use]
    pub fn echo(self) -> Option<String> {
        match self {
            Self::Default => None,
            Self::Pin => Some("null".to_owned()),
            Self::Unload => Some("0".to_owned()),
            Self::Seconds(secs) => Some(secs.to_string()),
        }
    }

    fn parse(text: &str) -> Option<Self> {
        let text = text.trim();
        if text == "-1" || text.eq_ignore_ascii_case("null") {
            return Some(Self::Pin);
        }
        if text == "0" {
            return Some(Self::Unload);
        }
        let (digits, multiplier) = match text.as_bytes().last() {
            Some(b's') => (&text[..text.len() - 1], 1),
            Some(b'm') => (&text[..text.len() - 1], 60),
            Some(b'h') => (&text[..text.len() - 1], 3600),
            _ => (text, 1),
        };
        let secs = digits.parse::<u64>().ok()?;
        secs.checked_mul(multiplier).map(Self::Seconds)
    }
}

impl Serialize for KeepAlive {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match *self {
            Self::Default => serializer.serialize_none(),
            Self::Pin => serializer.serialize_str("-1"),
            Self::Unload => serializer.serialize_str("0"),
            Self::Seconds(secs) => serializer.serialize_u64(secs),
        }
    }
}

impl<'de> Deserialize<'de> for KeepAlive {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let invalid = || {
            serde::de::Error::custom(
                "keep_alive must be -1, 0, positive seconds, a duration string, or null",
            )
        };
        match serde_json::Value::deserialize(deserializer)? {
            serde_json::Value::Null => Ok(Self::Pin),
            serde_json::Value::Number(number) => {
                if let Some(secs) = number.as_u64() {
                    return Ok(if secs == 0 {
                        Self::Unload
                    } else {
                        Self::Seconds(secs)
                    });
                }
                if let Some(-1) = number.as_i64() {
                    return Ok(Self::Pin);
                }
                Err(invalid())
            }
            serde_json::Value::String(text) => Self::parse(&text).ok_or_else(invalid),
            _ => Err(invalid()),
        }
    }
}

/// Caller-declared K/V layout of a reusable prefix. Reuse requires an exact
/// match with the resident layout under the verified identity; a mismatch is
/// rejected, never replayed against a different K/V shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct PrefixLayoutSpec {
    /// Cached prefix length in tokens.
    pub prefix_tokens: u32,
    /// Number of cached transformer layers.
    pub layers: u32,
    /// Per-layer K/V width.
    pub kv_dim: u32,
    /// K/V element type: `"f16"` or `"q8_0"`. Unknown values are rejected.
    pub quant: String,
}

/// Chat completion request.
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
pub struct ChatRequest {
    /// Model id (informational; the backend is chosen by the server).
    pub model: String,
    /// Conversation turns.
    pub messages: Vec<ChatMessage>,
    /// Max tokens to generate; backend default when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Sampling temperature; backend default when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Per-request residency budget for this model's swap entry, in seconds
    /// (NEW-8; the Ollama `keep_alive` / LM Studio `ttl` analog). The entry's
    /// effective window is `max(remaining, this)`, capped at
    /// `[swap] max_ttl_secs`; `0` = use-then-unload, still shielded by the
    /// remaining window so it cannot thrash. Values over the cap are clamped
    /// at the route (`warn!`, never a 400); `[swap] pin` entries ignore it
    /// entirely. Ignored when the swap manager is off (stub backends,
    /// `[swap] enabled = false`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl_seconds: Option<u64>,
    /// Additive Ollama-style residency override. Takes precedence over
    /// `ttl_seconds` when present; over-cap seconds are clamped, never a 400.
    #[serde(default, skip_serializing_if = "KeepAlive::is_default")]
    #[ts(type = "string | number | null")]
    #[schema(value_type = String)]
    pub keep_alive: KeepAlive,
    /// Per-request LLM feature knobs (TASK-llm-inference-feature-gating):
    /// each field is validated at admission against `GET /v1/capabilities`
    /// — an unknown knob or an above-capability value is a 400, never a
    /// silent clamp. `None` keeps the configured defaults.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub features: Option<RequestFeatures>,
    /// Explicit K/V layout of a prefix the caller expects this pipeline to
    /// reuse. Absent = ordinary admission; present = exact identity+layout
    /// reuse, miss = ordinary admission, mismatch = 409.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_layout: Option<PrefixLayoutSpec>,
}

/// The `features` object accepted on both chat surfaces. Unknown fields
/// are a deserialization error (a 400 at the route) — a knob this server
/// does not know is never silently ignored.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct RequestFeatures {
    /// Speculative decoding request (draft sessions). Rejected with the
    /// named `capability_unavailable` 400 unless
    /// `capabilities.features.spec_decoding.enabled` is `true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_decoding: Option<SpecDecodingFeatures>,
    /// KV cache element type for this request (`f16`/`q8_0`/`q4_0`/`bf16`/
    /// `iq4_nl`). Must be one of the advertised
    /// `capabilities.features.kv_quant` types; the override replaces the
    /// configured default for this request (a resident built with another
    /// type is reloaded, never reused).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_cache_quant: Option<String>,
}

/// The speculative-decoding knob set (`features.spec_decoding`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct SpecDecodingFeatures {
    /// Ask for speculative decoding on this request.
    pub enabled: bool,
    /// Requested draft depth; must be `<=` the advertised
    /// `spec_decoding.max_draft` (`0` = none advertised → any `>0`
    /// is a 400). Absent = the server default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_draft: Option<u32>,
}

#[cfg(test)]
mod features_tests {
    use super::super::OpenAiChatRequest;
    use super::*;

    #[test]
    fn features_parse_and_round_trip() {
        let parsed: RequestFeatures = serde_json::from_str(
            r#"{"spec_decoding": {"enabled": true, "max_draft": 4}, "kv_cache_quant": "q8_0"}"#,
        )
        .expect("valid features");
        assert_eq!(
            parsed,
            RequestFeatures {
                spec_decoding: Some(SpecDecodingFeatures {
                    enabled: true,
                    max_draft: Some(4),
                }),
                kv_cache_quant: Some("q8_0".to_owned()),
            }
        );
        // Both surfaces accept the same object.
        let openai: OpenAiChatRequest =
            serde_json::from_str(r#"{"messages": [], "features": {"kv_cache_quant": "f16"}}"#)
                .expect("openai request with features");
        assert_eq!(
            openai.features.expect("features").kv_cache_quant.as_deref(),
            Some("f16")
        );
        let native: ChatRequest = serde_json::from_str(
            r#"{"model": "m", "messages": [], "features": {"kv_cache_quant": "f16"}}"#,
        )
        .expect("native request with features");
        assert!(native.features.is_some());
        // Absent features = None (serde default).
        let plain: ChatRequest =
            serde_json::from_str(r#"{"model": "m", "messages": []}"#).expect("plain");
        assert!(plain.features.is_none());
    }

    #[test]
    fn unknown_feature_knobs_are_rejected() {
        let err = serde_json::from_str::<RequestFeatures>(r#"{"made_up_knob": 1}"#)
            .expect_err("deny_unknown_fields");
        assert!(err.to_string().contains("unknown field"), "{err}");
        // Nested too: an unknown field inside spec_decoding is a 400.
        let err = serde_json::from_str::<RequestFeatures>(
            r#"{"spec_decoding": {"enabled": true, "mode": "eagle3"}}"#,
        )
        .expect_err("nested deny_unknown_fields");
        assert!(err.to_string().contains("unknown field"), "{err}");
    }
}

/// Chat completion response.
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
pub struct ChatResponse {
    /// Which backend produced this.
    pub backend_id: String,
    /// Generated text.
    pub text: String,
    /// Number of generated tokens.
    pub tokens: u32,
    /// Wall-clock time in milliseconds.
    pub millis: u64,
    /// Prompt prefill time in milliseconds (includes vision projector eval when present).
    #[serde(default)]
    pub prefill_ms: u64,
    /// Token decode loop time in milliseconds (includes sampling).
    #[serde(default)]
    pub decode_ms: u64,
    /// Cumulative sampler time in milliseconds (subset of `decode_ms`).
    #[serde(default)]
    pub sampler_ms: u64,
    /// Multimodal projector evaluation time in milliseconds (omitted on text-only requests).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projector_ms: Option<u64>,
    /// Speculative tokens drafted during this request (`0` when speculative decoding is off).
    #[serde(default)]
    pub drafted: u32,
    /// Speculative tokens accepted during this request (`0` when speculative decoding is off).
    #[serde(default)]
    pub accepted: u32,
}

#[cfg(test)]
mod response_timing_tests {
    use super::*;

    #[test]
    fn chat_response_timings_are_additive_and_omit_absent_projector() {
        let legacy: ChatResponse =
            serde_json::from_str(r#"{"backend_id":"stub-llm","text":"ok","tokens":1,"millis":12}"#)
                .expect("legacy payload deserializes with zeroed timing defaults");
        assert_eq!(legacy.millis, 12);
        assert_eq!(legacy.prefill_ms, 0);
        assert_eq!(legacy.decode_ms, 0);
        assert_eq!(legacy.sampler_ms, 0);
        assert_eq!(legacy.projector_ms, None);
        assert_eq!(legacy.drafted, 0);
        assert_eq!(legacy.accepted, 0);

        let serialized = serde_json::to_value(&legacy).expect("serialize text-only response");
        assert!(
            serialized.get("projector_ms").is_none(),
            "text-only response should omit projector_ms: {serialized}"
        );

        let vision = ChatResponse {
            projector_ms: Some(7),
            prefill_ms: 9,
            decode_ms: 3,
            sampler_ms: 1,
            drafted: 4,
            accepted: 3,
            ..legacy
        };
        let vision_json = serde_json::to_value(&vision).expect("serialize vision response");
        assert_eq!(vision_json["projector_ms"], 7);
        assert_eq!(vision_json["prefill_ms"], 9);
        assert_eq!(vision_json["decode_ms"], 3);
        assert_eq!(vision_json["sampler_ms"], 1);
        assert_eq!(vision_json["drafted"], 4);
        assert_eq!(vision_json["accepted"], 3);
    }
}
