//! DTOs for `POST /v1/tokenize` (FEAT-tokenize-count-endpoint).

use super::{ChatMessage, Deserialize, Serialize, TS, ToSchema};

/// Prompt to tokenize against the resident chat model. Exactly one of
/// `prompt` and `messages` must be present.
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
pub struct TokenizeRequest {
    /// Catalog slug/alias of the resident chat model.
    pub model: String,
    /// Raw text to tokenize (no chat template applied).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// Conversation turns to render with the model's chat template.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub messages: Option<Vec<ChatMessage>>,
}

/// Exact token ids and count for [`TokenizeRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct TokenizeResponse {
    /// Token ids from the model tokenizer, BOS included where applicable.
    pub tokens: Vec<u32>,
    /// Number of token ids (never inferred from a word count).
    pub count: u32,
}

/// Advertisement for `POST /v1/tokenize` on `GET /v1/capabilities`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct TokenizeCapability {
    /// Whether the configured chat backend implements the tokenizer seam.
    pub enabled: bool,
    /// Route path served when `enabled`.
    pub path: String,
}
