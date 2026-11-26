//! Chat message DTOs: roles, content parts, tool calls, and the message.

use super::{Deserialize, Serialize, TS, ToSchema};

/// Chat role.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    /// Human / caller turn.
    User,
    /// Model turn.
    Assistant,
    /// System instructions.
    System,
    /// Tool result turn (`REQ-3`); pairs with `tool_call_id`.
    Tool,
}

/// One tool call as it appears on an assistant message (`REQ-3`).
/// `arguments` is a JSON-encoded **string**, exactly as `OpenAI` clients
/// exchange it.
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
pub struct ToolCall {
    /// Call id (unique per response on replies; echoed by `role: "tool"`
    /// messages as `tool_call_id`).
    #[serde(default)]
    pub id: String,
    /// Always `"function"`.
    #[serde(rename = "type")]
    pub call_type: ToolCallType,
    /// The invoked function.
    pub function: FunctionCall,
}

/// Flavor of a tool call. Only `OpenAI` function calls are supported.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "lowercase")]
pub enum ToolCallType {
    /// A named function call.
    #[default]
    Function,
}

/// Function invocation payload of a [`ToolCall`].
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
pub struct FunctionCall {
    /// Tool name.
    pub name: String,
    /// The arguments, as a JSON-encoded string ("{\"city\":\"Reykjavik\"}").
    #[serde(default)]
    pub arguments: String,
}

/// One `OpenAI` content part (REQ-8). Parsed from the widened
/// `ChatMessage.content` array form; text parts flatten into the message
/// text, `image_url` parts are flagged for the explicit vision refusal.
/// Requests naming any other `type` are a deserialization 400 naming the
/// offending type.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    /// Plain text.
    Text {
        /// The text itself.
        text: String,
    },
    /// An image reference (data URI or http(s) URL). Vision-capable models
    /// (a sibling `mmproj*.gguf` projector or an operator
    /// `capabilities.vision` override) accept the part; models without a
    /// vision backend reject the request with an explicit 400
    /// (`vision not supported by backend`), never a silent drop.
    ImageUrl {
        /// The image reference.
        image_url: ImageUrl,
    },
}

/// `image_url` part payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct ImageUrl {
    /// Data URI or http(s) URL.
    pub url: String,
}

/// Widened `ChatMessage.content` (REQ-8). Deserializes from a plain
/// string, `null`, a missing field, or the `OpenAI` content-parts array:
/// `text` parts concatenate into `text` (order preserved, no separator —
/// the `OpenAI` flattening), `image_url` parts set `has_image` and are
/// retained (with their text offset) for the vision path, any other part
/// type is a deserialization error naming the type. Serializes **always**
/// as the plain string or `null` — the flattened text — so the response
/// wire shape (`string | null`), the TS bindings and every existing
/// consumer stay byte-for-byte identical, and image payloads never echo
/// back. A vision-capable model (an mmproj projector discovered next to
/// the weights, or an operator override) accepts the images; without one
/// the chat routes reject the request explicitly (400), never a silent
/// drop.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ChatContent {
    /// Flattened text of the message (`None` = absent/`null`).
    pub text: Option<String>,
    /// At least one `image_url` part was present in the request.
    pub has_image: bool,
    /// `image_url` parts in request order, with their flattened-text
    /// offsets; empty when the message carried none. Request-side only —
    /// never serialized (the wire form stays the flattened text, so image
    /// payloads never echo back).
    pub images: Vec<ChatImageRef>,
    /// Original ordered request parts. `None` preserves the null/missing form;
    /// `Some` retains string and array boundaries for lossless internal
    /// transforms. Never serialized: the wire shape stays `string | null`.
    pub parts: Option<Vec<ContentPart>>,
}

/// One `image_url` part as received (vision chat): the raw `url` string
/// plus the byte offset it occupied in the flattened message text — the
/// splice point for the media marker the worker tokenizes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatImageRef {
    /// `image_url.url` verbatim (a `data:` URI, or whatever else the
    /// request carried).
    pub url: String,
    /// Byte offset into the flattened `text` where this part sat.
    pub text_offset: usize,
}

impl ChatContent {
    /// Plain-text content (reply shape; no image flag).
    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        let text = text.into();
        Self {
            text: Some(text.clone()),
            has_image: false,
            images: Vec::new(),
            parts: Some(vec![ContentPart::Text { text }]),
        }
    }

    /// Rebuild flattened text and image offsets from ordered request parts.
    #[must_use]
    pub fn from_parts(parts: Vec<ContentPart>) -> Self {
        let mut flat = String::new();
        let mut images = Vec::new();
        for part in &parts {
            match part {
                ContentPart::Text { text } => flat.push_str(text),
                ContentPart::ImageUrl { image_url } => images.push(ChatImageRef {
                    url: image_url.url.clone(),
                    text_offset: flat.len(),
                }),
            }
        }
        let text = (!flat.is_empty()).then_some(flat);
        let has_image = !images.is_empty();
        Self {
            text,
            has_image,
            images,
            parts: Some(parts),
        }
    }

    /// Original ordered request parts, when the request carried a string or
    /// parts array. Null/missing content returns `None`.
    #[must_use]
    pub fn ordered_parts(&self) -> Option<&[ContentPart]> {
        self.parts.as_deref()
    }

    /// Flattened text with `marker` spliced in at each `image_url` part's
    /// offset (vision chat): the string the worker tokenizes so media
    /// embeddings land where the client put the parts. A `None` text with
    /// images renders as one marker per image (image-only message).
    #[must_use]
    pub fn text_with_media_markers(&self, marker: &str) -> String {
        let mut out = self.text.clone().unwrap_or_default();
        // Offsets index the pre-splice text; inserting from the end keeps
        // every not-yet-inserted offset valid.
        for image in self.images.iter().rev() {
            let at = image.text_offset.min(out.len());
            out.insert_str(at, marker);
        }
        out
    }

    /// Parse the wire form: string | null | array of parts.
    pub(crate) fn parse(value: &serde_json::Value) -> Result<Self, String> {
        match value {
            serde_json::Value::Null => Ok(Self::default()),
            serde_json::Value::String(text) => Ok(Self::text(text.clone())),
            serde_json::Value::Array(parts) => {
                let mut parsed = Vec::with_capacity(parts.len());
                for part in parts {
                    let Some(object) = part.as_object() else {
                        return Err(format!(
                            "content part must be an object with a `type` field, got {part}"
                        ));
                    };
                    let value = match object.get("type").and_then(serde_json::Value::as_str) {
                        Some("text") => {
                            let text = object
                                .get("text")
                                .and_then(serde_json::Value::as_str)
                                .ok_or("text part requires a string `text` field")?;
                            ContentPart::Text {
                                text: text.to_owned(),
                            }
                        }
                        Some("image_url") => {
                            let url = object
                                .get("image_url")
                                .and_then(|image| image.get("url"))
                                .and_then(serde_json::Value::as_str)
                                .ok_or("image_url part requires a string `image_url.url` field")?;
                            ContentPart::ImageUrl {
                                image_url: ImageUrl {
                                    url: url.to_owned(),
                                },
                            }
                        }
                        Some(other) => {
                            return Err(format!(
                                "unsupported content part type {other:?}: supported types are `text` and `image_url`"
                            ));
                        }
                        None => {
                            return Err("content part requires a string `type` field".to_owned());
                        }
                    };
                    parsed.push(value);
                }
                Ok(Self::from_parts(parsed))
            }
            other => Err(format!(
                "content must be a string, null, or an array of content parts, got {other}"
            )),
        }
    }
}

impl Serialize for ChatContent {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match &self.text {
            Some(text) => serializer.serialize_str(text),
            None => serializer.serialize_none(),
        }
    }
}

impl<'de> Deserialize<'de> for ChatContent {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        Self::parse(&value).map_err(serde::de::Error::custom)
    }
}

/// One chat message.
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
pub struct ChatMessage {
    /// Who said it.
    pub role: ChatRole,
    /// Message content (REQ-8): accepts the plain string, `null` (the
    /// assistant-with-`tool_calls` shape), or the `OpenAI` content-parts
    /// array; always serializes as `string | null`. Carrying an
    /// `image_url` part is an explicit 400 upstream, never a silent drop.
    #[serde(default)]
    #[ts(type = "string | null")]
    #[schema(value_type = String, nullable)]
    pub content: ChatContent,
    /// Assistant turn: tool calls the model already made (`REQ-3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// `role: "tool"` turn: id of the assistant tool call this message
    /// answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}
