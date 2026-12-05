//! OpenAI-compatible chat DTOs: tool definitions, `tool_choice`,
//! `response_format`, and the `/v1/chat/completions` wire types.

use super::{
    ChatMessage, ChatRole, Deserialize, KeepAlive, RequestFeatures, Serialize, TS, ToSchema,
    ToolCallType,
};

/// One `OpenAI` tool definition (`REQ-3`).
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
pub struct ChatTool {
    /// Always `"function"`.
    #[serde(rename = "type")]
    pub tool_type: ToolType,
    /// The callable function.
    pub function: FunctionDefinition,
}

/// Flavor of a tool definition. Only `OpenAI` function tools are supported.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "lowercase")]
pub enum ToolType {
    /// A named function tool.
    #[default]
    Function,
}

/// Callable function description (`tools[].function`).
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
pub struct FunctionDefinition {
    /// Tool name.
    pub name: String,
    /// What the function does (model-facing hint).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// JSON Schema of the arguments object. Arbitrary JSON: it is forwarded
    /// to the schema→grammar converter verbatim.
    #[serde(default)]
    #[schema(value_type = Object)]
    pub parameters: serde_json::Value,
}

/// `OpenAI` `tool_choice` (`REQ-3`): a mode string or a named function.
/// Everything except `"none"` is clamped to `auto` behavior (tools are
/// offered; the model decides) — no rejection. The clamp is disclosed, not
/// silent: `Capabilities::tools` publishes the exact honored/clamped
/// vocabulary machine-readably before the client sends.
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
#[serde(untagged)]
pub enum ToolChoiceSpec {
    /// `"auto"`, `"none"`, `"required"`, or `"any"`.
    Mode(String),
    /// `{"type":"function","function":{"name":…}}`.
    Named {
        /// The named function.
        function: NamedFunction,
    },
}

/// Named function payload of [`ToolChoiceSpec::Named`].
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
pub struct NamedFunction {
    /// Tool name to steer the model towards.
    pub name: String,
}

impl ToolChoiceSpec {
    /// `tool_choice` string modes the chat routes honor verbatim: `"auto"`
    /// (tools offered, the model decides — the default behavior) and
    /// `"none"` (tools rendered for context but never called). Vocabulary
    /// note: the vendored llama.cpp binding (`llama-cpp-4` 0.11.0,
    /// `ToolChoice`) additionally exposes a grammar-enforced `required`;
    /// honkbox keeps `"required"` clamped to `"auto"` pending an exact-
    /// choice consumer (TASK-llm-tool-choice-contract optional follow-up).
    pub const HONORED_MODES: [&str; 2] = ["auto", "none"];
    /// `tool_choice` string modes accepted but clamped to `"auto"`
    /// behavior — never a 400; disclosed in `Capabilities::tools`.
    pub const CLAMPED_MODES: [&str; 2] = ["required", "any"];

    /// True when tool calls must not be offered (`"none"`). Any other
    /// value — `auto`, `required`, `any`, named — samples with tools
    /// available (clamped to `auto`).
    #[must_use]
    pub fn suppresses_tools(&self) -> bool {
        matches!(self, Self::Mode(mode) if mode == "none")
    }
}

/// Chat tool-calling fidelity (`Capabilities::tools`; REQ-3): the exact
/// `tool_choice` / `parallel_tool_calls` contract of the `OpenAI` chat
/// routes, published machine-readably so no request is silently downgraded
/// — a client can read the clamp and the ignored flag before it sends.
/// `tool_choice_honored` is exhaustive (`"none"` is the only mode that
/// changes generation); `tool_choice_clamped` lists the standard `OpenAI`
/// modes and is NOT exhaustive: this is an untagged string field, so any
/// other unrecognized value is accepted and behaves as `"auto"` too.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ToolCallingCapability {
    /// `tool_choice` string modes honored verbatim
    /// ([`ToolChoiceSpec::HONORED_MODES`]).
    pub tool_choice_honored: Vec<String>,
    /// `tool_choice` string modes accepted but clamped to `"auto"`
    /// behavior ([`ToolChoiceSpec::CLAMPED_MODES`]); never a 400. Not
    /// exhaustive: any unrecognized value is accepted and behaves as
    /// `"auto"` too. The named-function form clamps the same way.
    pub tool_choice_clamped: Vec<String>,
    /// The named-function form (`{"type":"function","function":{"name":…}}`)
    /// is accepted too — and likewise clamped to `"auto"` behavior.
    pub tool_choice_named_function_clamped: bool,
    /// `true` when `parallel_tool_calls` is honored. `false` today: at most
    /// one tool call is produced per turn; the field is still accepted so
    /// parallel-`true` clients are not rejected.
    pub parallel_tool_calls: bool,
}

impl ToolCallingCapability {
    /// The fidelity contract of the current chat routes. Built from the
    /// [`ToolChoiceSpec`] vocabulary so the capability document cannot
    /// drift from the wire behavior it describes.
    #[must_use]
    pub fn chat_routes() -> Self {
        Self {
            tool_choice_honored: ToolChoiceSpec::HONORED_MODES
                .iter()
                .map(ToString::to_string)
                .collect(),
            tool_choice_clamped: ToolChoiceSpec::CLAMPED_MODES
                .iter()
                .map(ToString::to_string)
                .collect(),
            tool_choice_named_function_clamped: true,
            parallel_tool_calls: false,
        }
    }
}

/// `OpenAI` `response_format` (`REQ-3`). `json_object` and `json_schema` are
/// **enforced**: the schema (or a generic any-JSON grammar for
/// `json_object`) is converted to GBNF and wired into the sampler chain, so
/// the model cannot emit a non-conforming string.
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
pub struct ResponseFormat {
    /// Format discriminator.
    #[serde(rename = "type")]
    pub format_type: ResponseFormatType,
    /// Required when `format_type` is `json_schema`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub json_schema: Option<JsonSchemaSpec>,
}

/// Supported `response_format` types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum ResponseFormatType {
    /// Plain text (unconstrained).
    Text,
    /// Any valid JSON object, enforced by grammar.
    JsonObject,
    /// One specific JSON schema, enforced by grammar.
    JsonSchema,
}

/// Schema payload of `response_format: {"type":"json_schema"}`.
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
pub struct JsonSchemaSpec {
    /// Schema name (`OpenAI` requires one; only echoed, never enforced).
    #[serde(default)]
    pub name: String,
    /// Optional schema description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// The JSON Schema itself; converted to a GBNF grammar on the llama.cpp
    /// path.
    #[serde(default)]
    #[schema(value_type = Object)]
    pub schema: serde_json::Value,
    /// `OpenAI` strict-mode flag; accepted (grammar enforcement is always
    /// strict here).
    #[serde(default)]
    pub strict: bool,
}

/// OpenAI-compatible chat completion request (`POST /v1/chat/completions`;
/// REQ-1). A translation surface over honkbox's native chat pipeline — the
/// request is served by the same pipeline, GPU lease, and swap decision as
/// `POST /v1/chat`.
///
/// Undeclared keys (`stop`, `reasoning_budget`, `cache_prompt`, …)
/// are accepted and silently ignored (serde's default unknown-key behavior);
/// only the fields below have honkbox-side meaning.
///
/// REQ-3 additions and their fidelity:
/// - **Enforced** (never silently ignored): `tools` + `tool_calls`,
///   `response_format` (`json_object`/`json_schema` → GBNF grammar), raw
///   `grammar` (llama.cpp GBNF, honored verbatim), `tool_choice: "none"`.
///   `tools` combined with `grammar`/`response_format` is a 400 (mutually
///   exclusive constraint), matching llama.cpp's own hard error.
/// - **Clamped, disclosed**: `tool_choice` `"required"`/`"any"`/named
///   function all behave as `"auto"` (tools offered, model decides) —
///   accepted, never a 400; the clamp is published machine-readably on
///   `GET /v1/capabilities` (`tools`), so the contract is visible before
///   the client sends.
/// - **Accepted and ignored, disclosed**: `parallel_tool_calls` — one tool
///   call is produced per turn regardless; the field exists so clients
///   that always send it are not rejected. `capabilities.tools.
///   parallel_tool_calls = false` says so up front.
/// - **Extended sampler params, wired into the sampler chain**: `top_k`,
///   `top_p`, `min_p`, `typical_p`, `repeat_penalty`, `xtc_probability`,
///   `dry_multiplier`/`dry_base`/`dry_allowed_length`,
///   `dynatemp_range`/`dynatemp_exponent`. All are supported by the
///   llama-cpp-4 binding; each is applied only when present.
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
pub struct OpenAiChatRequest {
    /// Model id: an operator alias or registry slug (`GET /v1/models`).
    /// Required on this route — an omitted/empty model is a 400 naming the
    /// requirement (the native route's empty-means-server-default fallback
    /// stays native-only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Conversation turns (string content; roles user/assistant/system).
    pub messages: Vec<ChatMessage>,
    /// Stream `OpenAI` SSE chunks (`chat.completion.chunk` frames + a final
    /// `data: [DONE]` line) instead of one JSON body. Default false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    /// Max tokens to generate; backend default when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Sampling temperature; backend default when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Deterministic sampling seed, honored end-to-end (sampler chain): the
    /// same prompt + seed streams the same tokens the non-streaming path
    /// returns.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Per-request residency advice; identical contract to
    /// `ChatRequest::ttl_seconds`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl_seconds: Option<u64>,
    /// Same additive override contract as `ChatRequest::keep_alive`.
    #[serde(default, skip_serializing_if = "KeepAlive::is_default")]
    #[ts(type = "string | number | null")]
    #[schema(value_type = String)]
    pub keep_alive: KeepAlive,
    /// `OpenAI` tool definitions (`REQ-3`). Non-empty arrays switch the
    /// worker onto the tool-capable chat template: the model's tool-call
    /// grammar constrains generation and tool calls are parsed from the
    /// output (`finish_reason: "tool_calls"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ChatTool>>,
    /// `"auto"` / `"none"` / `"required"` / named. Only `"none"` changes
    /// behavior; everything else is clamped to `auto` (accepted, never a
    /// 400 — see `capabilities.tools` on `GET /v1/capabilities` for the
    /// machine-readable honored/clamped vocabulary).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoiceSpec>,
    /// Accepted and ignored (disclosed: `capabilities.tools.
    /// parallel_tool_calls` is `false`): honkbox produces at most one tool
    /// call per turn. Present so parallel-`true` clients are not rejected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    /// Structured output (`REQ-3`): `json_object` → any-JSON grammar,
    /// `json_schema` → schema converted to GBNF. Both enforced on the
    /// llama.cpp path, never a silently unconstrained string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,
    /// Raw GBNF grammar (llama.cpp `grammar` field), honored verbatim as
    /// the sampler chain's head. An unparseable grammar is a 400.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grammar: Option<String>,
    /// Distinct tokens considered per step (llama.cpp `top_k`; `<= 0`
    /// disables). Wired when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i32>,
    /// Nucleus probability mass retained before temperature (`0 < top_p <= 1`).
    /// Wired when present; the attached llama-server backend rejects it locally.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    /// Minimum probability for a token to be kept (llama.cpp `min_p`).
    /// Wired when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    /// Locally-typical sampling mass (llama.cpp `typical_p`). Wired when
    /// present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub typical_p: Option<f32>,
    /// Repetition penalty (llama.cpp `repeat_penalty`; 1.0 = off). Wired
    /// when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f32>,
    /// Probability of excising the top token when a close runner-up exists
    /// (llama.cpp `xtc_probability`; 0 = off). Wired when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xtc_probability: Option<f32>,
    /// DRY repetition penalty strength (0 = off). Wired when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_multiplier: Option<f32>,
    /// DRY penalty exponent base (llama.cpp default 1.75). Wired when
    /// `dry_multiplier` is present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_base: Option<f32>,
    /// DRY sequence length below which no penalty applies (llama.cpp
    /// default 2). Wired when `dry_multiplier` is present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_allowed_length: Option<u32>,
    /// Dynamic temperature range (0 = off). Wired when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dynatemp_range: Option<f32>,
    /// Dynamic temperature exponent (llama.cpp default 1.0). Wired when
    /// `dynatemp_range` is present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dynatemp_exponent: Option<f32>,
    /// Per-request LLM feature knobs — identical contract to the native
    /// `ChatRequest::features` (admission-validated against
    /// `/v1/capabilities`; unknown knob or above-capability value = 400).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub features: Option<RequestFeatures>,
}

/// Why generation stopped (`choices[].finish_reason`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// Natural end of generation.
    Stop,
    /// `max_tokens` reached (heuristic: reported tokens >= requested cap —
    /// the worker does not surface a native stop cause).
    Length,
    /// The reply carries `message.tool_calls` (`REQ-3`).
    ToolCalls,
}

/// Token accounting (`usage`).
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct OpenAiUsage {
    /// Prompt tokens after tokenization (real count on the llama.cpp path;
    /// the stub reports 0).
    pub prompt_tokens: u32,
    /// Generated tokens.
    pub completion_tokens: u32,
    /// `prompt_tokens + completion_tokens`.
    pub total_tokens: u64,
}

/// One non-streaming choice (`choices[]`).
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct OpenAiChoice {
    /// Always 0 (single choice).
    pub index: u8,
    /// Assistant turn.
    pub message: ChatMessage,
    /// Why generation stopped.
    pub finish_reason: FinishReason,
}

/// Non-streaming response (`object: "chat.completion"`).
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct OpenAiChatCompletion {
    /// `chatcmpl-<ulid>`.
    pub id: String,
    /// Always `"chat.completion"`.
    pub object: String,
    /// Unix seconds at completion.
    pub created: u64,
    /// The resolved model's served id (alias when bound, else the slug);
    /// the server-default path echoes the request value.
    pub model: String,
    /// Exactly one choice.
    pub choices: Vec<OpenAiChoice>,
    /// Token accounting.
    pub usage: OpenAiUsage,
}

/// One streamed delta (`choices[].delta` of a chunk). All fields optional:
/// the first frame carries `role`, token frames carry `content`, tool-call
/// frames carry `tool_calls` (`REQ-3`), the final frame carries none.
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct OpenAiDelta {
    /// Assistant role marker, first frame only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<ChatRole>,
    /// Next text piece, token frames only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Tool-call fragments (`REQ-3`): the first frame of a call carries
    /// `id`/`type`/`name` + empty `arguments`, later frames append to
    /// `arguments` at the same `index`. Concatenating the `arguments`
    /// fragments per index yields the complete JSON string.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<DeltaToolCall>>,
}

/// One streamed tool-call fragment (`delta.tool_calls[]`). Mirrors the
/// `OpenAI` fragment shape: the first fragment of a call carries
/// `id`/`type` and a `function` object with `name` + empty `arguments`;
/// continuation fragments carry only `index` and `function.arguments`.
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct DeltaToolCall {
    /// Fragment position within the turn's tool calls.
    pub index: u32,
    /// Call id, first fragment only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Always `"function"`, first fragment only.
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub call_type: Option<ToolCallType>,
    /// The invoked function: `name` (+ empty `arguments`) on the first
    /// fragment, next `arguments` piece on every continuation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub function: Option<DeltaFunction>,
}

/// Function payload of [`DeltaToolCall`] (streamed incrementally).
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct DeltaFunction {
    /// Function name, first fragment only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Next piece of the JSON-encoded arguments string.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

/// One streamed chunk choice (`choices[]` of a chunk).
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct OpenAiChunkChoice {
    /// Always 0 (single choice).
    pub index: u8,
    /// Piece of the turn.
    pub delta: OpenAiDelta,
    /// `null` on every frame except the last.
    pub finish_reason: Option<FinishReason>,
}

/// Streaming chunk (`object: "chat.completion.chunk"`). `usage` rides only
/// on the final frame.
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct OpenAiChunk {
    /// `chatcmpl-<ulid>`, shared by every frame of one completion.
    pub id: String,
    /// Always `"chat.completion.chunk"`.
    pub object: String,
    /// Unix seconds at stream start.
    pub created: u64,
    /// The resolved model's served id.
    pub model: String,
    /// Exactly one choice per frame.
    pub choices: Vec<OpenAiChunkChoice>,
    /// Token accounting; present only on the final frame.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<OpenAiUsage>,
}

/// `OpenAI` error envelope detail (`error`).
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct OpenAiErrorDetail {
    /// Human-readable cause.
    pub message: String,
    /// OpenAI-style class: `invalid_request_error` (400/404),
    /// `rate_limit_error` (429), `server_error` (5xx).
    #[serde(rename = "type")]
    pub error_type: String,
    /// Offending request field, when known.
    pub param: Option<String>,
    /// Machine-readable code (`model_not_found`, `gpu_slot_busy`, …).
    pub code: Option<String>,
}

/// OpenAI-shaped error body (`{"error":{…}}`) for
/// `/v1/chat/completions`.
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct OpenAiError {
    /// The error detail.
    pub error: OpenAiErrorDetail,
}

impl OpenAiError {
    /// Build an envelope with the `OpenAI` status-class type string.
    #[must_use]
    pub fn new(status: u16, message: String, code: Option<String>) -> Self {
        let error_type = match status {
            400 | 404 => "invalid_request_error",
            429 => "rate_limit_error",
            _ => "server_error",
        };
        Self {
            error: OpenAiErrorDetail {
                message,
                error_type: error_type.to_owned(),
                param: None,
                code,
            },
        }
    }
}
