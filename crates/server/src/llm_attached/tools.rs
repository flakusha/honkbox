use super::{ChatRequest, LlmError, Value, json, upstream};

/// Refuse tool calls naming a function outside the request tool catalog.
/// `body` is shared by complete and stream, so neither can forward an
/// unknown tool and present an upstream no-call reply as success.
pub(super) fn validate_tool_calls(req: &ChatRequest, tools: &Value) -> Result<(), LlmError> {
    let names: Vec<&str> = tools
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|tool| tool.get("function")?.get("name")?.as_str())
        .collect();
    for message in &req.messages {
        for call in &message.tool_calls {
            if !names.contains(&call.name.as_str()) {
                return Err(LlmError::InvalidRequest(format!(
                    "unknown tool `{}`: not in the request tool catalog",
                    call.name
                )));
            }
        }
    }
    Ok(())
}

/// Refuse a schema type llama.cpp cannot map instead of forwarding a
/// constraint the upstream may drop and answer as unconstrained text.
pub(super) fn validate_schema(schema: &Value) -> Result<(), LlmError> {
    if let Some(kind) = schema.get("type").and_then(Value::as_str)
        && !matches!(
            kind,
            "object" | "array" | "string" | "number" | "integer" | "boolean" | "null"
        )
    {
        return Err(LlmError::InvalidRequest(format!(
            "json_schema is not convertible: type `{kind}`"
        )));
    }
    Ok(())
}

/// Accumulate one streamed tool-call delta into its indexed slot.
pub(super) fn apply_tool_call(
    call: &Value,
    tool_deltas: &mut Vec<(usize, String, String, String)>,
) -> Result<(), LlmError> {
    let index = call.get("index").and_then(Value::as_u64).unwrap_or(0);
    if index > 64 {
        return Err(upstream(502, "upstream tool-call index out of range"));
    }
    let index = usize::try_from(index).unwrap_or(0);
    if tool_deltas.len() <= index {
        tool_deltas.resize_with(index + 1, || {
            (0, String::new(), String::new(), String::new())
        });
    }
    let slot = &mut tool_deltas[index];
    if let Some(id) = call.get("id").and_then(Value::as_str) {
        slot.1.push_str(id);
    }
    let function = call.get("function");
    if let Some(name) = function.and_then(|f| f.get("name")).and_then(Value::as_str) {
        slot.2.push_str(name);
    }
    if let Some(args) = function
        .and_then(|f| f.get("arguments"))
        .and_then(Value::as_str)
    {
        slot.3.push_str(args);
    }
    Ok(())
}

#[derive(Default)]
pub(super) struct Usage {
    prompt: u32,
    completion: u32,
}

impl Usage {
    pub(super) fn read(&mut self, event: &Value) {
        let Some(usage) = event.get("usage") else {
            return;
        };
        if let Some(n) = usage.get("prompt_tokens").and_then(Value::as_u64) {
            self.prompt = u32::try_from(n).unwrap_or(u32::MAX);
        }
        if let Some(n) = usage.get("completion_tokens").and_then(Value::as_u64) {
            self.completion = u32::try_from(n).unwrap_or(u32::MAX);
        }
    }

    pub(super) fn to_json(&self) -> Value {
        json!({"prompt_tokens": self.prompt, "completion_tokens": self.completion})
    }
}
