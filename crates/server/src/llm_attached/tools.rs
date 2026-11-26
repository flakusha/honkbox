use super::{LlmError, Value, json, upstream};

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
