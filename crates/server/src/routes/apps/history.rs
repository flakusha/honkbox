//! Typed `ComfyUI` history mapping and view-query validation.
#[allow(clippy::wildcard_imports)] // split facade shares the parent route imports
use super::*;
use serde::Deserialize;

/// Map `ComfyUI`'s history status into the documented wire vocabulary.
pub(crate) fn history_status(entry: &serde_json::Value) -> String {
    let status = entry.get("status");
    if let Some(value) = status
        .and_then(|s| s.get("status_str"))
        .and_then(serde_json::Value::as_str)
        .filter(|value| matches!(*value, "success" | "error"))
    {
        return value.to_owned();
    }
    if status
        .and_then(|s| s.get("completed"))
        .and_then(serde_json::Value::as_bool)
        == Some(true)
    {
        return "completed".to_owned();
    }
    let running = status
        .and_then(|s| s.get("messages"))
        .and_then(serde_json::Value::as_array)
        .is_some_and(|messages| {
            messages
                .iter()
                .filter_map(|m| m.get(0).and_then(serde_json::Value::as_str))
                .any(|event| matches!(event, "executing" | "execution_start"))
        });
    if running {
        "running".to_owned()
    } else {
        "queued".to_owned()
    }
}

/// Extract view-ready artifact refs; drop anything that fails the same checks
/// `/view` applies. No raw path or unknown output type crosses the boundary.
pub(crate) fn history_artifacts(entry: &serde_json::Value) -> Vec<ComfyUiArtifact> {
    let Some(outputs) = entry.get("outputs").and_then(serde_json::Value::as_object) else {
        return Vec::new();
    };
    let mut artifacts = Vec::new();
    for (node, output) in outputs {
        for key in ["images", "gifs"] {
            let Some(items) = output.get(key).and_then(serde_json::Value::as_array) else {
                continue;
            };
            for item in items {
                let Some(filename) = item.get("filename").and_then(serde_json::Value::as_str)
                else {
                    continue;
                };
                let subfolder = item
                    .get("subfolder")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default();
                let kind = item
                    .get("type")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("output");
                if !safe_component(filename)
                    || (!subfolder.is_empty() && !safe_component(subfolder))
                    || !matches!(kind, "output" | "input" | "temp")
                {
                    continue;
                }
                artifacts.push(ComfyUiArtifact {
                    node: node.clone(),
                    filename: filename.to_owned(),
                    subfolder: subfolder.to_owned(),
                    kind: kind.to_owned(),
                });
            }
        }
    }
    artifacts
}

/// Best-effort progress from history status messages; absent upstream means
/// all fields stay unset (never fabricated).
pub(crate) fn history_progress(entry: &serde_json::Value) -> ComfyUiProgress {
    let mut progress = ComfyUiProgress {
        node: None,
        completed: None,
        total: None,
    };
    let Some(messages) = entry
        .get("status")
        .and_then(|s| s.get("messages"))
        .and_then(serde_json::Value::as_array)
    else {
        return progress;
    };
    for message in messages {
        let event = message
            .get(0)
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default();
        let Some(data) = message.get(1) else {
            continue;
        };
        if event == "progress" {
            progress.completed = data
                .get("value")
                .and_then(serde_json::Value::as_u64)
                .and_then(|value| usize::try_from(value).ok());
            progress.total = data
                .get("max")
                .and_then(serde_json::Value::as_u64)
                .and_then(|value| usize::try_from(value).ok());
        }
        if matches!(event, "progress" | "executing") && progress.node.is_none() {
            progress.node = data
                .get("node")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
        }
    }
    progress
}

#[allow(dead_code)] // query DTO mirrored by the parent view route
#[derive(Debug, Deserialize)]
pub(crate) struct ViewQuery {
    filename: String,
    #[serde(default)]
    subfolder: Option<String>,
    #[serde(default)]
    kind: Option<String>,
}
