//! Video and audio modes of the typed `ComfyUI` workflow seam
//! (`FEAT-comfy-video-audio-templates`, `FEAT-video-source-audio-reuse`).
//!
//! A template may carry several modes: each closed value of an `enum` slot
//! rewrites a few graph inputs. Only the nodes reachable from the declared
//! outputs are submitted, so a mode's classes join the required set exactly
//! when that mode is active, and a disabled branch is absent from both the
//! graph and the preflight.
use super::workflow_templates::WorkflowTemplate;
use super::workflow_templates::{TemplateError, WorkflowBinding, WorkflowOutput, WorkflowSlot};
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

/// File extensions an uploaded artifact may carry.
pub(crate) const UPLOAD_EXTS: &[&str] =
    &["png", "jpg", "jpeg", "webp", "mp4", "webm", "mkv", "mov"];
const MAX_CHOICES: usize = 16;
const MAX_BINDING_SETS: usize = 32;
const MAX_BINDING_VALUE_BYTES: usize = 4 * 1024;

/// One mode as the manifest declares it: the graph inputs one enum value
/// rewrites.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct WorkflowBindingFile {
    pub(super) slot: String,
    pub(super) value: String,
    pub(super) set: Vec<WorkflowSetFile>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct WorkflowSetFile {
    node: String,
    input: String,
    value: serde_json::Value,
}

/// One graph input copied into the manifest sidecar.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct WorkflowRecordFile {
    key: String,
    node: String,
    input: String,
}

/// A slot's kind-specific declarations must be complete and closed.
pub(super) fn check_slot(
    kind: &str,
    choices: &[String],
    ext: Option<&str>,
    min: Option<i64>,
    max: Option<i64>,
) -> Result<(), TemplateError> {
    if kind == "enum" {
        let unique: BTreeSet<&str> = choices.iter().map(String::as_str).collect();
        if choices.is_empty()
            || choices.len() > MAX_CHOICES
            || unique.len() != choices.len()
            || !choices.iter().all(|choice| super::safe_component(choice))
        {
            return Err(TemplateError::Invalid("enum choices"));
        }
    } else if !choices.is_empty() {
        return Err(TemplateError::Invalid("choices on a non-enum slot"));
    }
    let ext_ok = match (kind, ext) {
        ("artifact_name", Some(ext)) => UPLOAD_EXTS.contains(&ext),
        ("artifact_name", None) => false,
        (_, None) => true,
        (_, Some(_)) => false,
    };
    if !ext_ok {
        return Err(TemplateError::Invalid("artifact_name upload extension"));
    }
    if kind != "i64" && (min.is_some() || max.is_some()) {
        return Err(TemplateError::Invalid("bounds on a non-i64 slot"));
    }
    if matches!((min, max), (Some(min), Some(max)) if min > max) {
        return Err(TemplateError::Invalid("i64 bounds"));
    }
    Ok(())
}

/// The nodes reachable from `roots` through the graph's `[node, slot]` links.
pub(crate) fn reachable(
    graph: &Value,
    roots: impl IntoIterator<Item = String>,
) -> BTreeSet<String> {
    let nodes = graph.as_object();
    let mut seen = BTreeSet::new();
    let mut queue: Vec<String> = roots.into_iter().collect();
    while let Some(id) = queue.pop() {
        if !seen.insert(id.clone()) {
            continue;
        }
        let Some(inputs) = nodes
            .and_then(|nodes| nodes.get(&id))
            .and_then(|node| node.get("inputs"))
            .and_then(Value::as_object)
        else {
            continue;
        };
        for link in inputs.values().filter_map(Value::as_array) {
            if let [Value::String(source), Value::Number(_)] = link.as_slice() {
                queue.push(source.clone());
            }
        }
    }
    seen
}

/// Drop every node outside `keep`.
pub(crate) fn prune(graph: &mut Value, keep: &BTreeSet<String>) {
    if let Some(nodes) = graph.as_object_mut() {
        nodes.retain(|id, _| keep.contains(id));
    }
}

/// Rewrite the graph inputs of every active binding.
pub(crate) fn bind(graph: &mut Value, bindings: &[WorkflowBinding], active: &[(String, String)]) {
    for binding in bindings {
        if !active.contains(&(binding.slot.clone(), binding.value.clone())) {
            continue;
        }
        for (node, input, value) in &binding.sets {
            if let Some(inputs) = graph
                .get_mut(node.as_str())
                .and_then(|node| node.get_mut("inputs"))
                .and_then(Value::as_object_mut)
            {
                inputs.insert(input.clone(), value.clone());
            }
        }
    }
}

fn classes_of(graph: &Value, nodes: &BTreeSet<String>) -> BTreeSet<String> {
    nodes
        .iter()
        .filter_map(|id| graph.get(id))
        .filter_map(|node| node.get("class_type").and_then(Value::as_str))
        .map(str::to_owned)
        .collect()
}

/// The classes the graph needs under the active bindings: the bindings are
/// applied and only the nodes reachable from the declared outputs count.
pub(crate) fn required_for(
    template: &WorkflowTemplate,
    active: &[(String, String)],
) -> BTreeSet<String> {
    let mut graph = template.graph.clone();
    bind(&mut graph, &template.bindings, active);
    let roots = template.outputs.iter().map(|output| output.node.clone());
    classes_of(&graph, &reachable(&graph, roots))
}

/// The `(slot, value)` modes a request activates, or the client-facing
/// reason it does not: an enum slot takes a string from its closed choices.
pub(crate) fn active(
    slots: &BTreeMap<String, (String, Value)>,
    template: &WorkflowTemplate,
) -> Result<Vec<(String, String)>, String> {
    slots
        .iter()
        .filter(|(name, _)| {
            template
                .slots
                .get(*name)
                .is_some_and(|slot| slot.kind == "enum")
        })
        .map(|(name, (kind, value))| {
            if kind != "enum" {
                return Err(format!("slot {name} expects enum"));
            }
            let choice = template.slots[name]
                .choices
                .iter()
                .find(|choice| Value::String(choice.clone()) == *value);
            choice.map_or_else(
                || Err(format!("slot {name} rejects value {value}")),
                |choice| Ok((name.clone(), choice.clone())),
            )
        })
        .collect()
}

/// Parsed bindings: each names an `enum` slot and one of its closed values
/// (no value twice), and rewrites inputs the graph already declares.
pub(super) fn bindings(
    files: &[WorkflowBindingFile],
    slots: &BTreeMap<String, WorkflowSlot>,
    nodes: &serde_json::Map<String, Value>,
) -> Result<Vec<WorkflowBinding>, TemplateError> {
    let mut seen = BTreeSet::new();
    files
        .iter()
        .map(|file| {
            let slot = slots
                .get(&file.slot)
                .filter(|slot| slot.kind == "enum")
                .ok_or(TemplateError::Invalid("binding on a non-enum slot"))?;
            if !slot.choices.contains(&file.value) {
                return Err(TemplateError::Invalid(
                    "binding value outside the enum choices",
                ));
            }
            if !seen.insert((file.slot.clone(), file.value.clone())) {
                return Err(TemplateError::Invalid("duplicate binding"));
            }
            if file.set.len() > MAX_BINDING_SETS {
                return Err(TemplateError::Invalid("too many binding sets"));
            }
            let sets = file
                .set
                .iter()
                .map(|set| {
                    let present = nodes
                        .get(&set.node)
                        .and_then(|node| node.get("inputs"))
                        .and_then(Value::as_object)
                        .is_some_and(|inputs| inputs.contains_key(&set.input));
                    if !present {
                        return Err(TemplateError::Invalid("binding target absent"));
                    }
                    if set.value.to_string().len() > MAX_BINDING_VALUE_BYTES {
                        return Err(TemplateError::Invalid("binding value too large"));
                    }
                    Ok((set.node.clone(), set.input.clone(), set.value.clone()))
                })
                .collect::<Result<Vec<_>, TemplateError>>()?;
            Ok(WorkflowBinding {
                slot: file.slot.clone(),
                value: file.value.clone(),
                sets,
            })
        })
        .collect()
}

/// A sidecar row names an existing graph input under a safe, unique key.
pub(super) fn record(
    files: &[WorkflowRecordFile],
    nodes: &serde_json::Map<String, Value>,
) -> Result<Vec<(String, String, String)>, TemplateError> {
    let mut keys = BTreeSet::new();
    files
        .iter()
        .map(|row| {
            let declared = nodes
                .get(&row.node)
                .and_then(|node| node.get("inputs"))
                .and_then(Value::as_object)
                .is_some_and(|inputs| inputs.contains_key(&row.input));
            let valid = (super::safe_component(&row.key) && row.key.len() <= 64)
                && keys.insert(row.key.clone())
                && declared;
            valid
                .then(|| (row.key.clone(), row.node.clone(), row.input.clone()))
                .ok_or(TemplateError::Invalid("invalid sidecar record"))
        })
        .collect()
}

/// A template's modes must be honest: with no binding active the reachable
/// classes are exactly `required`, and every graph node is reachable in some
/// mode, so nothing dead or unpreflighted is ever submitted.
pub(super) fn check_modes(
    graph: &Value,
    required: &BTreeSet<String>,
    bindings: &[WorkflowBinding],
    outputs: &[WorkflowOutput],
) -> Result<(), TemplateError> {
    let mismatch = || TemplateError::Invalid("required_class_types do not match graph");
    let all = graph
        .as_object()
        .map(|nodes| nodes.keys().cloned().collect::<BTreeSet<_>>())
        .unwrap_or_default();
    let roots = outputs.iter().map(|output| output.node.clone());
    let mut union = reachable(graph, roots.clone());
    if bindings.is_empty() {
        // No modes: every graph class is required, as it always was.
        return (classes_of(graph, &all) == *required)
            .then_some(())
            .ok_or_else(mismatch);
    }
    if classes_of(graph, &union) != *required {
        return Err(mismatch());
    }
    for binding in bindings {
        let mut bound = graph.clone();
        bind(
            &mut bound,
            std::slice::from_ref(binding),
            &[(binding.slot.clone(), binding.value.clone())],
        );
        union.extend(reachable(&bound, roots.clone()));
    }
    (union == all)
        .then_some(())
        .ok_or_else(|| TemplateError::Invalid("graph node unreachable in every mode"))
}

/// Whether an output's own container is lossless. A muxed video never is.
pub(crate) fn lossless(ext: &str) -> bool {
    matches!(ext, "png" | "flac" | "wav")
}
/// An output must carry its declared container: `/view` answering an error
/// page under a media name is never stored as that media.
pub(crate) fn container_ok(ext: &str, bytes: &[u8]) -> bool {
    match ext {
        "flac" => bytes.starts_with(b"fLaC"),
        "wav" => bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WAVE"),
        "mp4" | "mov" => bytes.get(4..8) == Some(b"ftyp"),
        "webm" | "mkv" => bytes.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]),
        _ => true,
    }
}

/// `(type, payload start, end)` children of one MP4 container box.
fn mp4_children(bytes: &[u8], mut at: usize, end: usize) -> Option<Vec<(&[u8], usize, usize)>> {
    fn word(bytes: &[u8], at: usize) -> Option<usize> {
        bytes
            .get(at..at + 4)
            .map(|part| u32::from_be_bytes(part.try_into().expect("four bytes")) as usize)
    }
    let mut out = Vec::new();
    while at < end {
        let (mut size, mut head) = (word(bytes, at)?, 8);
        if size == 1 {
            let wide = bytes.get(at + 8..at + 16)?.try_into().expect("eight bytes");
            size = usize::try_from(u64::from_be_bytes(wide)).ok()?;
            head = 16;
        } else if size == 0 {
            size = end - at;
        }
        let kind = bytes.get(at + 4..at + 8)?;
        let stop = at.checked_add(size).filter(|stop| *stop <= end)?;
        out.push((kind, at + head, stop));
        at = stop;
    }
    Some(out)
}

/// Indices of the audio tracks of an MP4 file: each `trak` under `moov` whose
/// `hdlr` handler is `soun`, in track order. `None` for anything that is not
/// a well-formed MP4: honkbox reads the box structure and decodes nothing.
pub(crate) fn mp4_audio_streams(bytes: &[u8]) -> Option<Vec<usize>> {
    let top = mp4_children(bytes, 0, bytes.len())?;
    if top.first().map(|(kind, _, _)| *kind) != Some(b"ftyp") {
        return None;
    }
    let (_, moov, moov_end) = *top.iter().find(|(kind, _, _)| *kind == b"moov")?;
    Some(
        mp4_children(bytes, moov, moov_end)?
            .iter()
            .enumerate()
            .filter(|(_, (kind, _, _))| *kind == b"trak")
            .filter_map(|(index, (_, trak, trak_end))| {
                let media = mp4_children(bytes, *trak, *trak_end)?
                    .into_iter()
                    .find(|(kind, _, _)| *kind == b"mdia")?;
                let handler = mp4_children(bytes, media.1, media.2)?
                    .into_iter()
                    .find(|(kind, _, _)| *kind == b"hdlr")?
                    .1;
                (bytes.get(handler + 8..handler + 12) == Some(b"soun")).then_some(index)
            })
            .collect(),
    )
}

/// The sidecar of one run: the typed parameters, the recorded graph inputs,
/// the uploaded artifacts (with the audio tracks honkbox can find in an MP4
/// from its box structure alone) and the hashed outputs.
pub(crate) async fn sidecar(
    template: &WorkflowTemplate,
    parameters: &BTreeMap<String, Value>,
    graph: &Value,
    uploads: &[(String, String, String, String)],
    rows: &[Value],
    artifacts: &crate::artifacts::Registry,
) -> Value {
    let recorded = template
        .record
        .iter()
        .filter_map(|(key, node, input)| {
            let value = graph.get(node)?.get("inputs")?.get(input)?.clone();
            Some((key.clone(), value))
        })
        .collect::<BTreeMap<_, _>>();
    let mut inputs = Vec::new();
    for (_, _, sha, ext) in uploads {
        let streams = match ext.as_str() {
            "mp4" | "mov" => match artifacts.stored_blob(sha) {
                Some((path, _)) => tokio::fs::read(&path)
                    .await
                    .ok()
                    .and_then(|bytes| mp4_audio_streams(&bytes)),
                None => None,
            },
            _ => None,
        };
        inputs.push(serde_json::json!({"sha256": sha, "ext": ext, "audio_streams": streams}));
    }
    let outputs = rows
        .iter()
        .map(|row| {
            serde_json::json!({
                "kind": row["kind"],
                "bundle_name": row["bundle_name"],
                "sha256": row["sha256"],
                "artifact_id": row["artifact_id"],
            })
        })
        .collect::<Vec<_>>();
    serde_json::json!({
        "parameters": parameters,
        "graph_inputs": recorded,
        "artifact_inputs": inputs,
        "outputs": outputs,
    })
}
