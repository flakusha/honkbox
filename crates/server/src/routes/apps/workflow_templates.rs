//! Bounded registry of operator-authored `ComfyUI` workflow templates.
#[allow(clippy::wildcard_imports)] // split facade shares the parent route imports
use super::*;
use honkbox_external_tools::MapRole;
use serde::Deserialize;
use std::collections::BTreeSet;

// ── ComfyUI workflow pipeline (first slice) ──────────────────────────────
// Templates are operator-authored immutable files under
// `<data_dir>/comfy_workflows/templates.json`. The client supplies only an
// (id, version) and closed typed slots: no raw graph, upstream URL, path or
// arbitrary JSON reaches the execution seam. Class preflight makes one
// bounded `GET /object_info/{class}` per required class BEFORE `/prompt`,
// registration or a bundle; visibility is recorded, never pack provenance.

pub(crate) const COMFY_REQUEST_MAX_BYTES: usize = 64 * 1024;
pub(crate) const COMFY_TEMPLATES_MAX_BYTES: u64 = 1024 * 1024;
pub(crate) const COMFY_GRAPH_MAX_BYTES: usize = 1024 * 1024;
pub(crate) const COMFY_REPLY_MAX_BYTES: usize = 1024 * 1024;
pub(crate) const COMFY_VIEW_MAX_BYTES: usize = 16 * 1024 * 1024;
pub(crate) const COMFY_MAX_TEMPLATES: usize = 256;
pub(crate) const COMFY_MAX_CLASSES: usize = 512;
pub(crate) const COMFY_MAX_SLOTS: usize = 64;
pub(crate) const COMFY_MAX_OUTPUTS: usize = 64;
pub(crate) const COMFY_MAX_ITEMS: usize = 256;
pub(crate) const COMFY_PREFLIGHT_TIMEOUT_SECS: u64 = 2;

/// A named template rejection: the class name is always bounded and
/// operator-authored, never taken from the client request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TemplateError {
    AbsentClass(String),
    ForbiddenClass(String),
    DisallowedRuntimePolicy,
    MalformedClass,
    Invalid(&'static str),
}

impl TemplateError {
    pub(crate) fn message(&self) -> String {
        match self {
            Self::AbsentClass(class) => format!("class_type {class} is absent"),
            Self::ForbiddenClass(class) => format!("class_type {class} is forbidden"),
            Self::DisallowedRuntimePolicy => {
                "runtime_policy requires auto_install=false and runtime_fetch=false".to_owned()
            }
            Self::MalformedClass => "malformed class_type".to_owned(),
            Self::Invalid(what) => format!("invalid template: {what}"),
        }
    }
}

/// Operator assertion recorded in the template manifest. Both flags must be
/// `false`; honkbox rejects any other values at load, without claiming HTTP can
/// prove what a third-party Python node does at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
struct RuntimePolicyFile {
    auto_install: bool,
    runtime_fetch: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkflowFile {
    runtime_policy: RuntimePolicyFile,
    class_types: Vec<String>,
    templates: Vec<WorkflowTemplateFile>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkflowTemplateFile {
    id: String,
    version: String,
    required_class_types: Vec<String>,
    forbidden_class_types: Vec<String>,
    api_graph: serde_json::Value,
    pub(crate) slots: Vec<WorkflowSlotFile>,
    pub(crate) outputs: Vec<WorkflowOutputFile>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkflowSlotFile {
    name: String,
    pub(crate) node: String,
    pub(crate) input: String,
    pub(crate) kind: String,
    #[serde(default)]
    pub(crate) required: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkflowOutputFile {
    pub(crate) node: String,
    pub(crate) media_key: String,
    pub(crate) ext: String,
    /// PBR map role of a map-set template's output.
    #[serde(default)]
    pub(crate) role: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct WorkflowSlot {
    pub(crate) node: String,
    pub(crate) input: String,
    pub(crate) kind: &'static str,
    pub(crate) required: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct WorkflowOutput {
    pub(crate) node: String,
    pub(crate) media_key: String,
    pub(crate) ext: String,
    pub(crate) role: Option<MapRole>,
}

#[derive(Debug, Clone)]
pub(crate) struct WorkflowTemplate {
    pub(crate) graph: serde_json::Value,
    pub(crate) graph_sha256: String,
    pub(crate) slots: BTreeMap<String, WorkflowSlot>,
    pub(crate) outputs: Vec<WorkflowOutput>,
    pub(crate) map_set: Option<Vec<MapRole>>,
    pub(crate) required: BTreeSet<String>,
}

impl WorkflowTemplate {
    #[allow(dead_code)] // exercised by `#[path]` harness tests
    pub(crate) fn graph_sha256(&self) -> &str {
        &self.graph_sha256
    }

    #[allow(dead_code)] // exercised by `#[path]` harness tests
    pub(crate) fn class_count(&self) -> usize {
        self.required.len()
    }
}

/// Bounded registry of operator-authored templates. Required classes are
/// validated against the graph at load; runtime visibility comes from
/// targeted `object_info` reads, never a probe's cached inventory.
#[derive(Debug, Default)]
pub(crate) struct WorkflowTemplates {
    templates: BTreeMap<(String, String), WorkflowTemplate>,
}

impl WorkflowTemplates {
    #[allow(clippy::too_many_lines)] // one bounded manifest parser
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, TemplateError> {
        if bytes.len() as u64 > COMFY_TEMPLATES_MAX_BYTES {
            return Err(TemplateError::Invalid("file too large"));
        }
        let file: WorkflowFile = serde_json::from_slice(bytes)
            .map_err(|_| TemplateError::Invalid("malformed manifest"))?;
        if file.runtime_policy.auto_install || file.runtime_policy.runtime_fetch {
            return Err(TemplateError::DisallowedRuntimePolicy);
        }
        if file.class_types.is_empty() || file.class_types.len() > COMFY_MAX_CLASSES {
            return Err(TemplateError::Invalid("class_type count"));
        }
        let mut known = BTreeSet::new();
        for class in &file.class_types {
            if !safe_component(class) || class.len() > 128 {
                return Err(TemplateError::MalformedClass);
            }
            if !known.insert(class.clone()) {
                return Err(TemplateError::Invalid("duplicate class_type"));
            }
        }
        if file.templates.len() > COMFY_MAX_TEMPLATES {
            return Err(TemplateError::Invalid("too many templates"));
        }
        let mut templates = BTreeMap::new();
        for item in &file.templates {
            if !safe_component(&item.id) || !safe_component(&item.version) {
                return Err(TemplateError::Invalid("invalid id or version"));
            }
            let key = (item.id.clone(), item.version.clone());
            if templates.contains_key(&key) {
                return Err(TemplateError::Invalid("duplicate id and version"));
            }
            let mut forbidden = BTreeSet::new();
            for class in &item.forbidden_class_types {
                if !safe_component(class) || class.len() > 128 {
                    return Err(TemplateError::MalformedClass);
                }
                if !forbidden.insert(class.clone()) {
                    return Err(TemplateError::Invalid("duplicate forbidden_class_type"));
                }
            }
            let mut required = BTreeSet::new();
            for class in &item.required_class_types {
                if !safe_component(class) || class.len() > 128 {
                    return Err(TemplateError::MalformedClass);
                }
                if !known.contains(class) {
                    return Err(TemplateError::AbsentClass(class.clone()));
                }
                if forbidden.contains(class) {
                    return Err(TemplateError::ForbiddenClass(class.clone()));
                }
                if !required.insert(class.clone()) {
                    return Err(TemplateError::Invalid("duplicate required_class_type"));
                }
            }
            if required.is_empty() || required.len() > COMFY_MAX_CLASSES {
                return Err(TemplateError::Invalid("required_class_type count"));
            }
            let graph_text = crate::jobs::determinism::canonical_json(&item.api_graph);
            if graph_text.len() > COMFY_GRAPH_MAX_BYTES {
                return Err(TemplateError::Invalid("graph too large"));
            }
            let nodes = item
                .api_graph
                .as_object()
                .ok_or(TemplateError::Invalid("graph is not an object"))?;
            let mut classes = BTreeSet::new();
            for (node_id, node) in nodes {
                if !safe_component(node_id) || node_id.len() > 128 {
                    return Err(TemplateError::Invalid("invalid node id"));
                }
                let object = node
                    .as_object()
                    .ok_or(TemplateError::Invalid("non-object node"))?;
                let class = object
                    .get("class_type")
                    .and_then(serde_json::Value::as_str)
                    .filter(|name| !name.is_empty() && safe_component(name) && name.len() <= 128)
                    .ok_or(TemplateError::MalformedClass)?;
                if !known.contains(class) {
                    return Err(TemplateError::AbsentClass(class.to_owned()));
                }
                classes.insert(class.to_owned());
                let inputs = object
                    .get("inputs")
                    .and_then(serde_json::Value::as_object)
                    .ok_or(TemplateError::Invalid("missing inputs"))?;
                for link in inputs.values().filter_map(serde_json::Value::as_array) {
                    if link.len() == 2 {
                        let target = link[0].as_str().unwrap_or_default();
                        if link[1].is_u64() && !nodes.contains_key(target) {
                            return Err(TemplateError::Invalid("dangling link"));
                        }
                    }
                }
            }
            if classes != required {
                return Err(TemplateError::Invalid(
                    "required_class_types do not match graph",
                ));
            }
            if item.slots.len() > COMFY_MAX_SLOTS || item.outputs.len() > COMFY_MAX_OUTPUTS {
                return Err(TemplateError::Invalid("slot or output count"));
            }
            let mut slots = BTreeMap::new();
            let mut targets = BTreeSet::new();
            for slot in &item.slots {
                if !safe_component(&slot.name) || slot.name.len() > 128 {
                    return Err(TemplateError::Invalid("invalid slot name"));
                }
                if slots.contains_key(&slot.name) {
                    return Err(TemplateError::Invalid("duplicate slot name"));
                }
                let kind = match slot.kind.as_str() {
                    "text" => "text",
                    "u64" => "u64",
                    "bool" => "bool",
                    "artifact" => "artifact",
                    _ => return Err(TemplateError::Invalid("unknown slot kind")),
                };
                let node = nodes
                    .get(&slot.node)
                    .and_then(serde_json::Value::as_object)
                    .and_then(|node| node.get("inputs"))
                    .and_then(serde_json::Value::as_object)
                    .ok_or(TemplateError::Invalid("slot node absent"))?;
                if !node.contains_key(&slot.input)
                    || !targets.insert((slot.node.clone(), slot.input.clone()))
                {
                    return Err(TemplateError::Invalid("slot target absent or duplicated"));
                }
                slots.insert(
                    slot.name.clone(),
                    WorkflowSlot {
                        node: slot.node.clone(),
                        input: slot.input.clone(),
                        kind,
                        required: slot.required,
                    },
                );
            }
            let mut outputs = Vec::new();
            let mut output_nodes = BTreeSet::new();
            for output in &item.outputs {
                // A map-set template tags an output with its PBR role.
                let role = output
                    .role
                    .as_deref()
                    .map(super::workflow_map_set::role)
                    .transpose()?;
                if !nodes.contains_key(&output.node)
                    || !matches!(output.media_key.as_str(), "images" | "gifs")
                    || !matches!(output.ext.as_str(), "png" | "jpg" | "jpeg" | "webp" | "gif")
                    || (role.is_some() && output.ext != "png")
                    || !output_nodes.insert(output.node.clone())
                {
                    return Err(TemplateError::Invalid("invalid output declaration"));
                }
                outputs.push(WorkflowOutput {
                    node: output.node.clone(),
                    media_key: output.media_key.clone(),
                    ext: output.ext.clone(),
                    role,
                });
            }
            // Every output tagged, or none: the landed map-set rules hold at
            // load, before any class preflight or run.
            let map_set = super::workflow_map_set::map_set(&outputs)?;
            templates.insert(
                key,
                WorkflowTemplate {
                    graph: item.api_graph.clone(),
                    graph_sha256: crate::jobs::determinism::canonical_hash(&item.api_graph),
                    slots,
                    outputs,
                    map_set,
                    required,
                },
            );
        }
        Ok(Self { templates })
    }

    pub(crate) fn load(data_dir: Option<&Path>) -> Result<Self, TemplateError> {
        let Some(root) = data_dir else {
            return Ok(Self::default());
        };
        let path = root.join("comfy_workflows").join("templates.json");
        let bytes =
            std::fs::read(&path).map_err(|_| TemplateError::Invalid("templates.json missing"))?;
        Self::parse(&bytes)
    }

    pub(crate) fn get(&self, id: &str, version: &str) -> Option<&WorkflowTemplate> {
        self.templates.get(&(id.to_owned(), version.to_owned()))
    }
}
