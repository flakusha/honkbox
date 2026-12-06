//! Bounded registry of operator-authored `ComfyUI` workflow templates.
use super::workflow_video::{WorkflowBindingFile, WorkflowRecordFile, WorkflowSetFile};
#[allow(clippy::wildcard_imports)] // split facade shares the parent route imports
use super::*;
use honkbox_external_tools::MapRole;
use serde::Deserialize;
use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, LazyLock, Mutex};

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
    /// A class named like a weight loader that is not enumerated for pinning.
    UnknownLoader(String),
    /// A loader input names no single staged file under any `comfyui_dirs` root.
    WeightMissing {
        node: String,
        input: String,
        slug: String,
    },
    /// A pinned weight is other bytes than the ones its template was first
    /// pinned to.
    WeightDigestMismatch {
        node: String,
        slug: String,
        locked: String,
        found: String,
    },
    /// A staged weight could not be read, or changed while it was hashed.
    WeightUnreadable {
        node: String,
        input: String,
    },
    /// A loader input still names a documented placeholder, not a staged file.
    PlaceholderWeight {
        node: String,
        input: String,
        name: String,
    },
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
            Self::UnknownLoader(class) => {
                format!("loader class {class} is not enumerated for weight pinning")
            }
            Self::WeightMissing { node, input, slug } => format!(
                "weight not staged: node {node} input {input} names {slug}, which no comfyui root holds as one file"
            ),
            Self::WeightDigestMismatch {
                node,
                slug,
                locked,
                found,
            } => {
                format!(
                    "weight digest mismatch: node {node} {slug} was pinned {locked}, found {found}"
                )
            }
            Self::WeightUnreadable { node, input } => {
                format!("weight unreadable: node {node} input {input}")
            }
            Self::PlaceholderWeight { node, input, name } => format!(
                "template weight is a placeholder: node {node} input {input} names {name}; set it to a staged file"
            ),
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
    /// What one enum slot value rewires: the template's modes.
    #[serde(default)]
    pub(crate) bindings: Vec<WorkflowBindingFile>,
    /// Graph inputs copied into the job manifest's sidecar.
    #[serde(default)]
    pub(crate) record: Vec<WorkflowRecordFile>,
    /// Name of the manifest's provenance sidecar for this template.
    #[serde(default)]
    pub(crate) sidecar: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkflowSlotFile {
    name: String,
    /// Graph input a slot writes; absent for a mode selector.
    pub(crate) node: Option<String>,
    pub(crate) input: Option<String>,
    pub(crate) kind: String,
    #[serde(default)]
    pub(crate) required: bool,
    /// Closed value set of an `enum` slot.
    #[serde(default)]
    pub(crate) choices: Vec<String>,
    /// File extension an `artifact_name` slot uploads under.
    #[serde(default)]
    pub(crate) ext: Option<String>,
    /// Inclusive bounds of an `i64` slot.
    #[serde(default)]
    pub(crate) min: Option<i64>,
    #[serde(default)]
    pub(crate) max: Option<i64>,
}

impl WorkflowSlotFile {
    /// The graph input a slot writes; a mode selector has none.
    fn target(&self) -> Option<(String, String)> {
        Some((self.node.clone()?, self.input.clone()?))
    }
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
    /// Tag copied onto the manifest row (`video`, `frames`, `generated_audio`).
    #[serde(default)]
    pub(crate) kind: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) struct WorkflowSlot {
    /// The graph input a slot writes; `None` for a mode selector.
    pub(crate) target: Option<(String, String)>,
    pub(crate) kind: &'static str,
    pub(crate) required: bool,
    pub(crate) choices: Vec<String>,
    pub(crate) ext: Option<String>,
    pub(crate) min: Option<i64>,
    pub(crate) max: Option<i64>,
}

#[derive(Debug, Clone)]
pub(crate) struct WorkflowOutput {
    pub(crate) node: String,
    pub(crate) media_key: String,
    pub(crate) ext: String,
    pub(crate) role: Option<MapRole>,
    pub(crate) kind: Option<String>,
}

/// One mode of a template: the graph inputs one enum value rewrites.
#[derive(Debug, Clone)]
pub(crate) struct WorkflowBinding {
    pub(crate) slot: String,
    pub(crate) value: String,
    pub(crate) sets: Vec<(String, String, serde_json::Value)>,
}

#[derive(Debug, Clone)]
pub(crate) struct WorkflowTemplate {
    pub(crate) graph: serde_json::Value,
    pub(crate) graph_sha256: String,
    pub(crate) slots: BTreeMap<String, WorkflowSlot>,
    pub(crate) outputs: Vec<WorkflowOutput>,
    pub(crate) map_set: Option<Vec<MapRole>>,
    /// Classes the graph needs when no binding is active.
    pub(crate) required: BTreeSet<String>,
    pub(crate) bindings: Vec<WorkflowBinding>,
    /// `(key, node, input)` rows copied into the manifest sidecar.
    pub(crate) record: Vec<(String, String, String)>,
    /// Name of the manifest's provenance sidecar.
    pub(crate) sidecar: Option<String>,
    /// Weight inputs of the graph's loader nodes, as declared.
    pub(crate) weights: Vec<super::workflow_weights::WeightRef>,
    /// Those weights resolved against the staged roots and probed: complete
    /// after [`WorkflowTemplates::load`], empty after an offline `parse`.
    pub(crate) pins: Vec<super::workflow_weights::WeightPin>,
    /// A loader input that names a documented placeholder: the template loads
    /// unprobed and unpinned, and a run is refused by name.
    pub(crate) placeholder: Option<super::workflow_weights::PlaceholderWeight>,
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
            let mut weights = Vec::new();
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
                weights.extend(super::workflow_weights::declared(node_id, class, inputs)?);
                for link in inputs.values().filter_map(serde_json::Value::as_array) {
                    if link.len() == 2 {
                        let target = link[0].as_str().unwrap_or_default();
                        if link[1].is_u64() && !nodes.contains_key(target) {
                            return Err(TemplateError::Invalid("dangling link"));
                        }
                    }
                }
            }
            if !required.is_subset(&classes) {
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
                    "i64" => "i64",
                    "bool" => "bool",
                    "artifact" => "artifact",
                    "artifact_name" => "artifact_name",
                    "enum" => "enum",
                    _ => return Err(TemplateError::Invalid("unknown slot kind")),
                };
                super::workflow_video::check_slot(
                    kind,
                    &slot.choices,
                    slot.ext.as_deref(),
                    slot.min,
                    slot.max,
                )?;
                let target = slot.target();
                if let Some((node_id, input)) = &target {
                    let node = nodes
                        .get(node_id)
                        .and_then(serde_json::Value::as_object)
                        .and_then(|node| node.get("inputs"))
                        .and_then(serde_json::Value::as_object)
                        .ok_or(TemplateError::Invalid("slot node absent"))?;
                    if !node.contains_key(input)
                        || !targets.insert((node_id.clone(), input.clone()))
                    {
                        return Err(TemplateError::Invalid("slot target absent or duplicated"));
                    }
                    // Slots still cannot choose models: no slot reaches a weight.
                    if weights
                        .iter()
                        .any(|weight| &weight.node == node_id && &weight.input == input)
                    {
                        return Err(TemplateError::Invalid("slot targets a pinned weight input"));
                    }
                } else if kind != "enum" {
                    // Only a mode selector writes no graph input of its own.
                    return Err(TemplateError::Invalid(
                        "a slot without a target must be an enum",
                    ));
                }
                slots.insert(
                    slot.name.clone(),
                    WorkflowSlot {
                        target: target.clone(),
                        kind,
                        required: slot.required,
                        choices: slot.choices.clone(),
                        ext: slot.ext.clone(),
                        min: slot.min,
                        max: slot.max,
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
                    || !matches!(output.media_key.as_str(), "images" | "gifs" | "audio")
                    || !(if output.media_key == "audio" {
                        matches!(output.ext.as_str(), "flac" | "wav")
                    } else {
                        matches!(
                            output.ext.as_str(),
                            "png" | "jpg" | "jpeg" | "webp" | "gif" | "mp4" | "webm" | "mkv"
                        )
                    })
                    || (role.is_some() && output.ext != "png")
                    || !output_nodes.insert(output.node.clone())
                {
                    return Err(TemplateError::Invalid("invalid output declaration"));
                }
                let kind = match output.kind.as_deref() {
                    None => None,
                    Some(tag) if safe_component(tag) && tag.len() <= 32 => Some(tag),
                    Some(_) => return Err(TemplateError::Invalid("invalid output kind")),
                };
                outputs.push(WorkflowOutput {
                    node: output.node.clone(),
                    media_key: output.media_key.clone(),
                    ext: output.ext.clone(),
                    role,
                    kind,
                });
            }
            // Every output tagged, or none: the landed map-set rules hold at
            // load, before any class preflight or run.
            let map_set = super::workflow_map_set::map_set(&outputs)?;
            let bindings = super::workflow_video::bindings(&item.bindings, &slots, nodes)?;
            let record = super::workflow_video::record(&item.record, nodes)?;
            if item
                .sidecar
                .as_deref()
                .is_some_and(|name| !safe_component(name) || name.len() > 64)
            {
                return Err(TemplateError::Invalid("invalid sidecar name"));
            }
            super::workflow_video::check_modes(&item.api_graph, &required, &bindings, &outputs)?;
            templates.insert(
                key,
                WorkflowTemplate {
                    bindings,
                    record,
                    sidecar: item.sidecar.clone(),
                    graph: item.api_graph.clone(),
                    graph_sha256: crate::jobs::determinism::canonical_hash(&item.api_graph),
                    slots,
                    outputs,
                    map_set,
                    required,
                    weights,
                    pins: Vec::new(),
                    placeholder: None,
                },
            );
        }
        Ok(Self { templates })
    }

    /// Read, parse and pin the operator's templates against the staged
    /// `comfyui_dirs` roots. A registry is reused while the manifest, the
    /// roots and every pinned weight are unchanged; anything else reloads,
    /// and a swapped weight then fails against the pin record.
    pub(crate) fn load(
        data_dir: Option<&Path>,
        roots: &honkbox_registry::ModelRoots,
    ) -> Result<Arc<Self>, TemplateError> {
        let Some(root) = data_dir else {
            return Ok(Arc::new(Self::default()));
        };
        let dir = root.join("comfy_workflows");
        let path = dir.join("templates.json");
        let version = crate::downloads::FileVersion::of(&path)
            .map_err(|_| TemplateError::Invalid("templates.json missing"))?;
        let mut cache = LOADED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(loaded) = cache
            .get(&dir)
            .filter(|loaded| loaded.holds(&version, &roots.comfyui_dirs))
        {
            return Ok(Arc::clone(&loaded.templates));
        }
        let bytes =
            std::fs::read(&path).map_err(|_| TemplateError::Invalid("templates.json missing"))?;
        let mut parsed = Self::parse(&bytes)?;
        super::workflow_weights::pin(&mut parsed.templates, &dir, &roots.comfyui_dirs)?;
        let templates = Arc::new(parsed);
        cache.insert(
            dir,
            Loaded {
                manifest: version,
                roots: roots.comfyui_dirs.clone(),
                weights: templates
                    .templates
                    .values()
                    .flat_map(|template| {
                        template
                            .pins
                            .iter()
                            .map(|pin| (pin.path.clone(), pin.version))
                    })
                    .collect(),
                templates: Arc::clone(&templates),
            },
        );
        Ok(templates)
    }

    pub(crate) fn get(&self, id: &str, version: &str) -> Option<&WorkflowTemplate> {
        self.templates.get(&(id.to_owned(), version.to_owned()))
    }
}

/// One loaded registry with everything a later load must see unchanged to
/// reuse it. A swapped weight has a new file version, so it never serves
/// from the cache.
struct Loaded {
    manifest: crate::downloads::FileVersion,
    roots: Vec<PathBuf>,
    weights: Vec<(PathBuf, crate::downloads::FileVersion)>,
    templates: Arc<WorkflowTemplates>,
}

impl Loaded {
    fn holds(&self, manifest: &crate::downloads::FileVersion, roots: &[PathBuf]) -> bool {
        self.manifest == *manifest
            && self.roots == roots
            && self.weights.iter().all(|(path, version)| {
                crate::downloads::FileVersion::of(path).is_ok_and(|now| now == *version)
            })
    }
}

/// The registries loaded in this process, keyed by template directory: a
/// server has one, a test harness one per data dir.
static LOADED: LazyLock<Mutex<HashMap<PathBuf, Loaded>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
