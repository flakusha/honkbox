//! Weight pinning for `ComfyUI` workflow templates
//! (`TASK-comfy-template-weight-pinning`).
//!
//! A graph's loader nodes name weights by their `ComfyUI` model-folder path
//! (`checkpoints/x.safetensors`). At template load honkbox resolves every
//! such name against the operator's staged `comfyui_dirs` roots — never from
//! a request, and no slot may target a pinned input — probes the container
//! header and the SHA-256 once, and records `(node, input) -> slug + digest`
//! on the template. Job manifests cite those pins.
//!
//! The first load that pins a template writes `weights.lock.json`. A later
//! load that finds other bytes under the same graph fails closed and names
//! the mismatch: a template never serves new bytes under an old manifest
//! hash.
//!
//! Loader classes are enumerated. A class named like a loader that is not in
//! the table is refused by name until it is enumerated, because an unlisted
//! loader would load its weights unpinned.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use serde::{Deserialize, Serialize};

use super::workflow_templates::{TemplateError, WorkflowTemplate};

/// Name of the pin record beside `templates.json`.
pub(crate) const WEIGHTS_LOCK: &str = "weights.lock.json";
/// Schema marker of the lock file.
const LOCK_SCHEMA: &str = "honkbox.comfy-weight-pins.v1";

/// `ComfyUI` model folders in the order upstream registers them
/// (`folder_paths.py` at the revision cited on [`LOADERS`]).
const TEXT_ENCODERS: &[&str] = &["text_encoders", "clip"];
const DIFFUSION_MODELS: &[&str] = &["unet", "diffusion_models"];
/// Prefix of a documented placeholder: a curated graph's stand-in weight name
/// that no root is expected to hold. Such a template loads unprobed and
/// unpinned, and running it is refused by name.
pub(crate) const PLACEHOLDER_PREFIX: &str = "operator-set-";

/// The loader input a placeholder template still needs set.
#[derive(Debug, Clone)]
pub(crate) struct PlaceholderWeight {
    pub(crate) node: String,
    pub(crate) input: String,
    pub(crate) name: String,
}

/// Enumerated weight loaders: per class, the inputs that name one staged
/// file and the model folders each resolves against.
///
/// Authored from `Comfy-Org/ComfyUI` `nodes.py` at revision
/// `91cc89caa2201433513ee155d4fda955d7347733`, plus `ChordLoadModel` from
/// `ubisoft/ComfyUI-Chord` `nodes.py` at revision
/// `53296391fe2cf7f3f370a5c6536dcb2177221257`, plus four single-file loaders
/// from `comfy_extras` at the same revision: `TripleCLIPLoader`
/// (`nodes_sd3.py`, three `text_encoders` names), `ImageOnlyCheckpointLoader`
/// (`nodes_video_model.py`, `checkpoints`), `UpscaleModelLoader`
/// (`nodes_upscale_model.py`, `upscale_models`) and
/// `LatentUpscaleModelLoader` (`nodes_hunyuan.py`, `latent_upscale_models`).
/// `DiffusersLoader` is
/// deliberately absent: it names a directory tree, not one staged file, so
/// it is refused like every other unenumerated loader. A `VAELoader` name
/// that upstream expands from several files (`taesd`, `pixel_space`) is not
/// one staged file either and is reported missing, never guessed.
type Loader = (
    &'static str,
    &'static [(&'static str, &'static [&'static str])],
);

const LOADERS: &[Loader] = &[
    ("CheckpointLoaderSimple", &[("ckpt_name", &["checkpoints"])]),
    ("CheckpointLoader", &[("ckpt_name", &["checkpoints"])]),
    ("unCLIPCheckpointLoader", &[("ckpt_name", &["checkpoints"])]),
    ("LoraLoader", &[("lora_name", &["loras"])]),
    ("LoraLoaderModelOnly", &[("lora_name", &["loras"])]),
    ("VAELoader", &[("vae_name", &["vae", "vae_approx"])]),
    (
        "ControlNetLoader",
        &[("control_net_name", &["controlnet", "t2i_adapter"])],
    ),
    (
        "DiffControlNetLoader",
        &[("control_net_name", &["controlnet", "t2i_adapter"])],
    ),
    ("UNETLoader", &[("unet_name", DIFFUSION_MODELS)]),
    ("CLIPLoader", &[("clip_name", TEXT_ENCODERS)]),
    (
        "DualCLIPLoader",
        &[("clip_name1", TEXT_ENCODERS), ("clip_name2", TEXT_ENCODERS)],
    ),
    ("CLIPVisionLoader", &[("clip_name", &["clip_vision"])]),
    (
        "StyleModelLoader",
        &[("style_model_name", &["style_models"])],
    ),
    ("GLIGENLoader", &[("gligen_name", &["gligen"])]),
    ("ChordLoadModel", &[("ckpt_name", &["checkpoints"])]),
    (
        "TripleCLIPLoader",
        &[
            ("clip_name1", TEXT_ENCODERS),
            ("clip_name2", TEXT_ENCODERS),
            ("clip_name3", TEXT_ENCODERS),
        ],
    ),
    (
        "ImageOnlyCheckpointLoader",
        &[("ckpt_name", &["checkpoints"])],
    ),
    ("UpscaleModelLoader", &[("model_name", &["upscale_models"])]),
    (
        "LatentUpscaleModelLoader",
        &[("model_name", &["latent_upscale_models"])],
    ),
];

/// One weight input of an enumerated loader node, as the graph declares it.
#[derive(Debug, Clone)]
pub(crate) struct WeightRef {
    pub(crate) node: String,
    pub(crate) input: String,
    /// The graph's own model-folder path (`checkpoints/x.safetensors`).
    pub(crate) name: String,
    folders: &'static [&'static str],
}

/// One loader weight, resolved and probed. Serialized into job manifests:
/// node, input, registry slug, digest, size and the container header — never
/// a host path.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct WeightPin {
    pub(crate) node: String,
    pub(crate) input: String,
    /// Registry slug of the staged file (`comfy:checkpoints/x.safetensors`).
    pub(crate) slug: String,
    pub(crate) sha256: String,
    pub(crate) bytes: u64,
    /// Container header (GGUF / safetensors); `None` for other containers.
    pub(crate) header: Option<honkbox_registry::ModelFileMetadata>,
    /// Where the bytes were found, and their version when probed. Host
    /// state: never serialized.
    #[serde(skip)]
    pub(crate) path: PathBuf,
    #[serde(skip)]
    pub(crate) version: crate::downloads::FileVersion,
}

/// Digests of every weight probed in this process, keyed by file version: a
/// reload of unchanged weights is one metadata probe each, never a re-hash.
static DIGESTS: LazyLock<crate::downloads::StampDigestMemo> =
    LazyLock::new(crate::downloads::StampDigestMemo::new);

/// A loader's weight name is a model-folder-relative path: non-empty,
/// bounded, `/`-separated, with no empty, `.` or `..` component, so joining
/// it under a staged folder can never escape that folder. Backslashes and
/// control characters are refused rather than normalized.
fn staged_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 512
        && !name.contains('\\')
        && !name.chars().any(char::is_control)
        && name
            .split('/')
            .all(|part| !part.is_empty() && part != "." && part != "..")
}

/// The staged-file inputs of one node, or a named rejection.
///
/// A class that is not a loader declares nothing. An enumerated loader must
/// carry each of its weight inputs as a plain model-folder name that stays
/// inside the staged folder; anything else (a link, a missing input, a
/// traversing path) is refused at load. A class named like a loader that is
/// not enumerated is refused by name.
pub(super) fn declared(
    node: &str,
    class: &str,
    inputs: &serde_json::Map<String, serde_json::Value>,
) -> Result<Vec<WeightRef>, TemplateError> {
    let Some((_, weight_inputs)) = LOADERS.iter().copied().find(|(name, _)| *name == class) else {
        if class.contains("Loader") || class.contains("LoadModel") {
            return Err(TemplateError::UnknownLoader(class.to_owned()));
        }
        return Ok(Vec::new());
    };
    weight_inputs
        .iter()
        .map(|&(input, folders)| {
            let name = inputs
                .get(input)
                .and_then(serde_json::Value::as_str)
                .filter(|name| staged_name(name))
                .ok_or(TemplateError::Invalid(
                    "loader input must name a staged file",
                ))?;
            Ok(WeightRef {
                node: node.to_owned(),
                input: input.to_owned(),
                name: name.to_owned(),
                folders,
            })
        })
        .collect()
}

fn unreadable(weight: &WeightRef) -> TemplateError {
    TemplateError::WeightUnreadable {
        node: weight.node.clone(),
        input: weight.input.clone(),
    }
}

/// Locate one declared weight: the first staged root holding it, in the
/// class's registered folder order — upstream's own lookup rule.
fn locate(
    weight: &WeightRef,
    roots: &[PathBuf],
) -> Result<(PathBuf, String, String), TemplateError> {
    let head = weight.name.split('/').next().unwrap_or("");
    let name = if weight.folders.contains(&head) {
        weight
            .name
            .split_once('/')
            .map_or(weight.name.as_str(), |(_, rest)| rest)
    } else {
        weight.name.as_str()
    };
    for root in roots {
        for folder in weight.folders {
            let path = root.join(folder).join(name);
            if path.is_file() {
                return Ok((path, (*folder).to_owned(), name.to_owned()));
            }
        }
    }
    Err(TemplateError::WeightMissing {
        node: weight.node.clone(),
        input: weight.input.clone(),
        slug: format!("comfy:{}/{name}", weight.folders[0]),
    })
}

/// Resolve and probe every declared weight of one template: header + SHA-256,
/// each file hashed once per version it is seen with.
fn probe(weights: &[WeightRef], roots: &[PathBuf]) -> Result<Vec<WeightPin>, TemplateError> {
    weights
        .iter()
        .map(|weight| {
            let (path, folder, name) = locate(weight, roots)?;
            let version =
                crate::downloads::FileVersion::of(&path).map_err(|_| unreadable(weight))?;
            let sha256 = DIGESTS
                .verified_from_bytes(&path)
                .map_err(|_| unreadable(weight))?;
            Ok(WeightPin {
                node: weight.node.clone(),
                input: weight.input.clone(),
                slug: format!("comfy:{folder}/{name}"),
                sha256,
                bytes: std::fs::metadata(&path)
                    .map_err(|_| unreadable(weight))?
                    .len(),
                header: honkbox_registry::probe_model_file(&path),
                path,
                version,
            })
        })
        .collect()
}

/// A pinned weight as the lock records it.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct LockedWeight {
    node: String,
    input: String,
    slug: String,
    sha256: String,
}

/// The pins of one `(id, version)` and the graph they belong to.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct LockedTemplate {
    id: String,
    version: String,
    graph_sha256: String,
    weights: Vec<LockedWeight>,
}

/// honkbox's record of the bytes each template was pinned to.
#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct WeightLock {
    schema: String,
    templates: Vec<LockedTemplate>,
}

impl From<&WeightPin> for LockedWeight {
    fn from(pin: &WeightPin) -> Self {
        Self {
            node: pin.node.clone(),
            input: pin.input.clone(),
            slug: pin.slug.clone(),
            sha256: pin.sha256.clone(),
        }
    }
}

/// The lock on disk, or an empty one when none exists yet. A malformed or
/// foreign-schema lock is an error, never a fresh start: silently re-pinning
/// would defeat it.
fn read_lock(path: &Path) -> Result<WeightLock, TemplateError> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(WeightLock {
                schema: LOCK_SCHEMA.to_owned(),
                templates: Vec::new(),
            });
        }
        Err(_) => return Err(TemplateError::Invalid("weights.lock.json unreadable")),
    };
    let lock: WeightLock = serde_json::from_slice(&bytes)
        .map_err(|_| TemplateError::Invalid("weights.lock.json malformed"))?;
    if lock.schema != LOCK_SCHEMA {
        return Err(TemplateError::Invalid("weights.lock.json schema"));
    }
    Ok(lock)
}

/// Hold a pinned template to its lock entry. Only an unchanged graph is
/// compared: an edited graph has a new digest (a client pinning the old one
/// already gets a 409) and is pinned afresh.
fn check_lock(
    lock: &WeightLock,
    id: &str,
    version: &str,
    graph_sha256: &str,
    pins: &[WeightPin],
) -> Result<(), TemplateError> {
    let Some(entry) = lock
        .templates
        .iter()
        .find(|entry| entry.id == id && entry.version == version)
    else {
        return Ok(());
    };
    if entry.graph_sha256 != graph_sha256 {
        return Ok(());
    }
    for pin in pins {
        let recorded = entry
            .weights
            .iter()
            .find(|recorded| recorded.node == pin.node && recorded.input == pin.input);
        if let Some(recorded) = recorded.filter(|recorded| recorded.sha256 != pin.sha256) {
            return Err(TemplateError::WeightDigestMismatch {
                node: pin.node.clone(),
                slug: pin.slug.clone(),
                locked: recorded.sha256.clone(),
                found: pin.sha256.clone(),
            });
        }
    }
    Ok(())
}

fn write_lock(dir: &Path, lock: &WeightLock) -> Result<(), TemplateError> {
    let bytes = serde_json::to_vec_pretty(lock)
        .map_err(|_| TemplateError::Invalid("weights.lock.json encode"))?;
    // `write_atomic` names the host path on failure; the client never sees it.
    crate::jobs::write_atomic(dir, WEIGHTS_LOCK, &bytes)
        .map_err(|_| TemplateError::Invalid("weights.lock.json unwritable"))
}

/// Pin every template that declares weights and record the pins as the
/// lock. A failing template stops the whole load before anything is
/// written, so the previous lock always stands.
pub(super) fn pin(
    templates: &mut BTreeMap<(String, String), WorkflowTemplate>,
    dir: &Path,
    roots: &[PathBuf],
) -> Result<(), TemplateError> {
    let lock = read_lock(&dir.join(WEIGHTS_LOCK))?;
    let mut entries = Vec::new();
    for ((id, version), template) in templates {
        if template.weights.is_empty() {
            continue;
        }
        if let Some(weight) = template
            .weights
            .iter()
            .find(|weight| weight.name.starts_with(PLACEHOLDER_PREFIX))
        {
            template.placeholder = Some(PlaceholderWeight {
                node: weight.node.clone(),
                input: weight.input.clone(),
                name: weight.name.clone(),
            });
            continue;
        }
        let pins = probe(&template.weights, roots)?;
        check_lock(&lock, id, version, &template.graph_sha256, &pins)?;
        entries.push(LockedTemplate {
            id: id.clone(),
            version: version.clone(),
            graph_sha256: template.graph_sha256.clone(),
            weights: pins.iter().map(LockedWeight::from).collect(),
        });
        template.pins = pins;
    }
    if entries.is_empty() {
        return Ok(());
    }
    write_lock(
        dir,
        &WeightLock {
            schema: LOCK_SCHEMA.to_owned(),
            templates: entries,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::{LOADERS, TemplateError, declared, staged_name};
    use serde_json::json;

    #[test]
    fn weight_names_stay_inside_the_staged_folder() {
        for name in [
            "x.safetensors",
            "checkpoints/x.safetensors",
            "sub dir/model (v2).safetensors",
        ] {
            assert!(staged_name(name), "{name}");
        }
        for name in [
            "",
            "/x.safetensors",
            "a//b.safetensors",
            "../x.safetensors",
            "a/../b.safetensors",
            "./x.safetensors",
            "a/./b.safetensors",
            "C:\\x.safetensors",
            "a\\b.safetensors",
            "x\0.safetensors",
        ] {
            assert!(!staged_name(name), "{name}");
        }
    }

    #[test]
    fn loader_classes_are_enumerated_or_refused_by_name() {
        let empty = serde_json::Map::new();
        assert_eq!(
            declared("1", "KSampler", &empty)
                .expect("not a loader")
                .len(),
            0
        );
        for class in ["PackUpscaleLoader", "DiffusersLoader", "PackLoadModel"] {
            let error = declared("1", class, &empty).expect_err("unenumerated loader");
            assert_eq!(error, TemplateError::UnknownLoader(class.to_owned()));
        }
        for (class, _) in LOADERS {
            let error = declared("1", class, &empty)
                .expect_err("a loader without its weight input never loads");
            assert!(
                format!("{error:?}").contains("Invalid"),
                "{class}: {error:?}"
            );
        }
        let two = json!({"clip_name1": "a.safetensors", "clip_name2": "b.safetensors"});
        let pins = declared("3", "DualCLIPLoader", two.as_object().expect("object"))
            .expect("two staged files");
        assert_eq!(pins.len(), 2);
        assert_eq!(pins[1].name, "b.safetensors");
    }
}
