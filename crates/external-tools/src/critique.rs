//! The typed critique sidecar (`critique/v1`) of the fixed-view render loop
//! (TASK-render-critique-loop).
//!
//! A sidecar is closed JSON: it names the exact scene spec digest and the
//! engine pins it was written against, the ordered renders it looked at,
//! typed `findings`, and an optional list of closed `edits`. Nothing in it
//! is code, a path outside the bundle, a JSON pointer or a callback.
//!
//! [`validate_sidecar`] refuses anything else BEFORE it is used: unknown
//! fields, duplicate ids, hashes that do not match the scene or the
//! renders, unknown view/object ids, operations or properties outside the
//! vocabulary, unsafe values and every collection/byte cap. [`apply_edits`]
//! then replays the edits in recorded order onto a clone of the spec and
//! re-runs the whole scene-spec validator on the result. An invalid edit
//! fails the run; it is never dropped.

#![allow(clippy::module_name_repetitions)] // the public names are fixed by the schema contract

use std::collections::HashSet;
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::scene_spec::{self, SceneSpecError, ValidatedScene};

/// Schema identifier every v1 sidecar carries.
pub const CRITIQUE_SCHEMA: &str = "critique/v1";

/// Hard ceiling on one sidecar's UTF-8 bytes (256 KiB).
pub const MAX_SIDECAR_BYTES: usize = 256 * 1024;

/// Most findings one sidecar may hold.
pub const MAX_FINDINGS: usize = 64;

/// Most edits one sidecar may hold.
pub const MAX_EDITS: usize = 32;

/// Longest finding message, in characters.
pub const MAX_MESSAGE_CHARS: usize = 512;

/// Edit operation: replace an object's transform.
pub const OP_SET_TRANSFORM: &str = "set_transform";
/// Edit operation: set a material scalar.
pub const OP_SET_MATERIAL_SCALAR: &str = "set_material_scalar";
/// Edit operation: rebind one material texture slot.
pub const OP_SET_MATERIAL_TEXTURE_SLOT: &str = "set_material_texture_slot";
/// Edit operation: set one light property.
pub const OP_SET_LIGHT_PROPERTY: &str = "set_light_property";
/// Edit operation: set one camera property.
pub const OP_SET_CAMERA_PROPERTY: &str = "set_camera_property";

/// Largest absolute translation, rotation or position component.
const MAX_COORDINATE: f64 = 10_000.0;

/// The engine and recipe pins a sidecar was written against.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EnginePins {
    /// The scene's engine target (`blender_cycles_cpu`).
    pub target: String,
    /// The render recipe version.
    pub recipe_version: String,
    /// The sha256 of the render recipe bytes.
    pub recipe_sha256: String,
    /// The Blender version that rendered.
    pub blender_version: String,
}

/// One render a sidecar refers to: the same record the render manifest
/// carries, so a sidecar can only name renders that exist.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RenderRef {
    /// Id of the view that produced the render.
    pub view_id: String,
    /// Bundle-relative path of the PNG.
    pub path: String,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Content-addressed id: equal to the file digest.
    pub artifact_id: String,
    /// Lowercase hex sha256 of the PNG bytes.
    pub sha256: String,
    /// The derived render seed of the view.
    pub seed: u64,
}

/// How serious a finding is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    /// An observation; nothing is wrong.
    Info,
    /// Worth a look, the render is usable.
    Warn,
    /// The render should not be shipped as is.
    Error,
}

/// What a finding is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Category {
    /// Placement and framing.
    Composition,
    /// Surface look.
    Material,
    /// Illumination.
    Lighting,
    /// Camera choice.
    Camera,
    /// Mesh shape or scale.
    Geometry,
}

/// One typed finding.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Finding {
    /// Stable id, unique across findings and edits.
    pub id: String,
    /// How serious it is.
    pub severity: Severity,
    /// What it is about.
    pub category: Category,
    /// Bounded human-readable message.
    pub message: String,
    /// Views the finding refers to (known ids only).
    #[serde(default)]
    pub view_ids: Vec<String>,
    /// Objects the finding refers to (known ids only).
    #[serde(default)]
    pub object_ids: Vec<String>,
}

/// One closed edit. The operation decides which of `target_id`, `index`,
/// `property` and `value` are required; every other field is a rejection.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Edit {
    /// Stable id, unique across findings and edits.
    pub id: String,
    /// One of the `OP_*` operation names.
    pub op: String,
    /// Id of the object, material, light or camera the edit targets.
    #[serde(default)]
    pub target_id: Option<String>,
    /// Texture-slot index (texture-slot edits only).
    #[serde(default)]
    pub index: Option<u32>,
    /// Property name (property edits only).
    #[serde(default)]
    pub property: Option<String>,
    /// The closed value of the edit.
    #[serde(default)]
    pub value: Value,
}

/// A parsed `critique/v1` sidecar.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CritiqueV1 {
    /// Must equal [`CRITIQUE_SCHEMA`].
    pub schema: String,
    /// Digest of the canonical scene spec the renders came from.
    pub scene_spec_sha256: String,
    /// The engine and recipe pins.
    pub engine: EnginePins,
    /// The ordered renders the critique looked at.
    pub renders: Vec<RenderRef>,
    /// Typed findings.
    pub findings: Vec<Finding>,
    /// Closed edits, applied in recorded order.
    #[serde(default)]
    pub edits: Vec<Edit>,
}

/// A named rejection of a sidecar or of the spec an edit produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CritiqueError {
    /// The sidecar is over [`MAX_SIDECAR_BYTES`].
    TooLarge(usize),
    /// The bytes are not the schema's JSON shape.
    Malformed(String),
    /// A field outside the closed schema.
    UnknownField(String),
    /// `schema` is not `critique/v1`.
    UnknownSchema(String),
    /// `scene_spec_sha256` is not the digest of the scene.
    SceneHashMismatch {
        /// The scene's digest.
        expected: String,
        /// What the sidecar says.
        found: String,
    },
    /// A pin differs: the field that differs.
    EnginePinMismatch(&'static str),
    /// A view id that is not declared.
    UnknownView(String),
    /// An object id that is not declared.
    UnknownObject(String),
    /// The renders are not exactly the declared view plan.
    RenderSetMismatch {
        /// Declared renders.
        expected: usize,
        /// Renders in the sidecar.
        found: usize,
    },
    /// A digest or path field is malformed, or not the render's own.
    InvalidRenderRef(String),
    /// A collection is over its cap.
    TooMany {
        /// Which collection.
        collection: &'static str,
        /// Its cap.
        max: usize,
    },
    /// A finding or edit id used twice.
    DuplicateId(String),
    /// A finding message over [`MAX_MESSAGE_CHARS`], or empty.
    MessageInvalid(usize),
    /// An operation outside the closed vocabulary.
    UnknownOp(String),
    /// A property outside the operation's vocabulary.
    UnknownProperty {
        /// The operation.
        op: String,
        /// The property.
        property: String,
    },
    /// A field the operation does not take.
    FieldNotAllowed {
        /// The operation.
        op: String,
        /// The field.
        field: &'static str,
    },
    /// A field the operation requires.
    FieldMissing {
        /// The operation.
        op: String,
        /// The field.
        field: &'static str,
    },
    /// The target id is not in the collection the operation edits.
    UnknownTarget {
        /// The operation.
        op: String,
        /// The id.
        id: String,
    },
    /// A value outside its allowed range or shape.
    UnsafeValue(String),
    /// The edited spec no longer passes the scene-spec validator.
    SceneInvalid(SceneSpecError),
}

impl fmt::Display for CritiqueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge(bytes) => write!(f, "sidecar_too_large: {bytes} bytes"),
            Self::Malformed(reason) => write!(f, "sidecar_malformed: {reason}"),
            Self::UnknownField(field) => write!(f, "unknown_field: {field}"),
            Self::UnknownSchema(schema) => write!(f, "unknown_schema: {schema}"),
            Self::SceneHashMismatch { expected, found } => {
                write!(f, "scene_hash_mismatch: expected {expected}, found {found}")
            }
            Self::EnginePinMismatch(field) => write!(f, "engine_pin_mismatch: {field}"),
            Self::UnknownView(view) => write!(f, "unknown_view: {view}"),
            Self::UnknownObject(object) => write!(f, "unknown_object: {object}"),
            Self::RenderSetMismatch { expected, found } => {
                write!(
                    f,
                    "render_set_mismatch: expected {expected} renders, found {found}"
                )
            }
            Self::InvalidRenderRef(view) => write!(f, "invalid_render_ref: {view}"),
            Self::TooMany { collection, max } => {
                write!(f, "limit_exceeded: {collection} holds at most {max}")
            }
            Self::DuplicateId(id) => write!(f, "duplicate_id: {id}"),
            Self::MessageInvalid(chars) => write!(f, "message_invalid: {chars} characters"),
            Self::UnknownOp(op) => write!(f, "unknown_op: {op}"),
            Self::UnknownProperty { op, property } => {
                write!(f, "unknown_property: {op}.{property}")
            }
            Self::FieldNotAllowed { op, field } => write!(f, "field_not_allowed: {op}.{field}"),
            Self::FieldMissing { op, field } => write!(f, "field_missing: {op}.{field}"),
            Self::UnknownTarget { op, id } => write!(f, "unknown_target: {op} {id}"),
            Self::UnsafeValue(field) => write!(f, "unsafe_value: {field}"),
            Self::SceneInvalid(source) => write!(f, "scene_invalid: {source}"),
        }
    }
}

impl std::error::Error for CritiqueError {}

/// The renders a critique may refer to, in view order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderSet {
    /// Digest of the canonical scene spec the renders came from.
    pub scene_spec_sha256: String,
    /// The engine and recipe pins.
    pub engine: EnginePins,
    /// The ordered renders.
    pub renders: Vec<RenderRef>,
}

/// Parse and validate one sidecar against the scene and renders it claims
/// to describe. Pure: no IO, no clock.
pub fn validate_sidecar(
    bytes: &[u8],
    set: &RenderSet,
    scene: &ValidatedScene,
) -> Result<CritiqueV1, CritiqueError> {
    if bytes.len() > MAX_SIDECAR_BYTES {
        return Err(CritiqueError::TooLarge(bytes.len()));
    }
    let value: Value =
        serde_json::from_slice(bytes).map_err(|e| CritiqueError::Malformed(e.to_string()))?;
    let sidecar: CritiqueV1 =
        serde_json::from_value(value).map_err(|e| map_serde(&e.to_string()))?;
    if sidecar.schema != CRITIQUE_SCHEMA {
        return Err(CritiqueError::UnknownSchema(sidecar.schema));
    }
    if !is_hex64(&sidecar.scene_spec_sha256) || sidecar.scene_spec_sha256 != set.scene_spec_sha256 {
        return Err(CritiqueError::SceneHashMismatch {
            expected: set.scene_spec_sha256.clone(),
            found: sidecar.scene_spec_sha256,
        });
    }
    for (field, differs) in [
        ("target", sidecar.engine.target != set.engine.target),
        (
            "recipe_version",
            sidecar.engine.recipe_version != set.engine.recipe_version,
        ),
        (
            "recipe_sha256",
            sidecar.engine.recipe_sha256 != set.engine.recipe_sha256,
        ),
        (
            "blender_version",
            sidecar.engine.blender_version != set.engine.blender_version,
        ),
    ] {
        if differs {
            return Err(CritiqueError::EnginePinMismatch(field));
        }
    }
    if sidecar.renders.len() != set.renders.len() {
        return Err(CritiqueError::RenderSetMismatch {
            expected: set.renders.len(),
            found: sidecar.renders.len(),
        });
    }
    for (found, known) in sidecar.renders.iter().zip(&set.renders) {
        if found != known {
            return Err(CritiqueError::InvalidRenderRef(found.view_id.clone()));
        }
    }
    check_ids_and_refs(&sidecar, scene)?;
    for edit in &sidecar.edits {
        check_edit(edit, scene)?;
    }
    Ok(sidecar)
}

/// Findings and edits: caps, unique ids, known references, bounded messages.
fn check_ids_and_refs(sidecar: &CritiqueV1, scene: &ValidatedScene) -> Result<(), CritiqueError> {
    for (collection, count, max) in [
        ("findings", sidecar.findings.len(), MAX_FINDINGS),
        ("edits", sidecar.edits.len(), MAX_EDITS),
    ] {
        if count > max {
            return Err(CritiqueError::TooMany { collection, max });
        }
    }
    let mut ids = HashSet::new();
    let all = sidecar
        .findings
        .iter()
        .map(|finding| &finding.id)
        .chain(sidecar.edits.iter().map(|edit| &edit.id));
    for id in all {
        if id.is_empty() || id.len() > 128 {
            return Err(CritiqueError::Malformed(
                "ids are 1..=128 characters".to_owned(),
            ));
        }
        if !ids.insert(id.as_str()) {
            return Err(CritiqueError::DuplicateId(id.clone()));
        }
    }
    let objects: HashSet<&str> = scene
        .spec
        .objects
        .iter()
        .map(|object| object.id.as_str())
        .collect();
    for finding in &sidecar.findings {
        let chars = finding.message.chars().count();
        if finding.message.trim().is_empty() || chars > MAX_MESSAGE_CHARS {
            return Err(CritiqueError::MessageInvalid(chars));
        }
        for view in &finding.view_ids {
            if !scene.view_plan.iter().any(|plan| &plan.view_id == view) {
                return Err(CritiqueError::UnknownView(view.clone()));
            }
        }
        for object in &finding.object_ids {
            if !objects.contains(object.as_str()) {
                return Err(CritiqueError::UnknownObject(object.clone()));
            }
        }
    }
    Ok(())
}

/// Whether an operation takes a `property` field.
fn takes_property(op: &str) -> bool {
    matches!(
        op,
        OP_SET_MATERIAL_SCALAR | OP_SET_LIGHT_PROPERTY | OP_SET_CAMERA_PROPERTY
    )
}

/// The ids of the collection an operation edits; `None` for an unknown op.
fn targets<'a>(op: &str, scene: &'a ValidatedScene) -> Option<Vec<&'a str>> {
    Some(match op {
        OP_SET_TRANSFORM => scene.spec.objects.iter().map(|m| m.id.as_str()).collect(),
        OP_SET_MATERIAL_SCALAR | OP_SET_MATERIAL_TEXTURE_SLOT => {
            scene.spec.materials.iter().map(|m| m.id.as_str()).collect()
        }
        OP_SET_LIGHT_PROPERTY => scene.spec.lights.iter().map(|m| m.id.as_str()).collect(),
        OP_SET_CAMERA_PROPERTY => scene.spec.cameras.iter().map(|m| m.id.as_str()).collect(),
        _ => return None,
    })
}

/// Check one closed edit against the vocabulary and its collection.
fn check_edit(edit: &Edit, scene: &ValidatedScene) -> Result<(), CritiqueError> {
    let known =
        targets(&edit.op, scene).ok_or_else(|| CritiqueError::UnknownOp(edit.op.clone()))?;
    let required = |field: &'static str, present: bool, needed: bool| match (present, needed) {
        (false, true) => Err(CritiqueError::FieldMissing {
            op: edit.op.clone(),
            field,
        }),
        (true, false) => Err(CritiqueError::FieldNotAllowed {
            op: edit.op.clone(),
            field,
        }),
        _ => Ok(()),
    };
    required("value", !edit.value.is_null(), true)?;
    required(
        "property",
        edit.property.is_some(),
        takes_property(&edit.op),
    )?;
    required(
        "index",
        edit.index.is_some(),
        edit.op == OP_SET_MATERIAL_TEXTURE_SLOT,
    )?;
    let target = edit.target_id.clone().ok_or(CritiqueError::FieldMissing {
        op: edit.op.clone(),
        field: "target_id",
    })?;
    if !known.contains(&target.as_str()) {
        return Err(CritiqueError::UnknownTarget {
            op: edit.op.clone(),
            id: target,
        });
    }
    check_value(edit)
}

/// The closed value of one edit: shape and range. `name` prefixes the field.
fn triple(value: &Value, max: f64, name: &str) -> Result<(), CritiqueError> {
    let items = value
        .as_array()
        .filter(|items| items.len() == 3)
        .ok_or_else(|| CritiqueError::UnsafeValue(format!("{name}: three numbers")))?;
    let ok = items.iter().all(|item| {
        item.as_f64()
            .is_some_and(|n| n.is_finite() && n.abs() <= max)
    });
    ok.then_some(())
        .ok_or_else(|| CritiqueError::UnsafeValue(name.to_owned()))
}

/// A finite number inside `[min, max]`.
fn scalar(value: &Value, min: f64, max: f64, name: &str) -> Result<(), CritiqueError> {
    value
        .as_f64()
        .filter(|n| n.is_finite() && *n >= min && *n <= max)
        .map(|_| ())
        .ok_or_else(|| CritiqueError::UnsafeValue(name.to_owned()))
}

/// The unknown-property rejection of an edit.
fn unknown_property(edit: &Edit) -> CritiqueError {
    CritiqueError::UnknownProperty {
        op: edit.op.clone(),
        property: edit.property.clone().unwrap_or_default(),
    }
}

/// Check the value of a property edit against the operation's vocabulary.
fn check_property_value(edit: &Edit, property: &str) -> Result<(), CritiqueError> {
    let value = &edit.value;
    match (edit.op.as_str(), property) {
        (OP_SET_MATERIAL_SCALAR, "metallic" | "roughness") => scalar(value, 0.0, 1.0, property),
        (OP_SET_LIGHT_PROPERTY, "position" | "direction" | "attenuation")
        | (OP_SET_CAMERA_PROPERTY, "position" | "target" | "up") => {
            triple(value, MAX_COORDINATE, property)
        }
        (OP_SET_LIGHT_PROPERTY, "color") => triple(value, 1_000.0, property),
        (OP_SET_LIGHT_PROPERTY, "energy") => scalar(value, 0.0, 1_000_000.0, property),
        (OP_SET_CAMERA_PROPERTY, "lens") => scalar(value, 0.1, 10_000.0, property),
        (OP_SET_CAMERA_PROPERTY, "clip_near") => scalar(value, 0.001, MAX_COORDINATE, property),
        (OP_SET_CAMERA_PROPERTY, "clip_far") => scalar(value, 0.01, 1_000_000.0, property),
        _ => Err(unknown_property(edit)),
    }
}

/// The closed value of one edit: shape and range.
fn check_value(edit: &Edit) -> Result<(), CritiqueError> {
    let value = &edit.value;
    if edit.op == OP_SET_TRANSFORM {
        let Some(object) = value.as_object() else {
            return Err(CritiqueError::UnsafeValue("value: an object".to_owned()));
        };
        if object.is_empty()
            || object
                .keys()
                .any(|key| !matches!(key.as_str(), "translation" | "rotation" | "scale"))
        {
            return Err(CritiqueError::UnsafeValue(
                "value: translation, rotation and/or scale".to_owned(),
            ));
        }
        for (key, item) in object {
            if key == "scale" {
                let Some(items) = item.as_array() else {
                    return Err(CritiqueError::UnsafeValue(
                        "scale: three numbers".to_owned(),
                    ));
                };
                for component in items {
                    scalar(component, 0.000_001, MAX_COORDINATE, "scale")?;
                }
                if items.len() != 3 {
                    return Err(CritiqueError::UnsafeValue(
                        "scale: three numbers".to_owned(),
                    ));
                }
            } else {
                triple(item, MAX_COORDINATE, key)?;
            }
        }
        return Ok(());
    }
    if edit.op == OP_SET_MATERIAL_TEXTURE_SLOT {
        let valid = edit.index.is_some_and(|index| index < 16)
            && value.as_object().is_some_and(|slot| {
                slot.len() == 2
                    && slot.contains_key("role")
                    && slot
                        .get("asset_id")
                        .and_then(Value::as_str)
                        .is_some_and(is_hex64)
            });
        return valid
            .then_some(())
            .ok_or_else(|| CritiqueError::UnsafeValue("value".to_owned()));
    }
    check_property_value(edit, edit.property.as_deref().unwrap_or_default())
}

/// Whether a string is exactly 64 lowercase hex digits.
fn is_hex64(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// Map a serde rejection onto a named error.
fn map_serde(message: &str) -> CritiqueError {
    message.split_once("unknown field `").map_or_else(
        || CritiqueError::Malformed(message.to_owned()),
        |(_, rest)| {
            CritiqueError::UnknownField(rest.split('`').next().unwrap_or_default().to_owned())
        },
    )
}

/// The spec collection an operation edits.
fn collection_key(op: &str) -> &'static str {
    match op {
        OP_SET_TRANSFORM => "objects",
        OP_SET_MATERIAL_SCALAR | OP_SET_MATERIAL_TEXTURE_SLOT => "materials",
        OP_SET_LIGHT_PROPERTY => "lights",
        _ => "cameras",
    }
}

/// Apply edits, in recorded order, to a clone of the scene and re-validate
/// the whole result through the scene-spec validator.
///
/// The caller validates the sidecar first ([`validate_sidecar`]); an edit
/// that was never validated is refused here as well.
pub fn apply_edits(
    scene: &ValidatedScene,
    edits: &[Edit],
) -> Result<ValidatedScene, CritiqueError> {
    for edit in edits {
        check_edit(edit, scene)?;
    }
    let mut value =
        serde_json::to_value(&scene.spec).expect("scene spec serialization is infallible");
    for edit in edits {
        let target = edit.target_id.clone().unwrap_or_default();
        let collection = collection_key(&edit.op);
        let member = value
            .get_mut(collection)
            .and_then(Value::as_array_mut)
            .and_then(|members| {
                members.iter_mut().find(|member| {
                    member.get("id").and_then(Value::as_str) == Some(target.as_str())
                })
            })
            .ok_or_else(|| CritiqueError::UnknownTarget {
                op: edit.op.clone(),
                id: target,
            })?;
        if edit.op == OP_SET_MATERIAL_TEXTURE_SLOT {
            let index = usize::try_from(edit.index.unwrap_or(0))
                .map_err(|_| CritiqueError::UnsafeValue("index".to_owned()))?;
            let slots = member
                .get_mut("texture_slots")
                .and_then(Value::as_array_mut)
                .ok_or_else(|| CritiqueError::UnsafeValue("texture_slots".to_owned()))?;
            let slot = slots
                .get_mut(index)
                .ok_or_else(|| CritiqueError::UnsafeValue("index".to_owned()))?;
            *slot = edit.value.clone();
        } else if edit.op == OP_SET_TRANSFORM {
            for (key, item) in edit.value.as_object().into_iter().flatten() {
                member[key] = item.clone();
            }
        } else {
            let property = edit.property.clone().unwrap_or_default();
            member[&property] = edit.value.clone();
        }
    }
    scene_spec::validate(&value).map_err(CritiqueError::SceneInvalid)
}

#[cfg(test)]
#[path = "critique/tests.rs"]
mod tests;
