//! V2 value semantics: a literal must have exactly the wire type of its
//! port, and a committed artifact must exist and sniff as the media type
//! the port declares. `index` selection follows the port's cardinality.

use honkbox_api_types::{BlockPortType, BlockValue, PortDescriptor};
use salvo::http::StatusCode;

use super::Rejection;
use super::facts::PlanStore;
use super::validate::bad;

/// A named 404.
pub(super) fn not_found(code: &'static str, message: impl Into<String>) -> Rejection {
    (StatusCode::NOT_FOUND, message.into(), code)
}

/// The wire type a value carries.
pub(super) fn value_type(value: &BlockValue) -> BlockPortType {
    match value {
        BlockValue::Text { .. } => BlockPortType::Text,
        BlockValue::Number { .. } => BlockPortType::Number,
        BlockValue::U64 { .. } => BlockPortType::U64,
        BlockValue::Bool { .. } => BlockPortType::Bool,
        BlockValue::Enum { .. } => BlockPortType::Enum,
        BlockValue::Model { .. } => BlockPortType::Model,
        BlockValue::Artifact { .. } => BlockPortType::Artifact,
        BlockValue::ArtifactList { .. } => BlockPortType::ArtifactList,
    }
}

fn mismatch(message: impl Into<String>) -> Rejection {
    bad("command_cardinality_mismatch", message)
}

/// `index` must be present exactly for `artifact_list` ports, and inside
/// the port's declared bound when it is.
pub(super) fn check_index(port: &PortDescriptor, index: Option<u32>) -> Result<(), Rejection> {
    match (port.port_type, index) {
        (BlockPortType::ArtifactList, None) => Err(mismatch(format!(
            "port {:?} is an artifact_list: index is required",
            port.name
        ))),
        (BlockPortType::ArtifactList, Some(index)) => {
            if index < port.max_items.unwrap_or(u32::MAX) {
                Ok(())
            } else {
                Err(mismatch(format!(
                    "port {:?} index {index} is outside its declared bound",
                    port.name
                )))
            }
        }
        (_, None) => Ok(()),
        (_, Some(index)) => Err(mismatch(format!(
            "port {:?} is a single value: index {index} is not allowed",
            port.name
        ))),
    }
}

fn check_artifact(port: &PortDescriptor, id: &str, store: &dyn PlanStore) -> Result<(), Rejection> {
    let Some(media) = store.artifact_media(id) else {
        return Err(not_found(
            "unknown_artifact",
            format!("artifact {id} is not stored"),
        ));
    };
    match port.media.as_deref() {
        Some(declared) if declared != media => Err(bad(
            "command_artifact_media_mismatch",
            format!(
                "artifact {id} is {media}, but port {:?} requires {declared}",
                port.name
            ),
        )),
        _ => Ok(()),
    }
}

/// Check one literal against its port: wire type, then committed artifacts.
pub(super) fn check_value(
    port: &PortDescriptor,
    value: &BlockValue,
    store: &dyn PlanStore,
) -> Result<(), Rejection> {
    if port.port_type != value_type(value) {
        return Err(bad(
            "command_input_type_mismatch",
            format!(
                "port {:?} expects {:?}, got {:?}",
                port.name,
                port.port_type,
                value_type(value)
            ),
        ));
    }
    match value {
        BlockValue::Artifact { artifact_id } => check_artifact(port, artifact_id, store),
        BlockValue::ArtifactList { artifact_ids } => {
            if artifact_ids.len()
                > usize::try_from(port.max_items.unwrap_or(u32::MAX)).unwrap_or(usize::MAX)
            {
                return Err(mismatch(format!(
                    "port {:?} accepts at most {} artifacts; got {}",
                    port.name,
                    port.max_items.unwrap_or(u32::MAX),
                    artifact_ids.len()
                )));
            }
            for id in artifact_ids {
                check_artifact(port, id, store)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}
