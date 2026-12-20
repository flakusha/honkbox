//! Read-only inbound mesh provider manifest (`GET /mesh/v1/models`).
//!
//! Observation only: the document advertises what the model registry knows
//! and which admission routes are live. It is never a reservation, lease, or
//! scheduling hint - admission stays authoritative at request time, and the
//! snapshot may lag a load/unload.

use super::{ModelKind, Serialize, TS, ToSchema};

/// Schema tag of the manifest document. Additive versioning: consumers
/// ignore unknown fields; a new REQUIRED field needs a new tag.
pub const MESH_PROVIDER_MANIFEST_SCHEMA: &str = "honkbox.mesh.models.v1";

/// One advertised model: id and kind only. Paths, sizes, and provenance stay
/// out of the document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct MeshProviderModel {
    /// Served model id (operator alias when configured, else registry slug).
    pub id: String,
    /// Modality of the entry.
    pub kind: ModelKind,
}

/// One live admission route: the kind it admits and the path that admits it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct MeshAdmittingRoute {
    /// Admission kind label (`llm`, `sd`, ...), the same label the
    /// `/v1/capabilities` queue rows use.
    pub kind: String,
    /// Path that admits a job of this kind.
    pub path: String,
}

/// The provider manifest document served by `GET /mesh/v1/models`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct MeshProviderManifest {
    /// [`MESH_PROVIDER_MANIFEST_SCHEMA`].
    pub schema: String,
    /// Models in the catalog snapshot, sorted by id.
    pub models: Vec<MeshProviderModel>,
    /// Admission kinds with an admitting route, in the capabilities
    /// document's order; reserved kinds (capacity without a route) are
    /// omitted.
    pub admitting_routes: Vec<MeshAdmittingRoute>,
}
