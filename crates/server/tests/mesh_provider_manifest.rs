//! Read-only inbound mesh provider manifest (TASK-mesh-provider-manifest-readonly):
//! the document advertises model ids/kinds and live admitting routes, and
//! nothing else - no paths, no reservation, no scheduling state.

// Binary crate: include the modules the manifest builder needs, house pattern
// from tests/mesh_reroute.rs.
#[allow(dead_code)]
#[path = "../src/catalog.rs"]
mod catalog;
#[allow(dead_code)]
#[path = "../src/config.rs"]
mod config;
#[allow(dead_code)]
#[path = "../src/downloads.rs"]
mod downloads;
#[allow(dead_code)]
#[path = "../src/jobs.rs"]
mod jobs;
#[allow(dead_code)]
#[path = "../src/routes/mesh.rs"]
mod mesh_route;
#[allow(dead_code)]
#[path = "../src/metrics.rs"]
mod metrics;
#[allow(dead_code)]
#[path = "../src/routes/openai_constraints.rs"]
mod openai_constraints;

use honkbox_api_types::{
    MESH_PROVIDER_MANIFEST_SCHEMA, MeshProviderModel, ModelCapabilities, ModelCatalog,
    ModelCatalogEntry, ModelKind, ModelModalities, QueueKindCapacity,
};
use mesh_route::provider_manifest;

/// One catalog entry with only the fields the manifest reads meaningful.
fn entry(id: &str, kind: ModelKind) -> ModelCatalogEntry {
    ModelCatalogEntry {
        provenance: None,
        aliases: Vec::new(),
        id: id.to_owned(),
        slug: format!("llm:{id}"),
        kind,
        owned_by: "local".to_owned(),
        context_length: None,
        max_output: None,
        thinking: false,
        tool_calling: false,
        modalities: vec!["text".to_owned()],
        modality: ModelModalities::empty(),
        capabilities: ModelCapabilities::for_kind(kind),
        category: "root".to_owned(),
        path: format!("/private/models/{id}.gguf"),
        bytes: 1,
        metadata: None,
        components: Vec::new(),
    }
}

fn queue_row(kind: &str, reserved: bool) -> QueueKindCapacity {
    QueueKindCapacity {
        kind: kind.to_owned(),
        queue_cap: 1,
        ttl_secs: 0,
        reserved,
    }
}

#[test]
fn manifest_lists_ids_kinds_and_admitting_routes_only() {
    let catalog = ModelCatalog {
        object: "list".to_owned(),
        data: vec![
            entry("sd-base", ModelKind::Sd),
            entry("chat", ModelKind::Llm),
            // A duplicate id collapses; the manifest is a set of served ids.
            entry("chat", ModelKind::Llm),
        ],
    };
    let queue = vec![
        queue_row("llm", false),
        queue_row("sd", false),
        // Reserved: ledger capacity without a route - never advertised.
        queue_row("training", true),
    ];
    let admitting_routes = [
        ("llm", "/v1/chat/completions"),
        ("sd", "/v1/images/generations"),
        ("training", "/v1/fizgig/train"),
    ];

    let manifest = provider_manifest(&catalog, &queue, &admitting_routes);

    assert_eq!(manifest.schema, MESH_PROVIDER_MANIFEST_SCHEMA);
    assert_eq!(
        manifest.models,
        vec![
            MeshProviderModel {
                id: "chat".to_owned(),
                kind: ModelKind::Llm,
            },
            MeshProviderModel {
                id: "sd-base".to_owned(),
                kind: ModelKind::Sd,
            },
        ],
        "models are sorted by id and deduplicated"
    );
    assert_eq!(
        manifest
            .admitting_routes
            .iter()
            .map(|route| (route.kind.as_str(), route.path.as_str()))
            .collect::<Vec<_>>(),
        vec![
            ("llm", "/v1/chat/completions"),
            ("sd", "/v1/images/generations"),
        ],
        "only non-reserved kinds with a route are listed, in queue order"
    );

    // The document is an observation of public metadata: a catalog path must
    // never reach it.
    let wire = serde_json::to_string(&manifest).expect("manifest serializes");
    assert!(
        !wire.contains("/private/models"),
        "catalog paths must never be advertised: {wire}"
    );
    assert!(
        !wire.contains("x-job-id"),
        "read-only manifest observation: no job was created, never reached the slot"
    );

    let empty = provider_manifest(
        &ModelCatalog {
            object: "list".to_owned(),
            data: Vec::new(),
        },
        &[],
        &[],
    );
    assert_eq!(empty.models, Vec::new());
    assert_eq!(empty.admitting_routes, Vec::new());
}
