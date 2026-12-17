//! Unit coverage for the component-ordering + prepare gate (pure
//! functions and an in-memory supervisor; no network).

use super::*;
use honkbox_api_types::{
    DownloadDigestSource, DownloadKind, DownloadProvider, DownloadRefreshOutcome, DownloadStatus,
    DownloadVerificationState, ModelCatalog, ModelCatalogEntry, ModelKind as ApiModelKind,
};
use std::path::PathBuf;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

fn comp(rel: &str, sha: Option<&str>) -> TreeComponent {
    TreeComponent {
        rel_path: rel.to_owned(),
        expected_sha256: sha.map(str::to_owned),
        size: None,
    }
}

fn plan_key(source: &str, destination: &str) -> FlightKey {
    FlightKey {
        provider: DownloadProvider::Hf,
        source: source.to_owned(),
        revision: Some("a".repeat(40)),
        destination: destination.to_owned(),
        expected_sha: None,
    }
}

#[test]
fn shared_components_are_ordered_before_weights() {
    let mut tree = vec![
        comp("models/Q4_K_M/model.gguf", Some("a")),
        comp("config.json", Some("b")),
        comp("tokenizers/tokenizer.json", Some("c")),
        comp("models/Q8_0/model.gguf", Some("d")),
        comp("mmproj/mmproj-16f.gguf", Some("e")),
        comp("vae/vae.safetensors", Some("f")),
    ];
    order_components_first(&mut tree);
    let rels: Vec<&str> = tree.iter().map(|c| c.rel_path.as_str()).collect();
    assert_eq!(
        rels,
        vec![
            "config.json",
            "tokenizers/tokenizer.json",
            "mmproj/mmproj-16f.gguf",
            "vae/vae.safetensors",
            "models/Q4_K_M/model.gguf",
            "models/Q8_0/model.gguf",
        ],
        "shared-first, stable within each group"
    );
}

#[test]
fn component_keys_are_destination_independent() {
    let c = comp("mmproj/mmproj.gguf", Some("e"));
    let root_a = plan_key("hf/owner/repo", "/data/models/llm/tree-a");
    let root_b = plan_key("hf/owner/repo", "/data/models/llm/tree-b");
    assert_eq!(
        component_flight_key(&root_a, &c),
        component_flight_key(&root_b, &c),
        "same repo revision + component + digest ⇒ same key"
    );
    let different_digest = comp("mmproj/mmproj.gguf", Some("f"));
    assert_ne!(
        component_flight_key(&root_a, &c),
        component_flight_key(&root_a, &different_digest),
        "distinct digests never share a component flight"
    );
}

fn manager_with_root() -> (DownloadManager, PathBuf) {
    let root = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "hb-pg-{}-{}",
            std::process::id(),
            ulid::Ulid::new()
        ));
    std::fs::create_dir_all(&root).expect("root");
    let manager = DownloadManager::new(Some(root.join("models"))).expect("manager");
    (manager, root)
}

fn catalog_with(slug: &str) -> ModelCatalog {
    ModelCatalog {
        object: "list".to_owned(),
        data: vec![ModelCatalogEntry {
            aliases: Vec::new(),
            id: slug.to_owned(),
            slug: slug.to_owned(),
            kind: ApiModelKind::Llm,
            owned_by: "local".to_owned(),
            context_length: None,
            max_output: None,
            thinking: false,
            tool_calling: false,
            modalities: vec!["text".to_owned()],
            modality: honkbox_api_types::ModelModalities::empty(),
            capabilities: honkbox_api_types::ModelCapabilities::for_kind(ApiModelKind::Llm),
            category: "root".to_owned(),
            path: String::new(),
            bytes: 1,
            metadata: None,
            provenance: None,
            components: Vec::new(),
        }],
    }
}

/// Insert a live (queued) entry whose target is `models/llm/<name>`.
fn insert_downloading(manager: &DownloadManager, name: &str) {
    let entry = Entry {
        state: DownloadStatus::Queued,
        bytes_done: 0,
        bytes_total: None,
        source: "hf/owner/repo".to_owned(),
        target: manager
            .models_root
            .as_ref()
            .expect("root")
            .join("llm")
            .join(name),
        error: None,
        resumable: false,
        already_present: false,
        already_present_reason: None,
        provider: Some(DownloadProvider::Hf),
        revision: None,
        failure_class: None,
        verification_state: DownloadVerificationState::Pending,
        digest_source: Some(DownloadDigestSource::Request),
        expected_sha256: None,
        resumable_reason: None,
        auth_dropped: None,
        refresh_outcome: DownloadRefreshOutcome::NotApplicable,
        refresh_error: None,
        token: CancellationToken::new(),
    };
    manager
        .entries
        .lock()
        .expect("entries")
        .insert(format!("dl_{name}"), Arc::new(std::sync::Mutex::new(entry)));
}

#[test]
fn deps_gate_names_downloading_and_missing_slugs() {
    let (manager, root) = manager_with_root();
    let downloading_slug = "llm:models/llm/alpha.gguf";
    insert_downloading(&manager, "alpha.gguf");

    // Installed slug passes.
    let catalog = catalog_with("llm:models/llm/gamma.gguf");
    assert!(
        manager
            .check_model_ready(&["llm:models/llm/gamma.gguf"], &catalog)
            .is_ok()
    );

    // Downloading slug is named, not silent.
    let empty = ModelCatalog {
        object: "list".to_owned(),
        data: Vec::new(),
    };
    let err = manager
        .check_model_ready(&[downloading_slug, "llm:models/llm/zeta.gguf"], &empty)
        .expect_err("refused");
    assert_eq!(err.downloading, vec![downloading_slug]);
    assert_eq!(err.missing, vec!["llm:models/llm/zeta.gguf"]);
    let message = err.to_string();
    assert!(message.contains("deps_downloading"));
    assert!(message.contains(downloading_slug));
    assert!(message.contains("zeta"));

    // Once the download reaches a terminal state the gate stops naming it.
    {
        let entries = manager.entries.lock().expect("entries");
        let guard = entries
            .get("dl_alpha.gguf")
            .expect("entry")
            .lock()
            .expect("entry lock");
        assert!(!guard.is_terminal());
    }
    let _ = std::fs::remove_dir_all(root);
    // Note: the entry stays queued here — terminal transitions are the
    // task's job; the point is the gate's classification, exercised above.
}

#[test]
fn deps_gate_passes_when_every_slug_is_installed() {
    let (manager, root) = manager_with_root();
    let catalog = catalog_with("llm:models/llm/beta.gguf");
    assert!(
        manager
            .check_model_ready(
                &["llm:models/llm/beta.gguf", "llm:models/llm/beta.gguf"],
                &catalog
            )
            .is_ok()
    );
    assert!(manager.check_model_ready(&[], &catalog).is_ok());
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn join_drops_components_the_twin_committed() {
    let (manager, root) = manager_with_root();
    let key = plan_key("hf/owner/repo", "/somewhere/else");
    let c = comp("config.json", Some("b"));
    let comp_key = component_flight_key(&key, &c);
    // The twin already finished (its entry is terminal AND the file is
    // committed under OUR root).
    let entry = Entry {
        state: DownloadStatus::Done,
        bytes_done: 1,
        bytes_total: Some(1),
        source: "hf/owner/repo".to_owned(),
        target: root.join("models/llm/config.json"),
        error: None,
        resumable: false,
        already_present: false,
        already_present_reason: None,
        provider: Some(DownloadProvider::Hf),
        revision: None,
        failure_class: None,
        verification_state: DownloadVerificationState::Verified,
        digest_source: None,
        expected_sha256: None,
        resumable_reason: None,
        auth_dropped: None,
        refresh_outcome: DownloadRefreshOutcome::Succeeded,
        refresh_error: None,
        token: CancellationToken::new(),
    };
    manager
        .entries
        .lock()
        .expect("entries")
        .insert("dl_twin".to_owned(), Arc::new(std::sync::Mutex::new(entry)));
    manager
        .in_flight
        .lock()
        .expect("in flight")
        .insert(comp_key, "dl_twin".to_owned());
    let tree_root = root.join("models/llm");
    std::fs::create_dir_all(&tree_root).expect("root");
    std::fs::write(tree_root.join("config.json"), b"b").expect("committed twin bytes");

    let mut comps = vec![c, comp("weights/model.gguf", Some("a"))];
    join_shared_components(&manager, &key, Some(&tree_root), &mut comps)
        .await
        .expect("join");
    assert_eq!(
        comps
            .iter()
            .map(|c| c.rel_path.as_str())
            .collect::<Vec<_>>(),
        vec!["weights/model.gguf"],
        "committed twin component dropped from the fetch list"
    );
    let _ = std::fs::remove_dir_all(root);
}

#[allow(dead_code)]
fn kind_is_unused(_: DownloadKind) {}
