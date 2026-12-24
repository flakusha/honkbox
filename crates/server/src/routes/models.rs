//! Model catalog and model-lifecycle routes, extracted from `routes.rs`.
//!
//! Only handlers and their helpers live here: production routes are mounted
//! in `salvo_routes/*.rs`, and the `OpenAPI` coverage gate reads those
//! `Router::with_path(...)` builders.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use honkbox_api_types::{
    CatalogList, ModelCatalog, ModelComponent, ModelDeleteResult, OpenAiError, UnloadResult,
};
use salvo::http::StatusCode;
use salvo::prelude::Response;

use super::AppConfig;
use super::openai_constraints::json_response;

/// Error body in the documented `OpenAI` envelope (status codes unchanged).
fn text_response(status: StatusCode, body: String) -> Response {
    super::openai_error_response(status, body, None)
}

/// `GET /v1/catalog`: the raw catalog list, serialized from the shared
/// snapshot so the response is byte-identical across refreshes.
#[utoipa::path(
    get,
    path = "/v1/catalog",
    responses(
        (status = 200, description = "Curated catalog with local presence + fit pills", body = CatalogList),
    )
)]
pub(crate) async fn get_catalog(config: AppConfig) -> Response {
    let snapshot = config.catalog_snapshot();
    let list = crate::catalog::build(&snapshot, config.vram_budget);
    json_response(StatusCode::OK, &list)
}

/// `GET /v1/models`: the discovered-model catalog as an OpenAI-style list
/// envelope (`{object: "list", data: [...]}`). Served from the shared scan
/// snapshot; `POST /v1/models/refresh` re-scans and swaps it.
#[utoipa::path(get, path = "/v1/models", responses((status = 200, description = "Discovered model catalog", body = ModelCatalog)))]
pub(crate) async fn get_models(config: AppConfig) -> Response {
    let catalog = config.catalog_snapshot();
    json_response(StatusCode::OK, &*catalog)
}

/// `POST /v1/models/refresh`: re-scan the configured registry roots and
/// swap the shared catalog snapshot, returning the fresh body. Idempotent;
/// missing or unreadable roots never fail the request (the scan is lenient —
/// they contribute empty results). Root *configuration* still needs a
/// restart; refresh picks up files added under the configured roots.
#[utoipa::path(post, path = "/v1/models/refresh", responses((status = 200, description = "Freshly scanned model catalog", body = ModelCatalog)))]
pub(crate) async fn refresh_models(config: AppConfig) -> Response {
    match super::rescan_catalog(&config).await {
        Ok(catalog) => json_response(StatusCode::OK, &catalog),
        Err(err) => text_response(StatusCode::INTERNAL_SERVER_ERROR, err),
    }
}

/// Alias-or-slug resolution for the control routes: the owning registry
/// slug for a request id, `None` when the catalog has no such entry.
pub(super) fn control_slug<'a>(model: &str, catalog: &'a ModelCatalog) -> Option<&'a str> {
    super::resolve_model_slug(model, catalog)
}

/// Map an unload outcome to its HTTP response. `Pinned` is an explicit 409
/// refusal (a loud log accompanies it) - pinned residents are never evicted
/// silently; `NotLoaded` is a 200 idempotent no-op, deliberately NOT the
/// llama-swap 404 `no local server found` (loop-lore's client treats any
/// 200 as an unconditional continue-case, so 200 needs no body matching).
pub(super) fn unload_response(outcome: crate::swap::EvictOutcome, slug: String) -> Response {
    match outcome {
        crate::swap::EvictOutcome::Evicted => {
            tracing::info!(slug, "explicit unload evicted resident model");
            json_response(
                StatusCode::OK,
                UnloadResult {
                    unloaded: true,
                    slug,
                    reason: "explicit".to_owned(),
                },
            )
        }
        crate::swap::EvictOutcome::NotLoaded => json_response(
            StatusCode::OK,
            UnloadResult {
                unloaded: false,
                slug,
                reason: "not_loaded".to_owned(),
            },
        ),
        crate::swap::EvictOutcome::Pinned => {
            tracing::warn!(slug, "explicit unload refused: model is pinned");
            text_response(
                StatusCode::CONFLICT,
                format!("model {slug:?} is pinned via [swap].pin; remove the pin to unload it"),
            )
        }
    }
}

/// `POST /v1/models/{slug}/unload`: explicitly evict one resident model
/// (REQ-5). Accepts an operator alias or the registry slug. A resident
/// non-pinned entry is evicted (`{"unloaded":true,"reason":"explicit"}`);
/// a non-resident or unknown id is an idempotent 200
/// (`{"unloaded":false,"reason":"not_loaded"}`); a pinned resident is
/// refused with 409 and a loud log. In-flight requests are never aborted:
/// eviction only drops the cache's own `Arc` handle.
#[utoipa::path(
    post,
    path = "/v1/models/{slug}/unload",
    params(("slug" = String, Path, description = "Operator alias or registry slug")),
    responses(
        (status = 200, description = "Unloaded or not resident", body = UnloadResult),
        (status = 409, description = "Model is pinned or held by a live residency lease; explicit refusal")
    )
)]
pub(crate) async fn post_model_unload(config: AppConfig, model: String) -> Response {
    let catalog = config.catalog_snapshot();
    // Unknown ids resolve to themselves: the answer is the same idempotent
    // not-loaded no-op either way.
    let slug = control_slug(&model, &catalog).map_or_else(|| model.clone(), str::to_owned);
    // Release-before-mutate gate (TASK-model-mutation-release-gate): a live
    // residency lease covering the model (slug or served alias) refuses the
    // eviction — a running job's weights are never silently swapped out.
    let busy = [slug.as_str(), model.as_str()]
        .into_iter()
        .find_map(|name| {
            honkbox_residency::global()
                .ensure_model_unleased(name)
                .err()
        });
    if let Some(busy) = busy {
        tracing::warn!(
            slug,
            leases = busy.active_leases,
            "explicit unload refused: live residency lease holds the model"
        );
        return super::openai_error_response(
            StatusCode::CONFLICT,
            busy.to_string(),
            Some(busy.code()),
        );
    }
    let outcome = match &config.swap {
        Some(swap) => swap.evict_by_slug(&slug, crate::metrics::UnloadReason::Explicit),
        None => crate::swap::EvictOutcome::NotLoaded,
    };
    unload_response(outcome, slug)
}

/// `DELETE /v1/models/{slug}` (`NewItems` §1): explicit, **permanent** model
/// deletion — the weight file (or directory) is removed from disk and the
/// catalog entry is dropped; there is no trash and no undo, recovery means
/// downloading the model again. For a complete split-GGUF group
/// (`TASK-split-gguf-group-merge`) the scan-recorded sibling parts are
/// removed with the primary. Guardrails: an unknown slug (alias or
/// registry slug) is a 404; a resident or busy model (chat warm-set
/// residency: resident, pinned, or in-flight) is refused with 409 — unload
/// it first (`POST /v1/models/{slug}/unload`). A catalog path that
/// resolves outside every configured scan root is refused with 403 before
/// any filesystem mutation (finding N1; likewise when the target's
/// containment cannot be proven, e.g. unreadable metadata); a path already
/// gone from disk stays the idempotent no-op. Success removes the file(s),
/// re-scans the registry roots (best-effort SQLite cache sync) and drops
/// the entry from the shared catalog snapshot, then returns 200 naming
/// exactly what was removed.
#[utoipa::path(
    delete,
    path = "/v1/models/{slug}",
    params(("slug" = String, Path, description = "Operator alias or registry slug")),
    responses(
        (status = 200, description = "Model deleted permanently", body = ModelDeleteResult),
        (status = 404, description = "Unknown slug or alias", body = OpenAiError),
        (status = 409, description = "Model is resident, pinned, busy, or held by a live residency lease; unload it first", body = OpenAiError),
        (status = 500, description = "File removal failed", body = OpenAiError)
    )
)]
#[allow(clippy::too_many_lines)] // linear guard-then-delete pipeline
pub(crate) async fn delete_model(config: AppConfig, model: String) -> Response {
    let catalog = config.catalog_snapshot();
    let Some(entry) = catalog
        .data
        .iter()
        .find(|e| e.slug == model || e.id == model)
    else {
        return super::openai_error_response(
            StatusCode::NOT_FOUND,
            format!("unknown model {model:?}: not a catalog slug or alias (see GET /v1/models)"),
            None,
        );
    };
    let slug = entry.slug.clone();
    let path = PathBuf::from(&entry.path);
    // Split-GGUF group (`TASK-split-gguf-group-merge`): the scan-recorded
    // sibling parts. Only these exact paths are removed — never anything
    // globbed from the directory — and only after the primary removal
    // succeeded. An ungrouped entry has an empty list and behaves exactly
    // like the pre-grouping single-file deletion.
    let components = entry.components.clone();
    // Resident/busy guard: the swap manager is the chat warm set; any entry
    // it holds is either pinned, idle-resident, or in flight — all three
    // refuse (audio pipelines are startup-loaded and own no residency slot,
    // so they are never "resident" here).
    if let Some(swap) = &config.swap
        && let Some(resident) = swap.residency().iter().find(|r| r.slug == slug)
    {
        let why = if resident.pinned {
            "pinned via [swap].pin"
        } else if resident.in_use {
            "busy (in-flight request holds the pipeline)"
        } else {
            "resident"
        };
        tracing::warn!(slug, "model deletion refused: {why}");
        return super::openai_error_response(
            StatusCode::CONFLICT,
            format!("model {slug:?} is {why}; unload it before deleting"),
            None,
        );
    }
    // Release-before-mutate gate (TASK-model-mutation-release-gate): a live
    // residency lease covering the model (by registry slug or served `id`
    // alias) fails the mutation closed — the weight file on disk and the
    // catalog snapshot stay untouched until the last lease releases; after
    // that, this identical mutation commits.
    let busy = [slug.as_str(), entry.id.as_str()]
        .into_iter()
        .find_map(|name| {
            honkbox_residency::global()
                .ensure_model_unleased(name)
                .err()
        });
    if let Some(busy) = busy {
        tracing::warn!(
            slug,
            leases = busy.active_leases,
            "model deletion refused: live residency lease holds the model"
        );
        return super::openai_error_response(
            StatusCode::CONFLICT,
            busy.to_string(),
            Some(busy.code()),
        );
    }
    // Scan-root containment (finding N1, reviewed ops 2026-12-22): the
    // catalog is a snapshot, so a stale or tampered entry path must never
    // turn into an arbitrary-file delete. Resolve the target (symlink-safe
    // via canonicalize) and require it to sit strictly inside one of the
    // configured scan roots BEFORE any filesystem mutation.
    let roots = scan_root_paths(&config.roots);
    let (target, model_root) = match deletable_target(&path, &roots) {
        // The approved target is canonical, so its parent is already the
        // canonical model root for split-part containment — no rescan.
        Ok(DeletableTarget::Inside(resolved)) => {
            let root = resolved
                .parent()
                .map_or_else(PathBuf::new, Path::to_path_buf);
            (resolved, Some(root))
        }
        // The primary is a no-op, but recorded sibling parts are still
        // cleaned — only when the canonical parent is provably inside a
        // scan root. An unresolvable parent degrades (no split cleanup);
        // a resolvable parent outside every root refuses closed, exactly
        // like OutsideRoots for a present target.
        Ok(DeletableTarget::Gone) => match gone_split_root(&path, &roots) {
            Ok(root) => (path, root),
            Err(refusal) => {
                tracing::warn!(slug, ?path, refusal = %refusal, "model deletion refused");
                return super::openai_error_response(
                    StatusCode::FORBIDDEN,
                    format!("model {slug:?} cannot be deleted: {refusal}"),
                    None,
                );
            }
        },
        Err(refusal) => {
            // The host path stays server-side (same log policy as below);
            // the client body names only the slug and the refusal policy.
            tracing::warn!(slug, ?path, refusal = %refusal, "model deletion refused");
            return super::openai_error_response(
                StatusCode::FORBIDDEN,
                format!("model {slug:?} cannot be deleted: {refusal}"),
                None,
            );
        }
    };
    let removed = match delete_model_path(&target).await {
        Ok(removed) => removed,
        Err(err) => {
            // Host paths are operator data: log them server-side, never echo
            // them into a client error body.
            tracing::error!(%err, slug, ?target, "model deletion failed");
            return super::openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("delete of model {slug:?} failed"),
                None,
            );
        }
    };
    // The primary is gone; now remove the recorded sibling parts. A skipped
    // part (escaped, missing, or not a regular file) never fails the
    // request — it is logged, not reported in the response body.
    let mut removed = removed;
    removed.extend(delete_split_components(model_root.as_deref(), &components).await);
    // Catalog rows: the file walk is the source of truth, so a rescan is
    // the honest row drop (it also syncs/prunes the registry SQLite cache).
    // Best-effort: if the rescan falls back to the cache (empty roots), the
    // snapshot filter below still drops the deleted entry deterministically.
    if let Err(err) = super::rescan_catalog(&config).await {
        tracing::warn!(%err, slug, "post-delete rescan failed; dropping the entry from the snapshot anyway");
    }
    let mut fresh = (*config.catalog_snapshot()).clone();
    fresh.data.retain(|e| e.slug != slug);
    *config
        .catalog
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Arc::new(fresh);
    tracing::info!(slug, removed = removed.len(), "model deleted permanently");
    json_response(
        StatusCode::OK,
        ModelDeleteResult {
            deleted: true,
            slug,
            removed,
        },
    )
}

/// Remove one catalog weight file (or directory) from disk. A path that is
/// already gone is fine — the catalog is a snapshot and may be stale.
async fn delete_model_path(path: &Path) -> std::io::Result<Vec<String>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    if path.is_dir() {
        tokio::fs::remove_dir_all(path).await?;
    } else {
        tokio::fs::remove_file(path).await?;
        // The provenance sidecar (downloads.rs) must not outlive its file.
        crate::downloads::remove_artifact_meta(path).await;
    }
    Ok(vec![path.display().to_string()])
}

/// Every configured scan root as a flat path list (the five `ModelRoots`
/// buckets). `data_dir`-managed libraries participate only because the
/// config layer already appends them to these buckets.
fn scan_root_paths(roots: &honkbox_registry::ModelRoots) -> Vec<PathBuf> {
    roots
        .llm_dirs
        .iter()
        .chain(&roots.comfyui_dirs)
        .chain(&roots.stt_dirs)
        .chain(&roots.tts_dirs)
        .chain(&roots.ocr_dirs)
        .cloned()
        .collect()
}

/// Outcome of the pre-delete containment check.
#[derive(Debug)]
enum DeletableTarget {
    /// Already gone (stale catalog snapshot): the documented idempotent
    /// no-op — nothing to remove, the catalog drop still proceeds.
    Gone,
    /// The canonicalized target; strictly inside one configured scan root.
    Inside(PathBuf),
}

/// Why a delete target was refused before any mutation. The file's
/// refusal convention: hand-rolled enum with `Display` + `Error`.
#[derive(Debug)]
enum DeletionRefusal {
    /// The target exists but resolves outside every configured scan root
    /// (or through a link that does). Refused closed: the route cannot
    /// prove the path is operator-scoped model data.
    OutsideRoots,
    /// The target exists but its metadata is unreadable, so containment
    /// cannot be proven. Refused closed.
    Unverifiable,
}

impl std::fmt::Display for DeletionRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::OutsideRoots => "resolved path is outside every configured scan root",
            Self::Unverifiable => "target metadata is unreadable; containment cannot be proven",
        })
    }
}

impl std::error::Error for DeletionRefusal {}

/// Strict containment on canonical paths: `candidate` sits strictly below
/// `root` (equal is refused — a scan root itself is never deletable).
/// Both arguments must already be canonicalized for `starts_with` to be
/// sound against `..` segments; see `deletable_target`.
fn is_strictly_inside(candidate: &Path, root: &Path) -> bool {
    candidate != root && candidate.starts_with(root)
}

/// Containment decision for `DELETE /v1/models/{slug}` (finding N1): pure
/// std, no mutation, judgeable before anything is touched. The rule: a
/// target whose final component is missing (`ErrorKind::NotFound`) is the
/// stale-snapshot idempotent no-op (`Gone`); any other metadata error, or
/// a target that exists but cannot be `canonicalize`d, is refused closed —
/// the route never deletes a path it could not prove sits inside a scan
/// root. Symlinks in the catalog path resolve to their destination, so a
/// link inside a root pointing outside is refused. A root that cannot be
/// canonicalized grants nothing. Returns the resolved path to delete on
/// success.
fn deletable_target(target: &Path, roots: &[PathBuf]) -> Result<DeletableTarget, DeletionRefusal> {
    match target.symlink_metadata() {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(DeletableTarget::Gone);
        }
        Err(_) => return Err(DeletionRefusal::Unverifiable),
        Ok(_) => {}
    }
    let resolved = std::fs::canonicalize(target).map_err(|_| DeletionRefusal::OutsideRoots)?;
    for root in roots {
        let Ok(root) = std::fs::canonicalize(root) else {
            continue;
        };
        if is_strictly_inside(&resolved, &root) {
            return Ok(DeletableTarget::Inside(resolved));
        }
    }
    Err(DeletionRefusal::OutsideRoots)
}

/// Model root for split cleanup on the `Gone` arm: the canonical parent
/// of the (missing) catalog path, granted only when provably inside a
/// configured scan root. The parent may equal a scan root (a model
/// living directly under it): `delete_split_components` requires each
/// component strictly inside this root, so the component is then
/// strictly inside the scan root too. An uncanonicalizable parent (or
/// no parent) degrades to `Ok(None)` — no split cleanup, as before —
/// never a delete. A resolvable parent outside every canonicalized
/// root (unresolvable roots grant nothing, as in `deletable_target`)
/// refuses closed with `OutsideRoots`.
fn gone_split_root(target: &Path, roots: &[PathBuf]) -> Result<Option<PathBuf>, DeletionRefusal> {
    let Some(parent) = target.parent() else {
        return Ok(None);
    };
    let Ok(canonical_parent) = std::fs::canonicalize(parent) else {
        return Ok(None);
    };
    for root in roots {
        let Ok(root) = std::fs::canonicalize(root) else {
            continue;
        };
        if canonical_parent == root || is_strictly_inside(&canonical_parent, &root) {
            return Ok(Some(canonical_parent));
        }
    }
    Err(DeletionRefusal::OutsideRoots)
}

/// Remove the scan-recorded non-primary parts of a split-GGUF group after
/// its primary file is already gone. Destructive path, so maximally
/// conservative: only the exact component paths the registry scan recorded
/// are candidates (nothing is globbed from the directory); a component
/// whose path escapes the model root, is missing, or is not a regular file
/// is skipped with a warning and never fails the request. Each removed
/// part's provenance sidecar is cleared via the same helper the primary
/// uses. `canonical_root` is the already-canonicalized model directory
/// (computed once by the caller); `None` means it could not be resolved
/// and grants nothing. Returns the display paths actually removed.
async fn delete_split_components(
    canonical_root: Option<&Path>,
    components: &[ModelComponent],
) -> Vec<String> {
    let Some(canonical_root) = canonical_root else {
        tracing::warn!("split-gguf parts skipped: model root unresolvable");
        return Vec::new();
    };
    let mut removed = Vec::new();
    for component in components {
        let path = PathBuf::from(&component.path);
        // Root containment mirrors the resolution the route applies to the
        // primary `entry.path`: a recorded sibling part always lives beside
        // it, so anything outside that directory is stale catalog data.
        let resolved = match std::fs::canonicalize(&path) {
            Ok(resolved) => resolved,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                tracing::warn!(
                    path = %component.path,
                    slug = %component.slug,
                    "split-gguf part skipped: already gone (stale snapshot)"
                );
                continue;
            }
            Err(err) => {
                tracing::warn!(
                    %err,
                    path = %component.path,
                    slug = %component.slug,
                    "split-gguf part skipped: path unresolvable"
                );
                continue;
            }
        };
        if !is_strictly_inside(&resolved, canonical_root) {
            tracing::warn!(
                path = %component.path,
                slug = %component.slug,
                "split-gguf part skipped: recorded path escapes the model root"
            );
            continue;
        }
        let meta = match tokio::fs::metadata(&resolved).await {
            Ok(meta) => meta,
            Err(err) => {
                tracing::warn!(
                    %err,
                    path = %component.path,
                    slug = %component.slug,
                    "split-gguf part skipped: metadata unreadable"
                );
                continue;
            }
        };
        if !meta.is_file() {
            tracing::warn!(
                path = %component.path,
                slug = %component.slug,
                "split-gguf part skipped: not a regular file"
            );
            continue;
        }
        match tokio::fs::remove_file(&resolved).await {
            Ok(()) => {
                // Same rule as the primary: the sidecar must not outlive
                // its file.
                crate::downloads::remove_artifact_meta(&resolved).await;
                removed.push(resolved.display().to_string());
            }
            Err(err) => {
                tracing::warn!(
                    %err,
                    path = %component.path,
                    slug = %component.slug,
                    "split-gguf part skipped: removal failed"
                );
            }
        }
    }
    removed
}

/// Unit tests for the delete-route containment decision (finding N1):
/// pure-std helpers, per-test temp dirs, no GPU/network/models. Symlink
/// cases are unix-only (Windows CI cannot create symlinks without
/// privileges).
#[cfg(test)]
mod delete_containment_tests {
    use super::{
        DeletableTarget, DeletionRefusal, ModelComponent, deletable_target,
        delete_split_components, gone_split_root, is_strictly_inside,
    };
    use std::path::{Path, PathBuf};
    use std::time::{SystemTime, UNIX_EPOCH};

    /// Self-cleaning per-test scratch dir under the process temp root.
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let dir = std::env::temp_dir().join(format!(
                "honkbox-delete-containment-{}-{name}-{nanos}",
                std::process::id(),
            ));
            std::fs::create_dir_all(&dir).expect("create test temp dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_file(path: &Path, contents: &str) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create parent dir");
        }
        std::fs::write(path, contents).expect("write test file");
    }

    fn canonical(path: &Path) -> PathBuf {
        std::fs::canonicalize(path).expect("canonicalize test path")
    }

    #[test]
    fn target_inside_scan_root_is_allowed() {
        let tmp = TempDir::new("inside");
        let root = tmp.path().join("roots");
        let model = root.join("repo").join("model.gguf");
        write_file(&model, "weights");
        match deletable_target(&model, std::slice::from_ref(&root)) {
            Ok(DeletableTarget::Inside(resolved)) => {
                assert_eq!(resolved, canonical(&model));
            }
            other => panic!("expected Inside, got {other:?}"),
        }
    }

    #[test]
    fn target_outside_every_scan_root_is_refused() {
        let tmp = TempDir::new("outside");
        let root = tmp.path().join("roots");
        let model = tmp.path().join("elsewhere").join("secret.txt");
        write_file(&model, "keep me");
        match deletable_target(&model, &[root]) {
            Err(DeletionRefusal::OutsideRoots) => {}
            other => panic!("expected OutsideRoots, got {other:?}"),
        }
        // Refusal happens before mutation: the file survives.
        assert_eq!(
            std::fs::read_to_string(&model).expect("read refused target back"),
            "keep me",
            "refused target must survive"
        );
    }

    #[test]
    fn missing_target_is_idempotent_gone() {
        let tmp = TempDir::new("gone");
        let root = tmp.path().join("roots");
        std::fs::create_dir_all(&root).expect("create root");
        let missing = root.join("deleted.gguf");
        assert!(matches!(
            deletable_target(&missing, &[root]),
            Ok(DeletableTarget::Gone)
        ));
    }

    #[cfg(unix)]
    #[test]
    fn unreadable_target_is_refused_closed() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = TempDir::new("unreadable");
        let root = tmp.path().join("roots");
        let locked = root.join("locked");
        write_file(&locked.join("model.gguf"), "weights");
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000))
            .expect("lock test dir");
        let target = locked.join("model.gguf");
        // Root (uid 0) ignores permission modes; the test is meaningless there.
        let judged = if std::fs::symlink_metadata(&target).is_ok() {
            None
        } else {
            Some(deletable_target(&target, std::slice::from_ref(&root)))
        };
        // Restore before drop so TempDir cleanup can descend into `locked`.
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755))
            .expect("unlock test dir");
        if let Some(result) = judged {
            assert!(
                matches!(result, Err(DeletionRefusal::Unverifiable)),
                "unreadable target must be refused, got {result:?}"
            );
        }
    }

    #[test]
    fn scan_root_itself_is_not_deletable() {
        let tmp = TempDir::new("rooteq");
        let root = tmp.path().join("roots");
        std::fs::create_dir_all(&root).expect("create root");
        assert!(matches!(
            deletable_target(&root, std::slice::from_ref(&root)),
            Err(DeletionRefusal::OutsideRoots)
        ));
    }

    #[test]
    fn unresolvable_root_grants_nothing() {
        let tmp = TempDir::new("badroot");
        let real_root = tmp.path().join("real-roots");
        let model = real_root.join("model.gguf");
        write_file(&model, "weights");
        let phantom = tmp.path().join("never-created");
        assert!(matches!(
            deletable_target(&model, &[phantom]),
            Err(DeletionRefusal::OutsideRoots)
        ));
    }

    #[test]
    fn dotdot_laden_slug_cannot_escape() {
        let tmp = TempDir::new("dotdot");
        let root = tmp.path().join("roots");
        write_file(&root.join("sub").join("placeholder"), "x");
        let escape = tmp.path().join("escape.gguf");
        write_file(&escape, "keep me");
        // A catalog entry recorded with `..` segments: lexical
        // `starts_with(root)` would accept it; canonical resolution must
        // refuse it.
        let laden = root.join("sub").join("..").join("..").join("escape.gguf");
        assert!(matches!(
            deletable_target(&laden, &[root]),
            Err(DeletionRefusal::OutsideRoots)
        ));
        assert_eq!(
            std::fs::read_to_string(&escape).expect("read escape target back"),
            "keep me",
            "escape target must survive"
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlink_inside_root_pointing_outside_is_refused() {
        use std::os::unix::fs::symlink;
        let tmp = TempDir::new("symlink");
        let root = tmp.path().join("roots");
        std::fs::create_dir_all(&root).expect("create root");
        let outside = tmp.path().join("outside.gguf");
        write_file(&outside, "keep me");
        let link = root.join("model.gguf");
        symlink(&outside, &link).expect("create test symlink");
        assert!(matches!(
            deletable_target(&link, &[root]),
            Err(DeletionRefusal::OutsideRoots)
        ));
        // The link target survives the refusal.
        assert_eq!(
            std::fs::read_to_string(&outside).expect("read symlink target back"),
            "keep me",
            "symlink target must survive"
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_root_path_still_grants_containment() {
        use std::os::unix::fs::symlink;
        let tmp = TempDir::new("rootlink");
        let real_root = tmp.path().join("real-roots");
        let model = real_root.join("model.gguf");
        write_file(&model, "weights");
        let link = tmp.path().join("roots-link");
        symlink(&real_root, &link).expect("create root symlink");
        // The operator configured the symlinked spelling of the root; the
        // canonical comparison must still admit the model.
        assert!(matches!(
            deletable_target(&model, &[link]),
            Ok(DeletableTarget::Inside(_))
        ));
    }

    #[test]
    fn strict_containment_rejects_root_equality() {
        let tmp = TempDir::new("strict");
        std::fs::create_dir_all(tmp.path().join("roots")).expect("create root dir");
        let root = canonical(&tmp.path().join("roots"));
        assert!(is_strictly_inside(&root.join("m.gguf"), &root));
        assert!(!is_strictly_inside(&root, &root));
        assert!(!is_strictly_inside(root.parent().unwrap_or(&root), &root));
    }

    fn component(path: &Path) -> ModelComponent {
        ModelComponent {
            path: path.display().to_string(),
            slug: "part".to_string(),
            bytes: 1,
            part_index: 2,
            part_total: 2,
        }
    }

    #[tokio::test]
    async fn gone_parent_outside_roots_refuses_and_split_survives() {
        let tmp = TempDir::new("gone-outside");
        let root = tmp.path().join("roots");
        std::fs::create_dir_all(&root).expect("create root");
        let outside_dir = tmp.path().join("elsewhere");
        let missing = outside_dir.join("missing.gguf");
        let part = outside_dir.join("missing-00002.gguf");
        write_file(&part, "keep me");
        assert!(matches!(
            deletable_target(&missing, std::slice::from_ref(&root)),
            Ok(DeletableTarget::Gone)
        ));
        // The handler refuses here (403 OutsideRoots) before
        // delete_split_components is ever called: no root is granted.
        assert!(matches!(
            gone_split_root(&missing, std::slice::from_ref(&root)),
            Err(DeletionRefusal::OutsideRoots)
        ));
        assert_eq!(
            std::fs::read_to_string(&part).expect("read refused split back"),
            "keep me",
            "split part outside every scan root must survive"
        );
    }

    #[tokio::test]
    async fn gone_parent_inside_root_grants_split_cleanup() {
        let tmp = TempDir::new("gone-inside");
        let root = tmp.path().join("roots");
        let dir = root.join("repo");
        let missing = dir.join("model.gguf");
        let part = dir.join("model-00002.gguf");
        write_file(&part, "part");
        std::fs::create_dir_all(&dir).expect("create model dir");
        let components = vec![component(&part)];
        assert!(matches!(
            deletable_target(&missing, std::slice::from_ref(&root)),
            Ok(DeletableTarget::Gone)
        ));
        let granted = gone_split_root(&missing, std::slice::from_ref(&root))
            .expect("gone split root granted")
            .expect("gone split root resolves");
        assert_eq!(granted, canonical(&dir));
        let removed = delete_split_components(Some(&granted), &components).await;
        assert_eq!(removed.len(), 1, "inside split part must be removed");
        assert!(!part.exists(), "inside split part must be gone");
    }

    #[test]
    fn gone_parent_at_root_granted_and_unresolvable_parent_degrades() {
        let tmp = TempDir::new("gone-root-eq");
        let root = tmp.path().join("roots");
        std::fs::create_dir_all(&root).expect("create root");
        // Parent equal to the scan root: components strictly inside the
        // parent are strictly inside the root, so cleanup is granted.
        let granted = gone_split_root(&root.join("missing.gguf"), std::slice::from_ref(&root))
            .expect("parent at root granted")
            .expect("parent at root resolves");
        assert_eq!(granted, canonical(&root));
        // Parent that cannot be canonicalized (does not exist): degrade
        // to no split cleanup, never a refusal-turned-delete.
        let phantom_parent = tmp.path().join("never-created").join("missing.gguf");
        assert!(matches!(
            gone_split_root(&phantom_parent, std::slice::from_ref(&root)),
            Ok(None)
        ));
    }
}
