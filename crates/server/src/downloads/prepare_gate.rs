//! Single-flight component ordering and the model-readiness prepare gate
//! (`TASK-model-component-prepare-gate`).
//!
//! Two honkbox-side pieces over the download options contract:
//!
//! - Component ordering: a multi-file (tree) plan orders its shared
//!   components (`tokenizer`, `vae`, `text_encoder`, `mmproj`, `config`)
//!   BEFORE the primary weight file, so an interrupted pull always has
//!   the small shared pieces committed first. Per-component single-flight
//!   identities let independent tree plans (e.g. the same repo pulled to
//!   two destination roots) JOIN one in-flight component fetch instead
//!   of duplicating the bytes; the full tree commits only after every
//!   required component is present (the staged plan/commit boundary
//!   already refuses to publish a partial tree).
//! - Prepare gate: `DownloadManager::check_model_ready` refuses job
//!   admission with one typed [`DepsDownloadingError`] naming the
//!   missing / still-downloading slugs BEFORE a GPU lease or job record
//!   is created. No new HTTP route: the existing GPU admission seam calls
//!   it. 503 on the wire (`deps_downloading`), a retryable refusal.

use std::time::Duration;

use honkbox_api_types::ModelCatalog;

use super::staged_tree::TreeComponent;
use super::state::{DownloadManager, Entry, FlightKey};

/// How long a launch waits on a joined in-flight component before
/// refusing: the owning download terminates on its own (success, failure
/// or cancel), so the wait is bounded by that task's lifetime.
const JOIN_WAIT: Duration = Duration::from_millis(50);
/// Join-wait iteration ceiling (5 minutes at 50 ms).
const JOIN_WAIT_ITERATIONS: u64 = 6_000;

/// Model components a multi-file plan usually shares across pulls, in the
/// order they should be fetched before the primary weight file.
pub(super) const SHARED_COMPONENT_PREFIXES: [&str; 5] =
    ["tokenizer", "vae", "text_encoder", "mmproj", "config"];

/// Is `rel` a shared component file (a path component's stem starts with
/// a known shared prefix)?
#[must_use]
pub(super) fn is_shared_component(rel: &str) -> bool {
    let lower = rel.to_ascii_lowercase();
    SHARED_COMPONENT_PREFIXES.iter().any(|prefix| {
        lower
            .rsplit('/')
            .next()
            .is_some_and(|stem| stem.starts_with(prefix))
    })
}

/// Reorder tree components: shared components first, everything else in
/// repo order (stable — relative order inside each group is preserved).
pub(super) fn order_components_first(tree: &mut [TreeComponent]) {
    tree.sort_by_key(|comp| !is_shared_component(&comp.rel_path));
}

/// Per-component single-flight identity: the plan key scoped to ONE
/// component's repo path + expected digest. Deliberately destination-
/// root-independent, so two tree plans pulling the same repo revision
/// into different destination roots derive the SAME key for the same
/// component and join instead of duplicating the fetch.
#[must_use]
pub(super) fn component_flight_key(plan: &FlightKey, comp: &TreeComponent) -> FlightKey {
    FlightKey {
        provider: plan.provider,
        source: plan.source.clone(),
        revision: plan.revision.clone(),
        destination: comp.rel_path.clone(),
        expected_sha: comp.expected_sha256.clone(),
    }
}

/// Wait out every component of `comps` that another tree plan is already
/// fetching (same repo source/revision/digest), dropping the components
/// that appeared once the owning download committed them. Components with
/// no in-flight twin pass through untouched; a component whose owner
/// FAILED stays in the list (this plan fetches it itself). `root` is the
/// tree destination root used to re-check presence after the wait.
///
/// # Errors
/// [`super::state::EnqueueError::Metadata`] when the owning download is
/// still running after the bounded wait (refuse rather than duplicate
/// the bytes).
pub(super) async fn join_shared_components(
    manager: &DownloadManager,
    plan_key: &FlightKey,
    root: Option<&std::path::Path>,
    comps: &mut Vec<TreeComponent>,
) -> Result<(), super::state::EnqueueError> {
    let mut keep = Vec::with_capacity(comps.len());
    for comp in comps.drain(..) {
        let key = component_flight_key(plan_key, &comp);
        let owner = manager
            .in_flight
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
            .cloned();
        let Some(owner) = owner else {
            keep.push(comp);
            continue;
        };
        if wait_for_owner(manager, &owner).await {
            let appeared = root
                .map(|root| root.join(&comp.rel_path).is_file())
                .unwrap_or(false);
            if appeared {
                continue; // joined: the twin committed the component
            }
        }
        keep.push(comp);
    }
    *comps = keep;
    Ok(())
}

/// Wait until the owning download of `id` reaches a terminal state.
/// `false` when it is still running after the bounded wait.
async fn wait_for_owner(manager: &DownloadManager, id: &str) -> bool {
    for _ in 0..JOIN_WAIT_ITERATIONS {
        let terminal = {
            let entries = manager
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            entries.get(id).is_none_or(|entry| {
                entry
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .is_terminal()
            })
        };
        if terminal {
            return true;
        }
        tokio::time::sleep(JOIN_WAIT).await;
    }
    false
}

/// Why a job was refused at admission: one or more required model
/// components are not installed yet. `downloading` names slugs with an
/// in-flight managed download; `missing` names slugs that are neither
/// installed nor downloading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DepsDownloadingError {
    /// Required slugs with an in-flight managed download.
    pub downloading: Vec<String>,
    /// Required slugs neither installed nor downloading.
    pub missing: Vec<String>,
}

impl std::fmt::Display for DepsDownloadingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("deps_downloading: model components are not ready")?;
        if !self.downloading.is_empty() {
            write!(f, "; downloading: {}", self.downloading.join(", "))?;
        }
        if !self.missing.is_empty() {
            write!(f, "; missing: {}", self.missing.join(", "))?;
        }
        Ok(())
    }
}

impl std::error::Error for DepsDownloadingError {}

impl DownloadManager {
    /// The prepare gate: refuse job admission while any required model
    /// slug is not installed. A slug with an in-flight managed download
    /// lands in the typed [`DepsDownloadingError`] `downloading` list
    /// (HTTP 503, retry when the download finishes); a slug that is
    /// neither installed nor downloading lands in `missing` (the request
    /// would fail at model resolution anyway — refuse here, before any
    /// lease or job record exists).
    pub fn check_model_ready(
        &self,
        required_slugs: &[&str],
        catalog: &ModelCatalog,
    ) -> Result<(), DepsDownloadingError> {
        let mut downloading = Vec::new();
        let mut missing = Vec::new();
        for slug in required_slugs {
            let installed = catalog
                .data
                .iter()
                .any(|entry| entry.slug == *slug || entry.id == *slug);
            if installed {
                continue;
            }
            if self.slug_in_flight(slug) {
                downloading.push((*slug).to_owned());
            } else {
                missing.push((*slug).to_owned());
            }
        }
        if downloading.is_empty() && missing.is_empty() {
            Ok(())
        } else {
            Err(DepsDownloadingError {
                downloading,
                missing,
            })
        }
    }

    /// Does a non-terminal managed download target `slug`? Slug shapes
    /// are `<kind>:models/<rel>`; the entry target is compared both as
    /// the composed slug and by its file name (component files such as
    /// `mmproj` projectors appear in catalogs under either shape).
    fn slug_in_flight(&self, slug: &str) -> bool {
        let Some(models_root) = &self.models_root else {
            return false;
        };
        let entries = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        entries.values().any(|entry| {
            let guard = entry
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.is_terminal() {
                return false;
            }
            entry_matches_slug(&guard, models_root, slug)
        })
    }
}

/// Does one entry's target correspond to `slug`?
fn entry_matches_slug(entry: &Entry, models_root: &std::path::Path, slug: &str) -> bool {
    let target = entry.target.as_path();
    let file_hit = target.file_name().is_some_and(|name| {
        slug.rsplit(['/', ':'])
            .next()
            .is_some_and(|tail| name == std::ffi::OsStr::new(tail))
    });
    if file_hit {
        return true;
    }
    let Ok(rel) = target.strip_prefix(models_root) else {
        return false;
    };
    let kind_dir = rel
        .components()
        .next()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .unwrap_or_default();
    format!(
        "{kind_dir}:models/{}",
        rel.display().to_string().replace('\\', "/")
    ) == slug
}

#[cfg(test)]
#[path = "prepare_gate/tests.rs"]
mod tests;
