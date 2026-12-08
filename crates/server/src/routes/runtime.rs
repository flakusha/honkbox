#![allow(clippy::too_many_lines)]
//! Runtime residency and unload routes, extracted from `routes.rs`.
//!
//! The router registrations stay in `routes.rs`: the `OpenAPI` coverage gate
//! scans that file for `.route()` calls. Only handlers live here.

use std::time::{Duration, Instant};

use honkbox_api_types::{
    DemandSource, MemoryBudget, MemoryCapacity, MemoryGpu, MemoryInfo, ModelCatalog,
    PrefixLayoutDiagnostic, ResidentModel, RunningList, RunningModel, UnloadAllResult,
    UnloadResult,
};
use salvo::http::{HeaderName, HeaderValue, StatusCode};
use salvo::prelude::Response;

use crate::swap::{DrainProbe, EmbedCache, ResidentBytes, SwapManager};

use super::AppConfig;
use super::openai_constraints::json_response;

/// Fixed courtesy grace for an explicit unload: a real model can take much
/// longer to free, so control routes report the truth at the bound instead
/// of blocking indefinitely. No new config knob.
const DRAIN_BOUND: Duration = Duration::from_millis(200);
const DRAIN_POLL: Duration = Duration::from_millis(5);
/// Additive header; existing JSON bodies stay byte-compatible for loop-lore.
const DRAIN_HEADER: &str = "x-honkbox-drain";

/// Per-entry demand projection shared by `/v1/memory` and `/running`.
/// Weights come from the registry scan (or the entry's recorded estimate);
/// projector/KV ride the entry's recorded [`ResidentBytes`]. Absent
/// components stay `null` (unknown), never `0` (`0` means unmanaged
/// elsewhere). `total_bytes` is the server-side sum of the present
/// components.
struct DemandProjection {
    weights_bytes: Option<u64>,
    projector_bytes: Option<u64>,
    kv_bytes: Option<u64>,
    total_bytes: Option<u64>,
    measured: bool,
    demand_source: Option<DemandSource>,
}

impl DemandProjection {
    /// Estimator-only projection: weights from the catalog, everything
    /// else unknown, measured `false` until a harness exists.
    fn estimate(weights_bytes: Option<u64>) -> Self {
        Self {
            weights_bytes,
            projector_bytes: None,
            kv_bytes: None,
            // The only present component today; the sum grows here (never
            // client-side) when more components land.
            total_bytes: weights_bytes,
            measured: false,
            demand_source: weights_bytes.map(|_| DemandSource::Estimated),
        }
    }

    /// Projection of a resident entry's recorded [`ResidentBytes`]:
    /// weights/projector/KV as recorded at load, with the catalog snapshot
    /// filling in weights the estimator could not see (e.g. a slug that
    /// re-scanned after the load). The total is the server-side sum of the
    /// PRESENT components; `measured` stays the entry's honest flag.
    fn from_resident(bytes: ResidentBytes, catalog_weights: Option<u64>) -> Self {
        let weights_bytes = (bytes.weights_bytes > 0)
            .then_some(bytes.weights_bytes)
            .or(catalog_weights);
        let sum = |parts: [Option<u64>; 3]| {
            let total = parts
                .iter()
                .filter_map(|part| **part)
                .fold(0u64, u64::saturating_add);
            (total > 0).then_some(total)
        };
        Self {
            total_bytes: sum([
                Some(bytes.weights_bytes),
                bytes.projector_bytes,
                bytes.kv_bytes,
            ])
            .or(catalog_weights.filter(|_| {
                bytes.weights_bytes == 0
                    && bytes.projector_bytes.is_none()
                    && bytes.kv_bytes.is_none()
            })),
            weights_bytes,
            projector_bytes: bytes.projector_bytes,
            kv_bytes: bytes.kv_bytes,
            measured: bytes.measured,
            demand_source: weights_bytes.map(|_| DemandSource::Estimated),
        }
    }
}

/// Embed residents in the `/v1/memory` shape (TASK-embed-cache-parity):
/// the embed cache readout projected into the shared [`ResidentModel`],
/// discriminated by `kind: "embed"`. Read-only - the cache is never
/// mutated, no GPU slot is taken, and the seven embed fields ride the same
/// columns the chat residents use.
fn embed_resident_models(catalog: &ModelCatalog, cache: &EmbedCache) -> Vec<ResidentModel> {
    cache
        .residency()
        .into_iter()
        .map(|entry| {
            let weights_bytes = catalog
                .data
                .iter()
                .find(|e| e.slug == entry.slug)
                .map(|e| e.bytes);
            let demand = DemandProjection::estimate(weights_bytes);
            ResidentModel {
                alias: catalog
                    .data
                    .iter()
                    .find(|e| e.slug == entry.slug && e.id != e.slug)
                    .map(|e| e.id.clone()),
                kind: "embed".to_owned(),
                slug: entry.slug.clone(),
                loaded_at: entry.loaded_at,
                expires_at: entry.ttl_secs.map(|secs| entry.last_use_secs + secs),
                pinned: entry.pinned,
                ttl_secs: entry.ttl_secs,
                // The embed cache records no per-request keep-alive echo in
                // its readout; the pin state above is the whole advice.
                requested_keep_alive: None,
                in_use: entry.in_use,
                bytes: weights_bytes,
                weights_bytes: demand.weights_bytes,
                projector_bytes: None,
                kv_bytes: None,
                scratch_bytes: None,
                ram_bytes: None,
                total_bytes: demand.total_bytes,
                measured: entry.measured,
                demand_source: demand.demand_source,
                eviction_reason: None,
            }
        })
        .collect()
}

/// Ledger OOM-headroom pressure counter summed over kinds (newly surfaced
/// in `MemoryBudget`; the ledger already counts it per kind).
fn ledger_oom_near_misses() -> u64 {
    honkbox_residency::ResourceKind::ALL
        .iter()
        .map(|kind| honkbox_residency::global().stats(*kind).oom_near_misses)
        .sum()
}

/// Post-unload state of the evicted pipelines, observed without a lease.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DrainState {
    /// No holder left and no new resident under the evicted slug(s).
    Drained,
    /// An in-flight holder still owns the pipeline; it is never killed.
    InFlight,
    /// A queued admission re-loaded the slug inside the wait window.
    Reloaded,
}

impl DrainState {
    fn header_value(self) -> &'static str {
        match self {
            Self::Drained => "drained",
            Self::InFlight => "in-flight",
            Self::Reloaded => "reloaded",
        }
    }
}

/// Wait at most [`DRAIN_BOUND`] for the evicted pipelines' in-flight `Arc`
/// holders to drop. A queued admission can re-load the same slug in this
/// window; that is reported as `reloaded`, never hidden. No GPU slot is taken
/// here and no request is aborted — the readouts stay honest instead.
async fn drain_state(swap: &SwapManager, probes: &[(String, DrainProbe)]) -> DrainState {
    if probes.is_empty() {
        return DrainState::Drained;
    }
    let deadline = Instant::now() + DRAIN_BOUND;
    loop {
        let in_flight = probes.iter().any(|(_, probe)| !probe.is_empty());
        let resident = swap.residency();
        let reloaded = probes
            .iter()
            .any(|(slug, _)| resident.iter().any(|entry| entry.slug == *slug));
        if !in_flight && !reloaded {
            return DrainState::Drained;
        }
        if Instant::now() >= deadline {
            return if in_flight {
                DrainState::InFlight
            } else {
                DrainState::Reloaded
            };
        }
        tokio::time::sleep(DRAIN_POLL).await;
    }
}

fn with_drain(mut response: Response, state: DrainState) -> Response {
    response.headers_mut().insert(
        HeaderName::from_static(DRAIN_HEADER),
        HeaderValue::from_static(state.header_value()),
    );
    response
}

/// `GET /v1/memory`: residency readout (REQ-5) - exactly the models the
/// swap manager considers resident, with `loaded_at`, `expires_at`,
/// `pinned`, and the best-effort `in_use` flag, plus the configured
/// capacity and the GPU slot state. Without a swap manager (stub backends)
/// the resident list is empty and capacity reads zeros - nothing is
/// managed.
#[utoipa::path(
    get,
    path = "/v1/memory",
    responses((status = 200, description = "Residency readout", body = MemoryInfo))
)]
pub(crate) async fn get_memory(config: AppConfig) -> Response {
    let catalog = config.catalog_snapshot();
    let (mut resident, capacity) = match &config.swap {
        Some(swap) => {
            let entries = swap.residency();
            // REQ-12: per-entry estimated bytes from the catalog snapshot's
            // registry scan (`bytes` = on-disk weight file size — an
            // estimate, never a measurement); unknown slugs (catalog no
            // longer holds them) contribute nothing.
            let resident: Vec<ResidentModel> = entries
                .iter()
                .map(|entry| {
                    let weights_bytes = catalog
                        .data
                        .iter()
                        .find(|e| e.slug == entry.slug)
                        .map(|e| e.bytes);
                    let demand = DemandProjection::from_resident(entry.bytes, weights_bytes);
                    ResidentModel {
                        alias: catalog
                            .data
                            .iter()
                            .find(|e| e.slug == entry.slug && e.id != e.slug)
                            .map(|e| e.id.clone()),
                        kind: "llm".to_owned(),
                        slug: entry.slug.clone(),
                        loaded_at: entry.loaded_at,
                        expires_at: entry.expires_at,
                        pinned: entry.pinned,
                        ttl_secs: entry.ttl_secs,
                        requested_keep_alive: entry.requested_keep_alive.clone(),
                        in_use: entry.in_use,
                        bytes: weights_bytes,
                        weights_bytes: demand.weights_bytes,
                        projector_bytes: demand.projector_bytes,
                        kv_bytes: demand.kv_bytes,
                        scratch_bytes: None,
                        ram_bytes: None,
                        total_bytes: demand.total_bytes,
                        measured: demand.measured,
                        demand_source: demand.demand_source,
                        // `Some` only for a transition inside the current
                        // residency span (a KV-only drop); removals (explicit
                        // / LRU / expired / conflict) leave the map entirely.
                        eviction_reason: entry.last_eviction,
                    }
                })
                .collect();
            let (llm_max_loaded, llm_ttl_secs) = swap.capacity();
            let capacity = MemoryCapacity {
                llm_max_loaded: u32::try_from(llm_max_loaded).unwrap_or(u32::MAX),
                llm_ttl_secs,
            };
            (resident, capacity)
        }
        None => (
            Vec::new(),
            MemoryCapacity {
                llm_max_loaded: 0,
                llm_ttl_secs: 0,
            },
        ),
    };
    // Embed residents ride the same readout (TASK-embed-cache-parity):
    // additive entries under the `kind: "embed"` discriminator. The chat
    // warm set, the capacity block and the prefix diagnostics are unchanged.
    resident.extend(embed_resident_models(&catalog, &config.embed));
    let bytes_reserved = resident
        .iter()
        .filter_map(|entry| entry.bytes)
        .reduce(u64::wrapping_add);

    let prefix_layouts: Vec<PrefixLayoutDiagnostic> = config.swap.as_ref().map_or_default(|swap| {
        swap.prefix_layout_diagnostics()
            .into_iter()
            .map(|diag| PrefixLayoutDiagnostic {
                key: diag.key,
                slug: diag.slug,
                prefix_tokens: diag.prefix_tokens,
                layers: diag.layers,
                kv_dim: diag.kv_dim,
                quant: diag.quant.label().to_owned(),
                bytes_per_token: diag.bytes_per_token,
            })
            .collect()
    });
    // Reports headroom, never sets policy: committed is the server-side
    // sum of resident totals; headroom needs a configured budget.
    let budget = config.swap.is_some().then(|| {
        let committed_bytes: u64 = resident
            .iter()
            .filter_map(|entry| entry.total_bytes)
            .fold(0, u64::saturating_add);
        MemoryBudget {
            vram_budget_bytes: config.vram_budget,
            vram_committed_bytes: committed_bytes,
            vram_headroom_bytes: config
                .vram_budget
                .map(|bytes| bytes.saturating_sub(committed_bytes)),
            oom_near_misses: ledger_oom_near_misses(),
        }
    });
    json_response(
        StatusCode::OK,
        MemoryInfo {
            resident,
            capacity,
            gpu: MemoryGpu {
                slot_busy: honkbox_residency::global().is_busy(),
            },
            bytes_reserved,
            prefix_layouts,
            budget,
            voice_holds: super::voice_admission::voice_holds(),
        },
    )
}

/// `GET /running`: llama-swap-compatible warm-set envelope (REQ-5). The
/// envelope key `running` and the entry key `model` are load-bearing -
/// loop-lore's `readRunningModels` reads only `running[].model` and
/// classifies any other envelope as malformed (a probe failure that leaves
/// the LLM resident through a `ComfyUI` render). Extra fields are additive.
#[utoipa::path(
    get,
    path = "/running",
    responses((status = 200, description = "Running (resident) models", body = RunningList))
)]
pub(crate) async fn get_running(config: AppConfig) -> Response {
    let catalog = config.catalog_snapshot();
    let running: Vec<RunningModel> = match &config.swap {
        Some(swap) => swap
            .residency()
            .into_iter()
            .map(|entry| {
                let demand = DemandProjection::from_resident(
                    entry.bytes,
                    catalog
                        .data
                        .iter()
                        .find(|candidate| candidate.slug == entry.slug)
                        .map(|candidate| candidate.bytes),
                );
                RunningModel {
                    model: entry.slug,
                    state: "running".to_owned(),
                    ttl_secs: entry.ttl_secs,
                    pinned: entry.pinned,
                    weights_bytes: demand.weights_bytes,
                    projector_bytes: demand.projector_bytes,
                    kv_bytes: demand.kv_bytes,
                    scratch_bytes: None,
                    ram_bytes: None,
                    total_bytes: demand.total_bytes,
                    measured: demand.measured,
                    demand_source: demand.demand_source,
                    eviction_reason: entry.last_eviction,
                }
            })
            .collect(),
        None => Vec::new(),
    };
    json_response(StatusCode::OK, RunningList { running })
}

/// `POST /api/models/unload`: llama-swap-compatible bulk unload (REQ-5) -
/// evict every resident non-pinned entry. Pinned residents are skipped,
/// never refused (the bulk form is the caller's "make room" move).
#[utoipa::path(
    post,
    path = "/api/models/unload",
    responses((status = 200, description = "Non-pinned residents evicted; X-Honkbox-Drain: drained|in-flight|reloaded (evicted entries only)", body = UnloadAllResult))
)]
pub(crate) async fn post_unload_all(config: AppConfig) -> Response {
    // Capture weak handles BEFORE eviction; pinned survivors are not probed.
    let probes = config
        .swap
        .as_ref()
        .map_or_else(Vec::new, |swap| swap.drain_probes());
    let evicted = match &config.swap {
        Some(swap) => swap.evict_all_unpinned(crate::metrics::UnloadReason::Explicit),
        None => 0,
    };
    if evicted > 0 {
        tracing::info!(count = evicted, "bulk explicit unload");
    }
    if probes.is_empty() {
        return json_response(
            StatusCode::OK,
            UnloadAllResult {
                unloaded: u32::try_from(evicted).unwrap_or(u32::MAX),
                reason: "explicit".to_owned(),
            },
        );
    }
    let state = match &config.swap {
        Some(swap) => drain_state(swap, &probes).await,
        None => DrainState::Drained,
    };
    with_drain(
        json_response(
            StatusCode::OK,
            UnloadAllResult {
                unloaded: u32::try_from(evicted).unwrap_or(u32::MAX),
                reason: "explicit".to_owned(),
            },
        ),
        state,
    )
}

/// `POST /api/models/unload/{model}`: llama-swap-compatible single unload
/// (REQ-5). Accepts an operator alias or registry slug. Divergence from
/// llama-swap, deliberate: an unknown id is a 404 whose body contains the
/// literal `model not found` (loop-lore's classifier substring-matches it),
/// but a known id with nothing resident is a 200 `{"unloaded":false}` -
/// any 200 is an unconditional continue-case on the client, so the common
/// already-gone race needs no string matching at all. Pinned → 409.
#[utoipa::path(
    post,
    path = "/api/models/unload/{model}",
    params(("model" = String, Path, description = "Operator alias or registry slug")),
    responses(
        (status = 200, description = "Unloaded or not resident; X-Honkbox-Drain: drained|in-flight|reloaded", body = UnloadResult),
        (status = 404, description = "Unknown model (body contains `model not found`)"),
        (status = 409, description = "Model is pinned; explicit refusal")
    )
)]
pub(crate) async fn post_unload_one(config: AppConfig, model: String) -> Response {
    let catalog = config.catalog_snapshot();
    let Some(slug) = super::models::control_slug(&model, &catalog) else {
        // Literal substring is load-bearing for loop-lore's classifier.
        let mut response = Response::new();
        response.status_code(StatusCode::NOT_FOUND);
        response.render(format!("model not found: {model}"));
        return response;
    };
    let slug = slug.to_owned();
    // Weak handle captured while the entry is still resident: after eviction
    // it reports the in-flight holders that are deliberately left running.
    let probes: Vec<(String, DrainProbe)> = config
        .swap
        .as_ref()
        .and_then(|swap| swap.drain_probe(&slug))
        .map_or_default(|probe| vec![(slug.clone(), probe)]);
    let outcome = match &config.swap {
        Some(swap) => swap.evict_by_slug(&slug, crate::metrics::UnloadReason::Explicit),
        None => crate::swap::EvictOutcome::NotLoaded,
    };
    let response = super::models::unload_response(outcome, slug);
    if !response
        .status_code
        .is_some_and(|status| status.is_success())
        || probes.is_empty()
    {
        return response;
    }
    let state = match &config.swap {
        Some(swap) => drain_state(swap, &probes).await,
        None => DrainState::Drained,
    };
    with_drain(response, state)
}
