//! `POST /v1/jobs/openscad` — the typed `OpenSCAD` prop-job route.
// size-allow: 400
//!
//! The request is a closed box/cylinder description: it cannot carry SCAD,
//! argv, paths, or an output-format choice. This module validates that closed
//! contract, checks the probed engine, takes the shared `3d` admission lease,
//! and hands the plan to `openscad_exec` for supervised execution.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use honkbox_api_types::{
    OpenAiError, OpenScadJobAccepted, OpenScadJobRequest, OpenScadLimitsCapability, OpenScadProp,
};
use salvo::http::{HeaderMap, StatusCode};
use salvo::prelude::Response;
use tokio::sync::OnceCell;

use crate::jobs::determinism::canonical_hash;

use super::AppConfig;
use super::chat_prep::{admit_then_register, with_job_id};
use super::middleware::consumer_id;
use super::openai_constraints::{json_response, openai_error_response};

/// Largest accepted STL byte count and request output cap.
pub const MAX_OUTPUT_BYTES: u64 = 64 * 1024 * 1024;
/// Wall-clock bound used when the request omits `timeout_secs`.
pub const DEFAULT_TIMEOUT_SECS: u64 = 120;
/// Largest accepted wall-clock bound.
pub const MAX_TIMEOUT_SECS: u64 = 600;
/// Smallest accepted positive dimension, in millimetres.
pub const MIN_DIMENSION_MM: f64 = 0.1;
/// Largest accepted box dimension or cylinder diameter/height, in millimetres.
pub const MAX_DIMENSION_MM: f64 = 1000.0;
/// Smallest accepted cylinder segment count.
pub const MIN_SEGMENTS: u32 = 3;
/// Largest accepted cylinder segment count.
pub const MAX_SEGMENTS: u32 = 256;

const IDEMPOTENCY_KEY_MAX_CHARS: usize = 128;
const OPENSCAD_DEDUP_MAX_ENTRIES: usize = 256;

/// The enforced `OpenSCAD` job bounds advertised by `GET /v1/capabilities`.
pub fn limits() -> OpenScadLimitsCapability {
    OpenScadLimitsCapability {
        max_output_bytes: MAX_OUTPUT_BYTES,
        default_timeout_secs: DEFAULT_TIMEOUT_SECS,
        max_timeout_secs: MAX_TIMEOUT_SECS,
        min_dimension_mm: MIN_DIMENSION_MM,
        max_dimension_mm: MAX_DIMENSION_MM,
        min_segments: MIN_SEGMENTS,
        max_segments: MAX_SEGMENTS,
    }
}

/// A named pre-admission rejection: status, message, and `OpenAI` error code.
pub(super) type Rejection = (StatusCode, String, &'static str);

/// Everything one accepted job needs. Every field is validated or server-owned;
/// no caller path, argv, or recipe text crosses this boundary.
#[derive(Debug)]
pub(super) struct JobPlan {
    pub prop: OpenScadProp,
    pub openscad_version: String,
    pub timeout: Duration,
    pub max_output_bytes: u64,
    pub artifacts: Arc<crate::artifacts::Registry>,
    /// Filled from the registry guard after admission.
    pub job_id: String,
}

/// An owned settled outcome, so the process-global ledger stays `Sync`.
struct OpenScadSettled {
    succeeded: bool,
    outcome: SettledOutcome,
}

enum SettledOutcome {
    Accepted(OpenScadJobAccepted),
    Rejected {
        status: StatusCode,
        message: String,
        code: &'static str,
    },
}

impl OpenScadSettled {
    fn response(&self) -> Response {
        match &self.outcome {
            SettledOutcome::Accepted(accepted) => with_job_id(
                json_response(StatusCode::ACCEPTED, accepted.clone()),
                &accepted.job_id,
            ),
            SettledOutcome::Rejected {
                status,
                message,
                code,
            } => openai_error_response(*status, message.clone(), Some(code)),
        }
    }
}

impl From<Result<OpenScadJobAccepted, Rejection>> for OpenScadSettled {
    fn from(result: Result<OpenScadJobAccepted, Rejection>) -> Self {
        match result {
            Ok(accepted) => Self {
                succeeded: true,
                outcome: SettledOutcome::Accepted(accepted),
            },
            Err((status, message, code)) => Self {
                succeeded: false,
                outcome: SettledOutcome::Rejected {
                    status,
                    message,
                    code,
                },
            },
        }
    }
}

/// Concurrent identical requests await this one execution.
struct OpenScadDedupEntry {
    command_hash: String,
    outcome: OnceCell<OpenScadSettled>,
}

/// Process-local `(consumer, Idempotency-Key)` ledger with oldest-settled-first
/// eviction. In-flight entries are rotated rather than evicted.
#[derive(Default)]
struct OpenScadDedup {
    map: HashMap<(String, String), Arc<OpenScadDedupEntry>>,
    order: VecDeque<(String, String)>,
}

enum OpenScadReservation {
    Execute(Arc<OpenScadDedupEntry>),
    Replay(Arc<OpenScadDedupEntry>),
    Conflict,
}

impl OpenScadDedup {
    fn reserve(&mut self, consumer: &str, key: &str, command_hash: String) -> OpenScadReservation {
        let identity = (consumer.to_owned(), key.to_owned());
        if let Some(entry) = self.map.get(&identity) {
            return if entry.command_hash == command_hash {
                OpenScadReservation::Replay(Arc::clone(entry))
            } else {
                OpenScadReservation::Conflict
            };
        }
        let entry = Arc::new(OpenScadDedupEntry {
            command_hash,
            outcome: OnceCell::new(),
        });
        self.map.insert(identity.clone(), Arc::clone(&entry));
        self.order.push_back(identity);
        self.trim();
        OpenScadReservation::Execute(entry)
    }

    /// A failed attempt is forgotten so a genuine retry can execute.
    fn forget(&mut self, consumer: &str, key: &str) {
        let identity = (consumer.to_owned(), key.to_owned());
        self.map.remove(&identity);
        self.order.retain(|old| old != &identity);
    }

    fn trim(&mut self) {
        let mut examined = 0usize;
        while self.map.len() > OPENSCAD_DEDUP_MAX_ENTRIES && examined < self.order.len() {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            let unsettled = self
                .map
                .get(&oldest)
                .is_some_and(|entry| entry.outcome.get().is_none());
            if unsettled {
                self.order.push_back(oldest);
                examined += 1;
            } else {
                self.map.remove(&oldest);
            }
        }
    }
}

static OPENSCAD_DEDUP: LazyLock<Mutex<OpenScadDedup>> =
    LazyLock::new(|| Mutex::new(OpenScadDedup::default()));

#[cfg(test)]
#[allow(dead_code)] // each #[path] test binary compiles this; not all call it
pub(crate) fn reset_for_tests() {
    *OPENSCAD_DEDUP
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = OpenScadDedup::default();
}

/// `POST /v1/jobs/openscad`: validate and admit a typed parametric prop job.
#[utoipa::path(
    post,
    path = "/v1/jobs/openscad",
    request_body = OpenScadJobRequest,
    responses(
        (status = 202, description = "Job admitted; the bundle id names the durable job directory", body = OpenScadJobAccepted),
        (status = 400, description = "Malformed request, unsupported manifest, invalid prop/output/timeout, or invalid Idempotency-Key", body = OpenAiError),
        (status = 409, description = "The engine version differs or the consumer reused an Idempotency-Key with a different request", body = OpenAiError),
        (status = 429, description = "The 3d admission queue is full or its wait bound expired", body = OpenAiError),
        (status = 501, description = "No probed OpenSCAD engine is available, or the host lacks process-group supervision", body = OpenAiError),
        (status = 503, description = "No data dir: durable bundles and artifacts are disabled", body = OpenAiError)
    )
)]
pub(crate) async fn post_openscad_job(
    config: AppConfig,
    headers: HeaderMap,
    body: Vec<u8>,
) -> Response {
    let req: OpenScadJobRequest = match serde_json::from_slice(&body) {
        Ok(req) => req,
        Err(_) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                "invalid openscad job request: malformed JSON, unknown fields, or a non-finite number"
                    .to_string(),
                Some("openscad_request_invalid"),
            );
        }
    };
    let idempotency_key = match headers.get("Idempotency-Key") {
        Some(value) => match value
            .to_str()
            .ok()
            .filter(|key| (1..=IDEMPOTENCY_KEY_MAX_CHARS).contains(&key.chars().count()))
        {
            Some(key) => Some(key.to_owned()),
            None => {
                return openai_error_response(
                    StatusCode::BAD_REQUEST,
                    format!("Idempotency-Key must be 1..={IDEMPOTENCY_KEY_MAX_CHARS} characters"),
                    Some("openscad_idempotency_key_invalid"),
                );
            }
        },
        None => None,
    };

    if let Some(key) = idempotency_key {
        let consumer = consumer_id(&headers);
        let command_hash =
            canonical_hash(&serde_json::to_value(&req).unwrap_or(serde_json::Value::Null));
        let reserved = {
            // No await while holding the ledger lock.
            let mut dedup = OPENSCAD_DEDUP
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            dedup.reserve(&consumer, &key, command_hash)
        };
        let entry = match reserved {
            OpenScadReservation::Conflict => {
                return openai_error_response(
                    StatusCode::CONFLICT,
                    format!(
                        "Idempotency-Key {key:?} was already used with a different request — retries must resend the identical request; use a fresh key for different work"
                    ),
                    Some("openscad_idempotency_conflict"),
                );
            }
            OpenScadReservation::Execute(entry) | OpenScadReservation::Replay(entry) => entry,
        };
        // Both reservation arms drive the cell: a replay also settles a
        // reservation whose original request future was cancelled.
        let settled = entry
            .outcome
            .get_or_init(|| {
                let config = config.clone();
                let req = req.clone();
                async move { OpenScadSettled::from(execute_openscad_job(config, req).await) }
            })
            .await;
        if !settled.succeeded {
            let mut dedup = OPENSCAD_DEDUP
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            dedup.forget(&consumer, &key);
        }
        return settled.response();
    }

    OpenScadSettled::from(execute_openscad_job(config, req).await).response()
}

async fn execute_openscad_job(
    config: AppConfig,
    req: OpenScadJobRequest,
) -> Result<OpenScadJobAccepted, Rejection> {
    let Some(data_dir) = config.data_dir.clone() else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "no data dir: durable job bundles and artifacts are disabled".to_string(),
            "openscad_storage_unavailable",
        ));
    };
    let mut plan = plan_job(&req, config.artifacts.clone())?;
    let engine = engine_gate(&req)?;
    if !process_groups_supported() {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            "openscad jobs need a unix host: the process supervisor tears down the process group"
                .to_string(),
            "openscad_unsupported_platform",
        ));
    }

    // Admission first, registration second: a rejected request never enters
    // the registry or receives an X-Job-Id header.
    let (lease, guard) = match admit_then_register(
        crate::jobs_registry::global(),
        crate::admission::acquire(honkbox_residency::ResourceKind::ThreeD).await,
        crate::jobs_registry::JobKind::OpenScad,
        None,
        true,
    ) {
        Ok(pair) => pair,
        Err((status, message)) => return Err((status, message, "openscad_busy")),
    };
    let job_id = guard.id().to_string();
    plan.job_id.clone_from(&job_id);
    let bundle_id = ulid::Ulid::new().to_string();
    let bundle = data_dir.join("jobs").join(&bundle_id);
    let token = guard.token().clone();
    super::openscad_exec::start(plan, bundle, engine.binary, token, lease, guard);
    Ok(OpenScadJobAccepted {
        job_id,
        status: "queued".to_string(),
        bundle: Some(bundle_id),
    })
}

/// The engine gate runs before admission: an absent engine is a named 501 and
/// an unexpected exact version is a named 409.
fn engine_gate(
    req: &OpenScadJobRequest,
) -> Result<super::external_tools::OpenScadEngine, Rejection> {
    let Some(engine) = super::external_tools::openscad_engine() else {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            "no openscad engine is installed".to_string(),
            "openscad_unavailable",
        ));
    };
    if engine.version != req.engine.openscad_version {
        return Err((
            StatusCode::CONFLICT,
            format!(
                "engine.openscad_version {:?} does not match the installed openscad {:?}",
                req.engine.openscad_version, engine.version
            ),
            "openscad_version_mismatch",
        ));
    }
    Ok(engine)
}

fn process_groups_supported() -> bool {
    cfg!(unix)
}

/// Validate the complete closed request before any admission work.
fn plan_job(
    req: &OpenScadJobRequest,
    artifacts: Arc<crate::artifacts::Registry>,
) -> Result<JobPlan, Rejection> {
    if req.manifest != 1 {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "unsupported manifest version {}; this server speaks 1",
                req.manifest
            ),
            "openscad_manifest_version",
        ));
    }
    match &req.prop {
        OpenScadProp::Box {
            width_mm,
            depth_mm,
            height_mm,
        } => {
            validate_dimension("width_mm", *width_mm)?;
            validate_dimension("depth_mm", *depth_mm)?;
            validate_dimension("height_mm", *height_mm)?;
        }
        OpenScadProp::Cylinder {
            diameter_mm,
            height_mm,
            segments,
        } => {
            validate_dimension("diameter_mm", *diameter_mm)?;
            validate_dimension("height_mm", *height_mm)?;
            if !(MIN_SEGMENTS..=MAX_SEGMENTS).contains(segments) {
                return Err((
                    StatusCode::BAD_REQUEST,
                    format!("prop.segments must be {MIN_SEGMENTS}..={MAX_SEGMENTS}"),
                    "openscad_parameter_invalid",
                ));
            }
        }
    }
    if req.output.max_bytes == 0 || req.output.max_bytes > MAX_OUTPUT_BYTES {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("output.max_bytes must be 1..={MAX_OUTPUT_BYTES} bytes"),
            "openscad_output_invalid",
        ));
    }
    let timeout_secs = req.timeout_secs.unwrap_or(DEFAULT_TIMEOUT_SECS);
    if timeout_secs == 0 || timeout_secs > MAX_TIMEOUT_SECS {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("timeout_secs must be 1..={MAX_TIMEOUT_SECS} seconds"),
            "openscad_parameter_invalid",
        ));
    }
    Ok(JobPlan {
        prop: req.prop.clone(),
        openscad_version: req.engine.openscad_version.clone(),
        timeout: Duration::from_secs(timeout_secs),
        max_output_bytes: req.output.max_bytes,
        artifacts,
        job_id: String::new(),
    })
}

fn validate_dimension(name: &str, value: f64) -> Result<(), Rejection> {
    if !value.is_finite() || !(MIN_DIMENSION_MM..=MAX_DIMENSION_MM).contains(&value) {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("prop.{name} must be finite and in {MIN_DIMENSION_MM}..={MAX_DIMENSION_MM} mm"),
            "openscad_parameter_invalid",
        ));
    }
    Ok(())
}
