//! The idempotency identity of one `POST /v1/image-ops` request
//! (`TASK-image-ops-idempotency-isolation`): the registry-checked consumer
//! and the grant that authorized the call, resolved BEFORE the ledger is
//! touched. An unknown credential (the named 401) or a caller without the
//! authorizing grant (the named 403) is refused here and never reaches the
//! ledger, so a refused request leaves no entry behind.

use salvo::http::{HeaderMap, Method};
use salvo::prelude::Response;

use super::super::AppConfig;
use super::bearer_verdict::{BearerVerdict, bearer_verdict, presented_key};
use super::{consumer_id_for, insufficient_scope_response, required_scope, unauthorized_response};

/// The route the identity is scoped to; its required scope is the grant.
const IMAGE_OPS_PATH: &str = "/v1/image-ops";

/// Who is submitting, for the ledger key. Neither part is caller-chosen
/// text: both come from the bearer layer and the scope registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ImageOpIdentity {
    /// The consumer: the registry env NAME of a scoped key, else the sha256
    /// of the presented credential (of `anonymous` when none was presented).
    pub(crate) consumer: String,
    /// The grant that authorized the write (`write`; the scope registry
    /// must list it for a scoped key).
    pub(crate) grant: String,
}

/// Why no identity was issued: the bearer layer's own refusal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IdentityRefusal {
    /// No credential matched: the named 401.
    Unknown,
    /// The credential lacks this scope: the named 403.
    Forbidden(&'static str),
}

impl IdentityRefusal {
    /// The bearer layer's response for this refusal — the same 401/403 the
    /// Salvo hoop answers ahead of the handler.
    pub(crate) fn response(self) -> Response {
        match self {
            Self::Unknown => unauthorized_response(),
            Self::Forbidden(required) => insufficient_scope_response(required),
        }
    }
}

/// The identity a request carries once the bearer layer decided. A refused
/// verdict is returned as is: a refused request gets no consumer.
pub(crate) fn identity_for(
    presented: Option<&str>,
    scope_map: &[(String, Vec<String>)],
    verdict: BearerVerdict,
) -> Result<ImageOpIdentity, IdentityRefusal> {
    let grant = match verdict {
        BearerVerdict::Open | BearerVerdict::Trusted => {
            required_scope(&Method::POST, IMAGE_OPS_PATH)
        }
        BearerVerdict::Forbidden(required) => return Err(IdentityRefusal::Forbidden(required)),
        BearerVerdict::Unknown => return Err(IdentityRefusal::Unknown),
    };
    Ok(ImageOpIdentity {
        consumer: consumer_id_for(presented, scope_map),
        grant: grant.to_owned(),
    })
}

/// Resolve the identity of one request: the bearer layer decides first
/// (401/403 before any ledger lookup), then the consumer and its grant.
pub(crate) async fn image_op_identity(
    config: &AppConfig,
    scope_map: &[(String, Vec<String>)],
    headers: &HeaderMap,
) -> Result<ImageOpIdentity, IdentityRefusal> {
    let provided = presented_key(headers);
    let verdict = bearer_verdict(config, &Method::POST, IMAGE_OPS_PATH, provided).await;
    identity_for(provided, scope_map, verdict)
}
