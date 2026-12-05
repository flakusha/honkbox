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

#[cfg(test)]
mod tests {
    use salvo::http::StatusCode;

    use super::super::super::image_ops_dedup::sha256_hex;
    use super::super::set_env_var;
    use super::*;

    /// A scoped registry key is identified by its env NAME, never by the
    /// credential, and its grant is the scope the route requires.
    #[test]
    fn scoped_key_identity_is_the_env_name_with_the_write_grant() {
        let name = "HONKBOX_TEST_IDENTITY_SCOPED_KEY";
        set_env_var(name, Some("scoped-secret"));
        let scope_map = vec![(name.to_owned(), vec!["write".to_owned()])];
        let identity = identity_for(Some("scoped-secret"), &scope_map, BearerVerdict::Trusted)
            .expect("a trusted verdict issues an identity");
        assert_eq!(
            identity,
            ImageOpIdentity {
                consumer: name.to_owned(),
                grant: "write".to_owned(),
            }
        );
        set_env_var(name, None);
    }

    /// A credential outside the scope registry is identified by the sha256
    /// of the credential (never the credential itself); no credential at
    /// all is the one anonymous consumer.
    #[test]
    fn unregistered_credentials_are_identified_by_digest() {
        let legacy = identity_for(Some("legacy-key"), &[], BearerVerdict::Trusted)
            .expect("a trusted verdict issues an identity");
        assert_eq!(legacy.consumer, sha256_hex(b"legacy-key"));
        assert_eq!(legacy.grant, "write");
        let anonymous = identity_for(None, &[], BearerVerdict::Open)
            .expect("an open deployment issues an identity");
        assert_eq!(anonymous.consumer, sha256_hex(b"anonymous"));
        assert_ne!(anonymous.consumer, legacy.consumer);
    }

    /// A refused verdict issues no identity, and the refusal is the bearer
    /// layer's own status: 401 for an unknown credential, 403 for a missing
    /// grant.
    #[test]
    fn refused_verdicts_issue_no_identity() {
        let unknown = identity_for(Some("any-key"), &[], BearerVerdict::Unknown);
        assert_eq!(unknown, Err(IdentityRefusal::Unknown));
        let forbidden = identity_for(Some("any-key"), &[], BearerVerdict::Forbidden("write"));
        assert_eq!(forbidden, Err(IdentityRefusal::Forbidden("write")));
        let response = IdentityRefusal::Unknown.response();
        assert_eq!(response.status_code, Some(StatusCode::UNAUTHORIZED));
        let response = IdentityRefusal::Forbidden("write").response();
        assert_eq!(response.status_code, Some(StatusCode::FORBIDDEN));
    }
}
