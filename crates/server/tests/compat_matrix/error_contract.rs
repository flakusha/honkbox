//! TASK-api-error-envelope-map: the representative rows of
//! `docs/guide/api-error-envelopes.md`, pinned on the wire against the
//! native routes with stub workers. A truth map, not a harmonization: the
//! surprising rows (a 400 that carries no `code`, the plain-text native
//! family) are documented and pinned exactly as they answer today.

use super::{compat_app, listener::TestServer, run_cases, salvo_app, slot_and_ledger};

/// Five envelope rows plus the native plain-text contrast.
const FIXTURE: &str = include_str!("../fixtures/compat/error-envelope.json");

/// Every representative row answers with the envelope, `error.type`,
/// `error.code` and `param` the guide documents. `"code": null` pins that
/// today's handler returns `None`; no assertion invents a code or status.
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn representative_rows_keep_their_envelopes() {
    let (_slot, _ledger) = slot_and_ledger().await;
    let app = compat_app();
    let server = TestServer::start(salvo_app::router(&app)).await;
    let mut failures = Vec::new();
    run_cases(&server, FIXTURE, &mut failures).await;
    server.shutdown().await;
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
