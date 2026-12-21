//! TASK-api-error-envelope-map: the representative rows of
//! `docs/guide/api-error-envelopes.md`, pinned on the wire against the
//! native routes with stub workers. A truth map, not a harmonization: the
//! surprising rows (a 400 that carries no `code`, the plain-text native
//! family) are documented and pinned exactly as they answer today.

use super::{compat_app, listener::TestServer, run_cases, salvo_app, slot_and_ledger};

/// Eleven envelope rows plus the native plain-text contrast. Every row is
/// green on this branch: the transcribe 415 and catalog-search 400 rows are
/// covered by the wave34 M1 handler-level envelope conversion; the job
/// cancel/delete 404 and generation/tools-mount bad-JSON rows are covered by
/// the wave31 error-envelope conversion (the tools-mount row carries the
/// fizgig handler code `fizgig_request_invalid`, not null).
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

/// Over-limit JSON bodies answer 413 with the shared envelope code
/// (`payload_too_large`) on every route whose adapter bounds the body.
#[tokio::test]
async fn oversized_json_bodies_answer_413_envelope() {
    let app = compat_app();
    let server = TestServer::start(salvo_app::router(&app)).await;
    let body = vec![b' '; 2 * 1024 * 1024 + 1];
    let routes = [
        "/v1/synthesize",
        "/v1/texture-postprocess",
        "/v1/shader-validate",
        "/v1/recognize",
        "/v1/jobs/01ARZ3NDEKTSV4RRFFQ69G5FAV/replay",
        "/v1/models/import",
    ];
    let mut failures = Vec::new();
    for route in routes {
        let response = server
            .request(
                TestServer::client()
                    .post(server.url(route))
                    .header("content-type", "application/json")
                    .body(body.clone()),
            )
            .await;
        if response.status.as_u16() != 413 {
            failures.push(format!(
                "{route}: status {}, body: {}",
                response.status,
                response.text()
            ));
            continue;
        }
        match response.json::<serde_json::Value>() {
            Ok(value)
                if value["error"]["code"] == "payload_too_large"
                    && value["error"]["type"] == "server_error" => {}
            Ok(value) => failures.push(format!("{route}: unexpected envelope {value}")),
            Err(err) => failures.push(format!("{route}: body is not JSON ({err})")),
        }
    }
    server.shutdown().await;
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
