# TASK: Pin mesh bearer redaction across config Debug layers

<!-- markdownlint-disable MD013 MD034 -->

Status: done (2026-12-06; already on master as 108deded)
Priority: P1
Epic: epic-mesh-integration
Owner: unassigned
Acceptance: the literal `[[mesh.upstreams]] bearer_token` is absent from `Debug` output at both the resolved and file stages of config loading: `MeshUpstream`'s hand-written redactor (`mesh.rs:262-287`) keeps its `<redacted>` behaviour, and `FileMeshUpstream` gets the same redacting `Debug` so the derived `Debug` of `FileMesh`/`FileStages`/`LoadedConfig` cannot print the raw value. A regression test in `crates/server/src/mesh/tests.rs` resolves a `FileMesh` carrying a unique sentinel token and asserts the sentinel is absent from `format!("{:?}", …)` of the resolved config and that `<redacted>` is present. No config field, env-name indirection, route, or proxy-header behaviour changes.
Verification: `cargo test --locked -p honkbox-server --bin honkbox mesh::tests`
Links: `crates/server/src/mesh.rs:262-287,292-340,361-394,478-480`; `crates/server/src/config/load.rs:24-43`; `crates/server/src/config/file.rs:11,46`; `crates/server/src/config/staging.rs:18-45`; `crates/server/src/mesh/tests.rs:1-63`; `TASK-operator-threat-model-doc.md` and `TASK-federation-auth-identity-decision.md` (threat/decision docs, not Debug coverage)
Sources: `.tmp/research/secret-material-redaction-contract-2026-12-05.md` §§1,2,5
Resources: in-memory config structs only; no network, GPU, port, or shared state.

## Scope

- Add the test beside the existing `mesh/tests.rs` unit tests (`mesh.rs:478-480` includes them into the bin test target) using a sentinel that cannot collide with ordinary config strings.
- Cover the real composition path: file-stage `FileMesh` → `MeshConfig::resolve` → `MeshConfig`/`LoadedConfig` (which derives `Debug`, `config/load.rs:24-43`). The resolved `MeshUpstream` redactor already exists; the gap is the plain-derive file stage (`mesh.rs:309-340`).
- Keep the error strings and the outbound header path unchanged; the only code change is the file-stage `Debug` impl plus the regression test.

## Non-goals

- No sanitization of `base_url` userinfo, `MeshError::Display` transport text, signed-URL `sig`, or job journal `diagnostic` — none has an emitting sink today and each is a separate best-effort boundary.
- No file-at-rest encryption, env/process-memory redaction, token rotation/reload, or operator threat-model doc changes.

## Outcome

No product code was written for this ticket: the acceptance change had already landed on master as 108deded (test(mesh): redact file-stage bearer Debug, 2026-12-05). This lane branch contains the result of that commit: crates/server/src/mesh.rs has the hand-written Debug for FileMeshUpstream with <redacted> for a set bearer token, and crates/server/src/mesh/tests.rs::debug_redacts_bearer_token_at_file_and_resolved_stages resolves a FileMesh with a unique sentinel and asserts the sentinel is absent from both file-stage and resolved Debug output while <redacted> is present. Verified by reading the commit patch and the worktree sources; no cargo command was run for this ticket (server code stays UNVERIFIED by execution in this lane).

Residual verdict (r11-r12 lane, 2026-12-10): empirical sink sweep found NO reachable tracing sink for raw config/secret structs on current master — the only mesh tracing call is the fixed string at `mesh.rs:445`; no `?config`/`%bearer`/`token` tracing fields exist in `crates/`; `MeshError::Display` carries only upstream name + transport text (`mesh.rs:162-222`, HTTP envelope drops the message at `routes/mesh.rs:119-134`); discovery cache error strings stay in `Entry.error` and are never exposed (`mesh_discovery.rs:161-172,325-377`); every `Journal::fail` producer passes a fixed literal except the blender bundle error string bounded at 512 chars (`job_journal.rs:235-237`, `routes/blender_exec/run.rs:71-76`), and no producer passes config/token material. One latent inconsistency found and fixed in the same change: file-stage `FileMeshUpstream` Debug printed raw `base_url` (`mesh.rs:328`), so URL userinfo survived there while the resolved Debug (`mesh.rs:280`) and resolve errors (`mesh.rs:421-425`) already masked it; the file-stage field now uses the existing `redacted_url_text` helper, and the existing userinfo regression test asserts the file-stage Debug too. Status stays done.
