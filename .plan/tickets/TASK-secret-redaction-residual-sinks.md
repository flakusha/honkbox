# TASK: Redact base_url userinfo in mesh config sinks (secret-redaction residual gaps)

<!-- markdownlint-disable MD013 MD034 -->

Status: done (2026-12-09)
Priority: P2
Epic: epic-mesh-integration
Owner: unassigned
Acceptance: URL userinfo credentials (`user:pass@host`) inside `[[mesh.upstreams]] base_url` never reach a display sink: the resolved `MeshUpstream` `Debug` masks userinfo (`mesh.rs`, `redacted_userinfo`), and `MeshConfig::resolve`'s parse-error message masks the echoed raw string (`redacted_url_text`, whole-text `<redacted>` when unparseable with an `@`). A regression test in `crates/server/src/mesh/tests.rs` (`debug_and_resolve_errors_redact_base_url_userinfo`) asserts unique sentinel credentials are absent from both the resolve error and the resolved `Debug` while the stored field keeps its value. Raw file-stage bearer `Debug` and the job journal `diagnostic` producers were audited as already covered / non-sinks (see Scope); verdicts documented in `docs/guide/threat-model.md` §6. No config field, route, proxy-header, or wire behaviour changes.
Verification: `cargo test --locked -p honkbox-server --bin honkbox mesh::tests` (redaction tests); negative control run (hook temporarily disabled → test fails; restored → passes); `cargo fmt --all -- --check`; `cargo clippy --locked -p honkbox-server --bin honkbox -- -D warnings`; `bun run docs:check`
Links: `crates/server/src/mesh.rs:276-287,324-335,357-380,396-401`; `crates/server/src/mesh/tests.rs:274-320`; `docs/guide/threat-model.md` §6; `.tmp/research/next-items-refresh-2026-12-08.md:29`; `TASK-mesh-bearer-debug-redaction-test.md` (bearer Debug, its non-goals deferred this slice)
Sources: `.tmp/research/secret-material-redaction-contract-2026-12-05.md:19,31,48-52`
Resources: in-memory config structs and error strings only; no network, GPU, port, or shared state.

## Scope

- One redaction hook at the audited reachable sink: mesh config echo paths (`MeshUpstream` `Debug` and `MeshConfig::resolve` error), in the style of the existing bearer redactors.
- Sink audit (research item 5): raw file-stage structs cannot reach any tracing/format sink other than the already-redacted `FileMeshUpstream` bearer `Debug` (no `Debug`/`Display`/tracing print of `LoadedConfig`/`FileStages`/`FileConfig` exists in `crates/server/src`); auth config stores env NAMES only (`config/auth.rs:126-148`); `diagnostic` producers (`job_journal.rs:393,415,487,489`, `routes/chat.rs:482`, `routes/blender_exec/run.rs:71`) are fixed strings or engine-subprocess output with no path from config-secret bytes — non-sinks, documented not code.
- Docs: threat-model §6 records the verdicts and the residual best-effort boundaries.

## Non-goals

- No rejection of userinfo URLs at resolve time (config acceptance unchanged); no sanitization of `MeshError::Display` transport text, signed-URL `sig`, or `diagnostic` — best-effort boundaries per the contract doc.
- No file-at-rest encryption, env/process-memory redaction, or rotation changes.

## Outcome

Sink audit + one minimal redaction hook + test with negative control + threat-model doc section. Closeout (2026-12-11, R11 decision): branch redaction/residual-gaps-2026-12-09 confirmed absent with no landing on master - no landing owed because every residual gap is verified on master: userinfo redaction in MeshUpstream Debug (crates/server/src/mesh.rs:280,360-380,424), regression test debug_and_resolve_errors_redact_base_url_userinfo (crates/server/src/mesh/tests.rs:279), threat-model section 6 verdicts (docs/guide/threat-model.md:45-69); bearer file-stage redaction pinned by TASK-mesh-bearer-debug-redaction-test (landed 108deded). Fresh tracing-sink audit (.tmp/research/redaction-residual-2026-12-11.md) found no raw secret-bearing struct reaching any tracing sink. Verdict (a): already covered - no new ticket.


git issue: f8333bb
