<!-- markdownlint-disable MD013 MD034 -->

# Observed outbound timeout and cancellation limits

This page records today's behaviour, not a policy decision: it describes the
limits the current code exhibits, with no new timeout number, retry class, SLO,
or cancellation semantic. "Observed" means what the code does now, not a
guarantee about future runs. Job-level retry/resumability and cancel-checkpoint
contracts are covered by their own tickets; this page does not duplicate them.

| Path | Observed bound | Observed cancellation behaviour | Code anchor |
| --- | --- | --- | --- |
| ComfyUI typed job client (`POST /v1/jobs/comfyui`) | None: the handler-built client sets no whole-request timeout; no idle bound is declared. | No token-driven stop on the outbound calls; a client disconnect only drops the handler. | `crates/server/src/routes/apps.rs:369-373` |
| Download metadata (HF API) | 30 s on the metadata lookup; body transfers are deliberately unbounded, with no read or idle deadline. | A download token stops the body at a chunk boundary; the client disconnect is detached (see the download POST row). | `crates/server/src/downloads/state.rs:29-31` |
| Mesh forwarding | Connect 10 s and read 300 s per chunk; no whole-request or idle bound, and pooling is disabled (`pool_max_idle_per_host(0)`). | No explicit cancel token; stopping consumption of the response body is the observed stop. | `crates/server/src/mesh/proxy.rs:32-41` |
| Download POST task | None: the spawned task is detached from the POST that started it and lives in the supervisor registry. | Client disconnect does not cancel it; an explicit `cancel` triggers the download token. | `crates/server/src/downloads/manager.rs:288-290` |
| `JobGuard::drop` | None: dropping the guard applies no deadline. | Unregisters the job and publishes `Finished`; it does not mark the token cancelled, so no cancellation is implied. | `crates/server/src/jobs_registry/guard.rs:37-55` |
| ComfyUI cancel notification | None on the `/queue` delete and `/interrupt` POSTs. | Best-effort: errors and results are discarded; no upstream acknowledgment is recorded. | `crates/server/src/routes/apps/workflow_run.rs:156-167` |
