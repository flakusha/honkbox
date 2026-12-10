# TASK: Single-flight component ordering and prepare gate

Status: done
Priority: P3
Epic: epic-external-tools
Owner: unassigned
Acceptance: a multi-file model download plan enqueues shared components first, skips already-installed and already-pending components, and a job that needs a still-downloading component fails before admission with one typed `deps_downloading` error naming the missing slugs; no partial tree is admitted and no new HTTP route appears.
Verification: `cargo test --locked -p honkbox-server --test downloads`, `cargo test --locked -p honkbox-server --test models`, `cargo test --locked -p honkbox-server --test admit_before_register`, `bun run codegen:check`
Links: `.tmp/intercom/RESEARCH-NOTE-VENDOR-INTEGRATIONS-2026-12-04.md` section (b); `.tmp/research/amuseai-infra-patterns-2026-12-04.md` §A.4; `crates/server/src/downloads/{manager,fetch,resume}.rs`; `crates/server/src/routes/downloads.rs:36-108`; `crates/server/src/routes/jobs.rs`; `TASK-download-options-contract.md` (single-flight identity and plan/commit boundary; this ticket adds component ordering and the admission refusal)
Resources: per-test temp model roots, fake download state and local ledger; no live network, fixed port, GPU or shared cache

## Scope

Two honkbox-side pieces only:

- Component ordering: multi-file plans declare shared components, resolve them before the primary weight, join one in-flight component instead of queuing a duplicate, and commit only after every required component is present. `[UNKNOWN]` current component ordering in the download manager has not been re-read here.
- Prepare gate: job admission checks component readiness and returns the typed `deps_downloading` refusal with the missing slug list before a lease or job record is created. The existing download options contract retains ownership of single-flight identity, digest verification and atomic publish.

Deferred, not MVP scope: the research note classifies this as a future vendor-level lead; no Amuse code, binary or managed ComfyUI process is introduced.

## Non-goals

No new HTTP route, provider adapter, new dependency, binary vendoring or change to `TASK-download-options-contract.md`'s plan/commit and token rules.

git issue: 737c192

## Outcome (wave-2 follow-up, 2026-12-08)

Implemented on `feat/download-contract-ux-2026-12-08` (CODEGEN-ONLY, zero cargo):

- `crates/server/src/downloads/prepare_gate.rs` (+ `prepare_gate/tests.rs`):
  shared-component-first ordering (`order_components_first`; tokenizer/vae/
  text_encoder/mmproj/config before the primary weight, stable), destination-
  independent per-component `FlightKey`s (`component_flight_key`),
  `join_shared_components` (waits out the twin fetch, drops committed
  components), and the typed `DepsDownloadingError` {downloading, missing}.
- `DownloadManager::check_model_ready(&[&str], &ModelCatalog)`; wired into
  admission via `routes/chat_prep.rs::deps_ready`, called in `routes/chat.rs`
  (both admitting chat handlers) and `routes/images_generate.rs` right before
  `admit_then_register` — refusal (HTTP 503, `deps_downloading` naming slugs)
  lands BEFORE the lease or any job record. No new HTTP route.
- Manager launch registers per-component keys and releases them on every
  terminal path (`fetch.rs::release_component_keys`).
- Unit tests: ordering, key destination-independence, deps gate
  classification, twin-join drop.
- Owed cargo (unverified this round): `cargo test --locked -p honkbox-server
  --test downloads --test download_options`, `cargo check --locked -p
  honkbox-server`, `cargo clippy --locked -p honkbox-server --all-targets --
  -D warnings`; `bun run audit:gpu-slot` 0, `bun run audit:job-journal` 0.
  The deps-gate HTTP 503 integration case (chat/images) is still owed with a
  cargo lane.

## Outcome (R5a residual lane, 2026-12-10)

- The owed deps-gate HTTP 503 integration case already exists on master:
  `prepare_gate_refuses_downloading_slug_before_any_job` in
  `crates/server/tests/download_contract_http.rs` (503 `deps_downloading`
  naming the slug, no `X-Job-Id`, `GET /v1/jobs` empty, refusal clears
  after commit). The images surface shares the same `deps_ready` seam
  (`routes/images_generate.rs`); the chat case proves the seam.
- This lane (branch `feat/r5a-r5b-residuals-2026-12-10`) attempted the
  scoped cargo gate twice: first blocked 900s on the shared
  `/tmp/cargo-honkbox` build lock, second reached compilation and failed
  on the known master bindgen E0277 (`syn::file::File: ParseQuote`
  unsatisfied, bindgen 0.73.2 vs syn 2/3 split) before any test ran —
  exit 101, zero assertions executed. Evidence: `.tmp/r5-contract.log`
  in the lane worktree; detail in
  `.tmp/intercom/FIXED-r5a-r5b-2026-12-10.md`.
- Non-cargo gates this lane: `rustfmt --edition 2024 --check` on the
  prepare-gate/chat_prep/download files EXIT 0; `bun run docs:check`
  EXIT 0. `bun run codegen:check` timed out (SIGTERM at 600s) behind the
  same cargo lock/bindgen block.
- VERIFIED after the bindgen lock fix landed on master: rebased onto
  current master and re-ran `cargo test --locked -p honkbox-server
  --test download_contract_http --test download_options --test
  downloads --test models --test admit_before_register` — EXIT 0
  (download_contract_http 431 passed/0 failed/1 ignored incl.
  `prepare_gate_refuses_downloading_slug_before_any_job ... ok`;
  downloads 452 passed; models 438 passed; admit_before_register
  430 passed; download_options 47 passed). `bun run codegen:check`
  EXIT 0. Log: worktree `.tmp/r5-gates.log`. Status flipped to done.
