# TASK: Admit-then-register invariant

Status: done (2026-11-29; verification ran green in-lane: 273/273/278 passed across `admit_before_register` / `queue` / `salvo_middleware` on `--no-default-features`, commits through `c568e637`)
Priority: P1
Epic: epic-capabilities-contract
Owner: unassigned
Acceptance: ordering-invariant lint/test enforces admit-before-register on GPU-slot routes
Verification: `cargo test --locked -p honkbox-server --test admit_before_register`
Links: `.tmp/research/determinism-extended-fields-2026-11-25.md`, `TASK-queue-introspection.md`, `crates/server/src/jobs.rs`
Resources: per-test tmp dirs; port 0; no shared state

## Change

- Enforce admit-before-register ordering on GPU-slot routes via a lint/test: a lease must be held before a registry entry is created, closing the queued-vs-running overlap window.
- Cover the routes known to register before admitting today [RESOLVED 2026-11-29: the code read found every route already ordered through the shared `admit_then_register` seam (`routes/chat_prep.rs:179`); the guard test now pins it].

## Acceptance criteria

- [x] A test fails if any GPU-slot route registers before admitting. — `tests/admit_before_register.rs::no_route_registers_before_admission` walks `crates/server/src/**` and fails on any raw `.register(` outside the seam's owned files (self-test `scanner_flags_raw_register_and_spares_the_seam` pins both directions). [RAN 2026-11-29: `cargo test --locked -p honkbox-server --no-default-features --test admit_before_register -- --test-threads=1` — 273 passed, 0 failed]
- [x] `GET /v1/jobs` and `GET /v1/queue` agree after the fix with no transient overlap. — `tests/admit_before_register.rs::jobs_and_queue_readouts_agree_while_a_request_waits` (Salvo in-process harness): while one chat parks on the slot and a second waits in the admission queue, `/v1/jobs` shows exactly one entry, `/v1/queue` lists the same id with `state == "running"` and `queued == 1`; after release both readouts drain to empty. [RAN 2026-11-29: same command — 273 passed including this test; companion gates `--test queue` 273 passed and `--test salvo_middleware` 278 passed, 0 failed in all three]
- [x] Scope stays one invariant seam; no scheduler policy changes. — only the guard test plus a stale doc-paragraph fix in `routes/queue.rs` (it named four routes that had already migrated to the seam).

Neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license.

git issue: 15e1605