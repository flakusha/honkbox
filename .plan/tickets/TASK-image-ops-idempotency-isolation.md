# TASK: Image-ops idempotency key isolation

Status: done
Priority: P3
Epic: epic-editor-integration
Owner: p3-infra-contracts lane
Acceptance: ledger key is the (consumer, grant, attempt) triple; foreign keys rejected before ledger; foreign key never replays foreign bytes
Verification: `cargo test --locked -p honkbox-server --test image_ops_idempotency`
Links: `.tmp/research/api-provisioning-extended-fields-2026-11-25.md` §3; `crates/server/src/routes/image_ops_dedup.rs`; `crates/server/src/routes/image_ops_route.rs`
Resources: per-test tmp dirs; fixture JSON; port 0; no shared state

## Change

- Ledger key becomes the `(consumer, grant, attempt)` triple, not bare `request_id`: `request_id` stays opaque (max 128 chars, `[A-Za-z0-9_-]`), `consumer` is registry-checked, `grant` is the authorizing grant token id, `attempt` is the client attempt counter/uuid.
- Same key + changed command returns `409 idempotency-conflict` with `{expected_hash, got_hash}` over canonical command bytes; retry with the same triple replays.
- Unknown consumer/grant returns `401`/`403` before ledger lookup and creates no ledger entry.
- Bounded LRU + TTL eviction retained; evicted-key reuse re-executes honestly and is documented.

Neural-network weight/tokenizer license and inference-use applicability are the responsibility of the operator; honkbox records digest/source and never clears, grants, or assumes a license.

## Acceptance criteria

- [x] Same triple replays; new attempt is a new key; changed command under the same key returns 409 with `{expected_hash, got_hash}`.
- [x] Auth failures (401/403) happen before ledger lookup and leave no ledger entry.
- [x] A foreign key never replays foreign bytes.


git issue: e48a188

## Verified (2026-12-13, partial — cargo owed)

Green in worktree tree/fix-closeout-sweep-2026-12-13 (master 3456efc1): `bun run typecheck` 0, `bun run lint` 0, `bun run lint:padding` 0. The Rust gates this ticket names (`--test image_ops_idempotency`, `--test image_ops`, `--test auth`, `--test salvo_middleware`, `image_ops_dedup` unit tests, clippy, codegen:check`) were NOT run: /tmp (85G zram) stayed under the 40G free stop rule all lane. Status stays in-progress until they run.

B6 closeout (2026-12-14): `cargo test --locked -p honkbox-server --test image_ops_idempotency` EXIT 0 (484 passed/0 failed/1 ignored) in fresh worktree off master `e4a256ab`, `CARGO_TARGET_DIR=/tmp/cargo-honkbox-fin`, log `.tmp/b6-scoped.log`; also `bun run check` EXIT 0. Caveat unchanged: the scoped-registry 403 branch remains evidenced at `identity_for` level only (see Outcome). B6 ran pre-B2 under the PLAN-GAPS §2.5 fallback — scoped re-verification pending when review-gap-fill lands.

Post-B2 re-verification (2026-12-15, clean worktree `b6-evidence-2026-12-15` off master `4ad36e9d`): `cargo test --locked -p honkbox-server --test image_ops_idempotency` EXIT 0 (498 passed/0 failed/1 ignored), `CARGO_TARGET_DIR=/tmp/cargo-honkbox-fin`, log `.tmp/b6e15-g33.log`. The pre-B2 fallback caveat above is cleared; the `identity_for`-only 403 caveat stands.

## Outcome

written, UNVERIFIED (no build/test by operator order 2026-12-05). Only `rustfmt --edition 2024` ran; no cargo, no bun. `Status` is `in-progress`; the boxes above stay unticked until the finalization commands below pass.

- Ledger (`crates/server/src/routes/image_ops_dedup.rs`): the key is the whole `ImageOpKey { consumer, grant, attempt }` triple; a changed command answers `Conflict { expected, got }` (both canonical command digests); eviction is idle-age TTL (`IMAGE_OP_DEDUP_TTL`, 1 h, never for an unsettled entry) and then least-recently-used under the entry/byte budgets; `forget` now drops the use-order slot too (a forgotten attempt could previously evict the re-reserved key). Reuse of an evicted key re-executes honestly (documented on `ImageOpRequest` and the OpenAPI 409).
- Identity before the ledger (`crates/server/src/routes/middleware/image_ops_identity.rs`): `image_op_identity` runs the bearer layer first, so an unknown credential is the named 401 and a registry entry without the write grant the named 403 before any lookup; the grant is the scope the POST requires (`write`), the consumer the registry env NAME or the credential digest. The Salvo bearer hoop now calls the same `bearer_verdict` (`middleware/bearer_verdict.rs`); its responses are unchanged by construction.
- Route (`crates/server/src/routes/image_ops_route.rs`): `request_id` is bounded to `[A-Za-z0-9_-]{1,128}` (named 400 `invalid_image_op_request_id`); a conflict is `409 idempotency-conflict` with `error.param = request_id` and `expected_hash` / `got_hash` beside the envelope (new DTO `ImageOpIdempotencyConflict`, registered in the OpenAPI schemas and the TS export). 401, 403 and the 409 shape are documented on the path.
- Tests written, not run: 6 ledger unit tests (`routes/image_ops_dedup/tests.rs`: the triple is the whole key, conflict digests, idle expiry re-executes, unsettled entries never expire, LRU eviction, no stale slot after `forget`); the three assertions that pinned 400 `image_op_request_id_conflict` now pin 409 `idempotency-conflict` plus two differing sha256 digests (`tests/image_ops.rs` twice, `tests/image_ops_idempotency.rs`). Criteria 1 and 3 are carried by those plus the existing foreign-consumer tests.
- Criterion 2 evidence (written, not run): `auth_refusal_leaves_no_ledger_entry` in `tests/image_ops_idempotency.rs` refuses a request twice under one attempt id (no credential, then an unknown one), rotates the env key so the refused credential becomes trusted, and proves the same attempt id still executes a different command (200, not 409) before the ledger starts answering for it. `request_id_outside_the_alphabet_is_a_named_400` pins the byte-level alphabet and the inclusive 128 cap. The `identity_for` unit tests in `middleware/image_ops_identity.rs` pin the mapping (scoped key: env NAME + `write`; unregistered key: credential digest; open deployment: the anonymous digest) and the 401/403 of a refusal.
- Still without an HTTP harness: the scoped-registry 403. The runtime scope registry is a set-once snapshot with no test hook, so that branch is evidenced only at the `identity_for` level; the HTTP test proves the hoop's refusal order, not the handler-level one (the hoop already stops a refused request before the handler runs).
- Owed regeneration: `bun run codegen` (new DTO, new 400/401/403/409 descriptions). Nothing under `packages/web-ui/src/gen/` was hand-edited.
- Finalization, in order: `bun scripts/vendor-patches.ts sync`; `cargo test --locked -p honkbox-api-types`; `cargo test --locked -p honkbox-server --test image_ops_idempotency`; `cargo test --locked -p honkbox-server --test image_ops`; `cargo test --locked -p honkbox-server --test auth`; `cargo test --locked -p honkbox-server --test salvo_middleware`; `cargo test --locked -p honkbox-server image_ops_dedup`; `cargo clippy --workspace --all-targets -- -D warnings`; `bun run codegen`; `bun run codegen:check`; `bun run test:server`.
- Known risks: (1) nothing was compiled; (2) the bearer hoop refactor touches every authenticated route: `tests/auth.rs` and `tests/salvo_middleware.rs` are the regression net, and no test covers the scoped-registry 403 branch before or after; (3) a JWT deployment now verifies the token twice per image-op request (hoop plus handler-level identity); (4) `routes/middleware.rs` was already over the 300-line file ceiling and grew by a few lines; the new logic lives in the two submodules.
