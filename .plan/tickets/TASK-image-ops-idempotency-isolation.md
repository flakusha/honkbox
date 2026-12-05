# TASK: Image-ops idempotency key isolation

Status: in-progress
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

- [ ] Same triple replays; new attempt is a new key; changed command under the same key returns 409 with `{expected_hash, got_hash}`.
- [ ] Auth failures (401/403) happen before ledger lookup and leave no ledger entry.
- [ ] A foreign key never replays foreign bytes.


git issue: e48a188

## Outcome

written, UNVERIFIED (no build/test by operator order 2026-12-05). Only `rustfmt --edition 2024` ran; no cargo, no bun. `Status` is `in-progress`; the boxes above stay unticked until the finalization commands below pass.

- Ledger (`crates/server/src/routes/image_ops_dedup.rs`): the key is the whole `ImageOpKey { consumer, grant, attempt }` triple; a changed command answers `Conflict { expected, got }` (both canonical command digests); eviction is idle-age TTL (`IMAGE_OP_DEDUP_TTL`, 1 h, never for an unsettled entry) and then least-recently-used under the entry/byte budgets; `forget` now drops the use-order slot too (a forgotten attempt could previously evict the re-reserved key). Reuse of an evicted key re-executes honestly (documented on `ImageOpRequest` and the OpenAPI 409).
- Identity before the ledger (`crates/server/src/routes/middleware/image_ops_identity.rs`): `image_op_identity` runs the bearer layer first, so an unknown credential is the named 401 and a registry entry without the write grant the named 403 before any lookup; the grant is the scope the POST requires (`write`), the consumer the registry env NAME or the credential digest. The Salvo bearer hoop now calls the same `bearer_verdict` (`middleware/bearer_verdict.rs`); its responses are unchanged by construction.
- Route (`crates/server/src/routes/image_ops_route.rs`): `request_id` is bounded to `[A-Za-z0-9_-]{1,128}` (named 400 `invalid_image_op_request_id`); a conflict is `409 idempotency-conflict` with `error.param = request_id` and `expected_hash` / `got_hash` beside the envelope (new DTO `ImageOpIdempotencyConflict`, registered in the OpenAPI schemas and the TS export). 401, 403 and the 409 shape are documented on the path.
- Tests written, not run: 6 ledger unit tests (`routes/image_ops_dedup/tests.rs`: the triple is the whole key, conflict digests, idle expiry re-executes, unsettled entries never expire, LRU eviction, no stale slot after `forget`); the three assertions that pinned 400 `image_op_request_id_conflict` now pin 409 `idempotency-conflict` plus two differing sha256 digests (`tests/image_ops.rs` twice, `tests/image_ops_idempotency.rs`). Criteria 1 and 3 are carried by those plus the existing foreign-consumer tests.
- Acceptance criterion 2 is implemented but NOT evidenced: no HTTP test proves that a 401 leaves no ledger entry, no test covers the request_id charset 400 or the `identity_for` mapping, and the 403 path has no HTTP harness at all (the runtime scope registry is a set-once snapshot with no test hook). The session budget stopped the lane here; do not tick criterion 2 until those tests are written and green.
- Owed regeneration: `bun run codegen` (new DTO, new 400/401/403/409 descriptions). Nothing under `packages/web-ui/src/gen/` was hand-edited.
- Finalization, in order: `bun scripts/vendor-patches.ts sync`; `cargo test --locked -p honkbox-api-types`; `cargo test --locked -p honkbox-server --test image_ops_idempotency`; `cargo test --locked -p honkbox-server --test image_ops`; `cargo test --locked -p honkbox-server --test auth`; `cargo test --locked -p honkbox-server --test salvo_middleware`; `cargo test --locked -p honkbox-server image_ops_dedup`; `cargo clippy --workspace --all-targets -- -D warnings`; `bun run codegen`; `bun run codegen:check`; `bun run test:server`.
- Known risks: (1) nothing was compiled; (2) the bearer hoop refactor touches every authenticated route: `tests/auth.rs` and `tests/salvo_middleware.rs` are the regression net, and no test covers the scoped-registry 403 branch before or after; (3) a JWT deployment now verifies the token twice per image-op request (hoop plus handler-level identity); (4) `routes/middleware.rs` was already over the 300-line file ceiling and grew by a few lines; the new logic lives in the two submodules.
