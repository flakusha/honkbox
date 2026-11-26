# TASK: Preserve ordered chat content parts

Status: done (2026-11-29; API and exact-module tests pass; OpenAPI gate blocked by pre-existing server compile errors)
Priority: P2
Epic: epic-prompt-layout-cache
Owner: honkbox-cache-layout
Acceptance: ordered text/image content parts survive deserialization and worker mapping, flattened text and image offsets remain identical, and the existing serialized `string | null` shape plus generated TypeScript consumers stay compatible.
Verification: `cargo test --locked -p honkbox-api-types --lib chat_content`; `cargo test --locked -p honkbox-server --test chat_content_parts`; `bun run codegen:check`; `bun run lint:rs`
Links: `TASK-prompt-layout-shadow-transform.md`; `TASK-inference-cache-correctness.md`; `.tmp/research/prompt-structure-reordering-cache-research-2026-11-29.md`; `crates/api-types/src/lib.rs:489-657`; `crates/server/src/routes/chat_prep.rs:87-125`
Resources: pure unit/integration fixtures; no model, GPU, network, or shared cache

## Change

- Retain the original ordered `ContentPart` values in `ChatContent` through an
  additive request-side field/accessor; keep custom serialization unchanged.
- Centralize flattening so parsed arrays and reconstructed transforms rebuild
  text, `has_image`, and image offsets through one path.
- Preserve string, null/missing, empty array, duplicate text, mixed image/text,
  and image-only forms without echoing image payloads.
- Update existing struct literals/tests; do not reorder or transform messages.

## Acceptance criteria

- [x] Original part order/boundaries are observable after deserialization.
- [x] Existing string/null serialization remains byte-identical.
- [x] Media marker offsets match current behavior for every part sequence.
- [x] Tool-call-only/null content remains unchanged.
- [x] `bun run codegen:check` reports no generated drift.

## Caveats

**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

The retained parts are request-side only and must never serialize image URLs
back to clients. Additive internal state must not become a new wire contract by
accident.

## Non-goals

No block sorting, public layout API, message merge/split, semantic equivalence,
or cache behavior.

git issue: 678d2b2