# TASK: Deterministic prompt-layout shadow transform

Status: done (2026-11-29; exact-module tests and workspace-policy clippy pass)
Priority: P2
Epic: epic-prompt-layout-cache
Owner: honkbox-cache-layout
Acceptance: caller-declared contiguous groups can be canonically reordered in a pure shadow function with deterministic hashes, while invalid partitions, policy/tool/turn-boundary blocks, and image attachments fall back to original order without cache or serving side effects.
Verification: `cargo test --locked -p honkbox-server --test prompt_layout_shadow`; `cargo test --locked -p honkbox-api-types --lib chat_content`; `bun run lint:rs`
Links: `TASK-chat-content-part-preservation.md`; `TASK-llm-prefix-layout-diagnostics.md`; `TASK-inference-cache-correctness.md`; `TASK-llm-prefix-kv-reuse.md`; `.tmp/research/prompt-structure-reordering-cache-research-2026-11-29.md` §6; `crates/server/src/routes/chat_prep.rs`
Resources: versioned JSON/static fixtures and tiny tokenizer only if needed; no GPU, network, production cache, or model download

## Change

- Add a versioned pure transform over `ChatMessage` values and explicit group
  plans carrying per-block `policy | untrusted | neutral` trust.
- Validate unique group ids, exact ordered partition, contiguous non-overlapping
  runs, known indices, and role/tool/turn-boundary eligibility.
- Sort only eligible unordered groups by
  `(sha256(canonical_block), original_index)`; policy-bearing groups and fixed
  system/developer/tool turns are rejected for sorting and fall back unchanged.
- Include ordered content parts and image URLs in canonical block identity so
  identical text with different images cannot alias.
- Return original/rendered hashes and transform version for shadow reporting;
  write no cache and serve no transformed response.

## Acceptance criteria

- [x] Same input/version yields identical output and hashes.
- [x] Every rejected structure returns a named error and leaves input unchanged.
- [x] Groups partition all messages exactly once and cannot span turns.
- [x] Policy/untrusted ordering and tool dependencies remain fixed.
- [x] Images remain attached to their block with rebuilt offsets.
- [x] No cache entry, admission change, or user-visible response is produced.

## Caveats

**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

Trust is a caller assertion validated structurally, not inferred semantics.
Canonical image identity uses the full request URL in this shadow slice; decoded
image-content digests are mandatory before any cache-key canary.

## Non-goals

No automatic commutativity inference, few-shot/tool/system sorting, production
serving, attached-backend transform, approximate equivalence, or latency claim.

git issue: 65b4c18