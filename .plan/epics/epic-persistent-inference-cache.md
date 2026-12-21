# EPIC: Persistent inference cache and recovery

Status: in progress
Priority: P0
Owner: honkbox-cache-layout
Research: `.tmp/research/persistent-inference-cache-approach-2026-11-29.md`,
`.tmp/research/prompt-structure-reordering-cache-research-2026-11-29.md`

## Scope

Add private, bounded, content-addressed persistence for exact inference results
and resumable job state. Reuse the existing data directory, atomic bundle
conventions, and artifact store; do not create a second service or database.

## Ordered dependencies

1. `TASK-inference-cache-correctness.md` (P0, done) verifies
   weight/tokenizer/template/projector identity and same-path replacement safety.
   Model-backed cache lookups are unblocked; the gated job journal is on master.
2. `TASK-persistent-cache-store.md` (P0, done) supplies the private
   schema/checksum/TTL/quota/atomic-write foundation.
3. `TASK-ocr-persistent-result-cache.md` (P1, done) is the first
   end-to-end consumer because its source/engine/version/parameter key is
   already complete and does not depend on model-weight identity.
4. `TASK-durable-inference-job-journal.md` (P0, done) adds restart-safe
   stage recovery without promoting partial output.
5. `TASK-managed-llama-server-persistent-cache.md` (P1, done) is version
   probed before any engine-owned disk cache is enabled.

## Tickets

- `TASK-persistent-cache-store.md` — private atomic cache entries, integrity,
  TTL, entry/byte quotas, and deterministic GC.
- `TASK-ocr-persistent-result-cache.md` — restart-persistent exact OCR result
  reuse with fresh job bundles and no lease on a hit.
- `TASK-durable-inference-job-journal.md` — durable plan/stage journal and
  interrupted-job reconciliation.
- `TASK-managed-llama-server-persistent-cache.md` — bounded engine-native
  prompt-cache directory after deployed-version capability probing.

## Acceptance

Cache hits are scoped and content-verified; unknown identity misses; corruption,
partial writes, and orphan temporary files never become results; quotas include
payloads and metadata; public artifacts and job ids retain their existing
contracts; restart persistence is measured separately from warm-cache reuse.

## Verification

Run each ticket's narrow commands first, then `bun run lint:rs`,
`bun run codegen:check` when DTOs change, and `bun run test:server`. Use per-test
data dirs and no GPU/model downloads.

## Non-goals

Approximate sampler caches presented as exact hits; cross-tenant reuse; a second
cache database; persisting generated-token/sampler state before RNG, grammar,
and tool-parser recovery exist; changing public artifact or replay semantics.

## Verified (ompwave-c2 epic-refresh, 2026-12-20 — base master f138a773)

Docs reconciliation from code reads in the worktree; no gates run.
- `TASK-inference-cache-correctness.md:3` `Status: done` (final green runs
  recorded in its verification block, :135).
- `TASK-persistent-cache-store.md:3` and
  `TASK-managed-llama-server-persistent-cache.md:3` already said done; rows 2
  and 5 unchanged.
- `TASK-ocr-persistent-result-cache.md:3` `Status: done`; all six acceptance
  boxes ticked (:27-32); "None remaining" caveat at :90.
- `TASK-durable-inference-job-journal.md:3` `Status: done`; journal implemented
  (`crates/server/src/job_journal.rs`; `main.rs:16` mod decl, `main.rs:707-712`
  `resume_job_journal`, `main.rs:1057` `job_journal::reconcile`;
  `job_journal_stub.rs:3-6` points at the landed implementation), CI-gated by
  `audit:job-journal` (`.github/workflows/ci.yml:70`; gate commit `31db933d`).
- ALL five children are now done. Epic `Status:` deliberately NOT flipped to
  `done` per lane instruction (reported instead); status line left `in progress`.
- Left as-is: none — every row's truth was established by ticket/code reads.

git issue: 1c40638