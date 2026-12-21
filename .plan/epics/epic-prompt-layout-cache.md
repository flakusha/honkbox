# EPIC: Prompt layout and prefix-cache experiments

Status: in progress
Priority: P2
Owner: honkbox-cache-layout
Research: `.tmp/research/prompt-structure-reordering-cache-research-2026-11-29.md`,
`.tmp/research/prompt-reordering-promotion-candidates-2026-11-29.md`

## Scope

Preserve message content parts and implement a deterministic, caller-declared
shadow transform for explicitly unordered blocks. Production reuse remains
default-off and blocked on measured prefix-cache benefit plus quality/safety
review.

## Ordered dependencies

1. `TASK-chat-content-part-preservation.md` (P2, done) retains ordered
   parts additively while keeping the existing `string | null` wire shape.
2. `TASK-llm-prefix-layout-diagnostics.md` (P2, done) measures rendered
   hashes, longest cached prefix, prefill tokens, and TTFT without changing
   serving behavior.
3. `TASK-prompt-layout-shadow-transform.md` (P2, done) validates and
   canonicalizes only caller-declared contiguous groups; it serves nothing and
   writes no cache.
4. `FEAT-prompt-layout-opt-in-canary.md` (P3, blocked) requires shadow evidence,
   `TASK-llm-prefix-kv-reuse.md`, verified identity, explicit scope, and
   preregistered quality/latency thresholds.

## Tickets

- `TASK-chat-content-part-preservation.md` — done: additive ordered-part retention.
- `TASK-llm-prefix-layout-diagnostics.md` — done: bounded layout/TTFT diagnostics.
- `TASK-prompt-layout-shadow-transform.md` — done: validated deterministic shadow
  ordering with original-order fallback.
- `FEAT-prompt-layout-opt-in-canary.md` — blocked: isolated opt-in serving canary after
  evidence gates pass.

## Existing connections

- `TASK-llm-prompt-cache.md` is done bounded per-slug control/metrics only; it is
  not evidence of cross-request reuse.
- `TASK-inference-cache-correctness.md` owns verified model/tokenizer/template/
  projector identity and same-path replacement safety.
- `TASK-llm-prefix-kv-reuse.md` owns real cross-request prefix-state reuse.
- `TASK-generation-replay-endpoint.md` remains separate; no complete-response
  replay is added here.
- `TASK-resource-ledger-bounded-queue.md` keeps admission FIFO/bounds unchanged.

## Acceptance

Original parts and image attachments survive mapping; invalid or ambiguous
layouts fall back without side effects; policy/tool/turn-boundary blocks keep
order; transform output is deterministic and auditable; no transformed response
or cache entry ships before the canary gates pass.

## Verification

Run `cargo test --locked -p honkbox-api-types --lib chat_content`, the focused
server layout tests, `bun run codegen:check`, and `bun run lint:rs`. Structural
tests use no model, GPU, network, or shared cache.

## Non-goals

Automatic semantic reordering; system/developer/tool sorting; cross-tenant or
unscoped reuse; approximate output presented as exact; production transform
before shadow quality/safety evidence; admission-policy changes.

git issue: 36c74c8

## Verified (ompwave-d epic-rows, 2026-12-20 — base master f138a773dab54b47065c571e2f35a2e1df316bb0)

- docs reconciliation from ticket-header reads; no gates run.
- 4 child rows/lines updated to state each named ticket's actual `Status:` header (e.g. `— done:`, `— in progress:`, `— blocked:`, `— not started:`); row text otherwise verbatim.
- Every status taken from the ticket file's `Status:` header read in this worktree (`.plan/tickets/`); no ticket file, epic Status line, box, or priority was changed.
- No index regeneration (`plan:index`/`giwt sync`/`git issue` not run); generated `.plan` artifacts untouched.
