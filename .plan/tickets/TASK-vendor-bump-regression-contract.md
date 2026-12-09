# TASK: Vendor bump regression contract doc (ledger + checklist)

Status: done
Priority: P2
Epic: epic-llm-landscape-2026h2
Owner: unassigned
Acceptance: `docs/guide/vendor-patch-stack.md` exists with the applied-patch ledger at the current pin (19 declared entries), the ordered bump regression checklist naming the real gates, and the incident classes linked to their `.tmp/intercom/` evidence; no bump performed.
Verification: `bun run docs:check` exit 0; `bun scripts/vendor-patches.ts sync --dry-run` exit 0 in a converged worktree; `git diff --check` clean; `plan:index`/`plan:index:check`/`plan:index:validate` exit 0.
Links: `docs/guide/vendor-patch-stack.md`; `.plan/tickets/TASK-llm-landscape-vendor-bump-survey.md` (executes this checklist for the next llama.cpp bump); `.tmp/research/vendor-applied-state-bump-contract-2026-12-05.md` (2026-12-05 audit this ledger extends); `.tmp/research/next-items-refresh-2026-12-08.md` item 6.
Resources: doc-only; no vendor/ fetch, no rev bump, no patch edit, no cargo.

## Change

- Added the vendor patch-stack guide page and linked it from `docs/README.md`.
- No product, manifest, patch-stack or generated-file change.

## Non-goals

No rev bump; no bump cadence/ownership decision (still open, see the research note open questions).
