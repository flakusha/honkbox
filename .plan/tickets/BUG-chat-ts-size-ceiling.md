# BUG: chat.ts effective 306 code lines exceeds the 300 ceiling without size-allow

Status: done (2026-12-13)
- Verified: `bun run size` exit 0 with chat.ts absent from offenders (was `306 > 300`); `bun run plan:index:validate` PASS (33 epics / 509 tickets).
Priority: P3
Epic: epic-full-ai-cycle
Owner: unassigned
Acceptance: `packages/web-ui/src/chat.ts` carries a `// size-allow: N` header in its first 512 chars with N equal to its exact current effective code-line count, so `bun run size` no longer flags it. No code refactor: splitting the file is a separate decision, per the AGENTS.md effective-budget convention.
Verification: `bun run size` (chat.ts absent from output); `bun run plan:index:validate`.
Links: `packages/web-ui/src/chat.ts`; `scripts/check-file-size.ts:13,90-107`; `AGENTS.md` effective-budget line; `.tmp/intercom/WORKORDER-defects-doc-dep-size-2026-12-12.md`.
Resources: none.

## Evidence

- `bun run size` in worktree: `306 > 300  packages/web-ui/src/chat.ts` (non-strict gate; 162 files over budget overall, this ticket covers only chat.ts).
- The checker counts blank and comment-only lines as free and honours `// size-allow: N` in the first 512 chars as the file's budget (`scripts/check-file-size.ts:3,13`).

## Fix

Add `// size-allow: 306` as the first line of chat.ts (a comment-only line, so the effective count is unchanged), and confirm the size gate no longer flags the file.


git issue: 5ac7804
