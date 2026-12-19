# TASK: Make plan indexes regenerate from honkbox sources

Status: done
Priority: P2
Epic: epic-docs-tooling
Owner: surfaces-lane
Acceptance: one documented command set regenerates `.plan/epics-index.md`, `.plan/feature-matrix.md`, `.plan/interconnect.md`, and `.plan/code-map.json` from the current 24 epics and ticket headers with correct statuses, epic bindings, counts, and `crates/` source paths; no generated file is hand-edited.
Verification: `giwt plan gen-docs --check`, `giwt plan code-map --check`, `giwt plan links --check`, `giwt plan check-links`, `giwt plan validate --gates format,linkage,naming,spdx,status-vocab,epics-doc,matrix,code-map,links,interconnect`
Links: `.plan/README.md`, `.plan/epics-index.md`, `.plan/feature-matrix.md`, `.plan/interconnect.md`, `.plan/code-map.json`, `.tmp/research/plan-research-promotion-index-2026-11-25.md`
Resources: read-only plan fixtures in per-test temp dirs; no shared index, cache, git issue, or worktree state

## Observed drift (2026-11-25)

- `.plan/epics/` contains 24 epics; `.plan/epics-index.md` reports 23, omits `epic-salvo-migration.md`, and `giwt plan gen-docs --check` reports it stale.
- `.plan/tickets/` contains 193 ticket files; `.plan/feature-matrix.md` reports 201 stale records and `.plan/interconnect.md` reports 178 tickets/23 epics. The matrix freshness gate passes only because it validates the existing artifact shape, not these counts.
- `.plan/code-map.json` and `.plan/interconnect.md` use `src/...` keys, while this repository implements code under `crates/<crate>/src/...`; `giwt plan code-map --check` and `giwt plan links --check` report both artifacts stale.
- Installed `giwt plan` has no `matrix` subcommand. Its format gate expects bold frontmatter/required sections that honkbox tickets do not use (1,290 format errors), and its default status vocabulary does not include the repository's documented `proposed`/`done` values.
- `giwt plan check-links` passes 220 Markdown files. Link validity is not the current defect.

## Change

- Decide whether to adapt giwt configuration/header parsing or use a small honkbox-owned generator. Reuse the existing index schema where possible; do not add a second plan database.
- Parse the repository's actual plain `Status:`, `Priority:`, `Epic:`, `Owner:`, `Acceptance:`, `Verification:`, `Links:`, and `Resources:` headers. Preserve explanatory status suffixes while deriving a canonical status for aggregates.
- Derive code ownership from real repository paths, including `crates/`, `packages/`, `scripts/`, and `vendor_patches/`; never invent a root `src/` tree.
- Generate all four artifacts atomically from one input snapshot. A stale or partially written artifact fails the check instead of being silently accepted.
- Keep `.plan/README.md` as the human authority until the generator gate is green; document the exact command set and failure behavior there.

## Acceptance detail

- Counts match a direct file inventory: 24 epics and the current ticket-file count, with no epic counted as a ticket.
- A known done ticket and a known proposed epic appear in the correct aggregate columns; `epic-salvo-migration.md` appears once.
- `giwt plan code-map --find crates/server/src/swap.rs` (or the chosen equivalent) returns the tickets that actually own that path.
- Running either generator command twice produces byte-identical output; interrupting it leaves the previous complete artifact set intact.
- `giwt plan check-links` remains green and the scoped validation gates above pass without hand edits or `--force`.

## Non-goals

Adopting giwt worktrees, creating git issues, changing ticket status semantics, moving `.plan/` into another repository, or building a docs site.


git issue: a8eaf47

## Outcome

written, UNVERIFIED (no build/test by operator order).

- Decision recorded: chose a small honkbox-owned Bun generator (`scripts/plan-index.ts`, `scripts/plan-index-parse.ts`, `scripts/plan-index-render.ts`) over patching external `giwt` defaults, because `giwt plan code-map` only indexes root `src/` paths (returning no owners for `crates/server/src/swap.rs`), `giwt plan validate` expects bold frontmatter and a non-honkbox status vocabulary, and `giwt plan` has no `matrix` subcommand.
- Parses honkbox's plain headers (`Status:`, `Priority:`, `Epic:`, `Owner:`, `Acceptance:`, `Verification:`, `Links:`, `Resources:`, `Research:`), preserves raw explanatory status suffixes while deriving canonical status aggregates, separates `.plan/epics/epic-*.md` from `.plan/tickets/(TASK|FEAT|BUG)-*.md` (no epic counted as a ticket), derives code ownership from real repository paths (`crates/`, `packages/`, `scripts/`, `vendor_patches/`, `docs/`, `.githooks/`), and writes all seven gitignored artifacts (`.plan/epics-index.md`, `.plan/feature-matrix.md`, `.plan/interconnect.md`, `.plan/interconnect.json`, `.plan/code-map.json`, `.plan/tickets/index.json`, `.plan/tickets/index.json.stamp`) atomically (`.part.<pid>` + fsync + rename with rollback on staging failure) from a single input snapshot with byte-identical deterministic output.
- Wired `plan:index`, `plan:index:check`, `plan:index:validate`, `plan:code-map`, and `audit:plan-refs` in `package.json`, documented the exact command set and failure contract in `.plan/README.md`, and added disposable-fixture tests in `scripts/plan-index.test.ts`.
- Observed in this worktree: `giwt plan check-links` ran and exited 0 (no cargo invoked).
- Finalization commands owed: `bun test --isolate scripts/plan-index.test.ts`, `bun run plan:index`, `bun run plan:index:check`, `bun run plan:index:validate`, `bun run plan:code-map crates/server/src/swap.rs`, `giwt plan check-links`, `bun run audit:plan-refs`, `bun run format`, `bun run lint`, `bun run typecheck`.
- Known risks: generator and tests are UNRUN by operator order; `dprint` / `oxlint` / `tsc --noEmit` owed at finalization.

## Verified (2026-12-19)

Light-gate closeout in the dev checkout (no cargo, no commits; generated `.plan/` artifacts are gitignored and were regenerated freely).

| Command | Exit | Result |
| --- | ---: | --- |
| `bun test --isolate scripts/plan-index.test.ts` | 0 | 20 pass / 0 fail, 96 `expect()` calls, 4 files matched (5 tests / 24 assertions in this checkout's `scripts/plan-index.test.ts`, plus the same file in 3 `tree/*` worktrees) |
| `bun run plan:index` | 0 | `generated 7 plan artifacts (34 epics, 553 tickets, sha256=1168cb0ccff1)` |
| `bun run plan:index:check` | 0 | `ok: 7 plan artifacts fresh (34 epics, 553 tickets)` |
| `bun run plan:index:validate` | 0 | `ok: validated 34 epics and 553 tickets` |
| `bun run docs:check` | 0 | `docs:check: 31 files, links ok` |
| `bun run plan:code-map crates/server/src/swap.rs` | 0 | 7 owning tickets, `epics: []` |
| `giwt plan check-links` | 0 | `OK - 621 markdown file(s), 0 source file(s); all internal links and comment citations resolve` |
| `bun run audit:plan-refs` | 0 | `plan_md_files=591 repo_refs_checked=2803`; `all intra-repo plan references resolve` (advisory counters only) |
| second `bun run plan:index` then `sha256sum -c` on all 7 artifacts | 0 | all 7 artifacts `OK` (byte-identical re-run) |

Direct file inventory: `.plan/epics/epic-*.md` = 34; `.plan/tickets/(TASK|FEAT|BUG)-*.md` = 553 (all 553 ticket `.md` files match).

### Acceptance verdicts

- [x] **Counts match a direct file inventory: current epics and ticket count, with no epic counted as a ticket.** Proven: direct inventory 34 epics / 553 tickets matches `plan:index:validate` (`validated 34 epics and 553 tickets`) and `.plan/epics-index.md:5` (`Total epics: 34 | Total tickets: 553`). The "24 epics" figure in the 2026-11-25 header/acceptance text is historical (the observed-drift block itself says 24 epics at that date); current inventory is 34 epics. Separate directory filters: `scripts/plan-index-parse.ts:163-173` (epics from `.plan/epics/epic-*.md`; tickets from `.plan/tickets/(TASK|FEAT|BUG)-*.md`), mapped at `scripts/plan-index-parse.ts:175-224`.
- [x] **A known done ticket and a known proposed epic appear in the correct aggregate columns; `epic-salvo-migration.md` appears once.** Proven: `TASK-salvo-migration-decision.md` is `done` in `.plan/feature-matrix.md:487` (raw `done`); proposed epic `epic-llm-training.md` is `proposed` in `.plan/epics-index.md:27`; summary `.plan/feature-matrix.md:9` shows Epics total 34 with 6 proposed (6 proposed epics in `.plan/epics-index.md`); `epic-salvo-migration` occurs once in `.plan/epics-index.md` (row `.plan/epics-index.md:37`). Fixture test asserts unique appearance (`scripts/plan-index.test.ts:88`) and suffix-preserving canonical status (`scripts/plan-index-parse.ts:66-74`).
- [x] **`giwt plan code-map --find crates/server/src/swap.rs` (or the chosen equivalent) returns the tickets that actually own that path.** Proven by the chosen equivalent `bun run plan:code-map crates/server/src/swap.rs` exit 0, returning `FEAT-residency-control-plane`, `TASK-embed-cache-parity`, `TASK-inference-cache-correctness`, `TASK-llm-keepalive-knob`, `TASK-llm-prompt-cache`, `TASK-plan-index-generator`, `TASK-swap-byte-awareness`. Wiring: `package.json:83`, lookup `scripts/plan-index-render.ts:224-236`; unknown-path exit 1 covered at `scripts/plan-index.test.ts:128-138`.
- [x] **Running either generator command twice produces byte-identical output; interrupting it leaves the previous complete artifact set intact.** Proven: second `bun run plan:index` followed by `sha256sum -c` over the 7 artifacts exited 0 (all OK); tests `scripts/plan-index.test.ts:107-126` (repeat byte-identical + stale/content mismatch fails `--check`) and `scripts/plan-index.test.ts:140-156` (interrupted staging leaves previous complete set intact and `--check` still passes). Implementation: `.part.<pid>` + `fsyncSync` + `renameSync` with temp cleanup on staging failure (`scripts/plan-index-render.ts:257-297`).
- [x] **`giwt plan check-links` remains green and the scoped validation gates pass without hand edits or `--force`.** Proven: `giwt plan check-links` exit 0 (621 markdown files), `bun run plan:index:check` exit 0, `bun run plan:index:validate` exit 0, `bun run docs:check` exit 0, `bun run audit:plan-refs` exit 0; no `--force` used; no generated file hand-edited (byte comparison in `scripts/plan-index-render.ts:238-255` passed on the regenerated set). Premise note: the `Verification:` line's legacy `giwt plan gen-docs/code-map/links/validate` commands were deliberately superseded by the honkbox-owned generator (Outcome decision line above; `package.json:80-83`; documented in `.plan/README.md:27-32,79-82`), because `giwt plan` indexes only root `src/` and rejects honkbox's plain headers.

Status flipped to `done`: all acceptance boxes are proven by gates actually run above. `bun run format`, `bun run lint`, and `bun run typecheck` were not run in this light-gate closeout (out of assigned gate set; no acceptance box depends on them).
