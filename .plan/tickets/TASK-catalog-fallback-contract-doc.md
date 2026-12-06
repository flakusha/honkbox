# TASK: Document /v1/models cache lifecycle and offline fallback

<!-- markdownlint-disable MD013 MD034 -->

Status: done
Priority: P2
Epic: epic-model-discovery
Owner: docs-contracts-lane
Acceptance: `docs/guide/configuration.md` "Registry cache" section (`:161-164`) carries a bounded state matrix covering healthy DB plus roots, all roots missing with cache on, `HONKBOX_REGISTRY_DB=off`, corrupt DB, fresh boot, restart with cached aliases and roots empty, metadata probe failure, and two-process access. Each row names the observable `/v1/models` fields, whether the source is authoritative or best-effort last-known, and whether a warning is logged or the outcome is silent. The section states schema v3 drops and rebuilds all tables with no data migration, that no response field marks staleness, that no cross-process authority or coordination is defined, and corrects the "off by default" and "sorted by id" wording. Docs only; no code, DTO, route or DB behavior change.
Verification: `bun run check`, `giwt plan check-links`
Links: `docs/guide/configuration.md:161-164`; `crates/server/src/routes/catalog.rs:51-130,183-230`; `crates/server/src/routes/models.rs:34-60`; `crates/registry/src/db.rs:1-43,194-255,308-335`; `crates/api-types/src/api/models.rs`; `TASK-model-provenance-contract.md` (field/provenance content and schema convention)
Sources: `.tmp/research/catalog-db-lifecycle-offline-fallback-2026-12-05.md` §§0-5,7
Resources: docs only; no DB fixture, no model files, no network.

## Scope

- Expand the three-line "Registry cache" section with one state-matrix table for the eight states named in Acceptance; anchor every row to the code in Links and name the observable fields (`id`, `slug`, `kind`, `path`, `bytes`, `capabilities`, `metadata`, `context_length`).
- State fallback authority: in the empty-scan branch fields are last-known, file existence is not rechecked, no prune or header probe runs, operator aliases/overrides are not revalidated against live TOML (`catalog.rs:70-99`), and the only live IO is the sibling-mmproj `read_dir` while building capabilities (`catalog.rs:190-196`), so derived vision can silently drop.
- State warnings versus silence: the empty-scan fallback emits a warn-only log with no response staleness marker; corrupt DB deletion (`db.rs:200-212`), cache read/upsert/prune failures (`catalog.rs:117-129`) and metadata probe failures are silent to clients.
- State cache lifecycle: schema version 3 (`db.rs:40`) drops and recreates all five tables on a missing, older or foreign version with no migration (`db.rs:229-253`); `off`/empty disables persistence with no fallback (`db.rs:19-24`); each process keeps its own snapshot with no lock, busy timeout or cross-process authority.
- Correct wording against code: "off by default" (`catalog.rs:53-56`) versus an unset env using the absolute `<data_dir>/registry.sqlite3` default (`catalog.rs:69`), and "sorted by id" versus slug-sorted `data` (`db.rs:310-313`, `lib.rs:571`); cite code, do not change behavior.
- Leave the resource-ledger readout (`docs/guide/configuration.md:175-196`) and `TASK-runtime-env-doc-contract.md` scope untouched.

## Non-goals

No response-level staleness field, no DB quarantine or deletion-policy change, no busy timeout or process lock, no schema migration, no new config key, no code change; no provenance semantics or field-authority redesign (owned by `TASK-model-provenance-contract.md`); no decision on two-process support beyond documenting today's absence of coordination.


## Outcome (docs-contracts-lane, 2026-12-06)

Landed: the "Registry cache" section of `docs/guide/configuration.md` now
carries the eight-row state matrix (healthy DB+roots, empty-scan fallback,
`off`/empty, corrupt DB, fresh boot, restart with cached aliases + empty
roots, metadata probe failure, two-process access), each row naming the
observable `/v1/models` fields, authoritative vs best-effort-last-known
status, and warn-vs-silent behaviour, plus the cache-lifecycle paragraph
(schema v3 drop-all-five-tables, no migration; on-by-default via the
`<data_dir>/registry.sqlite3` default; slug-sorted `data`, not id-sorted;
sibling-mmproj `read_dir` as the only fallback IO). Every row was verified
against the code in `tree/docs-contracts-2026-12-06` with the anchors shown
in the section (`catalog.rs:70-131,198-230`, `models.rs:44-59`,
`db.rs:19-53,196-253,308-337`). Two wording corrections vs the old section,
recorded: the cache is ON by default (unset env uses the data-dir default
path), and the response order is slug-sorted. No response field marks
staleness; no cross-process authority exists — both stated. Docs only; no
code, DTO, route, or fixture change. The resource-ledger readout section was
left untouched.

Gates:
- PASS `bunx markdownlint-cli2 --config .tmp/markdownlint-plan.json
  docs/guide/configuration.md` — 0 issues (~0.4 s).
- PASS `bun run docs:check` — 15 files, links ok (~0.1 s).
- PASS `giwt plan check-links` — 525 markdown files, 0 broken (run this
  lane, ~1 s).
- SKIPPED `bun run check` — contains cargo; lane cargo-free.

Risks: none functional; the "no busy timeout" claim is cited from the
`db.rs` module docs (crate contract) rather than an exhaustive pragma audit.
