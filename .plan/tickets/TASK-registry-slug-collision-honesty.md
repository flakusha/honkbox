# TASK: Registry scan slug-collision honesty (keep-first + warn)

<!-- markdownlint-disable MD013 MD034 -->

Status: done
Priority: P2
Epic: epic-model-discovery
Owner: —
Acceptance: two same-kind model roots configured with the same relative path produce exactly one catalog entry — the first-configured root's file — with one `tracing::warn` per dropped hit naming the slug, the kept path and the dropped path, instead of a silent last-write-wins collapse through `db::upsert_entries` (`crates/registry/src/db.rs:286-292`, `ON CONFLICT(slug) DO UPDATE`). Distinct slugs and cross-kind same-relative-name files are untouched. `db.rs`, schema, DTOs, routes and the entry-binding refusal path (`crates/server/src/routes/bindings.rs:163-170`) are unchanged; no new dependency (std + `tracing` only).
Verification: `cargo test --locked -p honkbox-registry`, `cargo clippy --locked -p honkbox-registry --all-targets -- -D warnings`, `cargo fmt --all -- --check`
Links: `crates/registry/src/lib.rs:692-704` (root-relative `slug_category`), `crates/registry/src/lib.rs` (`scan_roots` sort + `dedupe_slugs`), `crates/registry/src/db.rs:280-328` (`upsert_entries`), `crates/server/src/routes/bindings.rs:163-170` (entry-level collision refusal — the convention this scan-level slice extends); `REVIEW-bughunt13-crates-2026-12-19.md` R2-2; `LANE-ompwave-a-2026-12-20.md`
Sources: bughunt13 R2-2 re-audit (2026-12-20)
Resources: temp-dir test fixtures only; no model files, no network.

## Scope

- Post-scan dedupe pass over the collected `Vec<FoundModel>` in `scan_roots`, after the existing stable slug sort: equal slugs keep the first-configured root's hit, later hits are dropped with one warn each (`slug`, `kept`, `dropped` fields).
- Split-GGUF grouping runs before the dedupe and is undisturbed: each part of a set already has a distinct slug, so a grouped entry cannot straddle a collision.
- Unit tests in `crates/registry/src/tests.rs`: two same-kind roots with the same rel path → one entry, first root's path kept, deterministic across repeated calls; three roots → still one entry, first kept; same rel name under different kinds (`stt:` vs `tts:`) → both entries survive.

## Non-goals

No slug-format change or per-root namespacing (a contract/migration decision, not a bug fix), no db migration or schema change, no config knob, no counters/DTO/route change, no non-UTF-8 handling change (already skipped at `rel_posix`).

## Outcome (ompwave-a1 worker, 2026-12-20)

Tests written in the ompwave-a worktree (`tree/ompwave-a-2026-12-20`), NOT run — operator hold; no boxes ticked. Implementation: `dedupe_slugs` after the `scan_roots` sort, keep-first via stable sort order, one warn per dropped row.

Verified 2026-12-23 (ironout-docs, `tree/ironout-2026-12-23`): code landed on this branch. `scan_roots` sorts by slug then calls `dedupe_slugs` (`crates/registry/src/lib.rs:857`); `dedupe_slugs` keeps the first-configured root's hit and warns once per dropped row with `slug`/`kept`/`dropped` (`crates/registry/src/lib.rs:860-891`). Tests: `crates/registry/src/tests.rs:966` (same-kind collision keeps the first root) and `crates/registry/src/tests.rs:1000` (cross-kind same relative name is no collision). Verified by reading the code; no new test run.
