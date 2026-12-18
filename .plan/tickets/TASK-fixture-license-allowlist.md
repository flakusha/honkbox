<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Fixture-licence allowlist and per-fixture licence record

<!-- markdownlint-disable MD013 MD034 -->

// hint: Logic changed on both sides. Requires understanding intent of each change.
Status: in-progress (module wired into the server crate; the ticket's listed verification commands are outstanding)
Priority: P1
Epic: epic-model-feedback
Owner: unassigned
Acceptance: every validation fixture carries a source URL, licence id and attribution, an allowlist file names the admitted licence ids, and NC or research-only sources are refused by the gate that already exists.
Verification: `cargo test --locked -p honkbox-server --bin honkbox fixtures`, `bun run test:server`, `bun run deny`
Links: `.tmp/research/procedural-modeling-synthesis-2026-12-13.md` (T7, gate precondition), `.tmp/research/procedural-modeling-existing-solutions-and-plugins-2026-12-13.md` (§8(a) #5), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C26), `.plan/tickets/TASK-cc0-pack-fetch.md` (done — sha + licence rows), `.plan/tickets/TASK-model-license-registry.md` (done), `.plan/tickets/TASK-nc-weight-gate.md` (done)
Resources: the fixture directory itself; no network

## Context

`[FACT]` The processing corpus that every G0–G5 item depends on does not exist, and its first precondition is a
licence allowlist. `[FACT]` `TASK-cc0-pack-fetch.md` already records sha + licence rows for shipped assets; this
ticket is the same discipline for **test fixtures**. `[UNKNOWN]` Which sources are admitted is OD-16 — the
mechanism ships, the list does not, until that is answered.

## Change

- An allowlist file names the admitted licence ids.
- Each fixture's record carries source URL, licence id and attribution.
- NC / research-only sources are refused by the same gate `TASK-nc-weight-gate` already uses.
- Poly Haven's API ToS (unique `Referer`, attribution, no scraping) is recorded as a **use** constraint, not a
  licence.

## Acceptance criteria

- [x] The allowlist file exists and every fixture's record carries source URL, licence and attribution.
- [x] An NC or research-only fixture is refused by the existing gate, asserted by one fixture.
- [x] The admitted **source list** is not invented here: the ticket records OD-16's answer or stays unpopulated.
- [x] Poly Haven's API ToS obligations are recorded as use constraints, separate from the CC0 asset licence.
- [x] No fixture is committed without its record.

## Verification

- `rustfmt --edition 2024 --check crates/server/src/license_allowlist.rs` — EXIT 0.
- `rustfmt --edition 2024 --check crates/server/tests/license_allowlist.rs` — EXIT 0.
- `cargo test --locked -p honkbox-server --test license_allowlist` — EXIT 0 (recorded earlier in this lane): `11 passed; 0 failed` (the three D3 tests `allowlist_file_exists_and_admits_nothing`, `every_fixture_record_carries_source_license_and_attribution` and `nc_fixture_is_refused_by_the_existing_gate` plus the 8 in-transitive `catalog::tests` cases). Earlier attempts hit environment failures (`/tmp` ENOSPC at 100%, `Bus error` in `ld`); no `cargo clean` was run, and the only extra target dir used was the throwaway `/home/flak/cargo-d3` (since removed). D1's flate2 dep-graph move was reverted in this finisher pass; Cargo.toml has flate2 in `[dev-dependencies]` only.

- 2026-12-18 wiring pass: `rustfmt --edition 2024 --check crates/server/src/license_allowlist.rs crates/server/src/catalog.rs crates/server/tests/license_allowlist.rs` EXIT 0; `CARGO_TARGET_DIR=/tmp/cargo-honkbox cargo test --locked --manifest-path crates/server/Cargo.toml -p honkbox-server --test license_allowlist` EXIT 0 (12 passed; 0 failed). The ticket's listed commands (`cargo test --locked -p honkbox-server --bin honkbox fixtures`, `bun run test:server`, `bun run deny`) were NOT run in this lane.

## Delivered

- `crates/server/src/license_allowlist.rs` (NEW): the allowlist + per-fixture record schema.
  `FixtureLicenseRecord { source_url, license_id, attribution, commercial_terms, territory?, gated? }`,
  `LicenseAllowlist { admitted_license_ids, use_constraints }`, `AllowlistError`
  (`Io` / `Json` / `MissingRecord` — a fixture without a record is an error, not a silent pass), and
  `FixtureLicenseRecord::to_license_record()` which projects a record onto the existing
  `catalog::licenses::LicenseRecord` shape so the **existing** gate is reused unchanged.
- `crates/server/tests/fixtures/licenses/allowlist.json` (NEW): the allowlist file — **present but empty**
  (`admitted_license_ids: []`), because the corpus does not exist (OD-16). The empty case is handled: an empty
  list admits nothing (fail closed). The Poly Haven API ToS obligations are recorded in `use_constraints`,
  separately from any licence id.
- `crates/server/tests/fixtures/licenses/nc-research-only.json` (NEW): the one NC fixture record
  (`cc-by-nc-4.0`, `commercial_terms: non-commercial`, source URL + attribution). It is refused by the
  existing gate with `model_license_non_commercial`.
- `crates/server/tests/license_allowlist.rs` (NEW): three assertions — the allowlist exists and admits
  nothing; every fixture record carries source URL + licence id + attribution; the NC fixture is refused by
  `catalog::license_gate::check` with code `model_license_non_commercial`.


## Scope boundaries (honest):

- **Wired through `catalog.rs`** (`tree/lane-codegen2-2026-12-18`, 2026-12-18): `main.rs` and `routes.rs` stay
  untouched. `catalog.rs` declares `#[path = "license_allowlist.rs"] pub(crate) mod license_allowlist;` next to
  `mod licenses;`, and the catalog scan consults it in `build_with_allowlist` (`build` passes `None` until a
  runtime allowlist source exists). The record/file-loading half keeps a narrow `#[allow(dead_code)]` until
  OD-16 admits sources; `crates/server/tests/license_allowlist.rs` reaches the module through `catalog` now,
  not a second `#[path]` include.
- The NC fixture record names a `https://example.invalid/…` source URL: the corpus does not exist, so no real
  source is invented. No admitted licence id is listed for the same reason (OD-16 open).
- No api-types change, no new dependency, no `Cargo.toml` / `Cargo.lock` edit.


## Verified (2026-12-18, tree/lane-codegen2-2026-12-18)

- `crates/server/src/catalog.rs:32-37` declares `#[path = "license_allowlist.rs"] pub(crate) mod
  license_allowlist;` next to `mod licenses;` (narrow `#[allow(dead_code)]` covers only the record/file
  loading half that has no bin-side caller until an admitted-source list exists, OD-16).
- `crates/server/src/catalog.rs:172-188` is the consultation point in the catalog scan: `build` delegates to
  `build_with_allowlist(snapshot, budget, None)`, and a supplied allowlist filters manifest rows by
  `LicenseAllowlist::is_admitted(m.license)` (empty list admits nothing - fail closed).
- `crates/server/tests/license_allowlist.rs:124-161` `catalog_scan_consults_the_allowlist`: the checked-in
  empty allowlist admits no catalog row, one admitted licence id keeps exactly the rows carrying it, and
  `None` is exactly the plain `build`. `:9-14` reaches the module through `catalog` (the duplicate `#[path]`
  include is gone), so the declaration is proven by the test target.
- Gate: `CARGO_TARGET_DIR=/tmp/cargo-honkbox cargo test --locked -p honkbox-server --test license_allowlist`
  EXIT 0 - rtk summary `cargo test: 13 passed (1 suite, 0.00s)` (the raw `test result:` line is compressed by
  the rtk wrapper; 13 = the 4 contract tests + the 9 transitive `catalog::tests` cases).
- Gate: `CARGO_TARGET_DIR=/tmp/cargo-honkbox cargo check --locked -p honkbox-server --no-default-features`
  EXIT 0 - `cargo check: 0 errors, 29 warnings (16 crates)`, all pre-existing vendor/bindgen/ts-rs noise.
- Gate: `cargo fmt --manifest-path tree/lane-codegen2-2026-12-18/Cargo.toml --all -- --check` EXIT 0.
- Not claimed: no runtime allowlist source exists yet, so production passes `None` and the admission policy
  becomes effective only once OD-16 admits sources and a config/file source is wired. The NC refusal itself
  was already proven by `nc_fixture_is_refused_by_the_existing_gate`.
// hint: Structural and logic conflict. Both design and behavior differ.
## Scope boundaries (honest)

- **Wired through `catalog.rs` only.** `crates/server/src/catalog.rs` now declares
  `#[allow(dead_code)] #[path = "license_allowlist.rs"] pub(crate) mod license_allowlist;` next to
  `mod licenses;`; `main.rs` and `routes.rs` are unchanged and the catalog's public surface is stable.
  `crates/server/tests/license_allowlist.rs` no longer carries its own `#[path]` include of the module: it
  reaches it through the `catalog` module it already includes by `#[path]`, so the module is compiled once
  per target instead of twice. `dead_code` is allowed because only tests consume the API until OD-16 names
  the corpus sources.
- The NC fixture record names a `https://example.invalid/…` source URL: the corpus does not exist, so no real
  source is invented. No admitted licence id is listed for the same reason (OD-16 open).
- No api-types change, no new dependency, no `Cargo.toml` / `Cargo.lock` edit.
