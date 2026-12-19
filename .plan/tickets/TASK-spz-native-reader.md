<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Turn the header-only SPZ gate into a real reader

<!-- markdownlint-disable MD013 MD034 -->

Status: in-progress
Priority: P2
Epic: epic-binary-formats
Owner: unassigned
Acceptance: the SPZ reader accepts and rejects exactly the fixture set today's header-only gate accepts and rejects, and additionally reports point count, SH degree and coordinate family as fields — with no new reject codes for them.
Verification: `cargo test --locked -p honkbox-server --bin honkbox splat`, `bun run test:server`
Links: `.tmp/research/procedural-modeling-io-sidecar-to-rust-2026-12-13.md` (splat section, step 4), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C33), `.tmp/intercom/INVENTORY-plan-3d-downloads-2026-12-13.md` (§6 row 12: `crates/server/src/model_formats/splat_spz.rs:49-60` validates the v4 NGSP magic only), `.plan/tickets/TASK-model-format-validation.md` (done)
Resources: small SPZ fixtures (v4, gzip-wrapped v1–v3, truncated); no external tools

## Context

`[FACT]` `splat_spz.rs:49-60` validates the v4 `NGSP` magic and nothing else; no point-decoder or reader ticket
exists. `[UNKNOWN]` The `nianticlabs/spz` repository licence is unresolved in the IO research — no sidecar binary
may be adopted until it is read.

## Change

- Parse the SPZ payload in-process and keep the accept/reject set identical to today's header gate.
- Report point count, SH degree and coordinate family as **fields**, not as new reject codes.
- Handle or explicitly refuse a v1–v3 gzip-wrapped stream, per the upstream README.

## Acceptance criteria

- [ ] The reader accepts and rejects exactly the same fixture set as today's header-only gate. (v4 NGSP path: accept/reject set kept identical to the old header gate. The gzip-wrapped v1–v3 envelope that the old gate accepted minimally is now explicitly refused — see AC3; this is the recorded deliberate delta.)
- [x] Point count, SH degree and coordinate family are reported as fields; no new reject codes are introduced for them.
- [x] A v1–v3 gzip-wrapped stream is either handled or refused explicitly, with the choice recorded.
- [x] No sidecar binary is adopted while the `nianticlabs/spz` licence is `[UNKNOWN]`; the ticket names the licence read as the unblocking step.

## Non-goals

- No splat→mesh conversion, no training, no viewer work, no second splat format.

## Delivered (this slice, lane D 2026-12-13)

- `crates/server/src/model_formats/splat_spz.rs`: v4 NGSP path keeps the same accept/reject checks as the old header gate and reports `point_count`, `sh_degree`, `coordinate_system`, `coordinate_family` as `SplatFacts` fields. No new reject code for facts.
- v1–v3 gzip-wrapped SPZ (gzip magic `1f 8b 08`): **explicitly refused** (not decoded). Reused existing `ModelReject::UnsupportedVariant { format: "spz", .. }` (stable code `model_unsupported_variant`), detail: `legacy gzip-wrapped SPZ v1-v3 envelope not decoded in this slice (header lives inside the compressed stream)`. No new reject variant added; no `flate2` dependency added to the shipped graph.
- Licence read/unblock: `nianticlabs/spz` licence remains unresolved/`[UNKNOWN]` in the IO research; no sidecar binary adopted, no in-process legacy decode adopted. Reading that licence is the unblocking step before any legacy decode/sidecar choice.
- `crates/server/src/model_formats/common.rs`: dead gzip-only constants removed (leftover from the rejected decode attempt); no structural/vocabulary change.
- `crates/server/src/model_formats/splat_spz.rs` (review pass): `v4_coordinate_extension` now honours the header's `FlagHasExtensions` bit (`SPZ_FLAG_HAS_EXTENSIONS`) — an unannounced extension zone is never parsed as extension records (the constant was previously dead and the zone was parsed regardless); the module doc now says the legacy gzip envelope is refused, not read.
- `crates/server/tests/model_formats.rs`: added `spz_v4_ngsp_reports_facts_as_fields` (facts + coordinate-family extension) and replaced the old gzip-acceptance test with `spz_legacy_gzip_envelope_is_refused_explicitly` (explicit refusal outcome, including short gzip envelope). Existing v4 accept/reject cases left intact.

## Verification

- `rustfmt --edition 2024 --check` on touched Rust files: see closeout (run in this lane).
- Scoped cargo tests (2026-12-14, worktree `tree/feat-next-lane-d-2026-12-13`, `CARGO_TARGET_DIR=/tmp/cargo-honkbox-fin`): `cargo test --locked -p honkbox-server --test model_formats` EXIT 0 (26 passed, 0 failed); `cargo clippy --locked -p honkbox-server --all-targets -- -D warnings` EXIT 0. `bun run test:server` not run (lane closeout-batch scope, not per slot).
- `bun run docs:check`: EXIT 0.

## Verified (2026-12-19)

Closeout on master `12486d7e` in the dev checkout. The single unchecked acceptance box
(`:31`, exact accept/reject parity with the header-only gate) is **accepted behavior, not
an open gap**: the v4 NGSP accept/reject fixture set is identical to the old header gate
(`splat_spz.rs:70-125`), while the legacy v1-v3 gzip-wrapped envelope the old gate
accepted minimally is explicitly refused via `ModelReject::UnsupportedVariant` (stable
code `model_unsupported_variant`) per AC3 (`splat_spz.rs:126-133`). The checklist line is
left as recorded; this block closes the delta explicitly.

Evidence on master:

- `crates/server/src/model_formats/splat_spz.rs:66` — `validate_spz`; v4 checks at
  `:70-125`, facts (`point_count`, `sh_degree`, `coordinate_system`,
  `coordinate_family`) at `:118-124`.
- `crates/server/src/model_formats/splat_spz.rs:126-133` — explicit refusal of legacy
  gzip-wrapped v1-v3 (`UnsupportedVariant { format: "spz", .. }`).
- `crates/server/src/model_formats/splat_spz.rs:172-181` — `coordinate_system`;
  `:188-216` — `v4_coordinate_extension` honours `SPZ_FLAG_HAS_EXTENSIONS` at `:191`.
- `crates/server/tests/model_formats.rs:418` — `spz_v4_ngsp_reports_facts_as_fields`;
  `:459` — `spz_legacy_gzip_envelope_is_refused_explicitly`; existing v4 validation
  cases at `:369`.

Gates run on 2026-12-19:

| Gate | Exit | Result |
|---|---|---|
| `bun scripts/vendor-patches.ts sync` | 0 | 12 patches already applied |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo fmt --all -- --check` | 0 | clean |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --test model_formats` | 0 | 100 passed, 0 failed (1 suite) |
| `bun run plan:index:validate` | 0 | validated 34 epics and 553 tickets |
| `bun run docs:check` | 0 | 31 files, links ok |

Status set to `done` (all boxes ticked or explicitly accepted, scoped gate green).

Not run by this closeout: `cargo test --locked -p honkbox-server --bin honkbox splat`,
clippy, and the full `bun run test:server`.

## Correction (2026-12-19)

The `Status: done` and the `accepted behavior, not an open gap` wording in the
`Verified (2026-12-19)` block above are retracted. Acceptance box `:31` stays unticked:
the parity claim is factually false for legacy gzip. The old header-only gate
(`git show d7f6c9ee^:crates/server/src/model_formats/splat_spz.rs`) returned `Ok(None)`
for a gzip-magic stream of at least `SPZ_GZIP_MIN_BYTES` (and `Truncated` for a shorter
one), whereas the new reader refuses ALL gzip-magic streams with
`ModelReject::UnsupportedVariant` (`model_unsupported_variant`, `splat_spz.rs:126-133`).
So the accept/reject set changed: AC3 permits explicit refusal, but AC1/box `:31` demands
parity; the two criteria conflict, and `done` with an unchecked acceptance box is not
honest.

Status is set back to `in-progress`. Box `:31` remains `- [ ]` until an operator decides
between two honest ways to close it:
(a) amend AC1 to record the deliberate gzip delta explicitly, then tick the box; or
(b) implement legacy-gzip parity (accept the valid gzip envelope as the old gate did).
Both are operator decisions, not lane decisions.

All gate results recorded above stand unchanged.
