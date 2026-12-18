<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# BUG: A failed provider-metadata call downgrades a download to unverified

<!-- markdownlint-disable MD013 MD034 -->

Status: done
Priority: P0
Epic: epic-managed-model-acquisition
Owner: unassigned
Acceptance: a provider-metadata failure on the single-file path fails the enqueue with a named class instead of proceeding without a source digest, and "metadata unavailable" is distinguishable from "metadata publishes no digest".
Verification: `cargo test --locked -p honkbox-server --test downloads --test download_options`, `bun run test:server`, `bun run codegen:check`, `bun run check`
Links: `.tmp/research/model-downloads-and-management-deep-dive-2026-12-13.md` (F-3, §12 draft 2), `.tmp/intercom/RESEARCH-procedural-modeling-followups-2026-12-13.md` (F-3 cross-check), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C02), `crates/server/src/downloads/manager.rs:1107-1128`, `crates/server/src/downloads/adapters.rs:410-417`, `crates/server/src/downloads/staged_tree.rs:509-521`, `TASK-download-options-contract.md:146-148`
Resources: per-test temp model roots, fake metadata fixtures; no live Hub traffic

## Context

`[FACT]` `TASK-download-options-contract.md:146-148` already makes the **tree** path fail closed when repo
metadata is unavailable. `[INFERENCE]` The **single-file** path can still degrade to "no source checksum" when the
sibling-metadata call fails, which makes a verified-looking download unverifiable without saying so.
`[UNKNOWN]` Xet-backed repositories publish `xetHash`, whose reconciliation with the sha256 sidecar is unresolved.

## Change

- Distinguish two named outcomes: metadata **unavailable** (fail the enqueue) and metadata **publishes no digest**
  (proceed only in the state the verification vocabulary already names).
- Read `lfs.oid` and `lfs.sha256` through one helper, asserted by one fixture per field.
- The tree path's per-component `Option` digest (`adapters.rs:410-417`) must not land as `NotRequested` for a
  component the provider did publish.

## Acceptance criteria

- [x] A fixture whose sibling-metadata call returns `500` makes the enqueue fail with a new named failure class — not `NetworkTransient`, not a silent proceed.
- [x] A fixture whose metadata succeeds but publishes no digest yields a state distinct from "metadata unavailable".
- [x] The tree path's per-component digest no longer lands as `NotRequested` for a component the provider published.
- [x] `lfs.oid` and `lfs.sha256` are read through one helper, with one fixture per field.
- [x] The "is an unverified download allowed at all" policy is **not** decided here: it is OD-02, and this ticket must not add a refusal-or-badge rule until it is answered.
- [x] Xet `xetHash` is recorded as an open question in the ticket, not as a passing criterion.

## Non-goals

- No new verification vocabulary, no policy decision on unverified downloads, no provider adapter, no live fetch.

## Outcome (2026-12-13, branch fix/next-items-2)

Implemented in `crates/server/src/downloads`:

- `hf_sibling_info` returns `Result<Option<SiblingInfo>, EnqueueError>`: an unavailable metadata
  call (HTTP error, network error, undecodable body) fails the enqueue with `EnqueueError::Metadata`;
  available metadata that publishes no digest for the file yields `Ok(None)` and proceeds under the
  existing `digest_source: None` / `NotRequested` vocabulary. No refusal-or-badge policy was added
  (OD-02 stays open).
- `adapters::hf_lfs_digest` is the single reader for `lfs.sha256` (preferred) and `lfs.oid`; both the
  single-file and the tree listing use it, so a published `lfs.oid` no longer lands as `NotRequested`.
- Open question (not a passing criterion): Xet `xetHash` reconciliation with the sha256 sidecar.

Focused gates (worktree, `CARGO_TARGET_DIR=/tmp/cargo-honkbox-fixes`):

- `cargo test --locked -p honkbox-server --no-default-features --bin honkbox lfs_digest` EXIT 0 (1 passed / 535 filtered)
- `cargo test --locked -p honkbox-server --no-default-features --test download_contract_http hf_` EXIT 0 (7 passed / 0 failed)
- `cargo check --locked -p honkbox-server --no-default-features --all-targets` EXIT 0

Not run here: `bun run test:server`, `bun run codegen:check`, `bun run check` (full gates).


## Verified (2026-12-18, tree/lane-codegen2-2026-12-18)

- Metadata unavailable fails closed: `crates/server/src/downloads/manager.rs:1781-1796` returns `EnqueueError::Metadata` for a transport error, a non-success HTTP status and an undecodable body; the single-file enqueue propagates it with `?` at `:720-727`, and the tree listing at `:1291-1308`. The class renders as "source metadata unavailable (plan refused)" (`crates/server/src/downloads/state.rs:123-125,200-202`).
- Metadata available with no digest is distinct: `manager.rs:1797-1808` returns `Ok(None)` - "Metadata is available; it simply publishes nothing for this file" - and the caller proceeds only in the existing `digest_source: None` vocabulary (`:728-740`).
- One LFS reader: `crates/server/src/downloads/adapters.rs:479-489` (`hf_lfs_digest`: `lfs.sha256` then `lfs.oid`), used by the single-file path (`manager.rs:1810`) and the tree path (`manager.rs:1320`); `filter_tree` carries it into the component (`adapters.rs:663-667`), so a published digest no longer lands as `NotRequested` (`NotRequested` remains only for plans with no pin at all: `manager.rs:969-977,1093-1097`).
- Fixtures: `crates/server/tests/download_contract_http.rs:761-780` (metadata `500` -> `EnqueueError::Metadata`), `:786-` (no digest -> unverified proceed), `:824-` (tree component that publishes only `lfs.oid` carries that digest).
- OD-02 untouched: no refusal-or-badge rule was added; the no-digest path proceeds as before. Xet `xetHash` stays an open question (Outcome above), not a passing criterion.

Not rerun in this sweep: `bun run test:server`, `bun run codegen:check`, `bun run check`; the focused gates recorded in the Outcome are from the implementing lane.
## Verified (2026-12-18, lane feat/dev-items-6-2026-12-18)

Focused gate re-run in the shared lane worktree (`CARGO_TARGET_DIR=/tmp/cargo-honkbox`, `--locked`):

- `cargo test --locked -p honkbox-server --test downloads --test download_options`: EXIT 0 (837 passed / 1 ignored).

Still not re-run in this lane: `bun run test:server`, `bun run codegen:check`, `bun run check` (finalize gates).
