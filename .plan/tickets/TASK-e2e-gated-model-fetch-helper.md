<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Real e2e gated model-fetch helper

<!-- markdownlint-disable MD013 MD034 -->

Status: in progress (helper, offline proof and pilot landed; see Landed 2026-12-18 below for what is still owed)
Priority: P3
Epic: epic-managed-model-acquisition
Owner: unassigned
Acceptance: a shared test-support helper `ensure_model(...)` exists (e.g. `crates/server/tests/support/fixture.rs`, `#[path]`-included like `listener.rs`) that is deny-by-default and only fetches when `HONKBOX_TEST_FETCH=allow`, reuses the download manager enqueue path through a local `TestServer`, lands the artifact under `<HONKBOX_DATA_DIR>/models/<llm|sd|stt|tts>/<name>` so `GET /v1/models` re-discovers it, records sha256/min bytes, returns a `Skip` (loud print, test early-returns) when the gate is unset, and is never invoked by CI.
Verification: `cargo test --locked -p honkbox-server` (offline unit test against the `downloads.rs` MockServer pattern: gate deny => Skip, gate allow + fake upstream => file lands with the expected digest); `bun run check`.
Links: `.tmp/research/dogfood-e2e-harness-readiness-2026-12-11.md` (§Summary, §2, §6, Recommended helper design), `.tmp/research/dogfood-download-readiness-2026-12-11.md`, `.tmp/intercom/PLAN-dogfood-next-items-2026-12-16.md`, `crates/server/tests/support/listener.rs`, `crates/server/tests/downloads.rs` (MockServer), `crates/server/src/routes/downloads.rs`, `crates/server/src/downloads/manager.rs`, `crates/server/src/config/load.rs`, `TASK-ash-llm-fixture-policy.md`, `scripts/llm-bench/fixture.md`
Sources: `.tmp/intercom/RECONCILE-intercom-research-2026-12-16.md` (row 22, rank 4)
Resources: one local `TcpListener` fake upstream; no live Hugging Face calls in CI; no API tokens in the repo.

## Context

- No "ensure model on disk or fetch" helper exists anywhere; every real-model test is `#[ignore]`-opt-in and skips loudly when its `HONKBOX_*` env var is unset.
- Repo policy is firmly "no downloads in tests/CI": helper must be explicitly opted in, never run in CI, and land in a gitignored managed path.
- The download manager and its HTTP surface already exist (`POST /v1/downloads` -> `config.downloads.enqueue`), and managed roots `<data_dir>/models/{llm,sd,stt,tts}` are appended by config loading, making a fetched model re-discoverable.
- `crates/server/tests/support/listener.rs` provides the `TestServer` pattern and `downloads.rs` has a MockServer precedent for offline tests.

## Scope

- Add the helper with a narrow API: name, source descriptor (repo/file or direct URL), sha256, min bytes, kind.
- Gate on `HONKBOX_TEST_FETCH=allow` (default deny); never silently fall back to plain reqwest unless the manager cannot be built in-test, and record that decision.
- Convert one pilot caller (smallest surface: `crates/llm-worker/tests/constrained_output_eval.rs` or `crates/server/src/llama_cli/tests.rs`).
- Add the offline unit test (deny => Skip; allow against MockServer => file + digest).
- Do not add any CI step.

## Acceptance criteria

// hint: Structural and logic conflict. Both design and behavior differ.
- [x] Helper exists, deny-by-default; the gate-unset path returns
      `EnsureError::AutoDownloadDisabled` (caller skips on it) instead of a
      literal `Skip` variant. (fixture_model.rs)
- [x] With the gate on (`HONKBOX_E2E_AUTO_DOWNLOAD=1` + required byte cap;
      renamed from the original `HONKBOX_TEST_FETCH` sketch) and a fake
      upstream, the artifact lands in the managed root with a verified
      sha256. (tests/fixture_model.rs `happy_path_downloads_polls_done_and_publishes_slug`)
- [ ] One pilot test uses it; normal `cargo test` remains offline and green.
      (Pilot exists but is `#[ignore]`-gated; suite-green claim not run.)
- [x] No CI workflow change and no download in CI. (no gate env in ci.yml)
- [ ] `bun run check` passes. (not run — gate not run — operator hold 2026-12-20; `bun run check` is a heavy gate and stays excluded by assignment)

## Landed 2026-12-18 (verified by reading master `f0eaeef8`)

- Helper exists: `crates/server/tests/support/fixture_model.rs`
  (`ensure_model` / `ensure_model_with`), `#[path]`-included next to
  `listener.rs` exactly as designed.
- Deny-by-default gate is `HONKBOX_E2E_AUTO_DOWNLOAD` (`parse_auto_download`),
  with a REQUIRED `HONKBOX_E2E_DOWNLOAD_MAX_BYTES` cap when on — a stricter
  contract than the original `HONKBOX_TEST_FETCH=allow` sketch. Unset gate
  returns `EnsureError::AutoDownloadDisabled` (a typed refusal the caller
  skips on), not a literal `Skip` variant.
- Offline proof: `crates/server/tests/fixture_model.rs` — flag-off => refusal
  with zero origin requests, present-file short-circuit, dry-run byte-cap
  refusal, happy path through `POST /v1/downloads` against a local
  `MockServer` landing the file in the managed root with the pinned sha256
  and the slug published via the async rescan, plus the flag/cap parse
  contract.
- Pilot caller: `crates/server/src/llama_cli/tests.rs:386-413`
  (`auto_download_live_model`), used by the `#[ignore]`-gated
  `live_perplexity_passthrough_smoke`.
- CI: `.github/workflows/ci.yml` sets neither gate env var; no CI step added.

Still owed: the pilot is an `#[ignore]` opt-in live smoke rather than a
plain pilot test, so "normal `cargo test` remains offline and green" needs
the server suite run to confirm (not done in this bookkeeping pass);
`bun run check` not run; only one model family (`tiny-llm-stories260k`) has
a verified `KNOWN_MODELS` entry.

## Non-goals

- Downloading in CI or committing weights.
- A general fixture registry or per-modality fetchers beyond one pilot.


git issue: 21a8af3


## Verified (2026-12-18, tree/lane-codegen2-2026-12-18)

Code-read only (no cargo/bun in this sweep).

- Helper: `crates/server/tests/support/fixture_model.rs:176-183` `ensure_model`; `:192-226` `ensure_model_with`; `:75-105` `parse_auto_download`; `:161-173` `managed_target` mirrors the download manager.
- Deny-by-default: `crates/server/tests/support/fixture_model.rs:203` returns `EnsureError::AutoDownloadDisabled` when the gate is off; `crates/server/tests/fixture_model.rs:298-324` test (a) asserts that error with zero requests to the mock origin.
- Gate name differs from the ticket text: the implementation uses `HONKBOX_E2E_AUTO_DOWNLOAD=1` plus a mandatory `HONKBOX_E2E_DOWNLOAD_MAX_BYTES` (`crates/server/tests/support/fixture_model.rs:37-39`), not `HONKBOX_TEST_FETCH=allow`.
- Fetch path (box 2): `crates/server/tests/fixture_model.rs:408-445` test (d) runs gate-on against the mock HF origin, downloads through `POST /v1/downloads` and asserts the committed bytes at the managed target; the fixture pins the body sha256 (`:412-420`). No `Skip` type exists: the helper returns `Err`, and the only pilot panics on it (`crates/server/src/llama_cli/tests.rs:405-411`).
- Pilot (box 3, partial): `crates/server/src/llama_cli/tests.rs:11-12` `#[path]`-includes the helper; `:386-413` `auto_download_live_model` calls `ensure_model`; the test stays `#[ignore]` (`:419-420`), so normal `cargo test` stays offline. Green not verified here.
- CI (box 4): no `HONKBOX_E2E_AUTO_DOWNLOAD`/`HONKBOX_E2E_DOWNLOAD_MAX_BYTES` reference exists under `.github` (repo-wide grep: only `scripts/llm-bench/fixture.md:3` documents them and states CI never sets them); no CI step was added.

Remaining gaps: box 1's `Skip` return with a loud print is not implemented (the pilot panics instead); the gate env name differs from the acceptance text; box 3's green run and box 5 (`bun run check`) were not run in this sweep.

## Verified (2026-12-19)

- Pilot skip is honored: `crates/server/src/llama_cli/tests.rs:385-393`
  `resolve_auto_download_outcome` maps `Err(EnsureError::AutoDownloadDisabled)`
  to `Ok(None)` and forwards every other `EnsureError` unchanged;
  `auto_download_live_model` (`:400-440`) returns `Option<PathBuf>` and
  prints the loud `SKIP live_perplexity_passthrough_smoke` line naming the
  reason (`HONKBOX_E2E_AUTO_DOWNLOAD` is off) and both enabling knobs
  (`HONKBOX_E2E_AUTO_DOWNLOAD=1` + `HONKBOX_E2E_DOWNLOAD_MAX_BYTES`) at
  `:426-433`. Any other error still panics at `:436-438`.
- Smoke early-return: `crates/server/src/llama_cli/tests.rs:449-455`
  `live_perplexity_passthrough_smoke` returns on `None`; `#[ignore]` gate
  (`:446-448`) untouched; CI untouched.
- New deterministic offline test: `crates/server/src/llama_cli/tests.rs:487-512`
  `auto_download_skips_only_when_gate_disabled` covers `Ok` path, the
  `AutoDownloadDisabled` skip, and all five other `EnsureError` variants
  remaining errors.
- Existing offline coverage unchanged and green: `crates/server/tests/fixture_model.rs`
  (flag-off refusal, present file, cap refusal, happy path, parser contract).

| Gate | Exit | Result |
|---|---:|---|
| `bun scripts/vendor-patches.ts sync` | 0 | 12 patches total, 0 applied now |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo fmt --all -- --check` | 0 | clean (52s) |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --test fixture_model` | 0 | 686 passed, 1 ignored |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --bin honkbox auto_download` | 0 | 1 passed, 772 filtered out |
| `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo clippy --locked -p honkbox-server --all-targets -- -D warnings` | 0 | 0 errors (only generated-binding warnings) |
| `bun run plan:index:validate` | 0 | validated 34 epics and 553 tickets |
| `bun run docs:check` | 0 | 31 files, links ok |

Acceptance note: boxes 3 and 5 stay unticked because the wide gates that
prove them were not run (see Owed gates); `Status` therefore stays
`in-progress`.

## Owed gates (2026-12-19)

- `cargo test --locked -p honkbox-server` (full server suite; proves box 3's
  suite-green claim).
- `bun run check` (box 5).
- `bun run test:server`.
- `bun run codegen:check`.

## Verified (2026-12-20, lane wave15/l2-tickets)

Code unchanged on this base (master `c240d29d`) vs the 2026-12-19 verified block above; boxes 1, 2
and 4 remain code-backed by those citations. Gate status under the 2026-12-20 operator hold:

| Gate | Exit | Result |
|---|---:|---|
| `cargo test --locked -p honkbox-server --test fixture_model` | — | NOT CLAIMED: started pre-hold but the run was aborted by a session restart before any result; nothing observed |
| `cargo test --locked -p honkbox-server --bin honkbox auto_download` | — | gate not run — operator hold 2026-12-20 |
| `bun run check` | — | gate not run — operator hold 2026-12-20 (heavy; excluded by assignment anyway) |

Related evidence from the same lane: the sibling caption gate
`cargo test --locked -p honkbox-server --bin honkbox jobs` exited 0 (112 passed, 663 filtered) after
an api-types rebuild cleared a shared-target `E0063` contamination (see
`TASK-caption-alt-text-sidecar.md`), so the `--bin honkbox` target itself compiles on this base.
Boxes 3 and 5 stay unticked; `Status` stays `in-progress`.
