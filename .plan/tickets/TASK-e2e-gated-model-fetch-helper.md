<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Real e2e gated model-fetch helper

<!-- markdownlint-disable MD013 MD034 -->

Status: in-progress (helper, offline proof and pilot landed; see Landed 2026-12-18 below for what is still owed)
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
- [ ] `bun run check` passes. (not run)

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
