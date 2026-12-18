# TASK: download job state and UX enrichment

<!-- markdownlint-disable MD013 MD034 -->

Status: in-progress (honesty correction 2026-12-18: boxes 3-5 have no proving code on the branch and no gate for this ticket was ever recorded green; see Read-verified block)
Priority: P2
Epic: epic-model-discovery
Owner: unassigned
Acceptance: existing managed download jobs expose richer operator-visible state and diagnostics (failure taxonomy, verification/progress metadata, post-completion registry refresh outcome, and an already-present target hint) without changing download supervisor safety semantics or duplicating the download-options contract.
Verification: `bun run test:server`, `bun run codegen:check`
Links: `.tmp/research/model-download-search-analysis-llmfit-inspiration-2026-12-05.md`, `.tmp/research/model-download-search-analysis-stability-matrix-2026-12-05.md`, `TASK-download-options-contract.md`, `FEAT-download-provider-adapters.md`, `TASK-model-provenance-contract.md`, `crates/server/src/downloads.rs`, `crates/server/src/routes/downloads.rs`, `crates/server/src/salvo_routes/health_downloads.rs`
Resources: per-test temp model dirs and fake HTTP/HF fixtures; no live Hub traffic, no real model downloads

## Context

Honkbox already has a managed download supervisor (`crates/server/src/downloads.rs`) with `.part` + `.part.meta.json`, ranged resume (`ETag`/`If-Range`), HF LFS sha256 when provided, 2-slot semaphore, cancel, stale-part handling, and metrics. The llmfit/Stability Matrix research shows UX patterns that make downloads trustworthy: clear state, verification outcome, size/progress, source identity, retry/resume affordance, and explicit "already installed/present" signals.

## Problem / Goal

The supervisor is functionally solid but its operator-visible job state is thin. Clients need to understand what is happening (or why a download failed/was refused) without reading logs, while preserving the existing safety semantics.

## Scope / contract

- Extend the download status DTO/state with additive, observable fields where available:
  - failure class/reason code (checksum mismatch, disk full, network/transient, canceled, resume-not-possible, target-conflict/already-present as applicable);
  - verification state (`not_requested`/`pending`/`verified`/`failed`) and expected digest source when known;
  - bytes known/unknown, bytes received, resumable flag reason;
  - post-success registry refresh outcome (queued/succeeded/failed/skipped) as metadata, not a second download state machine.
- Keep existing supervisor semantics: `.part` staging, strong-ETag resume only, checksum enforcement when source provides one, cancel deletes `.part`+meta, transient failures keep resumable bytes, 2-slot cap, no eviction.
- Add an "already present" / duplicate-target hint for completed local targets (by resolved target path and/or verified digest when already known) without changing single-flight identity rules owned by `TASK-download-options-contract.md`.
- Surface actionable operator messages for ENOSPC and checksum mismatch; do not add destructive auto-cleanup beyond existing policy.

## Acceptance criteria / tests

- [ ] DTO/status tests prove additive fields and stable failure/verification enums; existing download API tests remain green.
- [ ] Fake HTTP fixture proves checksum-mismatch and resume-not-possible states are reported with the expected reason class and no partial final file.
- [ ] ENOSPC/insufficient-space path reports an actionable failure class (advisory preflight is optional; reporting must be clear).
- [ ] Post-download registry refresh status is recorded as metadata; refresh failure does not corrupt a verified downloaded file.
- [ ] No change to request-contract validation semantics owned by `TASK-download-options-contract.md`; no provider-specific download logic beyond existing HF LFS behavior.

## Non-goals

- No new provider adapters, no remote catalog/search, no auto-retry loops.
- No silent overwrite of existing targets; no license/provenance policy changes.
- No full disk-space statvfs portability project in v1 (advisory only if cheap/safe).

## Sources

- Local research: `.tmp/research/model-download-search-analysis-llmfit-inspiration-2026-12-05.md` (§3 cross-cutting: provenance/verification, download UX primitives, provider-mediated clarity; §4 Slice C).
- Local research: `.tmp/research/model-download-search-analysis-stability-matrix-2026-12-05.md` (queue/state persistence, hash verification, auth/error taxonomy, post-download refresh lessons; § "What maps to honkbox" item 5).
- Stability Matrix (inspiration): https://github.com/LykosAI/StabilityMatrix — `StabilityMatrix.Core/Models/TrackedDownload.cs`, `StabilityMatrix.Core/Services/TrackedDownloadService.cs`, `StabilityMatrix.Core/Services/DownloadService.cs` (tracked job state, pause/resume/restart, redirect/auth/error mapping, post-download actions).
- Hugging Face Hub download/resume/cache patterns: https://huggingface.co/docs/huggingface_hub/main/guides/download, https://huggingface.co/docs/huggingface_hub/main/guides/manage-cache
- LM Studio download UX reference: https://lmstudio.ai/docs/app/basics/download-model
- Ollama pull/status model reference: https://docs.ollama.com/api (pull/list/show/delete semantics)
- Civitai file/hash/download identity reference (verification fields): https://developer.civitai.com/site/reference/model-versions.md

## Outcome (download-contract-ux, 2026-12-08)

Landed on master `b72975b6` (download-contract-ux finalize, 2026-12-10; see `.tmp/intercom/FIXED-finalize-download-2026-12-10.md`). Status swept done 2026-12-10 (R5); cargo HTTP verification remains owed under R3.

Delivered additively together with `TASK-download-options-contract` (see that outcome for the full file list and owed cargo commands; CODEGEN-ONLY round, no cargo gates run):

- `DownloadState` additive fields (`crates/api-types/src/api/downloads.rs`): `provider`, `revision`, `failure_class` (taxonomy: checksum_mismatch, disk_full, network_transient, cancelled, resume_not_possible, target_conflict, already_present, invalid_request, policy_refused, unknown), `verification_state` (not_requested/pending/verified/failed), `digest_source` (request/hf_lfs/both), `expected_sha256`, `resumable_reason`, `refresh_outcome` (not_applicable/queued/succeeded/failed/skipped), `refresh_error`, `already_present_reason` — all serde-default/skip-if-none so legacy consumers are unaffected.
- Population: `downloads/fetch.rs` maps failures to classes (ENOSPC via StorageFull/errno 28 → disk_full with an actionable message; checksum mismatch → checksum_mismatch + verification failed; cancelled; unusable resume → resume_not_possible; unset token_env → invalid_request), tracks verification_state through pending→verified/failed, records resumable_reason when the source offers no strong validator/ranges.
- Post-completion registry refresh: commit sets refresh_outcome queued; `rescan_on_downloads` (`routes/catalog.rs`) reports succeeded/failed (+refresh_error) via `DownloadManager::mark_refresh`. A failed rescan NEVER touches the committed verified file (metadata only). Pre-existing targets report skipped.
- Already-present hint: `already_present_reason` distinguishes legacy presence, digest-verified existing targets, and mid-race preserved targets; failure_class already_present rides done states.
- Supervisor safety semantics untouched: .part staging, strong-ETag-only resume, cancel deletes sidecars, transient failures keep resumable bytes, 2-slot cap, no eviction, no destructive auto-cleanup.
- Web-UI `packages/web-ui/src/downloads.ts` renders the new fields via safe guarded accessors so tsc --noEmit passes against the current gen/api-types.ts.

Owed cargo verification: `bun run test:server`, `bun run codegen:check` (exact command list in the sibling ticket outcome; integration-test debts: checksum-mismatch/ENOSPC/resume-not-possible DTO assertions over HTTP fixtures and refresh-failure preservation).

## Wave 2 follow-up (2026-12-08, same worktree)

Status: done (2026-12-10 R5 sweep; landed `b72975b6`). The failure-taxonomy/verification DTO fields shipped in
commit `9d9a89fc` remain UNVERIFIED by cargo; the owed HTTP assertions
(checksum mismatch → `failure_class: checksum_mismatch` + `verification_state:
failed`; non-resumable 200 fallback → `resumable: false` + `resumable_reason`;
ENOSPC helper classification → `disk_full` + actionable message — the helper
unit assertions were added to `downloads/options/tests.rs` this round) need a
cargo lane: `cargo test --locked -p honkbox-server --test downloads --test
download_options`, `cargo clippy --locked -p honkbox-server --all-targets --
-D warnings`.

## Read-verified 2026-12-18 (no gates run)

Worker `tickets-dl-honesty`, branch `fix/verify-grid-replay-2026-12-18`
(includes the landed auth-fixtures download fixtures, master `8523a89d`).

- DTO surface present: `DownloadFailureClass` (`crates/api-types/src/api/downloads.rs:104`),
  `DownloadVerificationState` (:131), `DownloadRefreshOutcome` (:166); fields
  `failure_class` (:348), `verification_state` (:351), `refresh_outcome` (:364),
  `already_present_reason` (:370). Failure mapping incl. `ResumeNotPossible`
  (`crates/server/src/downloads/fetch.rs:111`) and ENOSPC→`DiskFull` with
  actionable message (`fetch.rs:494-495`, `downloads/options.rs:441-455`).
- Wave-2 HTTP fixtures PRESENT in `crates/server/tests/download_contract_http.rs`:
  `failure_taxonomy_and_verification_dtos` (:682) asserts checksum mismatch →
  `failure_class: checksum_mismatch` + `verification_state: failed` (:699-706)
  and the non-resumable 200-fallback → `resumable: false` + non-empty
  `resumable_reason` (:729-740).
- Wave-2 fixtures MISSING on the branch: (a) no HTTP fixture asserts the
  `resume_not_possible` FAILURE class (only the field mapping at
  `fetch.rs:111` / `staged_tree.rs:463`; no test asserts the variant);
  (b) no ENOSPC HTTP fixture — the only ENOSPC proof is the helper unit test
  `enospc_classifies_as_disk_full_with_actionable_message`
  (`crates/server/src/downloads/options/tests.rs:406-416`); (c) no fixture for
  the post-download refresh metadata (`refresh_outcome`; wiring exists at
  `crates/server/src/downloads/manager.rs:369` `mark_refresh` +
  `crates/server/src/routes/catalog.rs:54`, but no test anywhere asserts it).
- No dedicated enum wire-stability unit test in `crates/api-types`; enum serde
  round-trip is exercised only through the HTTP taxonomy test above.

Box status unchanged (all unticked): boxes 1, 2 (partially proven — missing the
resume-not-possible class assertion), 3 (unit-level only), 4 (no test), 5 need
a gate run to tick.

### Fixture follow-up 2026-12-18 (worker `dl-ux-fixtures`, no gates run)

- (a) resume-not-possible: WRITTEN-UNRUN at the lowest HTTP-triggerable layer —
  `unusable_resume_self_heals_without_resume_not_possible_class`
  (`crates/server/tests/downloads.rs:1056`) reproduces the unusable-resume
  condition (206 at wrong offset, the `RetryCold` producer in
  `crates/server/src/downloads/resume.rs:121`) and asserts the download
  self-heals to `done` with `failure_class: None`. The
  `ResumeNotPossible` mapping itself (`fetch.rs:111`, `staged_tree.rs:463`) is
  a defensive arm that is UNREACHABLE over the public path by construction:
  `fetch_one`'s second (cold) attempt cannot produce `RetryCold` (its
  `resume` input is always false), so no fixture can assert the variant
  end-to-end without new product code; the precondition (mismatched 206) is
  the closest triggerable condition and is what the fixture proves.
- (b) ENOSPC: NOT-WRITTEN (missing seam). The write path
  (`crates/server/src/downloads/fetch.rs:493-497`, `tokio::fs` File) has no
  injectable error or fault hook, so no HTTP/manager fixture can surface
  ENOSPC through `/v1/downloads`; an HTTP fixture needs a fault-injection
  seam on the `.part` writer. Unit classification remains proven by
  `enospc_classifies_as_disk_full_with_actionable_message`
  (`crates/server/src/downloads/options/tests.rs:406`).
- (c) refresh_outcome: WRITTEN-UNRUN —
  `refresh_outcome_reports_queued_skipped_and_rescan_result`
  (`crates/server/tests/downloads.rs:1389`) asserts `queued` after a fresh
  commit, `skipped` for an already-present target, `mark_refresh(&Err)` →
  `failed` + `refresh_error` with the committed file byte-identical,
  `skipped` not rewritten, and `mark_refresh(&Ok)` → `succeeded`.

Owed (fixture follow-up): cargo test --locked -p honkbox-server --test
download_contract_http --test downloads (+ the unit target if touched); cargo
fmt --all -- --check; scoped clippy.

Owed gates (exact commands):

    cargo test --locked -p honkbox-server --test downloads --test download_options
    cargo test --locked -p honkbox-server --test download_contract_http
    cargo clippy --locked -p honkbox-server --all-targets -- -D warnings
    bun run codegen:check
