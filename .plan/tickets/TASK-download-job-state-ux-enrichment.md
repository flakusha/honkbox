# TASK: download job state and UX enrichment

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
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
