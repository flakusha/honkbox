# EPIC: Managed model acquisition and storage

<!-- markdownlint-disable MD013 -->

Status: in progress
Child evidence (2026-12-19): 9 child tickets - 5 done, 2 in progress, 2 proposed.
Priority: P1
Owner: unassigned
Research: `.tmp/research/model-downloads-and-management-deep-dive-2026-12-13.md`,
`.tmp/research/ModelLoadingManagement.md`,
`.tmp/research/model-platform-integrations-beyond-hf-civitai-2026-12-13.md`,
`.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md`

## Scope

The managed downloader's transport and the managed model root's lifecycle: provider fetch semantics (redirects,
retry and failure classes, resume), the byte integrity of what lands (digests, sidecars, re-hash), and the
on-disk managed root (import, export/shared-library wiring, quota/eviction/pinning, revision-scoped paths,
cross-process locking, stale-partial GC). Discovery, format validation and identity verdicts stay in their own
epics.

## Ticket table

| Ticket | Type | Priority | Deps |
| --- | --- | --- | --- |
| `BUG-download-hf-resolve-redirect-guard` | BUG | P0 | - |
| `BUG-download-metadata-unavailable-fails-closed` | BUG | P0 | - |
| `BUG-download-bearer-host-scoping` | BUG | P1 | - |
| `TASK-download-stale-part-sweep` | TASK | P2 | - |
| `FEAT-models-local-path-import` | FEAT | P2 | OD-07 (scope) |
| `FEAT-shared-asset-export` | FEAT | P2 | `TASK-shared-model-library` (done), OD-08 |
| `FEAT-downloads-verify-verb` | FEAT | P3 | OD-07 (scope) |

Existing siblings that stay where they are (cross-linked, not moved): `FEAT-download-provider-adapters.md`,
`TASK-download-options-contract.md`, `TASK-model-component-prepare-gate.md`, `TASK-shared-model-library.md`
(`epic-external-tools`); `TASK-download-job-state-ux-enrichment.md` (`epic-model-discovery`);
`TASK-model-mutation-release-gate.md` (`epic-full-ai-cycle`).

## Acceptance

A managed download either commits bytes whose digest is verified against a published or caller-supplied digest,
or fails with a named class; no silent downgrade to unverified. The managed root never loses a file that a
running job can resume, never overwrites an existing target, and never leaks a credential to a host that is not
the provider.

## Verification

`bun run test:server`, `bun run codegen:check`, `bun run check` at implementation time; scoped
`cargo test --locked -p honkbox-server --test downloads --test download_options` and
`cargo test --locked -p honkbox-registry --lib shared_library`.

## Non-goals

No second byte downloader, no background marketplace crawl, no marketplace accounts or payments, no secrets
vault, no universal `WeightProvider` trait, no writer for Hugging Face's internal cache, no mirror baked into the
product, no in-honkbox weight conversion. Quota/eviction/pinning, revision-scoped paths, cross-process locking
and mirror overrides are **deferred children** blocked on OD-01, OD-03, OD-05 and OD-04.
