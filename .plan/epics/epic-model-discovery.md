# EPIC: model discovery and hardware fit

<!-- markdownlint-disable MD013 -->

Status: in progress
Priority: P2
Owner: unassigned
Research: `.tmp/research/model-download-search-analysis-llmfit-inspiration-2026-12-05.md`, `.tmp/research/model-download-search-analysis-stability-matrix-2026-12-05.md`

## Scope

Give honkbox a read-only, provider-neutral model discovery path that hands a selected artifact to the existing managed download flow, plus a local-only hardware-fit analysis for registry or explicitly supplied model metadata. No background crawl, no new byte downloader, no false-precision speed claims.

## Ticket table

| Ticket | Type | Priority | Deps |
| --- | --- | --- | --- |
| `FEAT-remote-model-catalog-search` | FEAT | P2 | — |
| `FEAT-model-hardware-fit-analysis` | FEAT | P2 | — |
| `TASK-remote-model-hash-lookup-refresh` | TASK | P2 | remote catalog |
| `TASK-download-job-state-ux-enrichment` | TASK | P2 | remote catalog |

## Non-goals

No marketplace accounts, payments, Civitai implementation before policy review, HTML scraping, model ranking ML, or remote dependency for local fit analysis.

## Gates

`bun run plan:index:validate`, `giwt plan check-links`, `bunx markdownlint-cli2` on touched plan docs; scoped `bun run test:server`, `bun run test:registry`, `bun run codegen:check` at implementation time.
