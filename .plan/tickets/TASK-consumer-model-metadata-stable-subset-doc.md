# TASK: Document the consumer-visible model metadata stable subset

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P2
Epic: epic-cross-app-integration
Owner: unassigned
Acceptance: a "Consumer-visible model metadata" subsection beside the `/v1/models` documentation names `role-selection-stable-v1` and pins the five-item stable subset (`id` role pin, `kind` negative chat filter only, flat `tool_calling` and `context_length` advisory, `slug` diagnostic, `ModelInfo.raw` debug-only), states at least three explicit non-claims (no capability/modality role eligibility, no provenance/variant selection, no auto role assignment), states the alias rule (pin to the advertised `id`, never the slug; requests still resolve either; alias collisions are hard errors), and every claim carries a `file:line` anchor. No DTO, route, config, generated TS, or runtime change.
Verification: `bun run docs:check`, `bun run plan:index:validate`, `bun run plan:index:check`
Links: `crates/server/src/routes/catalog.rs:226-244`; `.tmp/research/consumer-model-metadata-passthrough-2026-12-06.md:73-97` (external consumer paths); `FEAT-local-model-alias-provision.md`, `TASK-remote-model-id-capability-mapping.md`, `TASK-model-provenance-contract.md` (server-side identity/provenance, dedupe)
Sources: `.tmp/research/next-items-refresh-2026-12-08.md:25,35-46`
Resources: docs only; no model, GPU, port, DB, or network.

## Scope

- Add a short "Consumer-visible model metadata" subsection beside the `/v1/models` documentation naming `role-selection-stable-v1`: `id` is the role pin (operator alias / future `advertise_as`); `kind` is a negative chat filter only; flat `tool_calling` and `context_length` are advisory; `slug` is diagnostic; `ModelInfo.raw` is debug-only.
- State the non-signals explicitly: `owned_by` is the constant `"local"`, `max_output` stays `null`, `thinking` stays `false`; nested `capabilities`, `metadata`, `components`, `path`, `bytes` have no typed consumer field; honkbox emits `"vision"` where the consumer checks `"image"` **[D]** — a consumer decision, not a wire change here.
- State the alias rule: pin to advertised `id`, never slug; requests still resolve either; alias collisions are hard errors.
- Cite `[V] crates/server/src/routes/catalog.rs:226-244` and the consumer paths from `consumer-model-metadata-passthrough-2026-12-06.md:73-97` as external evidence.

## Acceptance criteria

- Section exists with the five-item stable subset and at least three explicit non-claims (no capability/modality role eligibility, no provenance/variant selection, no auto role assignment).
- Every claim carries a `file:line` anchor; `bun run docs:check` exits 0.
- No DTO, route, config, generated TS, or runtime change; no `.plan` file created by this research lane.

## Dedupe

The three alias/mapping/provenance tickets above are server-side; this is consumption documentation.

git issue: 5747580
