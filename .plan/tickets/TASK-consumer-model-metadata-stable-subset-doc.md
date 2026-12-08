# TASK: Document the consumer-visible model metadata stable subset

<!-- markdownlint-disable MD013 MD034 -->

Status: done (2026-12-08)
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

## Outcome

Done 2026-12-08 (lane `feat/consumer-contracts-2026-12-08`). Added
`docs/guide/consumer-contracts.md` (linked from `docs/README.md` and
cross-linked beside the `/v1/models` quirks in `docs/guide/openai-compat.md`)
with the `role-selection-stable-v1` subsection: the five-item stable subset
(`id` role pin `[V] catalog.rs:226-230`, `kind` negative chat filter only
`[V] catalog.rs:232`, advisory flat `tool_calling`/`context_length`
`[V] catalog.rs:214-216,222-225,234,240`, `slug` diagnostic `[V] catalog.rs:231`,
`ModelInfo.raw` debug-only), the non-signals (`owned_by` constant "local"
`[V] catalog.rs:233`, `max_output` null `[V] catalog.rs:235-237`, `thinking`
false `[V] catalog.rs:238-239`, no typed consumer field for nested
`capabilities`/`metadata`/`components`/`path`/`bytes`, and the honkbox
`"vision"` vs consumer `"image"` vocabulary decision), three explicit
non-claims (no capability/modality role eligibility, no provenance/variant
selection, no auto role assignment), and the alias rule (pin to advertised
`id`, never `slug`; requests resolve either `[V] openai_chat.rs:78-81`;
alias collisions are hard errors `[V] bindings.rs:120-123,185-191`).
No DTO, route, config, generated TS, or runtime change. Gates: `bun run
docs:check` EXIT 0, `bun run plan:index:validate` EXIT 0.

git issue: 5747580
