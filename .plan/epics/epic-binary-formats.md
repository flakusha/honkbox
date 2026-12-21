# EPIC: Binary formats and containers

Status: in progress
Priority: P1
Owner: unassigned
Research: `.tmp/research/media-handling-consolidated-2026-11-24.md`,
`.tmp/research/model-identity-license-download-2026-11-25.md`

## Scope

One format registry, safe artifact transport, and container limits for images,
video frames, SVG/ORA, GLB/splats, and opaque project blobs. Advertise read/write
capabilities from compiled code and configured tools, not from README prose.

## Tickets

- `TASK-format-registry.md` — done: name/MIME/magic/limits registry (P1).
- `TASK-format-capability-advertisement.md` — done: expose formats in capabilities (P1).
- `TASK-container-safety.md` — done: zip/ORA/GLB entry + decompression caps (P1).
- `TASK-binary-artifact-api.md` — done: chunked upload + Range download (P2).
- `TASK-svg-ora-support.md` — done: safe SVG/ORA read path (P2).
- `TASK-model-format-validation.md` — done: GLB/splat validation gate (P2).
- `TASK-model-license-registry.md` — license registry + product/manifest rendering (done 2026-11-20).
- `TASK-nc-weight-gate.md` — refuse NC-flagged artifacts + stamp manifests (done 2026-11-20).
- `TASK-model-provenance-contract.md` — done: header/path/digest identity, persisted confidence/reason, component graph, exact license binding and existing-gate territory/revenue result (P1).
- `TASK-download-options-contract.md` — done: cross-epic dependency from `epic-external-tools`: full revisions, expected digests, staged-tree probe/commit and secret-safe provider options (P1).

Remaining open children (re-checked 2026-12-20, ompwave-d epic-rows): `TASK-exr-format-support.md` (in progress). `TASK-split-gguf-group-merge.md` is done. In-progress only — provenance-adjacent follow-up keeps this epic open.

## Acceptance

Magic bytes win over extensions; decompression bombs and path traversal are
rejected before extraction; no unbounded base64 body enters a job. Model identity
is evidence-based and persisted: ambiguous/unknown provenance never becomes a
license or redistribution claim, restricted weights are never auto-fetched or
bundled, and multi-file downloads become catalog-visible only after every digest
and component probe passes. Salvo auth middleware remains the
server-side boundary: downloads/refresh require admin scope, reads require read,
and rejected credentials/scopes cause no registry or filesystem mutation.

## Verification

`bun run test:server`, `cargo test --locked -p honkbox-server`, `bun run lint:rs`;
malformed fixture corpus generated locally.

## Non-goals

Native `.blend`/`.kra`/`.xcf`/`.sbsar` parsers, arbitrary URL fetch, and new
decoder deps without `deny.toml` approval.

## Verified (ompwave-d epic-rows, 2026-12-20 — base master f138a773dab54b47065c571e2f35a2e1df316bb0)

- docs reconciliation from ticket-header reads; no gates run.
- 10 child rows/lines updated to state each named ticket's actual `Status:` header (e.g. `— done:`, `— in progress:`, `— blocked:`, `— not started:`); row text otherwise verbatim.
- Every status taken from the ticket file's `Status:` header read in this worktree (`.plan/tickets/`); no ticket file, epic Status line, box, or priority was changed.
- No index regeneration (`plan:index`/`giwt sync`/`git issue` not run); generated `.plan` artifacts untouched.
