# honkbox documentation

Plain `.md` in this directory is the canonical published form — no docs site,
no new dependencies, no CI gates beyond the link check. See
[`meta/docs-shipping.md`](meta/docs-shipping.md) for the shipping review
(plain `.md` vs GitHub Pages vs VitePress).

## Authority

`AGENTS.md` > current repository code > README > epics > tickets > docs.
Here, README means `.plan/README.md`. Current behavior is what the code does;
ticket status is a claim to verify. Anything here that disagrees with a
higher-authority source is wrong or aspirational and must be marked as such.

## Contents

| Path | Content |
| --- | --- |
| `guide/configuration.md` | Data dir, config file, model roots, env overrides, auth, logs, registry cache |
| `guide/operations.md` | Jobs, cancellation, SSE events, deployment topology, ComfyUI read surface |
| `guide/vendor-patch-stack.md` | Vendored toolchain: sync command, applied-patch ledger at the current pin, bump regression checklist, incident classes |
| `guide/openscad-jobs.md` | Typed OpenSCAD prop jobs, STL artifacts, manifests, cancellation, and loop-lore ownership |
| `guide/tesseract-ocr.md` | External Tesseract OCR engine: provisioning, probes, request, process limits, cache identity, licenses |
| `guide/media-capabilities.md` | ControlNet, vision chat (mmproj), audio formats |
| `guide/image-edit-contract.md` | Image edit v1 contract: supported img2img/inpaint, explicit unsupported ops, field/route refs (no wire change) |
| `guide/vision-backend-parity.md` | Vision/chat image-input parity by backend (llama.cpp mtmd / managed mmproj / ash-llm no vision) |
| `guide/recognition-rerank-audio-contract.md` | Recognition, rerank, OCR, STT/TTS/diarize/translation route contract matrix (inputs, requires, errors/limits) |
| `guide/capabilities-matrix.md` | Hand-authored matrix of `Capabilities` fields/feature flags grounded in `crates/api-types/src/api/capabilities.rs` |
| `guide/capability-matrix.md` | `features.*` flags and optional capability blocks: routes, preconditions, honest absent cases |
| `guide/content-provenance.md` | Embedded image records and unsigned C2PA-shaped job manifests |
| `guide/voice-clone-policy.md` | Voice cloning consent policy and its named rejection codes |
| `guide/realtime-envelopes.md` | Realtime envelope contract: SSE/WS/WT shapes, terminal states, backpressure |
| `guide/api-error-envelopes.md` | HTTP error envelopes per route family: OpenAI-shaped vs native plain text, named codes, pinned rows |
| `guide/consumer-contracts.md` | Consumer contracts: `role-selection-stable-v1` model metadata subset, embeddings/rerank pilot preconditions, `/v1/systemone` non-parity |
| `guide/openai-compat.md` | OpenAI-compatible request quirks: required model, ignored keys, images n clamp vs batch reject, speech pcm |
| `guide/threat-model.md` | Operator threat model: bearer-key boundary, cleartext scope, gate split, consent, fail-closed bind |
| `guide/migrating.md` | Moving state from sd-rip / `~/.honkbox` layouts |
| `guide/releases.md` | Cutting a release: signed tags, guard checks, artifacts, verification |
| `guide/llm-conversion.md` | LLM weight conversion and loading notes |
| `guide/outbound-timeouts.md` | Outbound HTTP timeout budgets per client |
| `guide/prompt-prefix-layout.md` | Prompt/KV prefix layout and reuse contract |
| `guide/recommended-models.md` | Curated model guide generated from the manifest + role metadata: roles, tiers, legal/lineage fields, unattended-install status (OD-31/OD-32) |
| `decisions/federation-auth-identity.md` | Federation auth/identity contract per deployment mode (LAN, tailnet, public gateway) |
| `decisions/federation-capacity-snapshot-schema.md` | `honkbox.mesh.load.v1` observational peer-capacity snapshot schema |
| `decisions/remote-execution-shim-boundary.md` | Verdicts on AI Horde / remote ComfyUI shims and typed seams |
| `decisions/remote-model-id-capability-mapping.md` | Cross-peer model id / capability mapping contract |
| `decisions/geometry-screener-metrics.md` | Geometry screener metric names and rejection codes: measurements only, no thresholds |
| `decisions/processing-history-ledger.md` | XDG processing-history ledger design: state-class root, CAS/signed-URL reuse, compression policy, reference-lease and open ODs |
| `meta/docs-shipping.md` | Shipping/generation review: plain `.md` vs Pages vs VitePress |

Planned, created when content exists: `spec/` (decisions and contracts),
`reference/` (CLI/API/config reference — link generated OpenAPI, never copy
it), `research/` (promoted `.tmp/research/Reviewed*.md` with an owner and
consumer).

`.plan/` owns task state; `docs/` explains. Cross-link by epic/ticket ID instead
of duplicating status. Do not copy `packages/web-ui/src/gen/`, `NOTICE`, or
OpenAPI into prose.

## API version policy

`api_version` on `GET /v1/capabilities` is the **wire-contract version**
(`"v1"`), deliberately independent of the crate `version` (which tracks
releases, not the wire shape):

- **Bump `api_version` only for an incompatible wire change**: a DTO field
  removal or type change, an error-code change, or a semantic change to an
  advertised capability flag.
- **Purely additive optional fields land under the existing version** (serde
  `skip_serializing_if` keeps them absent on older servers); the
  `codegen:check` idempotence gate keeps the generated schema honest.
- There is deliberately **no `min_client_api_version`**: the server serves
  exactly one contract and additive fields are feature-detected by presence,
  so a min field would duplicate `api_version` until the first breaking bump.
  Introduce it only if a bump ever ships with a real compatibility window.

Clients discover the rule machine-readably: it is embedded in the
`Capabilities` schema description (`crates/api-types/src/lib.rs`), which
flows into the served `GET /v1/openapi.json`.

## Current sources

- Repository rules: `AGENTS.md`
- Work items: `.plan/README.md` and its tickets/epics
- Canonical design research: `.tmp/research/` (gitignored scratch; promote on
  stability, not on length)
- Rust API docs: `bun run doc:rs`
- Generated TS reference: `bun run docs:api` (gated by `bun run docs:api:check`)

## Tooling

`bun run docs:check` (`scripts/docs-links.ts`) verifies relative file targets in
`README.md` + `docs/**/*.md`; it runs inside `bun run check` and the CI `Rustdoc`
job. Anchor fragments, external URLs, and links inside `.plan/` are outside its
scope. dprint handles TS and JSON only — Markdown formatting is not gated.
