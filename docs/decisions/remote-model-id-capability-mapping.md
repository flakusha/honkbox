# Decision: cross-peer model id / capability mapping (2026-12-08)

Status: accepted (decision record; no runtime change in this record).
Ticket: `.plan/tickets/TASK-remote-model-id-capability-mapping.md`.
Grounding: `.tmp/research/federation-model-name-capability-mapping-2026-12-05.md`
(§2-§5) and code at master `a6c91e68`.

## Core statement

**No implicit remote-id-to-local-slug mapping occurs, and string equality
alone is insufficient for cross-peer routing.** Today's reroute forwards the
request `model` string unchanged — it is read only to derive scope/group
hints, never rewritten or matched to a peer identity
(`crates/server/src/routes/mesh.rs:193-205`, forward loop `:224-235`). Mesh
discovery is observational string dedupe of reachable model ids, not an
identity contract (`crates/server/src/mesh_discovery.rs:40-117` entry
parsing, `:257-377` observation/advertisement). Backend resolution is
local-slug-only with a loud exit on unknown slugs and no remote seam
(`crates/server/src/backends.rs:61-91` and the SD/STT/TTS constructors at
`:172-260`). This record keeps that behavior and defines the contract a
future implementation must follow.

## Verdict per seam

| Seam | Verdict | Contract |
| --- | --- | --- |
| `canonical_id` | ACCEPT (contract only) | `canonical_id` = the existing registry slug, grammar `<kind>:<posix-relative-path>` from the owning root (`llm:`/`comfy:`/`stt:`/`tts:`/`ocr:`). Source of truth: the local registry scan. Honkbox never invents a canonical id from a peer's wire name. |
| `remote_bindings[] {peer, remote_id}` | ACCEPT (operator-declared only) | Explicit per-peer binding rows extending the existing `[[models.entry]]` block; `peer` must name a configured `[[mesh.upstreams]]` entry; duplicates of `(canonical_id, peer, remote_id)` rejected; reject-on-invalid config, no half-applied table; binding removal is the rollback. No auto-inference, ever. |
| Capability-normalized eligibility | ACCEPT | A remote candidate is eligible only if its advertised/declared capabilities satisfy the request first; name/remote-id match is a secondary filter. Routing never forwards because two strings are equal. Unknown/ambiguous mapping is a named 4xx, not silent fallback. |
| Digest / provenance | ACCEPT (optional, never fabricated) | A content digest/provenance id is included when known and recorded with the binding; when absent the binding stays usable but the response/reason must record "no digest attestation". A digest is required (and mismatch refuses) only when the request itself pins one. |
| Leakage / opt-in | ACCEPT (default least-disclosure) | Cross-peer advertisement of ids/aliases/capability details is opt-in per binding (`advertise`-style flag, default deny for remote bindings); mesh discovery observation stays as-is; absolute paths, bytes, license text, and private model lineage must not cross a peer boundary. Reroute decisions must stay explainable (which binding/capability rule matched) without logging secrets or prompts. |

Rationale in one line each: slug is already the stable local identity; only
operators can know which peer name means "the same model"; capability-first
eligibility prevents quant/modality/license confusion; fabricated digests
would be lies; names are sensitive topology hints.

## Freshness / TOCTOU

Binding validity is checked at route time against the peer's current
reachability/freshness (same freshness rules as
`crates/server/src/mesh_discovery.rs:85-141`), never at discovery time only.
A stale peer makes the binding ineligible for that request.

## Follow-up slice (one, smallest)

Proposed ticket (to be filed when picked up): operator-declared remote
bindings — config schema/validation for `remote_bindings[]` on
`[[models.entry]]` with reject-on-invalid rules and eligibility
capability-check wiring, plus fixture tests. No reroute rewriting, no
advertisement change in that slice; the capability-normalized reroute
rewrite is a deliberate later slice, not part of it.
