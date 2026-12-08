# TASK: Admission dedupe analysis

Status: done (2026-12-08)
Priority: P3
Epic: epic-full-ai-cycle
Owner: unassigned
Acceptance: design-only dedupe-key field list plus must-NOT-coalesce counterexamples; implementation explicitly gated
Verification: `giwt plan check-links`
Links: `.tmp/research/determinism-extended-fields-2026-11-25.md`, `TASK-determinism-contract.md`
Resources: per-test tmp dirs; port 0; no shared state

## Change

- Design-only: define the in-flight admission dedupe key (content hash plus backend id, determinism profile, and output-format dims) with singleflight-style in-flight-only coalescing semantics; finished-artifact reuse is out of scope (separate cache decision).
- Document must-NOT-coalesce counterexamples: same content hash on different backends, streaming vs sync delivery expectations, side-effecting requests, and volatile-key-only differences that may coalesce [UNKNOWN: key completeness pending owner review].

## Acceptance criteria

- [x] Dedupe-key field list is published in the ticket.
- [x] Each counterexample states share vs no-share behavior.
- [x] Implementation is explicitly gated: no product code in this ticket.

## Design: in-flight admission dedupe key

Design-only, derived from `.tmp/research/determinism-extended-fields-2026-11-25.md`
and `TASK-determinism-contract.md`. Two admission requests coalesce onto
one in-flight inference job (singleflight) **only** when every field below
is equal. Coalescing is strictly in-flight-only: once a job finishes, its
artifact is never reused to answer a later request — finished-artifact
reuse is a separate cache decision and is explicitly out of scope here.

Dedupe key fields (all must match to coalesce):

1. **Content hash** — the canonicalized request payload (prompt/messages,
   image/conditioning inputs, sampler parameters that reach the backend).
2. **Canonical model/backend id** — the resolved backend slug (post
   alias/advertise_as resolution), not the raw request string: two names
   that resolve to the same backend coalesce; two backends never do.
3. **Determinism profile** — seed and the full determinism field set from
   the determinism contract (sampler chain, temperature/CFG, scheduling);
   a different seed or profile is a different job.
4. **Output-format dims** — response format/size/count/codec dimensions
   (image size and count, audio format/rate, text stop/max-token dims)
   that shape the produced artifact.
5. **Delivery mode** — streaming vs synchronous framing; a streaming
   consumer must observe its own token stream, not replay another's.
6. **Auth scope / consumer boundary** — the authenticated caller identity
   (or anonymous scope) the request was admitted under; one consumer's
   in-flight job never serves another's.

Must-NOT-coalesce counterexamples (each differs in a key field, so each
is a distinct job):

| Counterexample | Differing key field | Share? |
| --- | --- | --- |
| Same content hash, different backend (e.g. two allowlisted rerank slugs) | canonical model/backend id | no share — each backend owns its job |
| Same payload, one streaming client + one sync client | delivery mode | no share — the streaming client needs its own live stream |
| Same payload, but the request mutates server state (downloads, model refresh, side-effecting tool calls) | content hash covers only the payload, not effects | no share — side effects are never coalesced, period |
| Same payload, different authenticated consumers (or different scopes) | auth scope / consumer boundary | no share — cross-consumer job visibility is a security boundary |
| Same payload, different seed or determinism profile | determinism profile | no share — outputs are intentionally different |
| Same payload, different output format dims (e.g. 512px vs 1024px) | output-format dims | no share — different artifacts |

Volatile-only differences that MAY coalesce (fields outside the key):

- `request_id`, trace/`x-request-id`, and other correlation headers —
  re-generated locally, never part of the key.
- Client-side keep-alive/TTL hints that do not alter the artifact.
- Cosmetic field ordering or whitespace in the JSON body (the hash is
  over the canonicalized value, not the raw bytes).

Key completeness: **[UNKNOWN: pending owner review]** — the list above is
the design proposal; whether an additional field (e.g. residency/lease
context or per-slot GPU binding) must enter the key is not decided.

Implementation gate: **no product code in this ticket.** Landing the
singleflight admission dedupe requires a separate feature ticket that
re-opens this key list for owner review first.

## Outcome

Done 2026-12-08 (lane `feat/consumer-contracts-2026-12-08`). Design
embedded above: six-field dedupe key (content hash, canonical model/backend
id, determinism profile, output-format dims, delivery mode, auth
scope/consumer boundary), singleflight in-flight-only semantics with
finished-artifact reuse explicitly out of scope, six must-NOT-coalesce
counterexamples vs the volatile-only differences that may coalesce,
key completeness marked `[UNKNOWN: pending owner review]`, and
implementation explicitly gated to a future feature ticket. Zero product
code, zero route/DTO change. Gates: `bun run plan:index:validate` EXIT 0,
`bun run plan:index` + `plan:index:check` EXIT 0, `bun run
audit:plan-refs` EXIT 0, `git diff --check` EXIT 0.

Neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license.


git issue: 292d8d1
