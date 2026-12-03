# TASK: llama.cpp slots save/load semantics spike for persistent-KV design

Status: done (2026-12-03; research spike only, no code)
Priority: P3
Epic: epic-persistent-inference-cache
Owner: unassigned
Acceptance: Research spike documents upstream `/slots` save/load semantics
  (what is captured, identity/mismatch rules, failure modes) and maps each
  onto the filed persistent-KV tickets as adopt/adapt/skip; no code.
Verification: `bunx markdownlint-cli2` on the spike note
Links: `.tmp/research/llamacpp-inference-stats-validation-wiring-2026-12-03.md`
  W12, `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/tools/server/server.cpp:212-214`
Evidence: `.tmp/research/llama-slots-semantics-spike-2026-12-03.md`
Resources: read-only; no GPU, no server runs required (operator run optional)

## Change

- Read the upstream slots handlers (save/load payload, slot id ownership,
  KV identity vs prompt mismatch behavior, eviction interaction) and write
  a dated `.tmp/research/` spike note.
- Map each behavior onto the already-filed persistent-KV tickets
  (`TASK-persistent-prompt-kv-cache-…`): adopt verbatim, adapt to the
  swap/ledger model, or skip with reason.
- Record the `/props` split decision input: which slot/capability facts
  honkbox already covers via `/health` + `/v1/capabilities` + `/v1/models`,
  and what (if anything) is missing.

## Acceptance criteria

- [x] Spike note names every upstream slots behavior with file/line provenance.
- [x] Each behavior has an adopt/adapt/skip verdict linked to a specific KV ticket.
- [x] No route, DTO, or test changes; follow-up tickets filed separately
  if the spike finds gaps.

[FACT] Resolved: handlers live in upstream `server-context.cpp` /
`server-task.*`; the vendored tarball only ships the route registrations.
Pin: llama.cpp `1c2adc75f619d05efc5d49ce08eaaa96272ebfa2`.

Licensing: neural-network weight/tokenizer license and inference-use
applicability are the operator's responsibility; honkbox records
digest/source and never clears, grants, or assumes a license.


git issue: 011e840
