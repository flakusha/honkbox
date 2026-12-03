# TASK: llama.cpp server-compat parity decision (native vs attached-only vs refused)

<!-- markdownlint-disable MD013 -->

Status: done (2026-12-03; decision note `.tmp/research/llama-server-compat-parity-decision-2026-12-03.md`)
Priority: P3
Epic: epic-llm-expansion
Owner: unassigned
Acceptance: one dated decision record gives each upstream surface — `/tokenize`, slot monitoring (`/slots`), `/lora-adapters`, diffusers-tree import — a verdict of native route, attached-only, or named refusal, with the reason and the follow-up slice it implies; no endpoint is implemented by this ticket.
Verification: `bunx markdownlint-cli2` on the decision note; `giwt plan check-links`
Links: `.tmp/research/llama-server-compat-parity-decision-2026-12-03.md`, `.tmp/research/llamacpp-remaining-surfaces-2026-12-03.md` §1 R9, `.tmp/research/inference-provider-tooling-gaps-2026-12-03.md` G7, `vendor/llama-cpp-sys-4-0.12.0/llama.cpp/tools/server/server.cpp:205-219`, `FEAT-llama-server-client-backend.md`, `FEAT-tokenize-count-endpoint.md`
Resources: read-only decision note; no GPU, no server runs, no route or DTO change

## Decision (2026-12-03)

Recorded in `.tmp/research/llama-server-compat-parity-decision-2026-12-03.md`:
`/tokenize` native via `FEAT-tokenize-count-endpoint.md`; `/slots` attached-only
pending `TASK-llama-slots-semantics-spike.md`; `/lora-adapters` attached-only
with runtime apply unfiled; diffusers-tree import is a named refusal by
default, linked to `TASK-diffusers-tree-import-decision.md`. No route, DTO, or
capability change in this ticket.

## Change

- Record one verdict per upstream surface, each with a reason and a named follow-up:
  - `/tokenize`: native route — `FEAT-tokenize-count-endpoint.md` already owns the honkbox shape, so the decision only confirms it and links the ticket.
  - Slot monitoring (`/slots`, save/load): attached-only for now — upstream slot semantics are unproven (`TASK-llama-slots-semantics-spike.md`), so honkbox exposes no native slot surface until that spike lands.
  - `/lora-adapters`: attached-only — runtime adapter loading stays unfiled (R11), so honkbox advertises no adapter-management capability of its own.
  - Diffusers-tree import: named refusal by default — see `TASK-diffusers-tree-import-decision.md`; the decision here states the verdict and defers the rationale to that ticket.
- Each admitted native endpoint gets one thin follow-up slice through the existing route layer; each refusal names its error class. No broad llama.cpp route mirror is claimed.

## Acceptance criteria

- [x] Every one of the four surfaces has a verdict, a reason, and either a named follow-up slice or a named refusal.
- [x] No route, DTO, or capability change in this ticket; capability rows never claim an endpoint that is not implemented.
- [x] The diffusers row links `TASK-diffusers-tree-import-decision.md` instead of restating it.

[UNKNOWN] Upstream route layout at the pinned revision (the server splits its handlers across route files) — resolved while reading.
