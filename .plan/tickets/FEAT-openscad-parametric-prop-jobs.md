<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# FEAT: OpenSCAD parametric prop jobs

<!-- markdownlint-disable MD013 -->

Status: done
**Priority:** medium
**Effort:** Large
**Epic:** epic-external-tools
**Tags:** openscad, dcc, loop-lore
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

## Consumer and ownership

Loop-lore's `TASK-openscad-parametric-render-via-cli-allowlist` is the named consumer. loop-lore owns typed intent, authorization, approval, asset identity and retry policy. honkbox owns tool discovery, the closed recipe profile, admission, process supervision, cancellation, artifact identity and manifest-last publication. This ticket does not add a loop-lore job ledger or a generic DCC framework.

## Change

- Discover an operator-provisioned OpenSCAD executable and report its exact version plus one `parametric_mesh` capability only after a successful bounded probe.
- Add `POST /v1/jobs/openscad` with a closed `prop/v1` request: bounded box/cylinder parameters, STL output, optional exact engine version pin, idempotency key, deadline and output-byte cap.
- Generate the SCAD recipe inside honkbox from validated typed values. Reject unknown fields, non-finite/out-of-range values, raw SCAD, caller paths, caller argv and unsupported formats before admission.
- Run the fixed OpenSCAD argv under the existing supervisor and a dedicated CPU admission slot; publish the STL and a path-free `manifest.json` with recipe/tool versions, recipe digest, canonical parameters, artifact hash/size/role and warnings.
- Make failed, cancelled, timed-out and publication-incomplete outcomes terminal and fetchable without a success manifest or success artifact event.
- Document the consumer contract and cross-link loop-lore's existing OpenSCAD ticket plus honkbox's engine-export bundle work.

Status evidence: tests/openscad_jobs.rs + routes/openscad*.rs on master; acceptance boxes ticked in-ticket (reconciled 2026-11-29)

- [x] Missing/mismatched OpenSCAD, malformed parameters, oversize output, timeout and cancel fail closed with named statuses.
- [x] Duplicate submit with the same consumer/idempotency key executes once; changed parameters conflict; another consumer cannot replay the first consumer's result.
- [x] A deterministic box/cylinder fixture produces a valid bounded STL whose bytes are independently hashed and match the manifest.
- [x] No caller-controlled SCAD, Python, path, argv, shell string or plug-in reaches the process.
- [x] Success is published only after artifacts and manifest are durable; failed/cancelled/partial runs publish no success asset.
- [x] Capability and limits DTOs match the mounted route and enforced bounds; generated TypeScript/OpenAPI are current.
- [x] Targeted external-tools, API-type and server tests pass; documentation names the exact request/response and verification commands.

## Dependencies and relations

- Epic: `epic-external-tools.md`.
- Consumer: loop-lore `.plan/tickets/TASK-openscad-parametric-render-via-cli-allowlist.md`.
- Downstream: `FEAT-game-engine-export-bundles.md`, `TASK-mesh-qa-and-repair-chain.md` (loop-lore), and Blender import/UV/material stages.
- Reuse: `TASK-external-tool-registry.md`, `TASK-process-supervisor.md`, artifact registry, job registry, atomic bundle helpers and the Blender manifest-last pattern.

## Non-goals

Printer actuation; CadQuery/FreeCAD; arbitrary SCAD/Python execution; GUI/MCP control; native CAD round-trip; mesh repair; engine import/build; automatic tool installation; a second artifact or run protocol.

## Verification

- Live local OpenSCAD 2025.01 probe and box/cylinder CLI exports passed;
  published binary STLs were independently parsed and hash-checked.
- `openscad_jobs` integration target: 214 passed; `blender_jobs`: 212 passed;
  `capabilities`: 230 passed. The external-tools suite also passed.
- `bun run codegen:check`: generated TypeScript and OpenAPI are current.
- Contract review added the enforced `min_dimension_mm` and `min_segments`
  capability fields so loop-lore validates against the same inclusive bounds.
- The server test binaries were built with
  `-C link-arg=-Wl,--allow-multiple-definition` because the vendored
  `llama-cpp-sys` archive exposes duplicate `gml_backend_*` symbols in this
  environment. The workaround affects linking only; tests ran against the
  current source.
