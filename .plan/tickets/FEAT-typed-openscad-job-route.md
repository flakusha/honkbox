<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# FEAT: Typed OpenSCAD job route

**Status:** In Progress
**Priority:** high
**Effort:** Medium
**Epic:** epic-external-tools
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Acceptance: POST /v1/jobs/openscad accepts a content-addressed SCAD artifact id, a bounded name/value variable map, a pinned engine contract, and one bounded output format; runs through the existing jobs/events lifecycle and supervised process group; publishes output.stl plus a path-free manifest only after durable artifact/status commit. No filesystem path, raw argv, include/library passthrough, network, generic exec, automatic install, or new Rust dependency. Missing OpenSCAD is a named 501; invalid source/params/version/output bounds are rejected before admission; cancel/timeout kills the process group and releases the lease. First slice: OpenSCAD to STL for loop-lore Blender import; OFF/SVG/3MF and CadQuery/Inkscape remain explicit non-goals. Research: ../loop-lore/.tmp/research/dcc-closed-loop-honkbox-2026-11-25.md (H-DCC1/H-DCC2).

**Context:**

loop-lore owns chat/persona/chat-context authoring; honkbox owns bounded execution, process supervision, artifact publication, and engine capability truth. Reuse the Blender job lifecycle and external-tool probes; do not build a general shell endpoint or a CAD feature graph in this slice.

**Acceptance Criteria:**

- [ ] Typed request accepts only a 64-hex SCAD artifact id, a bounded deterministic variable map, an OpenSCAD version contract, and `{format: "stl", maxBytes}`; no path, raw argv, includes, libraries, or network controls.
- [ ] Request/source/variable/version/output validation happens before job admission; absent OpenSCAD returns a named 501 without registering a job.
- [ ] The run uses the existing supervised process group and job lease; cancel/timeout kills the group, writes explicit terminal status, and releases the lease.
- [ ] Success publishes `output.stl` and a path-free manifest after durable `.part`/fsync/rename commits; failure never promotes partial STL output.
- [ ] API/OpenAPI and tests cover success, missing tool, invalid input, output bound, cancel/timeout, and manifest publication ordering.
