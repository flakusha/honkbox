# TASK: Decide DeGrid stage home behind existing probe

Status: postponed
Priority: P3
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: one recorded decision assigns the absent DeGrid cleanup stage to either (a) the server output path when it is deterministic decoded-buffer pixel math, or (b) an operator-authored ComfyUI template plus class preflight when exact node semantics are required; the decision names the existing `probe_comfyui` gate, keeps the feature default-off in server config and adds no per-family template, new probe, weight or route.
Verification: filing gates `bun run plan:index`, `bun run plan:index:check`, `giwt plan check-links`, `bun run audit:plan-refs`, `bunx markdownlint-cli2 .plan/tickets/TASK-ash-degrid-stage-home-decision.md`; no cargo command is claimed because no code is added.
Links: `.tmp/intercom/RESEARCH-NOTE-VENDOR-INTEGRATIONS-2026-12-04.md` section (c); `.tmp/research/ash-qkm-gaps-stage2-2026-12-04.md` §4; `crates/server/src/routes/apps/workflow_templates.rs:1-14`; `crates/server/src/routes/apps/workflow_run.rs:12,341-373`; `crates/external-tools/src/lib.rs:642`.
Resources: none; decision-only, with no template file, ComfyUI process, port, database, GPU, model, network or build in this cycle.

## Scope

There is no `DeGrid`/`degrid` stage in `crates/` and no per-family node template
in code; templates are operator-authored files under
`<data_dir>/comfy_workflows/templates.json` with closed typed slots, and
`workflow_run.rs` performs class preflight before `/prompt`. The probe layer
already exists (`probe_comfyui` in `external-tools/src/lib.rs:642`). The
decision therefore picks an existing home; it does not create a third one.

## Unknowns

`[UNKNOWN]` whether the required cleanup is NumPy-level deterministic pixel
math or version-sensitive ComfyUI-DeGrid node behavior. Both branches are
recorded with their trigger; no tolerance, VRAM floor or node-class pin is
invented (`INFERENCE` only where the source doc states it).

Deferred; no Ash full-backend build in this cycle.

git issue: dbfa1b5
