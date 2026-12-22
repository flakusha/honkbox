# FEAT: Feature-graph staging to default (release set -> default, per OS)

Status: proposed
Priority: P0
Epic: epic-ash-server-wiring
Owner: unassigned
Acceptance: ash enters release, then Linux default, through staged gates;
win/mac default unchanged until winmac S1-S4. Build delta measured/stage.
Verification: per-OS combo link gate (default/release/no-default CPU legs);
bun run ci Linux leg; winmac ash-build/smoke jobs when present.
Links: DECISIONS §1.1/§2; PLAN-ash-default §1/§4; winmac §5.2/§6;
server Cargo.toml:128-147,215,224; ash-backend Cargo.toml:58-63; build.rs:37-56.

## Change

- Step 0 (blocking): llm-vulkan forward audit — keep/drop/gate the
  ash-llm->llm-worker/llm-vulkan forward (ash Cargo:58-63 vs server
  shed decision :139-147). Recorded decision; no Stage 1 before it.
- Stage 1: ash-llm (+ash-sd only if operator confirms §3 note) into
  release (Cargo:215); measure build delta (25 shaders + forward cost).
- Stage 2: Linux dogfood quarter (sister rows; non-blocking->blocking).
- Stage 3: ash-llm into default (Cargo:224) Linux-shaped via per-OS
  artifact feature sets (winmac §5.2; Cargo features aren't OS-conditional).
  Windows: after S1+S2. macOS: after S3+S4 GO only (Mac-3 = no flip).
- Precondition win/mac: checked-in SPIR-V (winmac §3.1) + regen-diff WITH
  binaries (INTERVIEW C10), so no leg needs glslangValidator.

## Acceptance criteria

- [ ] Step-0 decision recorded (no silent forward survives).
- [ ] Stage 1 green Linux release; delta recorded; defaults untouched.
- [ ] Stage 3 (after (g)): default Linux serves ash zero-config;
      win/mac sets unchanged until own gates pass.
- [ ] Any stage red on green leg => drop one stage (12-18 criteria).

## Outcome

Scope-check 2026-12-22 (wave1 P1-3/P2-4): NEEDS-DESIGN / decision-gated, not schedule-ready as implementation. Current master state matches the ticket preconditions: crates/server/Cargo.toml:217 release set still excludes ash-llm/ash-sd, and the ash-llm -> llm-worker/llm-vulkan forward still exists at crates/ash-backend/Cargo.toml:79, so Step 0 (keep/drop/gate the forward) is unrecorded and no Stage 1 has run. Overlap: P0-3 (FEAT-llm-ash-config-capabilities) capabilities rule compiled+configured+measured depends on which ash features are compiled into a build, so the Step-0 decision should land before or with P0-3 capabilities rows; Stage 3 (Linux default) is gated by TASK-ash-default-flip-gate evidence (P0-5 prep lane), not by this ticket alone. Schedule only a Step-0 decision lane now; Stages 1-3 stay blocked on that decision, operator confirmation for ash-sd in release (Stage 1 note), and flip-gate rows.

git issue: cad0ca5
