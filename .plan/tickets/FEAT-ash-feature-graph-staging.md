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

(pending)

git issue: cad0ca5
