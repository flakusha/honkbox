# TASK: VRAM budget excludes incoming host

Status: proposed
Priority: P3
Epic: epic-full-ai-cycle
Owner: unassigned
Acceptance: for a same-slot replacement, residency VRAM arithmetic sums only other hosts and floors at zero, so a replacement whose incoming model is the sole resident is admitted while a genuinely full budget still rejects; the rule is pinned by a table-driven ledger test and no new route or dependency appears.
Verification: `cargo test --locked -p honkbox-residency --lib`, `cargo test --locked -p honkbox-server --test residency`, `cargo test --locked -p honkbox-server --test models`
Links: `.tmp/intercom/RESEARCH-NOTE-VENDOR-INTEGRATIONS-2026-12-04.md` section (b); `.tmp/research/amuseai-infra-patterns-2026-12-04.md` §A.6; `crates/residency/src/lib.rs:136-177,745-752` (`Demand`, `enqueue`); `crates/server/src/routes/capabilities.rs:38-76`; `TASK-memory-readout-bytes.md` (additive readout fields, distinct), `TASK-multi-gpu-device-axis.md` (device axis, distinct)
Resources: per-test local ledger with synthetic byte demands; no physical GPU, process, network or shared ledger

## Scope

Adopt only the exclude-incoming-host arithmetic rule on honkbox's demand/lease path. `[UNKNOWN]` the current ledger has no per-host memory map; the ticket must establish how a replacement is represented before changing any budget math.

- In the replacement computation, exclude the incoming host's own demand from the "other residents" sum and clamp the remainder at zero.
- Keep existing rejection behavior when other residents actually consume the budget; never turn a real over-commit into an admission.
- Report the admitted/excluded bytes in local diagnostics only; no new public response field or capability flag is required by this ticket.

Deferred, not MVP scope: the research note classifies this as a future vendor-level lead; no Amuse code or binary is vendored.

## Non-goals

No new HTTP route, dependency, physical-device probe, GPU benchmark or change to the additive residency readouts of `TASK-memory-readout-bytes.md`.

git issue: ad8c18c
