# FEAT: Material Maker headless probe (3rd external engine)

Status: in progress
Priority: P2
Epic: epic-external-tools
Owner: unassigned
Acceptance: `materialmaker --export` probe passes and is cached like Blender/ComfyUI; capabilities advertised only after probe.
Verification: `cargo test --locked -p honkbox-server`
Links: `.tmp/research/texture-creation-workflows.md` §3
Resources: per-test tmp dirs

## Outcome (2026-12-03)

Code landed on master via `c7c5753` (Material Maker export probe), `ee76a33`
(reload lint after new probe) and `83d52bf` (external tool count raised to
eight); the source branch was patch-equivalent and its worktree removed.
Status stays `in progress`: a live `materialmaker --export` probe against an
installed binary is operator-gated and has not been run, so capabilities must
not be advertised as proven. Do not mark done until that probe passes.

## Change

- Add Material Maker to external-tools probe list (headless CLI export of `.ptex` graphs).
- Capability tokens `materialmaker/export` etc. only after passing probe.
- GPL tools remain subprocess-only; Material Maker is MIT and license-clean.
- honkbox is an inference provider; tool licensing is operator/company responsibility.


git issue: 9d26eb5
