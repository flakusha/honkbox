# FEAT: Material Maker headless probe (3rd external engine)

Status: in progress
Priority: P2
Epic: epic-external-tools
Owner: unassigned
Acceptance: `materialmaker --export` probe passes and is cached like Blender/ComfyUI; capabilities advertised only after probe.
Verification: `cargo test --locked -p honkbox-server`
Links: `.tmp/research/texture-creation-workflows.md` §3
Resources: per-test tmp dirs

## Change

- Add Material Maker to external-tools probe list (headless CLI export of `.ptex` graphs).
- Capability tokens `materialmaker/export` etc. only after passing probe.
- GPL tools remain subprocess-only; Material Maker is MIT and license-clean.
- honkbox is an inference provider; tool licensing is operator/company responsibility.
