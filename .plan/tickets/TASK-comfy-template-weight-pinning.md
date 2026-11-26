# TASK: Pin ComfyUI template loader weights at load time

Status: proposed
Priority: P3
Epic: epic-comfyui-managed-runtime
Owner: unassigned
Acceptance: Template load resolves each loader node's weight path against staged roots, probes header + digest once, and stores the `(node → slug/digest)` map in the template record; job manifests cite pinned digests; a swapped weight file fails load instead of running silently.
Verification: `cargo test --locked -p honkbox-server --test comfy_workflows`, `bun run codegen:check`
Links: `.tmp/research/conversions-metadata-training-comfyui-load-coverage-2026-12-03.md` §5, `FEAT-comfyui-workflow-pipeline.md:164-170`, `TASK-comfy-custom-node-capability-gate.md`
Resources: fixture templates + tiny weight files; fake ComfyUI; no live instance, no GPU

## Change

- At template load, walk loader-node inputs (`CheckpointLoader`, `UNETLoader`, `CLILoader`, `VAELoader`, LoRA loaders), resolve each path against the operator's staged roots (never from the request — slots still cannot choose models), probe header + SHA-256 once, store the node→digest map alongside `graph_sha256`.
- Job manifests cite the pinned digests; template reload after a weight swap fails closed with a named error instead of serving new bytes under an old manifest hash.

## Acceptance criteria

- [ ] Fixture template loads with a complete node→digest map; swapping one weight file makes reload fail with the digest mismatch named.
- [ ] No per-job re-resolution, no upstream fetch, no graph passthrough, no proxy-boundary change; fake-server tests only.

[UNKNOWN] Full loader-node class list — cover the five named classes first, refuse unknown loader classes by name until enumerated.
