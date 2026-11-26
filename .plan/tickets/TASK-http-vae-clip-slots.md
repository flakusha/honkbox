# TASK: Optional vae/clip slugs on HTTP image endpoints

Status: proposed
Priority: P2
Epic: epic-sd-native-backend
Owner: unassigned
Acceptance: Image DTOs accept optional `vae` / `clip` slugs resolved through the CLI's `resolve_model`; engine receives them via the existing `Txt2ImgRequest.vae` field; omitted slugs behave byte-identically to today.
Verification: `cargo test --locked -p honkbox-server --bin honkbox image`, `bun run codegen:check`, `bun run check`
Links: `.tmp/research/conversions-metadata-training-comfyui-load-coverage-2026-12-03.md` §6, `crates/server/src/routes/images_generate.rs:878-879`, `crates/server/src/routes/images_edit.rs:572-573`, `crates/server/src/main.rs:211-213,879-934`, `crates/sd-core/src/lib.rs:852-853`
Resources: per-test temp dirs, port 0, `StubSd`; no GPU, no model downloads

## Change

- Add optional `vae` (+`clip` where the engine accepts it) slug fields to the image request DTOs; resolve through the same `resolve_model` the CLI `--vae` path uses; pass into `Txt2ImgRequest.vae` instead of the hardcoded `None`.
- Advertise availability in `Capabilities` additively; TS via codegen; Flux2-style split-component inference stays ComfyUI-only (deferred, not this ticket).

## Acceptance criteria

- [ ] Request without slugs renders identically to before (existing tests unchanged).
- [ ] Unknown slug → 404 naming the slug before any engine admission; no engine started.
- [ ] VAE tiling behavior unchanged; no new dependency, no bundled weights.

[UNKNOWN] Whether `clip` override is honored by all backends — pass through where supported, named 501 where the backend refuses.
