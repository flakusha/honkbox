# TASK: Optional vae/clip slugs on HTTP image endpoints

Status: done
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

- [x] Request without slugs renders identically to before (existing tests unchanged).
- [x] Unknown slug → 404 naming the slug before any engine admission; no engine started.
- [x] VAE tiling behavior unchanged; no new dependency, no bundled weights.

[UNKNOWN] Whether `clip` override is honored by all backends — pass through where supported, named 501 where the backend refuses.

## Outcome

Written, UNVERIFIED (no build/test by operator order). Additive only:
optional `vae`/`clip` on `ImagesGenerationRequest` (DTO, kind-agnostic
like the CLI) + `ImageEditUpload` multipart fields; `resolve_vae_clip` in
`routes/images_inputs.rs` (catalog resolution, license gate, 404 unknown /
412 license / 501 `vae_clip_unsupported` for non-sd-cpp, all before engine
admission); pass-through into both `Txt2ImgRequest` sites;
`StubPipeline` refuses set `vae`/`clip` with `UnsupportedConditioning`
(engine-side selection); additive `features.vae_clip` in `Capabilities`
(sd-cpp truth). Tests: 404/501/pass-through + whitespace-omitted
(generations), 404/501 (edits), flag agreement + cross-check pin,
`capabilities-v1.paths` leaf added. Omitted slugs render byte-identically
(`None` flows as before; cache key covers the new fields via the request
hash). Verify with: `cargo test --locked -p honkbox-server --bin honkbox`,
`--test images --test edits --test capabilities`, `bun run codegen:check`
(regenerates `packages/web-ui/src/gen/api-types.ts`, stale until then),
`bun run check`. Risks: clip-on-stub semantics is the ticket's [UNKNOWN]
— resolved as 501 for every non-sd-cpp backend including ash; `clip` kind
is deliberately unrestricted (CLI parity); GDScript-adjacent spellings
n/a.


## Gates run (2026-12-13, gap-closing lane)

- `cargo test --locked -p honkbox-server --no-default-features --test images vae` EXIT 0 (3 passed).
- `cargo test --locked -p honkbox-server --no-default-features --test edits vae` EXIT 0 (1 passed).
- `cargo test --locked -p honkbox-server --no-default-features --test capabilities vae_clip` EXIT 0 (1 passed).
- `bunx tsc --noEmit` EXIT 0; the generated `vae`/`clip` fields and `vae_clip` flag are already present in `packages/web-ui/src/gen/`.
- Not run in this focused lane: `bun run codegen:check`, `bun run check` (heavy default-feature integration gates; see the gate log).
