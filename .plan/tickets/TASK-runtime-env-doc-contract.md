# TASK: document runtime env vars read outside config load

Status: Done
**Scope:** Document runtime env vars read outside config load in configuration guide
Priority: P2
Epic: (none)
Owner: unassigned
Acceptance: `docs/guide/configuration.md` (and example where useful) documents the runtime env vars that server code reads outside `config::load`, with scope/default/security semantics matching code.
Verification: `rg -n "HONKBOX_MATTING_URL|HONKBOX_VAD_MODEL|HONKBOX_ASH_CLIP_VOCAB_DIR|HONKBOX_FACE_ENABLED|HONKBOX_OIIO_BIN|HONKBOX_MAKETX_BIN|HONKBOX_ASSET_PACK_MIRROR|LLAMA_API_KEY|GGML_VK_VISIBLE_DEVICES" docs/guide/configuration.md honkbox.example.toml`; `bun run check`
Links: `.tmp/research/config-cli-env-surface-2026-12-05.md`; `.tmp/research/config-toml-internal-interfaces-2026-12-05.md`; `crates/server/src/routes/image_ops_exec.rs:139-144`; `crates/server/src/routes/audio_transcriptions.rs:393-404`; `crates/server/src/routes/images_generate.rs:105-113`; `crates/server/src/routes/recognition.rs:31-45`; `crates/server/src/texture_postprocess.rs:24-40`; `crates/server/src/asset_packs.rs:127-152`; `crates/server/src/llm_attached.rs:81-90`; `crates/server/src/main.rs:955-961`
Resources: docs/example only; no runtime behavior change

## Change

- Document the runtime-read env vars missing from the config guide/example, with exact semantics:
  - `HONKBOX_MATTING_URL` (`routes/image_ops_exec.rs:139-144`): optional sidecar base URL read per request; unset/empty means matting op returns the existing 501/unavailable path.
  - `HONKBOX_VAD_MODEL` (`routes/audio_transcriptions.rs:393-404`): optional VAD model path read per request; missing/unloadable falls back to fixed windows.
  - `HONKBOX_ASH_CLIP_VOCAB_DIR` (`routes/images_generate.rs:105-113`): required for ash tokenizer digest/cache identity when ash image generation is used; missing yields the existing error path.
  - `HONKBOX_FACE_ENABLED` (`routes/recognition.rs:31-45`, `:143`): operator opt-in (`1`/`true`) and also requires compiled face backend + data dir.
  - `HONKBOX_OIIO_BIN` / `HONKBOX_MAKETX_BIN` (`texture_postprocess.rs:24-40`): optional texture tool binary overrides; defaults are `oiiotool` / `maketx` on `PATH`; probe is frozen after first use (`LazyLock`).
  - `HONKBOX_ASSET_PACK_MIRROR` (`asset_packs.rs:127-152`, `routes/asset_packs.rs:101,128`): optional mirror base URL; only curated origin or configured mirror accepted.
  - `LLAMA_API_KEY` (`llm_attached.rs:81-90`): optional bearer sent only to the attached loopback llama-server; never forwarded as honkbox auth.
  - `GGML_VK_VISIBLE_DEVICES` (`main.rs:955-961`): sd.cpp Vulkan device-selection hint only (not a honkbox config key); document as operator hint, not a managed default.
- Add a short "runtime-read (not hot-reloaded config)" note distinguishing per-request/per-call reads from startup/config-stage reads, matching the research inventory.

## Acceptance criteria

- [ ] Each env var above appears in `docs/guide/configuration.md` with: scope (request-time/startup-hint/probe-time), default, and security/operational note where relevant.
- [ ] Docs state `LLAMA_API_KEY` is sent only to the attached loopback llama-server and is never forwarded as honkbox API auth.
- [ ] Docs state texture tool envs are read for binary resolution and the probe is process-lifetime (`LazyLock`), so changes after first probe do not take effect.
- [ ] Docs state `HONKBOX_FACE_ENABLED` is an operator opt-in gate and not sufficient alone without compiled backend/data dir.
- [ ] `honkbox.example.toml` remains config-only (no fake TOML keys for env-only knobs) but may include a brief comment pointing to the env-var section.

## Caveats

- These vars are runtime env reads, not `FileConfig` keys; do not add them to the TOML schema.
- `HONKBOX_REGISTRY_DB` is documented but owned by `crates/registry` (not server config load); keep it out of this ticket except as an existing registry note if already present.
- `PATH` and `RUST_LOG` are standard process envs; no honkbox-specific contract change.

## Non-goals

- No new env vars or behavior changes.
- No secret-value logging or config plumbing for these vars.
- No registry-crate refactor for `HONKBOX_REGISTRY_DB`.


git issue: ec726bb

**Resolved:** 2026-12-07 registry-driven close: git issue ec726bb (registry tip: aebfd861 Konstantin Fedotov Close issue)
