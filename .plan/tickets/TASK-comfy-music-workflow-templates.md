# TASK: ComfyUI music/ambient workflow templates

Status: in-progress
Priority: P3
Epic: epic-audio-streaming
Owner: comfy-lane
Acceptance: pinned Stable Audio Open / MusicGen templates for ambient loops + SFX; manifest-hash + validation shape; consumption target loop-lore soundscape.
Verification: `cargo test --locked -p honkbox-server`
Links: `.tmp/research/audio-video-capabilities.md` §3/§4
Resources: per-test tmp dirs

## Change

- Add ComfyUI music/ambient templates (`ambient-loop`, `sfx-spot`) mirroring texture-template shape.
- Verify weights per-model before pinning.
- No license-gating in app scope; operator/company responsibility.
- Consumption target is loop-lore soundscape, not a route.


## Note (2026-12-03)

Manifest shard landed (`crates/server/assets/comfy_workflows/templates.json`,
companion README and offline parse test). Weight pinning and live validation
remain unverified; status stays proposed/in-progress. Acceptance is not
claimed.

## Outcome

written, UNVERIFIED (no build/test by operator order).

- `ambient-loop` and `sfx-spot` are rewritten as one Stable Audio Open 1.0
text-to-audio graph with different defaults (`seconds` 47.6 and 4.0), after
  `Comfy-Org/workflow_templates`
  `templates/audio_stable_audio_example.json` at
  `332f91f2ffd7a22f69fe3fd253d3c9244e905d83`. All seven classes are
  `Comfy-Org/ComfyUI` core at `91cc89caa2201433513ee155d4fda955d7347733`
  (`nodes.py`, `comfy_extras/nodes_audio.py`). `UNKNOWN_MUSICGEN` and the
  image-output placeholders are gone.
- Slots: `prompt` (required), `negative`, `seed`, `seconds`.
- Both loader inputs are documented placeholders (`operator-set-`), so the
  curated manifest loads for an operator who has not staged the weights.
- Output declarations accept `media_key: "audio"` with `flac` or `wav`.
  `content_type_for_name` already maps both to `audio/flac` and `audio/wav`.
  A downloaded audio output must carry its container magic (`fLaC`, or
  `RIFF` at 0 and `WAVE` at 8) or the job fails with `invalid audio output`
  and publishes nothing. MP3 and Opus are not accepted.
- `templates.lock.json` carries both graph digests and the sources they were
  authored against.
- Weights: the official template names `stable-audio-open-1.0.safetensors`
  (`Comfy-Org/stable-audio-open-1.0` at
  `3eb100708b423cf59fc5bf2a152f5cc1e7718062`) and `t5-base.safetensors`
  (`ComfyUI-Wiki/t5-base` at `3b4fe6ab1442ee7c2325de799d52608b74d287cd`).
  honkbox publishes no digest for either: the operator verifies the download
  at the first pin (`weights.lock.json`, from
  `TASK-comfy-template-weight-pinning`). No license gate: license and
  inference-use terms are the operator's responsibility.
- MusicGen is blocked and not shipped. ComfyUI core has no MusicGen nodes at
  the cited revision, and `ebrinz/ComfyUI-MusicGen-HF` at
  `c706601b2a487d4559f4f8931c8452eaeacc5763` fetches `facebook/musicgen-*`
  from HuggingFace at run time: that contradicts `runtime_fetch: false` and
  names no single staged file to pin.
- Consumption is the job bundle (artifacts), not a route.
- Tests: `crates/server/tests/comfy_workflows.rs` — audio output pinned,
  stored and recorded; missing container magic never publishes; output
  declaration pairs; the offline curated-manifest and lock-digest tests
  follow the new graphs.

Finalization commands:

- `cargo test --locked -p honkbox-server --test comfy_workflows`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`

Known risks:

- Nothing was compiled or run. The `SaveAudioAdvanced` `format` input is
  sent as the string `"flac"`, read from `comfy_api/latest/_io.py`
  (`DynamicCombo`) and never exercised against a live ComfyUI.
- `SaveAudioAdvanced` reports its file under the history key `audio`; a
  revision that changes that key or the `SavedResult` fields breaks output
  collection with `declared output absent`.
- The map-set tests now stage a fixture checkpoint because a placeholder
  template refuses to run; the shipped lock digest for
  `texture-image-to-pbr` no longer matches the digest those tests send.
- The two audio graphs differ from the official template only in node ids,
  file-name prefixes and the `sfx-spot` defaults.
