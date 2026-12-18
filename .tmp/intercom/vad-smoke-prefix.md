# vad-smoke-prefix: WS2 VAD/ONNX smoke + ORT prefix assembly tooling (2026-12-18)

Owner lane WS2. Evidence for `NOTE-lto-followups-2026-12-18.md` items 2–3.
No `Cargo.toml`/`scripts/install.ts`/`vendor_patches/`/`vendor.manifest.toml` touched.

## JOB A — real VAD/ONNX workload smoke

How VAD runs: `crates/audio-worker/src/vad.rs` — `SileroVad::load` builds an
`ort::session::Session` (`commit_from_file`), `spans()` feeds 512-sample
16 kHz windows with `input`/`state`(`[2,1,128]`)/`sr` tensors and reads
`output`/`stateN` per frame; docstring pins the **Silero v5** interface.
Sole production caller: `crates/server/src/routes/audio_transcriptions.rs`
`vad_windows()` behind `audio-vad` feature + `HONKBOX_VAD_MODEL` env.

Model search (bounded): no `*.onnx` anywhere in repo (excluding vendor/target)
or `~/.local/share/honkbox/` (only `bin/`, `lib/`); only Silero artifact in-tree
is audio.cpp's safetensors weights (not an ONNX model). Downloaded real models:

| Model | Source | sha256 | Size |
|---|---|---|---|
| silero_vad.onnx (master = v6) | `snakers4/silero-vad@master/src/silero_vad/data/` | `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31` | 2.1M |
| silero_vad.onnx v5.1.2 | `snakers4/silero-vad@v5.1.2/src/silero_vad/data/` | `2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f` | 2.2M |

Runs (all `ORT_LIB_PATH=~/.local/share/honkbox/lib/onnxruntime-1.31.0-static/lib
ORT_SKIP_DOWNLOAD=1 ORT_OFFLINE=1 CARGO_TARGET_DIR=/tmp/honkbox/cargo-vad-smoke`, `--locked` where workspace):

| Command | Exit | Evidence |
|---|---|---|
| `cargo test --locked -p honkbox-audio-worker --no-default-features --features vad vad::` | 0 | 6 passed/0 failed — dev profile links ORT with **no** duplicate-symbol error (allow-multiple-definition is LTO-only) |
| smoke harness (`.tmp/honkbox-vad-smoke/smoke/`, path-dep on audio-worker `vad`) + v6 model | 0 | session loaded; silence/noise/synthetic-voiced 0 spans (correct rejection); LibriSpeech wav **0 spans** — v6 model silently under-fires through the v5-shaped honkbox code |
| same harness + v5.1.2 model + `vendor/audio-cpp-sys-0.9.0/audio.cpp/assets/asr_validation/librispeech/librispeech_test_clean_6930-75918-0000.wav` (56080 samples @16k) | 0 | **3 spans**: `[672,864) [928,1312) [1472,3424)` ms; bounded(300ms): 10 spans; `VAD_SMOKE_OK` |

Logs: `.tmp/honkbox-vad-smoke/{unit-tests,smoke,smoke-wav,smoke-wav-v5}.log`.
Notes: harness is throwaway scratch (gitignored `.tmp/`), not landed.
ort allows one environment per process (`only one environment is allowed per
process` on second `SileroVad::load`) — pre-existing `vad.rs` shape, noted not fixed.
Installed LTO binary was **not** re-exercised end-to-end (dev-profile linkage +
real session/inference through honkbox VAD code satisfies the item-2 criterion;
the server STT route additionally needs a whisper/ASR model, out of scope here).
Finding for director: pin a v5.x Silero model in `HONKBOX_VAD_MODEL`; v6-from-master
degrades to fixed-window fallback silently (route falls back when no spans).

## JOB B — `scripts/assemble-ort-prefix.ts`

Design (bun, strict TS, optique CLI via `scripts/lib/cli.ts`, no new deps):
dest defaults to `defaultLayout(env).prefix/lib/onnxruntime-1.31.0-static`
(reuses exported `defaultLayout` from `scripts/install.ts`, no second resolver).
Source order: `--lib`/`--header` flags (header also `HONKBOX_ORT_HEADER`) →
pyke dfbin cache `$XDG_CACHE_HOME|~/.cache/ort.pyke.io/dfbin/<target>/<dist>/`
(pinned `none`-features dist dir preferred) → download
`https://cdn.pyke.io/0/pyke:ort-rs/ms@1.31.0/<target>.tar.lzma2` (URL+dist-hash
read from ort-sys 2.0.0-rc.15 `build/download/dist.tsv` in the cargo registry)
and `https://raw.githubusercontent.com/microsoft/onnxruntime/v1.31.0/include/onnxruntime/core/session/onnxruntime_c_api.h`.
All pinned sha256 verified before any write (lib `184360ce…`, header
`43d584f5…`, dist `02aac0d3…`); header must contain `OrtGetApiBase`.
Manifest: computed sha256s, `kind=static`, `backend_flags=cpu`,
`source_rev=onnxruntime-v1.31.0`, `patch_hashes=` empty, `abi_sentinel=OrtGetApiBase`,
`target_triple` from `rustc -vV` (spawned). Writes via staging dir + rename;
refuses non-empty dest unless `--force`. `--dry-run` prints plan, no writes/network.

Gotcha found by live test: the dfbin tarball is a **raw LZMA2 stream**
(Deno-tar payload), not an xz container — `tar -xJf` fails (`File format not
recognized`). Extraction is `xz -dc --format=raw --filters=lzma2=dict=64MiB`
(stdout redirected to a file fd; pipe buffer overflows at 111 MB decoded) then
`tar -xf`. Requires system `xz`+`tar`.

Validation (all exit 0):

| Command | Exit |
|---|---|
| `bun test scripts/assemble-ort-prefix.test.ts` | 0 (8 pass: sha256 vector, URLs, default dest, manifest shape, cache prefer-pinned, dry-run no-write, assembly+refuse/--force, sentinel reject) |
| `bunx dprint fmt` + `bunx oxlint --max-warnings=0` + `bun run typecheck` | 0 / 0 / 0 |
| `bun scripts/assemble-ort-prefix.ts --dest /tmp/honkbox/ort-prefix-temp --dry-run` | 0 (plan only) |
| real assembly (cache lib + network header) → `/tmp/honkbox/ort-prefix-temp` | 0 |
| gate: `HONKBOX_ORT_LINK_SOURCE=system:/tmp/honkbox/ort-prefix-temp cargo run --quiet --manifest-path tools/native-lib-source/Cargo.toml -- ort -- echo OK` | 0 (`OK`); manifest byte-identical to hand-assembled prefix |
| real assembly, empty `XDG_CACHE_HOME` (fresh-machine download path) → `/tmp/honkbox/ort-prefix-temp2` | 0; gate exit 0; manifest identical |

Temp dests deleted after validation; existing prefix untouched.
Follow-up (not done here — `package.json` is another lane's file): register
`"assemble-ort-prefix": "bun scripts/assemble-ort-prefix.ts"` if a short alias is wanted.

## Commits

See git log for `scripts/assemble-ort-prefix.ts` +
`scripts/assemble-ort-prefix.test.ts` (this file + NOTE item 2–3 status updates
are `.tmp/intercom/` scratch/evidence, force-added per prior lane practice).
