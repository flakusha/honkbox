# Configuration

## Local install

```sh
bun install
bun run install:local       # vendor sync + web build + release build, then install
honkbox serve               # via ~/.local/bin/honkbox
```

`install:local` places the binary at `$XDG_DATA_HOME/honkbox/bin/honkbox`
(default `~/.local/share/honkbox/bin/honkbox`) and creates the command link
`~/.local/bin/honkbox`. It refuses to replace a foreign command or symlink at
the binary path unless `--force` is passed. On Windows the binary is
`honkbox.exe`; the installer tries a symlink first, warns on failure, then
copies it into the bind directory.

Installer flags: `--prefix DIR`, `--bindir DIR` (absolute paths), `--dry-run`,
`--no-build`, `--force`, `--profile <name>`. A marker in the install prefix
identifies a fallback copy. `bun run uninstall:local` removes only the
installer-owned link or marked copy; `--purge` also removes the install prefix,
never the runtime state dir.

Build profiles:

| Profile | Command | Cargo profile / notes |
| --- | --- | --- |
| `release` (default) | `bun run install:local` | `--release` (`thin` LTO, debuginfo stripped) + `--features release` |
| `release-lto` | `bun run install:local:lto` | `release-lto` (`fat` LTO, 1 CGU, symbols stripped) + `--features release` |
| `pgo` | see below | `release-lto` + `-Cprofile-use=<merged>` (requires merged profdata) |
| `dev-opt` | `bun run install:local -- --profile dev-opt` | `dev-opt` (opt-level 2 deps, fast local debug build) |

PGO flow (representative workload required between gen and merge):

```sh
bun run pgo:clean
bun run pgo:gen      # instrumented release-lto build
# run a representative workload against target/release-lto/honkbox
bun run pgo:merge    # llvm-profdata merge -> target/pgo/merged.profdata
bun run install:local:pgo
```

`pgo:merge` needs `llvm-profdata` on `PATH` (Rust `llvm-tools` component). PGO
data lives under `${CARGO_TARGET_DIR:-target}/pgo`.

## Native build environment

The default Vulkan build needs `cmake`, a C++ compiler, `libclang` (bindgen),
Vulkan headers, `glslc`, and SPIR-V headers. On Debian/Ubuntu these come from
`cmake clang libvulkan-dev glslang-tools spirv-headers`.

Export one working `LIBCLANG_PATH` in every shell before running Cargo or Bun,
for example:

```sh
export LIBCLANG_PATH=/path/to/newest/installed/llvm/lib
```

Use the installed LLVM library directory on the host. Bindgen and native
rebuilds depend on this value; changing it can rebuild all of sd.cpp. If the
default LLVM mis-generates bindings (`_IO_FILE` size errors), point it at
another installed LLVM. Code generation and tests also build the native backend.
For multi-GPU Vulkan selection and the context-lost caveat, see
[media capabilities](media-capabilities.md#multi-gpu-vulkan).

## Runtime data dir

The whole on-disk state lives under ONE **data dir**, resolved as:

1. `--data-dir` global CLI flag
2. `HONKBOX_DATA_DIR` env
3. `[core] data_dir` in the config file
4. default: `$XDG_STATE_HOME/honkbox`, else `$HOME/.local/state/honkbox` (empty
   or relative XDG/env values are treated as unset). This XDG/HOME fallback is
   Unix-style; on Windows/macOS prefer an explicit `--data-dir` or
   `HONKBOX_DATA_DIR` (or set `XDG_STATE_HOME`/`HOME`) if the default is unsuitable.

Derived paths: `<data_dir>/honkbox.toml` (config), `<data_dir>/jobs/`,
`<data_dir>/logs/honkbox.log`, `<data_dir>/registry.sqlite3` (registry cache),
`<data_dir>/artifacts/` (artifact blobs/uploads), and `<data_dir>/fizgig/`
(sidecar work dirs, swept by GC with the job bundles). Starter model dirs are
`<data_dir>/models/{stt,tts}`; managed download roots also live under
`<data_dir>/models/`. Rebuildable caches:
`<data_dir>/cache/llama-server/<generation>/` (managed `llama_server` with
`disk_prompt_cache = true` only) and `<located_data_dir>/ash/pipeline-cache/`
(pre-refinement located data dir; compiled only when an `ash-*` feature is
enabled). The startup log names the active data dir. Model/discovery roots
stay explicit (external weight trees).

Transient scratch lives under `<base>/honkbox/<subsystem>`, never bare in the
OS temp dir, where `<base>` resolves as `$HONKBOX_TMP_ROOT` (non-blank) >
`$LOOP_LORE_TMP_ROOT` (non-blank) > the OS temp dir (`%TEMP%` on Windows,
`$TMPDIR` on macOS, usually `/tmp` or `$TMPDIR` on Linux). `bucket_dir` /
`scratch_dir` subsystems are `sd-decode`, `sd-control`, `images-edit`, `nsfw`,
`fizgig-probe`, and `python-sidecar`; `shader-validate` and
`ocr-tesseract/<job-id>` use direct `tmp_root()` joins under the same root.
GC sweeps `.png` files in `sd-decode`/`sd-control` and directories directly
under `ocr-tesseract` older than the active GC max age (`[jobs] gc_ttl` /
`HONKBOX_GC_TTL`, or `honkbox gc --max-age-secs`).

To relocate an installed binary's runtime state without reinstalling it:

```sh
honkbox serve --data-dir /absolute/path/to/honkbox-state
```

The flag overrides `HONKBOX_DATA_DIR` and `[core] data_dir`. Because the config
file is located in one pass, `[core] data_dir` refines the derived state/model
roots but does not relocate the config file being read. Managed download roots
remain under the selected data dir as described below.

A ready-to-copy example lives in [`honkbox.example.toml`](../../honkbox.example.toml).
Copy it to `<data_dir>/honkbox.toml` and edit; every table is optional.

### Env file (secrets, optional)

In addition to `honkbox.toml`, `honkbox` loads dotenv-style env files at
startup (if they exist). Format: `KEY=VALUE` lines, `#` comments, blank lines;
optional `export ` prefix and quotes.

File selection: an explicit `--env-file` (relative or absolute) or an absolute
`HONKBOX_ENV_FILE` (a relative value is ignored) selects one file. Otherwise
the default candidates are `<repo>/honkbox.env`
(current working directory) then `<data_dir>/honkbox.env` (same dir as
`honkbox.toml`); the first file that defines a key wins.

Real process environment variables always win over env-file values. Env-file
values are loaded into honkbox's in-memory env store (not exported into the
process environment). `config::get()` consumers (download provider tokens such
as `HF_TOKEN` / `CIVITAI_TOKEN`, resolved at fetch time) see env-file values.
Config loading reads process env vars directly for `HONKBOX_*` knobs, so an
env-file-only `HONKBOX_*` config value is not picked up by config loading today;
set those in the real process environment or in `honkbox.toml`.

Allocate the template (never overwrites an existing file):

```sh
honkbox env init          # creates the selected env file (<located_data_dir>/honkbox.env by default; best-effort 0600 on Unix) if missing
honkbox env path          # list every candidate env file path, which exists and wins
honkbox --env-file /path/to/honkbox.env serve  # explicit path (or HONKBOX_ENV_FILE)
```

A ready-to-copy template lives in [`honkbox.env.example`](../../honkbox.env.example).
Keep the env file private; it may hold secrets (e.g. `HF_TOKEN`, `CIVITAI_TOKEN`).

## Model roots / discovery

Each `[models]` root list accepts `llm_dirs`, `comfyui_dirs`, `stt_dirs`,
`tts_dirs`, and `ocr_dirs`. Legacy singular `[models] comfyui_dir` still works
and is merged before `comfyui_dirs`. `[discovery]` provides matching extra
root lists appended after the base roots. Precedence is built-in defaults →
config file → env overrides; path lists use the platform path separator, and
`[discovery]` extras are appended after base roots.

| Root | Base config | Discovery config | Base env | Discovery env |
| --- | --- | --- | --- | --- |
| LLM | `[models] llm_dirs` | `[discovery] llm_dirs` | `HONKBOX_LLM_DIRS` | `HONKBOX_DISCOVERY_LLM_DIRS` |
| ComfyUI | `[models] comfyui_dirs` | `[discovery] comfyui_dirs` | `HONKBOX_COMFYUI_DIRS` | `HONKBOX_DISCOVERY_COMFYUI_DIRS` |
| STT | `[models] stt_dirs` | `[discovery] stt_dirs` | `HONKBOX_STT_DIRS` | `HONKBOX_DISCOVERY_STT_DIRS` |
| TTS | `[models] tts_dirs` | `[discovery] tts_dirs` | `HONKBOX_TTS_DIRS` | `HONKBOX_DISCOVERY_TTS_DIRS` |
| OCR | `[models] ocr_dirs` | `[discovery] ocr_dirs` | `HONKBOX_OCR_DIRS` | `HONKBOX_DISCOVERY_OCR_DIRS` |

`HONKBOX_COMFYUI_DIR` is the legacy singular ComfyUI env override. Every
configured root is scanned and exact duplicates are dropped. Without an
explicit STT/TTS file setting, starter roots derive from the final data dir as
`<data_dir>/models/stt` and `<data_dir>/models/tts`; explicit file roots replace
those starters. The managed download roots are appended independently:
`<data_dir>/models/{llm,sd,stt,tts,ocr}` (SD downloads use
`models/sd/checkpoints`). They remain scannable even when other roots are
configured, so completed downloads appear in `GET /v1/models`; exact duplicates
are removed. `DELETE /v1/models/{slug}` only removes files strictly inside these
configured scan roots (symlink-safe; outside/unverifiable targets are refused
closed); see [Models](models.md#delete-a-model-delete-v1modelsslug).

HuggingFace conventions: built-in default LLM root `~/.cache/huggingface`
(used unless `[models] llm_dirs` or `HONKBOX_LLM_DIRS` replaces the base
roots; `$HF_HOME`/`$XDG_CACHE_HOME` do not replace it); a hub cache at
`$HF_HUB_CACHE`, `$HF_HOME/hub`, or `$XDG_CACHE_HOME/huggingface/hub` is
appended as an extra LLM root when set. The registry understands
`hub/models--<owner>--<name>/snapshots/<sha>/...` and reports category
`<owner>/<name>`; `hf download --local-dir` flat trees work under ordinary
roots.

Gated HuggingFace weights (for example the upscaler checkpoints) need a
credential: pass `token_env` on `POST /v1/downloads` with the NAME of an env var
holding the token (conventionally `HF_TOKEN`). The value is resolved only at
fetch time, sent as a bearer header, and never stored, logged, or echoed; an
unset variable is a fetch-time `invalid_request`. The bearer is host-scoped:
it is sent to the provider host only, so a redirect to a different host (the
usual HF LFS resolve to a CDN) continues unauthenticated and the download
state names the drop as `auth_dropped: "cross_host_redirect"` (`GET
/v1/downloads`, additive field; never the credential value). The resolve hop
is a single explicit redirect re-validated under the SSRF guard; a second
hop is `redirect_limit_exceeded`, a missing `Location` is
`redirect_without_location`, and a non-public target is
`redirect_target_refused` — all fetch-time `invalid_request` failures
(`crates/server/src/downloads/resume.rs:164-253`). `expected_sha256` (or the
source's published checksum) is still enforced on the fetched bytes. Without a
token, download a gated file manually into the scanned root (for upscalers,
`<data_dir>/models/sd/upscale_models/`) and let the registry scan pick it up.

### Default download provider tokens (`[downloads]`)

`[downloads]` configures default token env-var NAMES used when a download
request omits `token_env`. Only the NAME is stored in config; the secret value
is read from that env var at fetch time and is never stored, logged, or echoed.
Put the secret in `<data_dir>/honkbox.env` (see [Env file](#env-file-secrets-optional))
or export it in the process environment; the config stores the NAME only.

| TOML key | Env override (name) | Applies to | Typical secret env var |
| --- | --- | --- | --- |
| `[downloads] hf_token_env` | `HONKBOX_DOWNLOADS_HF_TOKEN_ENV` | `provider = \"hf\"` downloads | `HF_TOKEN` |
| `[downloads] civitai_token_env` | `HONKBOX_DOWNLOADS_CIVITAI_TOKEN_ENV` | direct downloads whose URL host is `civitai.com` (or a subdomain) | `CIVITAI_TOKEN` |
| `[downloads] github_token_env` | `HONKBOX_DOWNLOADS_GITHUB_TOKEN_ENV` | `provider = "github_release"` downloads | `GITHUB_TOKEN` |
| `[downloads] modelscope_token_env` | `HONKBOX_DOWNLOADS_MODELSCOPE_TOKEN_ENV` | `provider = "model_scope"` downloads | `MODELSCOPE_TOKEN` |
| `[downloads] zenodo_token_env` | `HONKBOX_DOWNLOADS_ZENODO_TOKEN_ENV` | `provider = "zenodo"` downloads | `ZENODO_TOKEN` |

Example (`<data_dir>/honkbox.toml`):

```toml
[downloads]
hf_token_env = "HF_TOKEN"
civitai_token_env = "CIVITAI_TOKEN"
github_token_env = "GITHUB_TOKEN"
modelscope_token_env = "MODELSCOPE_TOKEN"
zenodo_token_env = "ZENODO_TOKEN"
```

Then export the secrets in the server environment (values, not names):

```sh
export HF_TOKEN=hf_...        # Hugging Face token value
export CIVITAI_TOKEN=...      # Civitai API token value
export GITHUB_TOKEN=...       # GitHub token value (optional; see below)
export MODELSCOPE_TOKEN=...   # ModelScope token value (optional; private repos only)
export ZENODO_TOKEN=...       # Zenodo token value (optional; public records need none)
```

`hf` downloads (`POST /v1/downloads` with `provider: "hf"` — also the
inferred provider for `repo` + `file` requests — `repo: "owner/name"`,
`file: "<repo path>"` and optional `revision: "<full 40-hex commit SHA>"`)
resolve through the Hugging Face hub API and enforce the published LFS
sha256 digest. The optional `hf_kind` discriminator selects the repo
namespace: omitted or `"model"` (the default) resolves model repos;
`"dataset"` resolves dataset repos (e.g. parquet files), whose metadata
and files live under the `/api/datasets` + `/datasets/{repo}/resolve/...`
namespace. Any other `hf_kind` value is refused by name, and `hf_kind`
on any other provider is refused too. `hf_kind` is not `kind`: `kind`
still picks the landing modality directory, so dataset files land
wherever the request's `kind`/`destination_root` says — there is no
dataset catalog kind. The bearer rules are identical in both
namespaces (per-request `token` > `token_env` > `[downloads]` default,
host-scoped to huggingface.co).

`github_release` downloads (`POST /v1/downloads` with
`provider: "github_release"`, `repo: "owner/repo"`, `file: "<asset name>"`
and optional `revision: "<release tag>"` — omitted pins the latest release)
resolve the asset through the GitHub REST releases API and enforce its
published sha256 digest when the asset carries one (assets uploaded
since 2025-03-10). Public assets need no credential; the token only
widens access to private repositories and the authenticated API limit.
The bearer is host-scoped like every provider: the asset redirect to the
GitHub CDN continues unauthenticated.

`model_scope` downloads (`POST /v1/downloads` with
`provider: "model_scope"`, `repo: "owner/name"`, `file: "<repo path>"`
and optional `revision: "<branch|tag|commit>"` — omitted uses the
default branch) resolve the file through the ModelScope repo-files
listing and enforce its published per-file sha256. Public repos need
no credential; the token only enables private repositories. The
bearer is host-scoped like every provider.

`zenodo` downloads (`POST /v1/downloads` with
`provider: "zenodo"`, `repo: "<record id or DOI>"`,
`file: "<file key>"`) resolve the file through the Zenodo record API
and enforce the listing `size`. The record id (or DOI —
`10.5281/zenodo.<id>`, optionally a `doi.org` URL) IS the version pin;
there is no `revision` option. **Digest caveat:** Zenodo records
publish `md5:` checksums only, which are below honkbox's sha256
verification vocabulary and are therefore **not enforced** — the same
precedent as Poly Haven. A caller-supplied `expected_sha256` is still
enforced exactly like other providers, and the landed digest is
recorded as a locally computed sha256 with no source claimed
(`digest_source` stays absent unless the caller supplied one).
Public records need no credential; the token only widens access. The
bearer is host-scoped like every provider.

`ambient_cg` downloads (`POST /v1/downloads` with
`provider: "ambient_cg"`, `repo: "<asset id>"`,
`file: "<zip file name>"`, kind `asset`) resolve the exact ZIP
through the ambientCG public API and enforce the listing `size`.
The ZIP is verified in staging first (a caller `expected_sha256`
over the ZIP bytes is enforced when supplied — the API publishes
no digest of its own, so without one nothing claims source
verification), then extracted with bounded, traversal-safe rules
under `<data_dir>/models/asset/<asset-id>/`; the ZIP itself is
discarded after verified extraction. There is no `revision`
option and no credential: the public API is anonymous, so
`token`/`token_env` are refused by name and no `[downloads]`
ambientCG setting exists.

A per-request `token_env` still wins over the configured default. An unset
secret env var is a fetch-time `invalid_request` (the download fails clearly;
no secret is guessed).

Per-request token (server env NOT required): `POST /v1/downloads` also
accepts an optional `token` field carrying the credential VALUE itself
for that one request. Precedence: `token` overrides `token_env` and the
`[downloads]` defaults for that request only; env/config remains the
fallback, and with no token anywhere the existing honest error/no-auth
behavior is unchanged. The value is sent only as a bearer header to the
provider host (same cross-host drop rule as above), is never persisted
to download state, sidecars, logs, metrics, or responses, and never
appears in stored URLs. Prefer `token_env` when the secret already
lives in the server environment; use `token` when it must not.

### Poly Haven assets (`provider = "polyhaven"`)

Poly Haven CC0 assets download through the same supervisor with no
credential required: the public files API needs no key, so there is no
`[downloads]` token entry. A per-request `token` (or `token_env`) is still
honored at fetch time exactly like the HF/Civitai paths; with neither,
fetching is anonymous.
Requests send the shared `honkbox/<version>` user-agent, which carries
the attribution the Poly Haven API terms require. The asset id rides
`url` and `path` names the exact file to select from the asset listing:

```json
{ "provider": "polyhaven", "kind": "asset", "url": "ArmChair_01", "path": "ArmChair_01.gltf" }
```

Files land under `<data_dir>/models/asset/`; the registry scan does not
catalog assets. The listing publishes an md5 per file, which is below
the sha256 verification vocabulary and is not enforced — supply
`expected_sha256` for digest enforcement, or verify after the fact with
`POST /v1/downloads/verify`.

## Curated-model VRAM budget

`[models] vram_budget_bytes` sets the curated catalog's VRAM budget ceiling;
`HONKBOX_VRAM_BUDGET` overrides it with a byte count. An absent setting leaves
the budget unset. Empty or invalid env values retain the file/default value.
The loader clamps a model's context/cache size to this ceiling.

## Queue bound

`[server] queue_wait_secs` (file) and `HONKBOX_QUEUE_WAIT_SECS` (env) set the
same bound: how long the ONE admission-queue waiter may wait for the GPU slot
before a 429. Default 10 seconds; `0` disables queueing (immediate 429,
the pre-REQ-6 behavior). Huge values are clamped to 24 hours. The env value
wins when parseable; an invalid env value keeps the file/default value. See
`crates/server/src/config/core.rs:98-116`.


## Runtime-read environment (not config keys)

The env vars described above (`HONKBOX_DATA_DIR`, the model-root overrides,
`HONKBOX_VRAM_BUDGET`, `HONKBOX_QUEUE_WAIT_SECS`, `HONKBOX_LOG_FILE`, …)
are consumed by `config::load` at startup. There is no file watcher or hot
reload for `honkbox.toml`: changing a file key needs a restart, and the
process-global `runtime_config` facts (NSFW/python/auth) are first-wins
snapshots for the same reason. The one deliberate request-time exception is
the bearer (and JWT) key VALUE named by `[auth] api_key_env`, which is
re-read per request so keys can rotate without a restart (see Auth below).

The variables below are **runtime reads outside config load**. None is a
`FileConfig` key, none appears in `LoadedConfig`, and each is read at its own
scope — request-time, startup/client construction, or a one-time probe —
rather than being hot-reloaded from the config file. Adding them to
`honkbox.toml` has no effect.

<!-- markdownlint-disable MD060 -->

| Variable | Scope | Default | Contract / notes |
| --- | --- | --- | --- |
| `HONKBOX_MATTING_URL` | Request-time (read on every capability/image-op request) | unset/empty: matting disabled | Operator's matting sidecar base URL, trimmed on read. Unset or empty returns the existing 501 `matting_unavailable` from the `matting` op and reports `matting_available: false` in `/v1/capabilities`. The caller never chooses the URL. (`routes/image_ops_exec.rs:139-144`, `routes/image_ops_settle.rs:228-236`, `routes/capabilities.rs:532`) |
| `HONKBOX_VAD_MODEL` | Request-time (per streaming transcription) | unset: fixed 5 s windows | Build must include `audio-vad`. Path to a local Silero ONNX model; if unset, unloadable, or no speech spans are found, the chunker falls back to fixed windows so silence is still transcribed. Operator-owned path, never a client-supplied field. (`routes/audio_transcriptions.rs:342-344,388-414`) |
| `HONKBOX_AUDIOCPP_THREADS` | Request-time (read on every audio.cpp task-session creation) | unset/blank: `std::thread::available_parallelism()` clamped to 1..=16 | Build must include `audio-cpp`. Per-session CPU thread count for the audio.cpp STT, TTS, and diarization offline sessions only (whisper.cpp and other backends are unaffected). A non-blank value is trimmed and parsed as a positive integer; an unparsable or zero/negative value logs a warning naming the variable and the raw text, then falls back to the clamped default. Read at call time — no cache, no config-file surface. (`audio-worker/src/audiocpp.rs`, `audiocpp_tts.rs`, `audiocpp_diar.rs` task-session call sites) |
| `HONKBOX_ASH_CLIP_VOCAB_DIR` | Request-time (ash inline generation) | unset | Directory holding `vocab.json` and `merges.txt`; both are SHA-256-digested for the ash tokenizer component of the response-cache identity. Missing dir or unreadable assets make the identity `Unverifiable` (lookup AND insert bypassed, never a stable `none` key) and ash follows its existing tokenizer error path. Env-only assets; no serve-side config knob. (`routes/images_generate.rs:100-114,182-186,687-689`) |
| `HONKBOX_FACE_ENABLED` | Request-time (capabilities + `POST /v1/recognize`) | unset/other values: disabled | Operator opt-in: only exact `1` or `true` count. It is **not sufficient alone** — face serving also needs a compiled face backend (`config.recognition.serves(Face)`) and a resolved data dir (local-only retention). Otherwise capabilities reports `recognition.face: false` and face requests get the named 501/403 gate. (`routes/recognition.rs:26-42,132-145,170-172`, `routes/capabilities.rs:549-551`) |
| `HONKBOX_OIIO_BIN` / `HONKBOX_MAKETX_BIN` | Probe-time, frozen for the process lifetime | `oiiotool` / `maketx` resolved on `PATH` | Binary overrides for the texture toolchain. One 5 s version probe behind a `LazyLock` caches the outcome; both tools must pass for `TexturePostprocessCapability.available`. Changing either env after the first probe has no effect — restart to re-probe. The server executes these binaries, so set only trusted paths. (`texture_postprocess.rs:20-49`) |
| `HONKBOX_ASSET_PACK_MIRROR` | Request-time (asset-pack fetch enqueue and write seam) | unset: only the curated publisher origin | Operator mirror base URL. A `source_url` is accepted only when its scheme/host/port origin matches the curated publisher or this mirror; userinfo and non-HTTP(S) URLs are refused. The gate runs both when enqueuing and before fetching; invalid sources get 400 `invalid_source_url`. Bytes are still checked against the curated sha256. Do not point the mirror at an untrusted host. (`asset_packs.rs:124-177,252-261`, `routes/asset_packs.rs:89-104,119-130`) |
| `LLAMA_API_KEY` | Startup (attached-backend client construction) | unset: no `Authorization` header | Optional bearer for the attached llama-server only. The URL is validated as credential-free loopback HTTP (`127.0.0.1`/`localhost`/`[::1]`, no query/fragment) and redirects are disabled, so the key cannot be redirected off-host. It is **never forwarded as honkbox API auth**, never stored in config, and never advertised by capabilities. (`llm_attached.rs:36-96`) |
| `GGML_VK_VISIBLE_DEVICES` | Startup hint (CLI `generate`, Vulkan builds) | unset: sd.cpp selects Vulkan device 0 | Not a honkbox config key: the value belongs to sd.cpp. When unset, `generate` prints a hint that device 0 may be an iGPU (slow; 1024² can abort with context-lost) and suggests exporting the dGPU index, e.g. `1`. honkbox does not validate or manage it; see [media capabilities](media-capabilities.md#multi-gpu-vulkan). (`main.rs:1337-1343`) |

<!-- markdownlint-enable MD060 -->

Three scope details are easy to miss:

- `LLAMA_API_KEY` is sent **only** to the attached loopback llama-server named
  by `[tools] llama_server_url`. It is not a honkbox API credential: incoming
  honkbox bearer auth and scopes are unaffected, and the key is not echoed in
  capabilities or logs.
- The texture probe is **process-lifetime**: `PROBE: LazyLock<...>` freezes
  both the binary choice and the probe result on first use, so changing
  `HONKBOX_OIIO_BIN`, `HONKBOX_MAKETX_BIN`, or `PATH` afterwards changes
  nothing until the process restarts.
- `HONKBOX_FACE_ENABLED` is the operator half of a three-part gate. Enabling
  it without a compiled face backend and a data dir does not serve face and
  does not advertise it in `/v1/capabilities`.

## Attached `llama-server`

The attached and managed `llama-server` backends are the preferred LLM path;
the in-process llama.cpp FFI wrapper is the legacy/fallback path.

`--llm-backend attached` consumes the server at
`[tools] llama_server_url` (loopback only; `/health` and `/v1/models` are
proved at startup). Its process stays operator-owned. `LLAMA_API_KEY`, when
set, is sent only to that server; honkbox's own bearer is never forwarded.
The key is read when the attached client is constructed, not per request;
see [runtime-read environment](#runtime-read-environment-not-config-keys).

## Managed `llama-server` (`--llm-backend llama-server`)

The managed variant consumes the honkbox-spawned child declared under
`[apps.llama_server]` (backend id `llama-server-managed`; BYO stays
`llama-server-http`). It is lazy: no probe at startup, endpoint and the
generated child api-key resolve per request, and requests before Ready get
an honest 503. With `auto_start = true`, `serve()` starts the child and
waits for Ready (within `health_timeout_secs`) before advertising chat;
an explicitly selected backend keeps a loud startup exit-1 on failure,
while the implicit preference below falls back instead. Managed chat requires a TCP
loopback host (`unix` remains for standalone managed apps only) and exactly
one ownership mode: setting both `[tools] llama_server_url` and managed
`--llm-backend llama-server` refuses startup. The supervisor holds a
zero-GPU-slot lease in chat-consuming managed mode, so per-request chat
leases remain the GPU gate; standalone managed apps keep the full-slot
lease. Requests naming a model other than the served one get a 400. Vision
image parts are forwarded as `image_url` data URIs only when an mmproj
projector resolved (explicit `mmproj` or sibling discovery); the BYO
attached backend still refuses image parts. `top_p` stays locally rejected
in phase 1, `logits_topk` stays unsupported (the `honkbox logits` CLI keeps
its in-process GGUF path), and the swap manager is not built for the
managed backend. Embeddings run on the managed process only when
`embedding = true` (backend id `llama-server-managed-embed`).

### Backend preference

The preferred LLM path is the managed or attached `llama-server`: a real
`llama-server` process owns the model and its VRAM and honkbox only speaks
HTTP to it. The in-process llama.cpp FFI wrapper (`llama-cpp`) is the
legacy/fallback path.

With no `--llm-backend`, `HONKBOX_LLM_BACKEND`, or `[llm] backend` set, a
configured and healthy `llama-server` is selected over the in-process
llama.cpp wrapper: a healthy `[tools] llama_server_url` selects the attached
backend, else an enabled `[apps.llama_server]` with `auto_start = true` is
started and, once Ready, selected as managed. `enabled` alone never selects
chat (it only means the app may be started). A configured but unhealthy
server falls back explicitly: the wrapper (which needs `--llm-model`) when a
model is given, otherwise the stub; the startup log names the backend that
actually runs. Explicit values always win, and the legacy in-process wrapper
stays the choice for CPU-only hosts, offline tools, and the logits dump.

## Auth (`[server] auth`, REQ-7)

With `auth = "bearer"`, every route except
`GET /health`, `GET /metrics`, and the static web UI requires
`Authorization: Bearer <key>`; failures return a 401 with an OpenAI-shaped
error body. The key VALUE is read at request time from the env var named by
`[auth] api_key_env` (rotation needs no restart) and is never logged.
Fail-closed startup: `auth = "none"` with a non-loopback `--host`
(`127.0.0.0/8`, `::1`, `localhost` are loopback) refuses to start unless
`honkbox serve --allow-unauthenticated-bind` is passed.

Signed URLs are file-only configuration: `[auth] signed_url_secret_env` names
the env var holding the HMAC secret (default `HONKBOX_SIGNED_URL_SECRET`), and
`signed_url_ttl_secs` bounds their lifetime (default 300 seconds). The config
stores the env-var name, never the secret value.

`[[auth.scopes]]` grants scopes to API keys. Each entry has `api_key_env` (the
NAME of the key env var) and a `scopes` list; duplicate `api_key_env` entries
are de-duplicated. Empty scope strings are removed and only names are stored.

The additive JWT bearer arm is enabled by either `[auth] jwt_secret_env` (the
env-var name holding an HS256 secret) or `[auth] jwt_jwks_url` (an HTTP JWKS
URL for RS256 with `kid` selection). `jwt_issuer` and `jwt_audience` pin the
expected `iss` and `aud` claims when set; `jwt_clock_skew_secs` allows `exp`/`nbf`
leeway (default 60 seconds; `0` requires exact timing). Signature, expiry,
issuer, and audience verification fail closed. HS256 secrets are re-read per
request; JWKS keys refresh through a TTL cache. With neither key source
configured, the arm is off and the existing env-key bearer path is unchanged.

## Runtime facts: enforcement vs advertisement

`GET /v1/capabilities` publishes a small set of shared "runtime facts". The
interface split is intentional, not a missing gate: `LoadedConfig` resolves
`nsfw`/`python`/`auth_facts` once at startup
(`crates/server/src/config/load.rs:206-207,247-259`), `runtime_config::configure`
publishes them into a process-global first-wins `OnceLock` snapshot — later
calls are ignored, so facts are NOT reloadable
(`crates/server/src/runtime_config.rs:40-46,56-70`) — and `AppConfig` carries
only the auth config, never the resolved facts
(`crates/server/src/routes/state.rs:96-99`). Each fact below is classified by
what actually enforces it today.

<!-- markdownlint-disable MD060 -->

| Fact | Config source → accessor | Capability field (`/v1/capabilities`) | Enforcement site | Classification | Refusal as implemented |
| --- | --- | --- | --- | --- | --- |
| NSFW | `[safety.nsfw]` → `runtime_config::nsfw_facts` (`runtime_config.rs:80-102`) | `nsfw` (`routes/capabilities.rs:557-566`) | Single classifier path `nsfw::classify` (`nsfw.rs:90-113`) via `classify_for_image` (`nsfw.rs:119-137`), called by both image routes (`routes/images_generate.rs:1096`, `routes/images_edit.rs:651`) | **enforced** | Policy `block` over threshold → 422 `nsfw_blocked` "image blocked by the configured NSFW policy"; classifier binary missing or out-of-range score → 501 `nsfw_classifier_unavailable` with named reason ("nsfw classifier binary is not configured" / "nsfw classifier returned an out-of-range score: N"). `policy = "off"` or surface disabled → `Decision::Skipped`: no annotation, no refusal (`nsfw.rs:62-64,92-94`). |
| Python sidecar | `[python] enabled` → `runtime_config::python_enabled` (`runtime_config.rs:105-107`) | `features.python_sidecar` (`routes/capabilities.rs:469`) | Sidecar job gate `python_sidecar.rs:53` (disabled), allowlist `:56-58`, venv `:59-61`; the `python sidecar unavailable:` prefix maps to 501 (`python_sidecar.rs:22,28-30`, mapped at `routes/rerank.rs:173-175`) | **enforced** | 501 `python sidecar unavailable: <detail>; see GET /v1/capabilities python` (details: `disabled`, `model <slug> is not allowlisted`, `no sidecar venv configured`). |
| Rerank | Same python switch + allowlist → `runtime_config::rerank_supported` (`runtime_config.rs:134-135`) | `features.rerank` (`routes/capabilities.rs:467`) | Route guard `routes/rerank.rs:152-154` → `no_ranker` (`rerank.rs:107-113`) | **enforced** (same predicate as the route 501, per `BUG-capabilities-rerank-flag-without-ranker`) | 501 `rerank unavailable: no ranker model configured; see GET /v1/capabilities rerank`. Distinct from `python_sidecar`: the flag requires the ranker predicate, not just the python switch. |
| Signed URLs | `[auth] signed_url_secret_env` NAME + TTL → `runtime_config::signed_url_facts` (`runtime_config.rs:156-172`; a NAME, never the secret value) | `signed_urls` (`routes/capabilities.rs:568-571`) | Mint gate `routes/content_urls.rs:77-91`; re-read at content serve `routes/job_content.rs:271` | **enforced** | Disabled → 503 `signed_urls_disabled`; secret env var unset/empty → 503 `signed_url_unavailable` (`content_urls.rs:78-91`). |
| Scopes | `[[auth.scopes]]` → `runtime_config::scope_facts` (`runtime_config.rs:174-179`; api_key env NAMES, never values) | `scopes` (`routes/capabilities.rs:572-578`, names only) | Bearer middleware `crates/server/src/salvo_middleware.rs:63-72` → `insufficient_scope_response` (`routes/middleware.rs:163-169`); consumer identity maps the matched scope name at `routes/middleware.rs:118-136`; credential minting additionally requires `read` (`routes/middleware.rs:138-142`) | **enforced** (middleware) | 403 `insufficient_scope` "Missing required scope: `<scope>`" (no key value echoed). |

<!-- markdownlint-enable MD060 -->

No published fact above is advertise-only: every row has a request-time
enforcement site or an explicit middleware classification. This section is a
truth audit, not a policy promise; refusal bodies are recorded as implemented.

## Logs

`HONKBOX_LOG` > `RUST_LOG` > built-in `info,honkbox_registry=warn` select
the env filter (first non-blank value wins; an unparseable directive keeps
the default). The destination is `--log-file <path>` > `HONKBOX_LOG_FILE`
(empty counts as unset; read once, in `logging::init`) >
`<data_dir>/logs/honkbox.log` (stderr human-readable, file JSONL; the file
rotates at 10 MiB to `<path>.1`).

The writer is a bounded queue drained by one thread, read once at startup:
`HONKBOX_LOG_QUEUE` (default 8192 records), `HONKBOX_LOG_MAX_LINE_BYTES`
(default 8192; longer lines are escaped and truncated), and
`HONKBOX_LOG_ERROR_WAIT_MS` (default 100 ms; a full queue makes
`warn`/`error` wait up to this bound, then fall back to raw stderr).
Non-positive or unparseable values warn and keep the default. Dropped
`info`-level records are summarised by a rate-limited `log_dropped`
warning in both sinks (`crates/server/src/logging.rs:362-435`).

## Registry cache

`HONKBOX_REGISTRY_DB` (path; the values `off`/empty disable persistence) >
`<data_dir>/registry.sqlite3` when unset — the cache is ON by default via the
data-dir default, not off (`crates/registry/src/db.rs:19-24`,
`routes/catalog.rs:70`). The file walk stays the source of truth; the SQLite
DB is an incremental, best-effort cache (`db.rs:1-17`).

State matrix (all anchors from `routes/catalog.rs`, `routes/models.rs`,
`crates/registry/src/db.rs`):

| State | Observable `/v1/models` outcome | Authority | Logged? |
| --- | --- | --- | --- |
| Healthy DB + non-empty roots | Full scan; entries + operator bindings upserted, rows whose files vanished pruned | authoritative scan (`catalog.rs:104-131`) | cache failures warn-only |
| All roots missing/unreadable, cache on + non-empty | Cached catalog served with cached aliases/overrides; last-known `slug`/`kind`/`category`/`path`/`bytes`; `metadata`/`context_length` are `null` (cached rows carry no headers) | **best-effort last-known**; file existence not rechecked, no prune or header probe, operator aliases not revalidated against live TOML (`catalog.rs:71-101`, `db.rs:308-336`) | warn "scan found no models; serving cached registry catalog" (`catalog.rs:85-88`); **no response field marks staleness** |
| `HONKBOX_REGISTRY_DB=off`/empty | Plain scan result; empty scan yields an empty list — no fallback | authoritative scan (`catalog.rs:94,97-100`; `db.rs:19-24`) | silent |
| Corrupt DB file | Scan proceeds without cache; the `.sqlite3` + `-wal`/`-shm` files are deleted and recreated on next open | cache-only impact (`db.rs:196-213`) | warn server-side; **silent to clients** |
| Fresh boot, empty cache, roots empty | Empty `data: []` | — (`catalog.rs:91,97-100`) | silent |
| Restart with cached aliases, roots empty | Cached catalog with operator aliases resolved (bindings round-trip) | best-effort last-known (`catalog.rs:76-89`) | warn as above |
| Metadata probe failure during a real scan | Fields served without the header-derived values (`context_length` stays `null`) | best-effort; probe failures are non-fatal (`catalog.rs:222-225`) | **silent to clients** |
| Two processes on one DB file | Undefined coordination: each process keeps its own snapshot; no lock, no busy timeout, no cross-process authority is defined (`db.rs:1-33`) | per-process | — |

Cache lifecycle: schema version 3 (`db.rs:40`) drops and recreates ALL five
tables (`entries`, `aliases`, `entry_overrides`, `provenance`, `meta`) on a
missing, older or foreign version — there is **no data migration**
(`db.rs:244-253`). The only live IO in the fallback path is the sibling-`mmproj`
`read_dir` while building per-entry capabilities
(`catalog.rs:198-205`), so derived vision flags can silently drop when the
projector file is gone. The served `data` array is slug-sorted
(`ORDER BY slug`, `db.rs:310-313`), not "sorted by id": `id` is the display
alias or slug and follows the cached order (`catalog.rs:226-230`).

## Busy slot (REQ-6)

When one job holds the GPU slot, the NEXT request
waits up to `[server] queue_wait_secs` for it to free (a waiting client
sees latency, not an error); any further concurrent request gets the
immediate 429 (`queue_full`) and a waiter past its bound gets 429
(`queue_timeout`), both with a `Retry-After` hint. `0` restores the old
fail-fast 429 for every request.

## Resource ledger readout

The resource ledger tracks GPU slots, VRAM, RAM, and CPU threads against the
`[ledger]` budgets (`gpu_slots`, `vram_budget_bytes`, `ram_budget_bytes`,
`cpu_threads`). Two readouts expose it:

- `GET /v1/queue` carries a `resources` object: `capacities` (the configured
  budgets), `committed` (the aggregate), and `per_kind` (one row per ledger
  kind with `committed`, `queue_depth`, and `running`). A byte/thread budget
  of `0` in `[ledger]` leaves that dimension unmanaged and serializes as
  `null` — never as a zero budget.
- `GET /metrics` renders `honkbox_ledger_gpu_slots`,
  `honkbox_ledger_vram_bytes`, `honkbox_ledger_ram_bytes`, and
  `honkbox_ledger_cpu_threads` gauges with `kind` (the fixed kind list plus
  `all`) and `reason` (`committed` or `capacity`) labels; unmanaged budgets
  have no `capacity` series.

Every **committed** value is the sum of the admission-time estimates
configured per kind (`[ledger.vram_demand]` and friends) for the jobs
currently holding a lease. They are estimates, not measurements: the server
does not read device VRAM or process RSS to produce them. `/v1/memory` and
`/v1/running` are unchanged and report swap-manager residents separately.

## The `/metrics` surface

`GET /metrics` concatenates THREE exporters in one Prometheus text body: the
server metrics module, the download families, and the residency ledger grids
(`crates/server/src/routes/health.rs:116-119`). A section covering only one
module misses the rest. The exposition follows Prometheus text/naming
conventions only — there is no vLLM family-name compatibility and no converter
(`crates/server/src/metrics.rs:1-7`).

The `kind` label is FOUR disjoint namespaces that must not be joined:

| Namespace | Size | Closed set defined at |
| --- | --- | --- |
| model (`api-types::ModelKind`) | 17 | `metrics.rs` — `KIND_LABELS` (`KIND_LABELS[kind_slot(k)]`; enum in `crates/api-types`) |
| ledger (`ResourceKind`) | 10 | `crates/residency/src/lib.rs:61-119` (`ALL`, `label`) |
| job (`JobKind`) | 14 | `metrics.rs` — `JOB_KIND_LABELS` |
| download (`DownloadKind`) | 7 | `crates/server/src/downloads/metrics.rs:7-28` (`KIND_LABELS`, `kind_slot`) |

`embedding` is a model kind while `embed` is the ledger kind, and the `ocr`
label exists in the model, ledger and download namespaces with different meanings —
so a cross-family join on `kind=` mixes namespaces and is always wrong.

Drift rules when something new is added:

- A new route must enter the `ROUTES` table; a dynamic route also needs a
  `route_label` template arm, or its traffic counts under `other`
  (`metrics.rs:46-148,513-631`). Unlisted status codes also collapse to
  `other` (`metrics.rs:151`).
- A new `ModelKind` or `DownloadKind` needs a `kind_slot` arm; the label
  arrays are the cardinality bound, so series counts stay fixed.
- A new `JobKind` label is only a string filter in `note_job_started`
  (`metrics.rs:700-704`): a caller passing an unlisted string is silently
  uncounted.
- The four audio routes sharing the `llm` admission slot are the only
  `route` labels of `honkbox_audio_admission_wait_seconds`
  (`AUDIO_WAIT_ROUTES`, `metrics.rs:753-758`); a caller passing any other
  label is silently ignored (`metrics.rs:771-777`), keeping the family
  bounded at four series.

The ledger `reason="committed"` series is the sum of admission-time estimates
held by live leases, never a device measurement (see the resource-ledger
readout above). A `0` series is not a capability signal — compare the
`features.*` flags and `queue.kinds[].reserved` in `GET /v1/capabilities`
instead (`routes/capabilities.rs:480-498`).

## Observed outbound limits

See [outbound timeouts](outbound-timeouts.md) for the timeout and cancellation
behaviour the current code exhibits, with code anchors.

## Configuration reference (FileConfig sections)

Every top-level table in `honkbox.example.toml` / `FileConfig` is optional.
Defaults and env overrides (file → env, env wins when parseable):

- `[core]`: `data_dir` (absolute path only; cannot relocate the config file
  being read). Data dir precedence: `--data-dir` > `HONKBOX_DATA_DIR` >
  `[core] data_dir` > `$XDG_STATE_HOME/honkbox` (or `$HOME/.local/state/honkbox`).
  The XDG/HOME fallback is Unix-style; on Windows/macOS prefer an explicit
  `--data-dir` or `HONKBOX_DATA_DIR`.
- `[server]`: `auth = "none"|"bearer"` (default `none`); `queue_wait_secs`
  (default 10, `0` disables, clamped to 24 h; `HONKBOX_QUEUE_WAIT_SECS`).
- `[ledger]`: `gpu_slots` (default 1, clamped ≥1; `HONKBOX_LEDGER_GPU_SLOTS`),
  `vram_budget_bytes` (`HONKBOX_LEDGER_VRAM_BUDGET`), `ram_budget_bytes`
  (`HONKBOX_LEDGER_RAM_BUDGET`), `cpu_threads` (`HONKBOX_LEDGER_CPU_THREADS`),
  `oom_headroom_bytes` (`HONKBOX_LEDGER_OOM_HEADROOM`), `queue_cap`
  (default 1, clamped ≥1; `HONKBOX_LEDGER_QUEUE_CAP`), plus file-only
  `[ledger.queue_caps]` and `[ledger.vram_demand]` per-kind maps.
- `[auth]`: `api_key_env` (default `HONKBOX_API_KEY`), `signed_url_secret_env`
  (default `HONKBOX_SIGNED_URL_SECRET`), `signed_url_ttl_secs` (default 300),
  `jwt_secret_env`, `jwt_jwks_url`, `jwt_issuer`, `jwt_audience`,
  `jwt_clock_skew_secs` (default 60), and file-only `[[auth.scopes]]`
  (`api_key_env` + `scopes[]`). Auth mode/key env names are file-only (no env
  override); secret values are read at request time from the named env vars.
- `[safety]` / `[safety.nsfw]`: `enabled`, `policy` (`off`/`flag`/`block`),
  `model_version`, `threshold`, `classifier_bin`.
- `[python]`: `enabled`, `venv`, `timeout_secs` (default 300),
  `model_allowlist`.
- `[models]`: `llm_dirs`, `comfyui_dir` (legacy singular), `comfyui_dirs`,
  `stt_dirs`, `tts_dirs`, `ocr_dirs`, `vram_budget_bytes`
  (`HONKBOX_VRAM_BUDGET`), and file-only `[[models.entry]]` (slug/match,
  aliases, `advertise_as`, capabilities, cache: `n_ctx`, `kv_quant`,
  `offload`, `n_gpu_layers`).
- `[discovery]`: `llm_dirs`, `comfyui_dirs`, `stt_dirs`, `tts_dirs`,
  `ocr_dirs` (appended to base roots). Env: `HONKBOX_*_DIRS` and
  `HONKBOX_DISCOVERY_*_DIRS` (see model roots table).
- `[jobs]`: `gc_ttl` (default 604800 s; `HONKBOX_GC_TTL`),
  `gc_max_bytes` (default 4 GiB; `HONKBOX_GC_MAX_BYTES`).
- `[swap]`: `enabled` (default true), `llm_ttl_secs` (default 600;
  `HONKBOX_SWAP_LLM_TTL`), `llm_max_loaded` (default 1;
  `HONKBOX_SWAP_LLM_MAX_LOADED`), `max_ttl_secs` (default 86400;
  `HONKBOX_SWAP_MAX_TTL`), `pin` (`HONKBOX_SWAP_PIN`),
  `max_resident_bytes` (default unset — opt-in resident-bytes ceiling;
  `HONKBOX_SWAP_MAX_RESIDENT_BYTES`; when set, the trim evicts expired
  entries first, then LRU, then drops recorded K/V before evicting
  further weights; `llm_max_loaded` and pin semantics are unchanged), and
  `prefix_layout_diagnostics` (default false;
  `HONKBOX_SWAP_PREFIX_LAYOUT_DIAG`; observational rendered-prefix
  diagnostics — never alters admission, generation, response bytes, or
  cache keys; see `docs/guide/prompt-prefix-layout.md`).
- `[artifacts]`: `max_artifact_bytes` (default 1 GiB;
  `HONKBOX_ARTIFACT_MAX_BYTES`; `0` warns and keeps prior).
- `[mesh]`: `enabled` (default false), `max_response_bytes` (default 64 MiB),
  `discovery_ttl_secs` (default 300), `discovery_cap` (default 256, min 1),
  and `[[mesh.upstreams]]` (`name`, `base_url`, optional `bearer_token`).
- `[apps]`: `llama_server` / `comfyui` managed app declarations (off by
  default; no auto-start unless `auto_start` below). Keys: `enabled`, `launch`
  (`path`/`installation`/`script`; llama-server accepts `path` only),
  `binary`, `installation`, `script`, `model`, `host` (loopback or `unix`),
  `port`, `health_timeout_secs` (default 120, floor 15, ceiling 3600),
  `disk_prompt_cache`, `resource_kind` (`llm` / `comfy`; default `llm` for
  `[apps.llama_server]`, `comfy` for `[apps.comfyui]`), and llama-server-only
  `auto_start` (default false; `serve()` starts and
  waits for Ready before advertising chat when `--llm-backend llama-server`
  is set), `n_gpu_layers` (`--n-gpu-layers`; omit = all layers, `0` = CPU;
  `HONKBOX_LLAMA_SERVER_N_GPU_LAYERS`), `n_ctx` (`--ctx-size`;
  `HONKBOX_LLAMA_SERVER_CTX_SIZE`), `threads` (`--threads`;
  `HONKBOX_LLAMA_SERVER_THREADS`), `mmproj` (`--mmproj`; omit = sibling
  `mmproj*.gguf` discovery; `HONKBOX_LLAMA_SERVER_MMPROJ`), `embedding`
  (`--embedding`, serves `POST /v1/embeddings` on the managed process;
  `HONKBOX_LLAMA_SERVER_AUTO_START` overrides `auto_start`). Binary
  discovery is `[apps.llama_server] binary`, then `HONKBOX_LLAMA_SERVER`,
  then `PATH` — no other probe dirs. Invalid env values warn and keep the
  file value.
- `[tools]`: `blender_path`, `openscad_path`, `materialmaker_path`,
  `sbsrender_path`, `comfyui_url`, `llama_server_url`, `tesseract_path`,
  `imagemagick_path`, `tessdata_dir`, `timeout_secs` (default 5).
- `[licenses]`: `enforce` (default false; `HONKBOX_LICENSES_ENFORCE`),
  `territory` (default `unknown`; `HONKBOX_LICENSES_TERRITORY`), `commercial`
  (default true; `HONKBOX_LICENSES_COMMERCIAL`).
- `[llm]`: `backend` (`HONKBOX_LLM_BACKEND`:
  stub|llama-cpp|attached|llama-server|ash; the explicit `--llm-backend` flag
  wins over it; unset prefers a configured-and-healthy llama-server — the
  preferred path — while `llama-cpp` is the legacy/fallback in-process
  wrapper, see [backend preference](#backend-preference)), `moe_cache_mib`
  (`HONKBOX_LLM_MOE_CACHE_MIB`),
  `moe_cache_cpu_share`
  (`HONKBOX_LLM_MOE_CACHE_CPU_SHARE`, 0..=1), `kv_cache_quant`
  (`HONKBOX_LLM_KV_CACHE_QUANT`: f16|q8_0|q4_0|bf16|iq4_nl), `prefix_kv_reuse`
  (`HONKBOX_LLM_PREFIX_KV_REUSE`), and `[llm.spec_decode]` (`type`, `n_draft_max`,
  `n_min`, `p_min`, `draft_model` with `HONKBOX_LLM_SPEC_*` overrides).
- `[vision]`: `remote_image_urls` (default false; without it non-`data:`
  image URLs stay rejected) and `remote_image_allowlist` (exact hostnames or
  IP/CIDR entries; file-only, no env stage). Fetches are pinned and
  re-authorized on every redirect, capped at 10 MiB / 10 s per hop, and
  limited to `image/png`, `image/jpeg`, `image/webp`.
- `[downloads]`: default token env-var NAMES only (never secret values):
  `hf_token_env` (`HONKBOX_DOWNLOADS_HF_TOKEN_ENV`), `civitai_token_env`
  (`HONKBOX_DOWNLOADS_CIVITAI_TOKEN_ENV`), `github_token_env`
  (`HONKBOX_DOWNLOADS_GITHUB_TOKEN_ENV`), `modelscope_token_env`
  (`HONKBOX_DOWNLOADS_MODELSCOPE_TOKEN_ENV`); unset means no default token
  env is configured. See
  [Default download provider tokens](#default-download-provider-tokens-downloads).

Other runtime env vars (outside config load) are documented in the research
note and include `HONKBOX_API_KEY`, `HONKBOX_SIGNED_URL_SECRET`,
`HONKBOX_LOG_FILE`, `HONKBOX_REGISTRY_DB`, `HONKBOX_FACE_ENABLED`,
`HONKBOX_MATTING_URL`, `HONKBOX_VAD_MODEL`, `HONKBOX_ASH_CLIP_VOCAB_DIR`,
`HONKBOX_OIIO_BIN`, `HONKBOX_MAKETX_BIN`, `HONKBOX_ASSET_PACK_MIRROR`,
`LLAMA_API_KEY`, `HONKBOX_LLAMA_SERVER`, `GGML_VK_VISIBLE_DEVICES`,
`RUST_LOG`.
