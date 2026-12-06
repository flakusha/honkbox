# TASK: Pin ComfyUI template loader weights at load time

Status: In Progress
**Scope:** ComfyUI video/audio templates, typed workflow surface
Priority: P3
Epic: epic-comfyui-managed-runtime
Owner: comfy-lane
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

## Outcome

written, UNVERIFIED (no build/test by operator order).

- Loader classes are enumerated in the new
  `crates/server/src/routes/apps/workflow_weights.rs` (`LOADERS`): the five
  named classes plus every other single-file loader of `Comfy-Org/ComfyUI`
  `nodes.py` at `91cc89caa2201433513ee155d4fda955d7347733`, and
  `ChordLoadModel` (`ubisoft/ComfyUI-Chord` `nodes.py` at
  `53296391fe2cf7f3f370a5c6536dcb2177221257`). Any other class whose name
  contains `Loader` or `LoadModel` is refused by name (`UnknownLoader`);
  `DiffusersLoader` (a directory tree) is among the refused.
- `WorkflowTemplates::parse` collects each loader's weight inputs
  (`WorkflowTemplate.weights`). An input that is not a plain in-folder name —
  a link, a missing input, `..`, an absolute path, a backslash — fails the
  parse.
- `WorkflowTemplates::load(data_dir, roots)` resolves every declared weight
  against `[models].comfyui_dir(s)` in upstream's folder order, probes the
  header (`honkbox_registry::probe_model_file`, new) and the SHA-256
  (`StampDigestMemo::verified_from_bytes`, new: hashes the bytes on disk,
  consults and writes no sidecar, memoized by file version), and stores
  `WorkflowTemplate.pins` (`node`, `input`, `slug`, `sha256`, `bytes`,
  `header`).
- The first pin writes `<data_dir>/comfy_workflows/weights.lock.json`. A
  reload that finds other bytes under the same `graph_sha256` fails with
  `WeightDigestMismatch` (node, slug, both digests) before any upstream call
  or job, and the record keeps the first digest. An edited graph is pinned
  afresh. A malformed or foreign-schema record is an error, never a fresh
  start.
- A slot that targets a loader's weight input is refused at parse: slots
  still cannot choose models.
- Loaded registries are cached per template directory and revalidated by file
  version (manifest, roots, every pinned weight). The load runs on the
  blocking pool because a first pin streams whole weight files.
- Job manifests carry `weights` rows (the pins). No DTO, route, proxy
  boundary or upstream call changed, so `bun run codegen:check` has nothing
  new to drift.
- Tests: `crates/server/tests/comfy_workflows.rs` (pin map, swap → named
  mismatch through `load` and the route, manifest rows, unenumerated loaders,
  unstaged and unsafe names, slot guard, edited graph and cache reuse,
  damaged record), inline `workflow_weights.rs` tests, one case each in
  `crates/registry/src/metadata/tests.rs` and
  `crates/server/src/downloads/tests.rs`. The opt-in CHORD live test now stages
  `HONKBOX_COMFYUI_MODELS_DIR`.
- Docs: `docs/guide/operations.md` ("Template weight pinning") and the
  assets `README.md`.
- Follow-up `bb9abef65`: a loader input whose name starts with
  `operator-set-` is a documented placeholder. Its template loads unprobed
  and unpinned with an explicit `placeholder` state, so the curated
  manifest loads while the other templates pin as usual; a run of that
  template is refused with `PlaceholderWeight` naming the node and input
  to set. Without this, the shipped `operator-set-chord-checkpoint` made
  every template in the curated manifest fail to load.

Finalization commands:

- `cargo test --locked -p honkbox-registry metadata`
- `cargo test --locked -p honkbox-server --test comfy_workflows`
- `cargo test --locked -p honkbox-server --bin honkbox downloads::tests`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `bun run codegen:check`

Known risks:

- Nothing was compiled or run (operator order: no cargo).
- The `[UNKNOWN]` above is answered only for `nodes.py` loaders at the cited
  revision and `ChordLoadModel`. Loaders in other `comfy_extras` modules
  (`UpscaleModelLoader`, `TripleCLIPLoader`, `ImageOnlyCheckpointLoader`, …)
  and in third-party packs are refused by name until the table lists them
  with their folders.
- The digest is checked per load, not when `ComfyUI` opens the file. A
  same-length replacement written within the filesystem's timestamp
  granularity of the previous version is not noticed until the next process
  start.
- The first pin of a multi-GB checkpoint holds that request for one full
  read of the file (on the blocking pool).
- An operator who replaces a weight on purpose must delete the template's
  entry in `weights.lock.json` to re-pin; there is no CLI for it.

## Addendum (`comfy-video-lane`, 2026-12-06)

The remainder verified on master: everything listed under Outcome above is
landed (`workflow_weights.rs`, `WorkflowTemplates::load`, manifest `weights`
rows, the `comfy_workflows.rs` tests). Nothing to re-implement.

Landed in this lane on `feat/p1-comfy-video-audio`
(commit "feat(comfy): ship LTX-2.5 and MiniMax H3 audio-video templates"):

- Four more single-file loaders are enumerated (`LOADERS`):
  `TripleCLIPLoader` (three `text_encoders` names),
  `ImageOnlyCheckpointLoader` (`checkpoints`), `UpscaleModelLoader`
  (`upscale_models`) and `LatentUpscaleModelLoader`
  (`latent_upscale_models`), each from `Comfy-Org/ComfyUI`
  `91cc89caa2201433513ee155d4fda955d7347733`
  (`comfy_extras/nodes_sd3.py`, `nodes_video_model.py`,
  `nodes_upscale_model.py`, `nodes_hunyuan.py`). This answers part of the
  `[UNKNOWN]` risk above; loaders in third-party packs stay refused by name.
- The two tests that named `UpscaleModelLoader` as an unenumerated loader
  now name `PackUpscaleLoader`.
- The video templates ship on `operator-set-` placeholders, so the curated
  manifest still loads without weights and a run is refused with
  `PlaceholderWeight` naming the input to set.

| gate | result |
| --- | --- |
| `cargo fmt --all -- --check` | PASS |
| server tests (`comfy_workflows`, `apps`) | FAILED-environment |

The one bounded server-test attempt, 2026-12-06:

- Command: `cargo test --locked -p honkbox-server --features
  no-vulkan-tests --test comfy_workflows --test apps`, under `timeout 45m`,
  the serialize flock and the required env.
- Result: exit 101 after `real 0m25.647s`, at 11:14:52 +0900, in the
  `whisper-rs-sys` and `llama-cpp-sys-4` build scripts: `gmake: getcwd:
  No such file or directory`; `gmake[2]:
  ggml/src/CMakeFiles/ggml-cpu.dir/build.make: No such file or directory`;
  `fatal error: opening dependency file
  CMakeFiles/vulkan-shaders-gen.dir/vulkan-shaders-gen.cpp.o.d: No such
  file or directory`; then `glslc: error: cannot open input file:
  .../vulkan-shaders/dsv4_hc_post.comp`.
- Meaning: the shared target dir `/tmp/cargo-honkbox` was removed and
  re-created while the build ran. Not a stale artifact and not a code
  verdict: no test binary was built, and this lane's Rust is uncompiled.
  Timeline: `FEAT-comfy-video-audio-templates.md`, Outcome. The other
  finalization commands above were not run.
