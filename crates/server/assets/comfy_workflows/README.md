# Curated ComfyUI workflow manifest (operator-install)

`templates.json` is an operator-install manifest for
`<data_dir>/comfy_workflows/templates.json`. It is **not** a runtime default
and advertises no capability: an operator must copy it into the data dir and
supply compatible ComfyUI nodes and weights.

Templates (all version `1`): `ambient-loop`, `sfx-spot`,
`image-to-pbr-marigold`, `texture-tileable-pbr`, `texture-image-to-pbr`.

## Weight pins

No weight file ships here and no real file name is written in the graphs.
A loader node's weight is pinned when the installed manifest is loaded: the
name is resolved under the staged `[models].comfyui_dir(s)` roots, probed and
recorded in `<data_dir>/comfy_workflows/weights.lock.json`, and a swapped
file fails the load with the mismatch named (`docs/guide/operations.md`,
"Template weight pinning"). A loader class that names a weight honkbox has
not enumerated is refused at load.

Shipped graphs name no weight: each loader input starts with
`operator-set-`, a documented placeholder. Such a template loads unprobed and
unpinned, so one template never blocks the others, and a run is refused with
the node and input to set. Set the input to the staged file's model-folder
name in the installed copy and load again: the file is then probed and its
SHA-256 recorded — the first pin is the operator's verification of the bytes
(`templates.lock.json` pins graphs, not weights).

## Audio templates (Stable Audio Open 1.0)

`ambient-loop` and `sfx-spot` are the same text-to-audio graph with different
defaults: `CheckpointLoaderSimple` → `CLIPLoader` (type `stable_audio`) → two
`CLIPTextEncode` → `EmptyLatentAudio` → `KSampler` (50 steps, cfg 4.98,
`dpmpp_3m_sde_gpu`, `exponential`) → `VAEDecodeAudio` → `SaveAudioAdvanced`
(FLAC). It follows the official template
`Comfy-Org/workflow_templates` `templates/audio_stable_audio_example.json` at
`332f91f2ffd7a22f69fe3fd253d3c9244e905d83`; all seven classes are ComfyUI
core at the revision cited under **Pins**.

- Slots: `prompt` (required), `negative`, `seed`, `seconds` (all optional).
  `seconds` writes `EmptyLatentAudio.seconds`; upstream rounds it to the
  latent length.
- Outputs are declared `media_key: "audio"` with `ext: "flac"` or `"wav"`.
  Each downloaded file must carry its container magic (`fLaC`, or `RIFF`…`WAVE`);
  anything else fails the job with `invalid audio output`. MP3 and Opus are
  not accepted.
- To set up, set `CheckpointLoaderSimple.ckpt_name` and `CLIPLoader.clip_name`
  in the installed copy. The weights the official template names:
  `stable-audio-open-1.0.safetensors` from `Comfy-Org/stable-audio-open-1.0`
  at `3eb100708b423cf59fc5bf2a152f5cc1e7718062` (4853889016 bytes, licence
  `other` on the repository) under `checkpoints/`, and `t5-base.safetensors`
  from `ComfyUI-Wiki/t5-base` at `3b4fe6ab1442ee7c2325de799d52608b74d287cd`
  (891646390 bytes, Apache-2.0) under `text_encoders/`. honkbox publishes no
  digest for either: the operator verifies the download against the source
  before the first pin.
- License and inference-use terms for each weight are the operator's
  responsibility; honkbox records a digest and grants nothing.
- MusicGen is not shipped. ComfyUI core has no MusicGen nodes at the cited
  revision, and the third-party pack `ebrinz/ComfyUI-MusicGen-HF` fetches
  `facebook/musicgen-*` from HuggingFace at run time, which contradicts the
  manifest's `runtime_fetch: false` and names no single staged file to pin.

## Texture map-set templates

Both texture templates are **map sets**: every output carries a `role`
(`albedo`, `normal`, `rough`, `metal`, `height`) and the server holds the
produced maps to the landed PBR map-set rules before the bundle manifest is
written. A series whose outputs are not all PNG, or that disagrees in
dimensions or bit depth, fails with `pbr_map_set_mismatch` and publishes
nothing. A passing manifest records each map's `role`, `colorspace` (the
role's: `srgb` for albedo, `linear` for data maps), `width`, `height` and
`sha256`, plus `pbr_map_set.missing_required_maps` (`ao`: neither node
estimates ambient occlusion) and `pbr_map_set.bit_depth_unvalidated` (empty
for PNG outputs, whose headers state the depth).

- `texture-tileable-pbr`: `PatinaMaterialNode` (ComfyUI built-in) from a
  text prompt to a seamlessly tiling set. Patina is a **partner API node**
  (`partner/3d/fal`, `is_api_node`): it runs upstream through the Comfy.org
  proxy, needs that account's credentials and is billed per map. It is not a
  local model and its output is not reproducible.
- `texture-image-to-pbr`: one image to baseColor/normal/roughness/metalness
  with the Ubisoft La Forge CHORD nodes, plus `ChordNormalToHeight` for the
  height map. The operator sets `ChordLoadModel.ckpt_name` in the installed
  copy to their CHORD checkpoint (published under
  `Ubisoft/ubisoft-laforge-chord`); the shipped placeholder
  `operator-set-chord-checkpoint` is not a file name. A Marigold/Lotus
  depth-to-normal chain is an alternative source for the normal map and is
  not wired here.

### Pins

`templates.lock.json` records each template's canonical graph digest
(`canonical_hash` in `crates/server/src/determinism.rs`: compact JSON, keys
sorted by UTF-8 byte order, SHA-256) and the node definitions the graphs were
authored against:

| class | source | revision |
| --- | --- | --- |
| `PatinaMaterialNode` | `Comfy-Org/ComfyUI` `comfy_api_nodes/nodes_patina.py` | `91cc89caa2201433513ee155d4fda955d7347733` |
| `ChordLoadModel`, `ChordMaterialEstimation`, `ChordNormalToHeight` | `ubisoft/ComfyUI-Chord` `nodes.py` | `53296391fe2cf7f3f370a5c6536dcb2177221257` |

A client pins a run by sending the digest as `template_sha256`; a mismatch
with the installed template is a `409`. Editing the installed copy (for
example `ckpt_name`) changes its digest, so clients pin what is installed. An
offline test fails when the lock and the manifest disagree.

### Unverified

Nothing here has been run against a live ComfyUI. Class preflight, the
Patina `image_size` encoding (`"1:1 (1024x1024)"`, the node's preset label)
and both graphs' socket links are authored from the pinned sources and
checked only by the mocked-HTTP tests. The live run stays opt-in.
