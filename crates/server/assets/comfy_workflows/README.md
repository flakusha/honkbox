# Curated ComfyUI workflow manifest (operator-install)

`templates.json` is an operator-install manifest for
`<data_dir>/comfy_workflows/templates.json`. It is **not** a runtime default
and advertises no capability: an operator must copy it into the data dir and
supply compatible ComfyUI nodes and weights.

Templates (all version `1`): `ambient-loop`, `sfx-spot`,
`image-to-pbr-marigold`, `texture-tileable-pbr`, `texture-image-to-pbr`,
`ltx25-t2v`, `ltx25-i2v`, `h3-t2v`, `ltx25-v2a-audio-source`,
`wan21-t2v-1_3b`.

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

## Video templates (LTX-2.5, MiniMax H3)

`ltx25-t2v`, `ltx25-i2v` and `h3-t2v` render synchronized audio-video
through `ComfyUI` core nodes and save one muxed MP4. They were authored
from the official templates of `Comfy-Org/workflow_templates` at
`be42bbea934d80421cbb5b3c3959850af54f46bd`:
`templates/video_ltx2_5_t2v.json`, `templates/video_ltx2_5_i2v.json` and
`templates/video_minimax_h3_t2v.json` (UI format, subgraphs). Each shipped
graph is the template's first sampler stage pruned to one API graph: the
latent-upscale second stage, the prompt enhancer, the resolution selector,
the switch and math helpers are removed and their constants inlined. The
staged weights, samplers, schedules and latents are the templates' own.

| template | slots (beyond `prompt`, `seed`) | latent | sampler |
| --- | --- | --- | --- |
| `ltx25-t2v` | `negative` | 640×360, 97 frames, 24 fps | `euler_ancestral`, 9 sigmas, distilled CFG 1 |
| `ltx25-i2v` | `negative`, `image` (artifact) | the same, keyframe at strength 0.7 | the same |
| `h3-t2v` | none | 1344×768, 124 frames | `res_multistep`, `simple`, 20 steps, no LoRA |

- **Classes**: `LTXVEmptyLatentAudio` and `LTXVAudioVAEDecode`
  (`comfy_extras/nodes_lt_audio.py`) and `MiniMaxH3ImageToVideo`
  (`comfy_extras/nodes_minimax_h3.py`) are in `Comfy-Org/ComfyUI` at
  `cc0fe986ca236fac5254d1a18613462dcbb53fd1`, not at the older revision the
  other classes are pinned to. An instance without one of them fails the
  class preflight with a named 501 and makes zero `/prompt` calls; class
  visibility never says which node pack or version answered.
- **Outputs**: `SaveVideo` reports under the `images` key, so the output is
  declared `media_key: "images"`, `ext: "mp4"`, `kind: "video"`. The bytes
  must carry an MP4 `ftyp` box. The manifest row records `lossless: false`:
  an MP4 master is lossy whatever its codec, and no separate audio artifact
  is derived from it.
- **Sidecar**: the manifest's `video` object holds the typed parameters of
  the run (`prompt`, `seed`, …) and the recorded graph inputs (`fps`,
  `frames`, `width`, `height`, the guidance scales).
- **Weights**: the graphs ship `operator-set-` placeholders (see **Weight
  pins**). LTX-2.5 names a distilled 22B transformer (int8 convrot), a video
  VAE and an audio VAE (bf16) and a Gemma 4 12B text encoder (int8); H3
  names an FL2V-A transformer (int8 convrot), a video VAE (int8), an audio
  VAE (fp32) and a Qwen3-VL-32B text encoder. LTX-2.x code is Apache-2.0 but
  the LTX-2.x weights use the LTX-2.x Community License; MiniMax H3 weights
  use the H3 Community License. honkbox records digests and grants nothing.
- **No Foley template ships**: neither `Comfy-Org/workflow_templates` at the
  revision above nor `Lightricks/ComfyUI-LTXVideo` at
  `ced6bad92b82f90028e1e1fd5a37527302550fc5` carries an LTX-2.3 Foley V2A
  workflow to pin, so none is authored here.

## Audio source of an LTX-2.5 video (`ltx25-v2a-audio-source`)

One muted-video-plus-prompt run that puts sound on a staged video and
takes a typed `audio_source` parameter for the track the video already
carries. The graph is composed from `ComfyUI` core nodes only
(`nodes.py`, `comfy_extras/nodes_lt.py`, `nodes_video.py`, `nodes_audio.py`
at `91cc89caa2201433513ee155d4fda955d7347733`); no upstream template ships
it. The source video is an honkbox artifact uploaded under a generated
`comfy_<digest>.mp4` name: no client path reaches `ComfyUI`.

| `audio_source` | what runs | what is preflighted |
| --- | --- | --- |
| (absent) or `generate` | audio is generated for the frozen frames; the original track is not read | no mix or reference class |
| `mix_original` | the original track and the generated track, each through `AudioAdjustVolume`, into `AudioMerge`; the merged track is the video's audio and the FLAC artifact | `AudioAdjustVolume`, `AudioMerge` |
| `reference_original` | a 3 s `TrimAudioDuration` of the original track conditions the sampler through `LTXVReferenceAudio`; the source track is never substituted | `TrimAudioDuration`, `LTXVReferenceAudio` |

- Only the nodes reachable from the declared outputs are submitted, so a
  disabled branch is absent from both the graph and the class preflight.
- Bounded parameters: `merge_method` is one of `add`, `mean`, `subtract`,
  `multiply`; `original_gain_db` and `generated_gain_db` are integers in
  −100..100 dB. honkbox claims no ducking or sidechain: the core nodes mix
  waveforms.
- The manifest's `audio_source` sidecar records the mode, the merge method
  and gains, the uploaded video's digest and the audio tracks found in its
  MP4 box structure (`audio_streams`, by track index). honkbox decodes
  nothing: a video without an MP4 box structure reports no stream.
- Weights are the LTX-2.5 placeholders of the video templates.

## Wan 2.1 1.3B T2V (`wan21-t2v-1_3b`)

The official `Comfy-Org/workflow_templates`
`templates/text_to_video_wan.json` at
`be42bbea934d80421cbb5b3c3959850af54f46bd`, unchanged except for two
outputs: the upstream graph saves one video; this graph also saves the
decoded frames through `SaveImage`, so a run puts the frame sequence and its
sidecar in the job bundle.

- Slots: `prompt` (required), `negative`, `seed`. Graph defaults: 832×480,
  33 frames at 16 fps, 30 steps, CFG 6, `uni_pc` / `simple`, shift 8.
- Outputs: `comfy_<node>_0.mp4` (`kind: "video"`, `lossless: false`) and one
  PNG per frame (`kind: "frames"`, `lossless: true`). The manifest's `video`
  sidecar records `frames`, `fps`, `width`, `height`, `steps` and `seed`.
- Weights: placeholders for the Wan 2.1 T2V 1.3B diffusion model (fp16), the
  umT5-XXL text encoder (fp8) and the Wan 2.1 VAE.
- VRAM tier: unmeasured. Upstream lists the 1.3B model for about 8 GB of
  VRAM at 480p; honkbox has no tier of its own and reserves nothing for a
  `ComfyUI` run.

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
