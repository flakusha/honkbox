# Curated ComfyUI workflow manifest (operator-install)

`templates.json` is an operator-install manifest for
`<data_dir>/comfy_workflows/templates.json`. It is **not** a runtime default
and advertises no capability: an operator must copy it into the data dir and
supply compatible ComfyUI nodes and weights.

Templates: `ambient-loop`, `sfx-spot`, `image-to-pbr-marigold`,
`image-to-pbr-chord` (all version `1`).

## Unverified weight pins

Upstream blueprints reference ACE-Step, Stable Audio, Marigold and CHORD
weights, but no revision or sha256 has been verified for any of them. This
manifest pins no weights; do not treat these graphs as reproducible builds.

## `UNKNOWN` marker policy

`UNKNOWN_CHORD` and `UNKNOWN_MUSICGEN` are explicit placeholders for
third-party node classes whose upstream names could not be verified. They
appear in `class_types` and as node `class_type` values solely to keep the
manifest structurally parseable. They are expected to fail class preflight
until an operator supplies a real node; never guess a class name in their
place.

`images`/`png` output declarations are placeholders constrained by the current
output validator. They are not a claim that audio nodes emit images; no audio
`media_key` is advertised here.
