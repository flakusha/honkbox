# TASK: SVG generator spike

Status: in-progress
Priority: P3
Epic: epic-vector-materials
Owner: svg-generator-spike (epic-vector-materials)
Acceptance: one external vector generator produces an SVG from a prompt or image and the artifact passes `TASK-svg-artifact-validation.md`; no native SVG model in honkbox.
Verification: opt-in local fixture; `bun run lint:rs`
Links: `.tmp/research/ReviewedCreative-SVG.md` (VectorFusion, SVGDreamer, OmniSVG)
Resources: per-test generator output dirs; no CI model download

## Gates owed

- `bun run lint:rs` (workspace-wide clippy, forbidden by the operator rules for
  this lane; scoped `cargo clippy --locked -p honkbox-external-tools
  --all-targets -- -D warnings` ran green instead, exit 0).

## Spike verdict (2026-12-11)

- Generator tried: `potrace` 1.16 (installed locally, `/usr/bin/potrace`,
  GPL-2.0-or-later; operator-supplied binary, never linked or downloaded).
  Real smoke: 8x8 PBM in → `potrace -s -t 2 -o trace.svg in.pbm` exit 0,
  valid SVG with `<g>/<path>` trace. VectorFusion / SVGDreamer / OmniSVG
  have no locally installable plain CLI (research/model-server stacks), so
  the only prompt-driven path would be a heavy Python/model install —
  recorded here, not attempted; image-driven tracing is the practical lane.
- Module: `crates/external-tools/src/svg_generator.rs` — probe
  (`--version`), exact argv (`-s -t <turdsize> -o <out> <input>`), run via
  the shared `external_process` supervisor (deadline/cancel), structural
  screen mirroring the server read path danger classes (script, DTD,
  external scheme refs, byte/element caps, `<svg>` root), sidecar with
  binary/version/license/argv/input+output sha256 and both verdicts. 8
  fake-binary tests, no real tool install, no network.
- Honest finding: default `potrace` SVG emits a `<!DOCTYPE>` naming the W3C
  SVG 1.0 DTD; the server read path rejects any DTD with a named 400, so the
  raw artifact does NOT pass `TASK-svg-artifact-validation` as-is. `run()`
  strips exactly that declaration and re-screens; the stored bytes stay
  verbatim and `output.doctype_stripped` is recorded in the sidecar. With
  the strip, the document passes the full structural screen.
- Conclusion: potrace is a viable vectorization lane with one mechanical
  pre-ingest step; no route is added by this ticket.

## Change

- Try one external generator through the process supervisor; record binary,
  version, license, and exact argv in the sidecar.
- Judge output by structural validity (parses, safe, preview matches request),
  not byte equality.

## Acceptance detail

If the spike is unconvincing, close the epic's generation follow-up as postponed;
no route is added by this ticket.
