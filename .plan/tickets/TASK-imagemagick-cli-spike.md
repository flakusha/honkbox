# TASK: ImageMagick CLI contact-sheet spike

Status: in-progress
Priority: P2
Epic: epic-external-tools
Owner: unassigned
Acceptance: one bounded PNG-frame-sequence to contact-sheet job runs through the
existing external-tool probe and process supervisor; the sidecar records the
binary, version, license note, exact argv and input/output SHA-256; a missing
tool returns a named unavailable error and never falls back to another
operation.
Verification: fake-binary tests for argv, bounds, cancellation/deadline,
missing/malformed output and absent tool; one opt-in local CLI fixture proves
contact-sheet geometry and deterministic manifest ordering. NOT RUN in this
lane: no compile/test/clippy gate (director order: tests busy).
Outcome: `crates/external-tools::imagemagick` probes an operator-installed
`magick` binary by name through the shared supervisor (`crates/external-tools/src/imagemagick.rs:138`
`probe`, `:182` `check_job`, `:237` `argv`, `:258` `run`), forces the PNG coder
on inputs and output, caps frames (<=64), columns (<=16), tile edge (<=1024),
sheet edge (<=8192), frame bytes and frame pixels, derives the output path
from the staged job directory, records binary/version/license/exact argv and
input+output SHA-256 in the sidecar, and verifies the output sheet geometry.
Fake-binary tests cover probe, success, bounds, missing output, deadline kill,
cancel marker and absent tool; the local CLI fixture is `#[ignore]`. Registry
vocabulary added as `ToolId::ImageMagick` and `Capability::ImageMagick` with a
job-tool `status()` (not in `ToolId::ALL`, like OIIO), so no route or
capability advertisement changed. No MagickWand/MagickCore linkage, no raw
argv/filter API, no shell, no caller-selected binary or output path, no
PDF/SVG/document coder and no arbitrary delegate. Follow-up fix: the probe
working directory is `probe_cwd(binary)` (`imagemagick.rs:126-134`), so the
default bare name `magick` (empty parent) falls back to the current directory
instead of an empty one that made the supervisor fail the spawn and report an
installed ImageMagick as unavailable; covered by a unit test and a fake-binary
bare-name probe in a child test binary. UNVERIFIED: no
compile/test/clippy gate was run (director order: tests busy).
Links: `.tmp/research/ash-vulkan-consolidation-2026-12-10.md` §"ImageMagick:
narrow supervised integration, not another media framework";
`.tmp/research/next-research-non-ash-2026-12-11.md` §2.
Resources: per-job staged directory; process group killed on deadline; no CI
download.

## Change

- Discover an operator-installed ImageMagick CLI through the existing external
  tool registry seams; record binary/version/license and only the capabilities
  the adapter probes. Never link MagickWand/MagickCore.
- Run one bounded PNG-frame-sequence to contact-sheet job through
  `external_process`, with exact argv, a staged per-job directory, deadline,
  cancellation, input/frame/pixel/output caps and explicit output dimensions.
  Record the exact argv and the input/output SHA-256 in the normal sidecar.
- First proof accepts PNG frames only. No raw argv/filter/expression, shell,
  caller-selected binary, output path, URL, PDF/SVG/document coder or arbitrary
  ImageMagick delegate. A missing capability returns a named unavailable error
  and never silently falls back to a different operation.
- Verify with fake-binary tests for arguments, bounds, cancellation/deadline,
  malformed/missing output and absent tool; one opt-in local CLI fixture proves
  contact-sheet geometry and deterministic manifest ordering. No model or GPU is
  involved.

## Acceptance detail

A missing binary reports a named unavailable error naming the binary; a job
outside the caps is rejected before any process starts; a cancelled or
timed-out job leaves no orphan process; the output sheet dimensions equal the
requested grid; the sidecar frame order is deterministic; no byte-equality
claim is made across ImageMagick builds.
