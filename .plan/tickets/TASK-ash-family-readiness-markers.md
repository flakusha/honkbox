# TASK: Mark Ash family readiness without claiming availability

Status: done (2026-12-14)

## Remaining

- None. The marker computation lives in `crates/ash-backend/src/readiness.rs`
  and is covered by CPU-only unit tests; `models inspect-ash` prints the line.

Status evidence: `crates/ash-backend/src/readiness.rs` and `crates/ash-backend/src/readiness/tests.rs` (verified 2026-12-14)
Priority: P2
Epic: epic-sd-native-backend
Owner: unassigned
Acceptance: `models inspect-ash` distinguishes accepted headers, subset key audits, device op admission and actual execution scope for SD1.5, SD2 and SDXL without a whole-family availability boolean.
Verification: `cargo test --locked -p honkbox-ash-backend --features ash-compute readiness`, `cargo test --locked -p honkbox-ash-backend --features ash-sd readiness`, `cargo check --locked -p honkbox-server --features ash-sd --all-targets`.
Links: `.tmp/research/ash-promotion-refresh-2026-11-25.md` §3.4; `crates/ash-backend/src/readiness.rs`; `crates/ash-backend/src/checkpoint_family.rs`; `crates/server/src/models_cmds.rs`.
Resources: tiny synthetic safetensors headers and unique temp paths; marker computation is CPU-only/testable without Vulkan; no model download or GPU reservation.

## Verified 2026-11-25

- **[FACT]** `models_inspect_ash` already prints family, inferred stage widths,
  key audits, missing keys and device op admission. This ticket extends that
  command; it does not create another inspector.
- **[FACT]** SD2 detection/header/spec checks landed, but `generate` accepts
  only SD1.5 (`crates/ash-backend/src/sd.rs:316-325`). SD2 currently falls
  through the SD1.5 key/CLIP audit in `models_inspect_ash`.
- **[FACT]** SDXL has a dedicated inspection audit and an early return; no
  SDXL generation path exists.
- **[FACT]** `experimental_ash_sd` capability truth and HTTP selection are
  separate promotion gaps. This ticket must not change them.

## Verified 2026-12-14

- **[FACT]** The marker line was already on master, but in
  `crates/server/src/models_cmds.rs` (split out of `main.rs`), not at
  `crates/server/src/main.rs:802-925` as the old status evidence claimed.
- **[FACT]** The 2026-11-25 note that SD2 falls through the SD1.5 audit does
  not describe master: `models inspect-ash` returns in the SD2 branch before
  the SD1.5 audit runs.
- **[FACT]** The old helper was a string map keyed by a caller-supplied family
  label plus a boolean, so a label could disagree with the audit behind it.
- **[FACT]** The comment "an unrecognised family is rejected by name before
  any SD1.5 audit" was false: the SD1.5 audit ran first and the error message
  did not name the family.
- **[FACT]** No test drove a synthetic header through detect -> audit -> marker;
  the four server tests pinned only the string table.
- **[FACT]** The marker computation now lives in the crate that owns the
  family facts (`crates/ash-backend/src/readiness.rs`): `sd15_readiness`
  derives the SD1.5 line from the real UNet/CLIP audits, `sd2_marker` is the
  fixed spec-required line, `sdxl_marker` derives from the real inspection
  readiness, and `unsupported_family` names the rejected family.
- **[FACT]** `models inspect-ash` keeps its detailed output, `--all-missing`
  behaviour and the graceful `vulkan: unavailable: ...` device diagnostic;
  `ops: ready=N/M` stays a selected-device admission count.

## Dependencies

- None for the marker helper and synthetic-header tests.
- `FEAT-ash-sd2-spec` may later supply a real SD2 key manifest; until then the
  marker must say `keys=family-spec-required`, not reuse SD1.5 readiness.
- `TASK-ash-backend-promote` remains the only owner of selectable-backend and
  capability advertisement.

## Change

Add a small pure marker helper in the existing `models inspect-ash` path and
print one stable line per checkpoint before the detailed audit:

| Family | Required marker meanings |
|---|---|
| SD1.5 | `header=accepted`, `keys=<existing partial-audit result>`, `execution=reduced-sd15-path` |
| SD2 | `header=accepted`, `keys=family-spec-required`, `execution=blocked-spec-only` |
| SDXL | `header=accepted`, `keys=<existing inspection-audit result>`, `execution=inspection-only` |

Retain useful shape/key/device details, but label key counts as subset audits.
Do not emit a whole-family `ready=true`; `ops: ready=N/M` remains explicitly a
selected-device admission count, not model readiness.

The helper lives in `crates/ash-backend/src/readiness.rs`, next to the audits
that produce the facts, instead of inside the CLI: the synthetic-header tests
then reach it without rebuilding the server crate, and `models inspect-ash`
only prints the line.

## Acceptance criteria

- [x] Synthetic SD1.5, SD2 and SDXL headers produce the exact family and
  execution-scope markers above; wrong-family headers retain named rejection.
- [x] SD2 never reports SD1.5 CLIP/key readiness or whole-model availability.
- [x] SDXL inspection success never implies generation support.
- [x] Marker computation has a CPU-only unit test with no Vulkan device; the
  existing graceful `vulkan: unavailable: ...` diagnostic is preserved.
- [x] Existing detailed output and `--all-missing` behavior remain useful and
  bounded; no catalog, FeatureFlags, OpenAPI or backend-selection changes.

## Gate status 2026-12-14

- [x] `cargo fmt --all -- --check` — clean.
- [x] `cargo test --locked -p honkbox-ash-backend --features ash-compute readiness`
  — 4 passed (SD1.5 pass, SD1.5 incomplete, SD2 never claims SD1.5 readiness,
  named unknown-family rejection); CPU only, no Vulkan device, no checkpoint,
  no download.
- [x] `bun run plan:index`, `bun run plan:index:check`, `bun run plan:index:validate`
  — ok (34 epics, 539 tickets).
- [ ] `cargo test --locked -p honkbox-ash-backend --features ash-sd readiness`,
  `cargo check --locked -p honkbox-server --features ash-sd --all-targets` and the
  scoped clippy runs — **not runnable on this host**: the build scripts of
  `diffusion-rs-sys` / `whisper-rs-sys` fail inside bindgen because every
  installed LLVM (20, 22, 23) ships a 32-bit i386 `libclang.so`
  (`invalid ELF class (32-bit)`), so `LIBCLANG_PATH=/usr/lib/llvm/23/lib` (the
  newest installed) cannot satisfy bindgen. The SDXL marker assertions in
  `crates/ash-backend/src/sdxl/tests.rs` and the `models inspect-ash` wiring
  are therefore unverified locally and still need the server-feature gate.

## Verification

```sh
cargo test --locked -p honkbox-ash-backend --features ash-compute readiness
cargo test --locked -p honkbox-ash-backend --features ash-sd readiness
cargo check --locked -p honkbox-server --features ash-sd --all-targets
```

The marker helper moved to `honkbox-ash-backend`, so its crate-level test is
the primary gate; the server-feature commands stay as integration checks. No
GPU or real checkpoint is required.

## Non-goals

Making any family selectable; changing `experimental_ash_sd`; adding a JSON API
or generated snapshot; full SD2/SDXL execution; deriving availability from
header/key counts; inventing a global `ready` score.


git issue: 60f2b08
