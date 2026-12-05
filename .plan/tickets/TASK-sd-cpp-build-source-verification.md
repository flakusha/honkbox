# TASK: sd.cpp build-source verification and attribution gates

Status: in progress
Priority: P2
Epic: epic-native-build-sources
Owner: unassigned
Acceptance: narrow verification of `HONKBOX_SD_LINK_SOURCE` proves (a) the new vendor patch applies cleanly in manifest order to a pristine patched vendor tree, (b) invalid/missing identity fails with the named error before any C++ compilation or cmake configure, (c) the default selector leaves the crate's build path unchanged, and (d) any external-library mode is explicitly recorded as outside the Cargo graph so attribution and the duplicate-ggml link gate are not silently bypassed. No model, download, GPU, benchmark, full `bun run check`, or CI rerun.
- (OPEN GAP) The four required gates are not recorded here with verbatim commands and exit codes: `git apply --check`, `rustfmt --check`, the six negative fixtures, and `cargo check --locked -p diffusion-rs-sys`. No exit-code table was left in this ticket by the 2026-12-05 lane.
Verification: `git apply --check` on a worktree-local pristine copy; `rustfmt --check` on the patched `build.rs` (or `cargo fmt --all -- --check` if tracked Rust changes); negative fixtures with `HONKBOX_SD_LINK_SOURCE=pinned:/nonexistent`, a malformed identity file, wrong source rev/patch hash/header hash/sentinel, wrong target triple and wrong backend flags; `cargo check --locked -p diffusion-rs-sys` with the selector unset, default cargo target dir. Report each command with its exit code.
Links: `.tmp/research/sd-cpp-build-source-2026-12-05.md` §§4-5; `vendor/diffusion-rs/sys/build.rs#8645:12-50,57-76,246-256`; `vendor.manifest.toml#0593:34-39`; `.tmp/research/llama-cpp-sys-system-lib-feasibility-2026-12-05.md` §5 (attribution gap for native code outside the Cargo graph, lane convention only).
Resources: worktree-local scratch fixture directory; no alternate shared cargo cache, no sccache.

## Scope

Four gates only: patch applicability, Rust syntax/formatting of the patched build
script, fail-closed negative fixtures, and one scoped crate check. Fixtures are text
files built from the pinned identity values in research §4; they do not need a real
prebuilt library because every rejection must happen before library loading. A valid
`pinned:`/`system:` library is not produced here — that is the remaining seam.

## Non-goals

No new test framework, no committed fixtures outside the worktree scratch, no full
suite, no 91-binary link gate, no `giwt sync`, no finalize, no ticket status binding.
The attribution note is a recorded risk, not a NOTICE edit.

## Evidence format

Record each command verbatim with exit code, and for negative fixtures the exact named
error. Mark anything not executed as `[NOT RUN]`; never claim a build speedup or a
system-library success.

## Verification Notes (2026-12-06)

- Code under test: `vendor_patches/0009-sd-link-source-selector.patch:87-246` (`honkbox-sd-identity.txt` parser and named codes) and `:264-273` (external-mode exit before CMake); manifest order at `vendor.manifest.toml:34`.
- Finalize `bun run check` failed 14:18 at `notice:check` (`.tmp/giwt/runs/20261205T141844-2522615-finalize/check.log:912-913`) and passed 14:35 (`.tmp/giwt/runs/20261205T143513-2714380-finalize/meta.json:20`). Those are whole-repo gate runs, not the four narrow gates this ticket owns.
- Local `bun scripts/vendor-patches.ts sync --dry-run` reports 0009 as "would apply" and then stops on unrelated audio vendor-scratch CRLF drift; it is not a clean-apply result for this checkout.
