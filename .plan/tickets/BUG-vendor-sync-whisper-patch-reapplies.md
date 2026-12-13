# BUG: the second `vendor-patches.ts sync` re-applies whisper patch 2100

<!-- markdownlint-disable MD013 -->

Status: done
Priority: P2
Epic: epic-llamacpp-vulkan-perf
Owner: unassigned
Acceptance: on a fresh tree the second `bun scripts/vendor-patches.ts sync` is a no-op — `bun scripts/vendor-patches.ts sync --dry-run` reports `tree is converged` after a single sync, `applied now (1)` never reappears for `whisper-rs-sys-0.15.0`, and `vendor/whisper-rs-sys-0.15.0/build.rs` carries the `config.cxxflag("-Dvk_instance_t=honkbox_whisper_vk_instance_t")` block (three-line comment plus call) exactly once.
Verification: from an empty `vendor/`: `bun scripts/vendor-patches.ts sync`, `bun scripts/vendor-patches.ts sync`, then `bun scripts/vendor-patches.ts sync --dry-run`; `grep -c 'Dvk_instance_t=honkbox_whisper_vk_instance_t' vendor/whisper-rs-sys-0.15.0/build.rs` prints `1`; `bun test --isolate scripts/vendor-patches.test.ts`; the dry run still reports every other crate and repo converged.
Links: `scripts/vendor-patches.ts:445-487` (`applyCratePatches`), `scripts/vendor-patches.ts:663-675` (`appliedPrefix`), `scripts/vendor-patch-bytes.ts`, `scripts/vendor-patches.test.ts`, `vendor_patches/2100-rename-whisper-vk-instance.patch`, `vendor_patches/2101-rename-whisper-ggml-comdat.patch`, `vendor.manifest.toml`, `.plan/tickets/TASK-vendor-patch-stack-layering-kld-gate.md`, `.tmp/intercom/FIXED-vendor-sync-crlf-patch-2026-12-06.md`
Resources: one fresh worktree with network for the first fetch (crates.io tarballs and the pinned repos); no cargo build, no GPU, no model.

## Evidence (2026-12-06)

Found while proving that `5a7a3c32f` (raw-before-LF patch bytes) makes a fresh
sync converge. It is independent of that fix: all four whisper patches are
LF-only, so the old and the new code hand `git apply` identical bytes.

Three syncs on one fresh tree (`tree/fix-vendor-sync-crlf-patch`, master
`4de2bc53` + `5a7a3c32f`), then a dry run; all exit 0:

| run | `vendor:` line for `whisper-rs-sys-0.15.0` |
| --- | --- |
| first `sync` | `fetched crate whisper-rs-sys-0.15.0`, then `patches already applied (0), applied now (4)` |
| second `sync` | `patches already applied (3), applied now (1)` |
| third `sync` | `patches already applied (4), applied now (0)` |
| `sync --dry-run` | all four `already applied`, `dry-run: tree is converged` |

The same sequence reproduced on a second fresh tree
(`tree/feat-p2-api-compat-decisions`). The main checkout's synced copy also
carries the block twice.

After the second sync the file holds 2100's block twice (fresh fix worktree,
`vendor/whisper-rs-sys-0.15.0/build.rs:236-245`): the comment
`// honkbox vendor patch: rename whisper's vk_instance_t at compile time so`
and `config.cxxflag("-Dvk_instance_t=honkbox_whisper_vk_instance_t");` appear
at lines 237-240 and again at 242-245.

Replay on the pristine `build.rs` (tarball copy, each patch fed to
`git apply` on stdin in manifest order `2000, 2100, 2101, 2200`), probing
2100 after each step:

| after | `git apply --check --reverse` (2100) | `git apply --check` (2100) |
| --- | --- | --- |
| `2000` + `2100` | rc 0 | rc 0 |
| `2101` | rc 1 (`error: patch failed: vendor/whisper-rs-sys-0.15.0/build.rs:190`) | rc 0 |
| `2200` | rc 1 | rc 0 |

## Mechanism

- `2100-rename-whisper-vk-instance.patch` is one hunk,
  `@@ -190,3 +190,8 @@`: two leading context lines (`.very_verbose(true)`,
  `.pic(true);`), five added lines that start with an empty one (the three
  comment lines and the `cxxflag` call follow), and one trailing context
  line — the empty line that was pristine line 192.
- Because the added block starts with an empty line and the trailing context
  is an empty line, the pre-image (`.very_verbose(true)`, `.pic(true);`,
  empty) is still present after the patch is applied: the added empty line
  serves as the context line. 2100's forward check therefore passes forever
  (rc 0 in every row above).
- `2101-rename-whisper-ggml-comdat.patch` is layered on top of 2100
  (`Provenance: … extends 2100-rename-whisper-vk-instance.patch`): its three
  leading context lines are 2100's second and third comment lines plus its
  `cxxflag` call, and it inserts its own flags right after that call —
  between 2100's last added line and 2100's trailing context. From then on
  2100's reverse probe, which needs its added lines followed by that empty
  context line, no longer matches.
- `applyCratePatches` (`scripts/vendor-patches.ts:445-487`) probes each crate
  patch on its own — reverse probe, else forward check, else apply — and has
  no equivalent of `appliedPrefix()` (`scripts/vendor-patches.ts:663-675`),
  the rule the main diffusion-rs stack already uses for exactly this
  shadowing ("an earlier patch's reverse context is shadowed once a later
  patch touches the same file"). So the second sync sees 2100 as
  not-applied-yet-applicable and applies it again; the duplicate block then
  satisfies the reverse probe, which is why the third sync is stable.

## Consequence

- A tree is only stable after two syncs, and `build.rs` differs between the
  first and the second: the duplicated comment and `cxxflag` call.
- [INFERENCE] `whisper-rs-sys-0.15.0`'s build script recompiles on the next
  cargo build after the second sync because its `build.rs` changed — not
  observed here (no cargo build was run).
- Harmless for the compiler: a repeated `-D` define is idempotent, and the
  third sync and the dry run are converged.
- Misleading accounting: CI's second sync prints `applied now (1)` for a
  tree that was already complete.

## Fix options (none applied here)

1. Teach the crate pass the prefix rule: scan the crate stack top-down for
   the first reverse-applying patch and treat every predecessor as applied,
   mirroring `appliedPrefix()`. Robust for any later patch that lands on top
   of an earlier one's added lines.
2. Reshape 2100 alone — tested in scratch on the pristine file, neither
   shape works:
   - three trailing context lines (the empty line, `if cfg!(target_os =
     "windows") {`, `config.cxxflag("/utf-8");`): the reverse probe still
     fails after the stack lands and the forward check fails too, so with
     today's logic the second sync would exit 1 (`patch failed to apply`)
     instead of duplicating;
   - no trailing context (`@@ -190,2 +190,7 @@`): `2101` then fails to
     apply (rc 1).
3. Fold 2100's hunk into 2101 (one patch, one reverse probe). [INFERENCE]
   Untested; it changes the layered patch layout that
   `TASK-vendor-patch-stack-layering-kld-gate.md` documents.

## Non-goals

- No change to the whisper COMDAT isolation itself (the flags stay as they
  are), to `vendor.manifest.toml` pins, or to the diffusion-rs main stack.
- Not the CRLF patch-bytes bug: that one is `5a7a3c32f`
  (`scripts/vendor-patch-bytes.ts`), and this ticket does not depend on it.

## Outcome

Fixed 2026-12-13 in `scripts/vendor-patches.ts`: the crate patch pass now computes the
largest reverse-applying prefix (`crateAppliedPrefix`) exactly like the main diffusion-rs
stack's `appliedPrefix()`, so a later patch that shadows an earlier one's context no longer
makes the earlier patch look unapplied. Verified from an empty `vendor/`: two `sync` runs
then `sync --dry-run` reports `vendor: dry-run: tree is converged`; the second sync prints
`whisper-rs-sys-0.15.0: patches already applied (4), applied now (0)`;
`rg -c 'Dvk_instance_t=honkbox_whisper_vk_instance_t' vendor/whisper-rs-sys-0.15.0/build.rs`
is `1`; `bun test --isolate scripts/vendor-patches.test.ts` 5 pass / 0 fail;
`bunx tsc --noEmit` and `bunx dprint check scripts/vendor-patches.ts` exit 0.
