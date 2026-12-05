# TASK: verify ort link-source gate

<!-- markdownlint-disable MD013 MD034 -->

Status: done (2026-12-06; wrapper gate rechecked on master 63f9cce9)
Priority: P2
Epic: epic-external-tools
Owner: unassigned
Acceptance: `HONKBOX_ORT_LINK_SOURCE` selects a validated prebuilt/system ONNX Runtime prefix by exporting the existing ort-sys seams only after identity validation; unset/`vendor` leaves the published crate's behavior unchanged, and a bad identity stops before the wrapped build command runs.
Verification: commands and exit codes recorded below; no full check/CI/benchmark.
Links: `FEAT-native-lib-source-selection-other.md`; `.tmp/research/other-native-build-sources-2026-12-05.md`; `tools/native-lib-source/src/main.rs`; `tools/native-lib-source/tests/negative_identity.rs`
Resources: temporary ONNX-style prefix fixtures with fake libs/header; no ONNX Runtime download, no model, no GPU.

## Checks (worktree `tree/feat-native-source-other`)

- [x] `cargo test --manifest-path tools/native-lib-source/Cargo.toml` — exit 0. The `negative_identity` test sets `HONKBOX_ORT_LINK_SOURCE=system:<fixture>` with a manifest missing `target_triple`, wraps a fake cargo command that would create a marker file, and asserts nonzero exit, `target_triple` in stderr and no marker: validation precedes command execution.
- [x] `cargo check --manifest-path Cargo.toml --locked -p honkbox-audio-worker --no-default-features --features vad` — exit 0 (59 crates; pre-existing bindgen warnings only). This is the narrowest workspace gate that compiles the `ort` dependency (VAD feature) without the whisper default feature.
- [x] `cargo fmt --manifest-path tools/native-lib-source/Cargo.toml -- --check` — exit 0.
- [x] No `Cargo.lock` change: `tools/native-lib-source/Cargo.toml` declares its own empty `[workspace]` and is not a workspace member; no Cargo feature was added.

## Exact remaining seam

`ort-sys` 2.0.0-rc.15 is consumed from crates.io (`Cargo.lock:4071-4079`), not from a `[patch.crates-io]` path. Its `build/main.rs:47-68` honours `ORT_LIB_PATH`/`ORT_LIB_LOCATION`, `:70-78` defers when downloads are skipped, and `:80+` is the `download-binaries` path (not enabled by the workspace defaults). There is no hook that reads an identity manifest. Adding a `vendor.manifest.toml` `[[vendor.crate]]` + a path patch would rewrite `Cargo.lock`, which this lane forbids, so the gate is a command wrapper and a direct `cargo check -p ort` bypasses it. A follow-up lane must either vendor ort-sys with a lockfile update or wait for an upstream identity hook; no fake success is claimed here.

## ABI notes

- `ORT_API_VERSION` is computed from `api-*` features (`ort-sys/src/version.rs:17`); the workspace uses the default `api-17`. The identity manifest's `backend_flags` must match the gate's expected set exactly, and the header sentinel/hash plus library checksums pin the foreign build.
- `kind=shared` exports `ORT_PREFER_DYNAMIC_LINK=1`; `kind=static` exports `0` and lets ort-sys's `static_link` path consume `<root>/lib`.

## Sources

- Local research: `.tmp/research/other-native-build-sources-2026-12-05.md` § ort, § Identity manifest contract, § Checks.
- Code anchors: `tools/native-lib-source/src/lib.rs` (`ort_spec`, `resolve_value`, `validate`); `tools/native-lib-source/src/main.rs`; `tools/native-lib-source/tests/negative_identity.rs`; `crates/audio-worker/Cargo.toml:11-12,27`.
- Upstream: local registry `ort-sys-2.0.0-rc.15/build/main.rs:25-78`, `build/vars.rs:5-15`, `build/dynamic_link.rs:6-11`, `build/static_link/mod.rs:18-61`, `src/version.rs:17`.

## Verification Notes (2026-12-06)

- Gate: `tools/native-lib-source/src/main.rs:64-79` validates through `ort_spec` (`tools/native-lib-source/src/lib.rs:65-75,123-224`) before spawning the wrapped command and only then exports `ORT_LIB_PATH`, `ORT_SKIP_DOWNLOAD`, `ORT_OFFLINE` and `ORT_PREFER_DYNAMIC_LINK`.
- Re-ran `cargo test --manifest-path tools/native-lib-source/Cargo.toml` on master: exit 0, 5 tests passed; `tools/native-lib-source/tests/negative_identity.rs:18-52` proves the wrapped command is not executed on bad identity. Finalize exit 0 at `.tmp/giwt/runs/20261205T145322-2885595-finalize/meta.json:20`.
- Exact remaining seam at line 23 still stands: a direct `cargo check -p ort` bypasses this wrapper; no build.rs identity hook was added.
