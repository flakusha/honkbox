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

`ort-sys` 2.0.0-rc.15 is consumed from crates.io (`Cargo.lock`), not from a `[patch.crates-io]` path. Its `build/main.rs:47-68` honours `ORT_LIB_PATH`/`ORT_LIB_LOCATION`, `:70-78` defers to the linker when downloads are skipped, and `:80+` is the `download-binaries` path. Until 2026-12-17 both crates using `ort` declared it without `default-features = false`, so ort defaults (`std`, `ndarray`, `tracing`, `download-binaries`, `tls-native`, `copy-dylibs`, `api-31`) were in effect and `download-binaries` WAS enabled; they now declare `default-features = false, features = ["std", "api-17"]`, so `download-binaries` and `tls-native` are off. There is no hook that reads an identity manifest. A `vendor.manifest.toml` `[[vendor.crate]]` + path patch would rewrite `Cargo.lock`, so the gate is a command wrapper and a direct `cargo check -p ort` bypasses it. A follow-up lane must either vendor ort-sys with a lockfile update or wait for an upstream identity hook; no fake success is claimed here.

## ABI notes

- `ORT_API_VERSION` is computed from `api-*` features (`ort-sys/src/version.rs:17`): the base is 17 and each `api-N` feature raises it. `ort`'s own default is `api-31`; the two crates now pin `api-17` explicitly (`crates/audio-worker/Cargo.toml:28`, `crates/recognition-worker/Cargo.toml:63`). The identity manifest's `backend_flags` must match the gate's expected set exactly, and the header sentinel/hash plus library checksums pin the foreign build.
- `kind=shared` exports `ORT_PREFER_DYNAMIC_LINK=1`; `kind=static` exports `0` and lets ort-sys's `static_link` path consume `<root>/lib`.

## Sources

- Local research: `.tmp/research/other-native-build-sources-2026-12-05.md` § ort, § Identity manifest contract, § Checks.
- Code anchors: `tools/native-lib-source/src/lib.rs` (`ort_spec`, `resolve_value`, `validate`); `tools/native-lib-source/src/main.rs`; `tools/native-lib-source/tests/negative_identity.rs`; `crates/audio-worker/Cargo.toml:11,28`.
- Upstream: local registry `ort-sys-2.0.0-rc.15/build/main.rs:25-78`, `build/vars.rs:5-15`, `build/dynamic_link.rs:6-11`, `build/static_link/mod.rs:18-61`, `src/version.rs:17`.

## Verification Notes (2026-12-06)

- Gate: `tools/native-lib-source/src/main.rs:64-79` validates through `ort_spec` (`tools/native-lib-source/src/lib.rs:65-75,123-224`) before spawning the wrapped command and only then exports `ORT_LIB_PATH`, `ORT_SKIP_DOWNLOAD`, `ORT_OFFLINE` and `ORT_PREFER_DYNAMIC_LINK`.
- Re-ran `cargo test --manifest-path tools/native-lib-source/Cargo.toml` on master: exit 0, 5 tests passed; `tools/native-lib-source/tests/negative_identity.rs:18-52` proves the wrapped command is not executed on bad identity. Finalize exit 0 at `.tmp/giwt/runs/20261205T145322-2885595-finalize/meta.json:20`.
- Exact remaining seam at line 23 still stands: a direct `cargo check -p ort` bypasses this wrapper; no build.rs identity hook was added.

## Verification Notes (2026-12-17)

- Declaration in both crates: `ort = { version = "=2.0.0-rc.15", default-features = false, features = ["std", "api-17"], optional = true }` (`crates/audio-worker/Cargo.toml:28`, `crates/recognition-worker/Cargo.toml:63`). No `download-binaries`, no `tls-native` (OpenSSL), no `ndarray`, no `copy-dylibs`; `api-17` is explicit instead of ort's `api-31` default.
- `CARGO_TARGET_DIR=/tmp/cargo-honkbox LIBCLANG_PATH=/usr/lib/llvm/23/lib64 cargo check --manifest-path Cargo.toml --locked -p honkbox-audio-worker --no-default-features --features vad` - exit 0 (worktree `tree/fix-api-build-conflicts-2026-12-17`; only pre-existing whisper-rs-sys bindgen warnings).
- Same command with `-p honkbox-recognition-worker --no-default-features --features face,ocr-onnx,tag` - exit 0 (only the pre-existing unused `OCR_ONNX_WEIGHTS_LICENSE` warning).
- `Cargo.lock` must be regenerated in the same commit: dropping the default features removes `native-tls`, `openssl`, `openssl-sys`, `openssl-macros`, `hmac-sha256`, `lzma-rust2`, `ureq 3.5.2`, `ureq-proto`, `der`, `pem-rfc7468`, `base64ct`, `foreign-types`, `foreign-types-shared` and `utf8-zero` from the graph (regenerated in this worktree; `--locked` then passes).
- Linking: with `download-binaries` off, a real link needs `ORT_LIB_PATH`/`ORT_LIB_LOCATION` (what `HONKBOX_ORT_LINK_SOURCE` exports) or `load-dynamic`/`alternative-backend`; `cargo check` does not link. No system ONNX Runtime exists on this machine, so the link step was not exercised.
