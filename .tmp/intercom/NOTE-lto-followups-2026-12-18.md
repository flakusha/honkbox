# NOTE: LTO / ORT follow-ups (low priority, not-now)

- Date: 2026-12-18
- Status: proposed / low-priority — user decision 2026-12-18 ("good note, not high priority")
- Commits: `baaf2576` (vendor patch 1500), `bdec40f0` (ort link-source wiring in `scripts/install.ts`)
- Evidence: `.tmp/intercom/lto-commit-ort.md` Risks/follow-ups (lines 54-59) + prefix provenance (lines 29-38); `.tmp/intercom/lto-ort-audit.md` §6

## 1. Replace `-Wl,--allow-multiple-definition` workaround
- Where: `scripts/install.ts:352-359`; needed because fat LTO duplicates protobuf-lite symbols from `audio-cpp-sys` + static ONNX Runtime; first definition wins, copies not byte-compared.
- Why it matters: silent wrong-symbol risk if duplicates ever diverge; flag masks real dedup bugs.
- Trigger to revisit: next `install:local:lto` breakage, or proactively try per-package `lto=false` for `ort-sys`/`audio-cpp-sys` in `[profile.release-lto]` (`Cargo.toml`) or vendor dedup, then drop the flag.

## 2. Real VAD/ONNX workload smoke outstanding
- Only `--version` was run on the installed binary from the `bdec40f0` e2e; no real VAD/ONNX inference exercised.
- Why it matters: link success does not prove runtime ORT/audio paths work under LTO.
- Trigger to revisit: any VAD bug report, or before relying on an LTO binary for audio work; run a real VAD/ONNX workload smoke then.
- Status 2026-12-18: DONE (dev-profile linkage, not LTO binary). `honkbox-audio-worker` `vad` unit tests 6 pass exit 0 with `ORT_LIB_PATH` at the static prefix — no duplicate-symbol link error in dev. Real inference smoke (throwaway harness in `.tmp/honkbox-vad-smoke/`, `SileroVad::load`/`spans`/`bounded_spans`, ORT 1.31.0 static): silence/noise/synthetic-voiced correctly yield 0 spans; LibriSpeech `librispeech_test_clean_6930-75918-0000.wav` (vendored audio.cpp fixture) with the v5.1.2 Silero model yields 3 spans `[672,864) [928,1312) [1472,3424)` exit 0. Caveat: the upstream master-branch (v6) `silero_vad.onnx` runs inference but yields 0 spans on the same speech — `vad.rs` is written for the v5 interface; pin a v5.x model via `HONKBOX_VAD_MODEL`. Evidence: `.tmp/intercom/vad-smoke-prefix.md`.

## 3. ORT prefix is machine-local, not portable
- `~/.local/share/honkbox/lib/onnxruntime-1.31.0-static/` exists only on this machine (provenance: `lto-commit-ort.md:29-38`); fresh machines need the same assembly or a system ORT.
- Why it matters: `install:local:lto` on a fresh machine fails without it (now fails fast with instructions, not a cryptic linker error).
- Trigger to revisit: release packaging, a second developer/CI machine needing LTO installs, or any install failure citing the missing prefix.
- Status 2026-12-18: DONE — `scripts/assemble-ort-prefix.ts` assembles a gate-valid prefix (dfbin cache -> pinned `cdn.pyke.io` download + raw-LZMA2 extract; upstream v1.31.0 header; computed sha256 manifest). Validated both paths to temp dests: gate `ort -- echo OK` exit 0, manifest byte-identical to the hand-assembled prefix. Evidence: `.tmp/intercom/vad-smoke-prefix.md`.

## 4. Untracked `tools/native-lib-source/Cargo.lock`
- Left by gate smoke (`cargo run` without `--locked`); wrapper crate has no committed lock by design.
- Why it matters: stray untracked file could be committed by accident or confuse lockfile audits; low risk.
- Trigger to revisit: at leisure — delete it or gitignore it on next `.tmp`/tools cleanup; no urgency.
