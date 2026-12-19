<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: ash-image-backend-routing-policy

**Status:** done
**Priority:** high
**Effort:** Medium
**Epic:** epic-sd-native-backend
**Caveats:** Preflight only (never a retry), ComfyUI explicit-only, one process-wide pipeline.

**Summary:**

One typed image-backend routing decision, computed BEFORE any generation
work, for the six native priority families (SDXL, MOSS-Image, Krea 2 Turbo,
Qwen-Image-2.1, Anima, MiniMax H3). Strict Ash returns named errors instead of
substituting; sd.cpp and ComfyUI are explicit modes; automatic routing prefers
Ash only for an admitted priority family and otherwise stays on sd.cpp.
ComfyUI is never selected implicitly. The actual backend is recorded by the
existing job manifest/sidecar `backend_id` (with the existing component
identities), so no new manifest field was needed.

**Context:**

`crates/server/src/backends.rs` built exactly one process-wide `SdBackend`
from `--sd-backend`; there was no automatic family router or preflight
fallback decision. The routing contract lives in
`.tmp/research/ash-priority-image-backends-2026-12-11.md` §2 and the tight
spec `.tmp/research/ash-followups-tight-specs-2026-12-11.md` §7 (gitignored
scratch, read-only). The implementation reuses the existing seams: `make_sd`,
the single `SdPipeline` trait, the placement grammar and the capabilities
route. No second backend registry, no new `SdPipeline` impl, no
model-specific HTTP route.

**What landed:**

- `crates/server/src/sd_routing.rs`: the typed contract
  (`RoutingMode` = strict-ash / explicit-sd-cpp / explicit-comfyui /
  automatic-priority / automatic-non-priority, `ImageFamily` = the six
  priority families + other, `Admission`, `RoutingDecision`, `RoutingError`
  with stable codes). `route()` is pure and runs once, before construction.
- `crates/server/src/backends.rs`: `SdBackend` gains
  `automatic-priority` / `automatic-non-priority`; `make_sd` routes first and
  constructs only the decided engine. `--sd-backend ash-sd` is strict-ash,
  `sd-cpp` is explicit-sd-cpp. ComfyUI has no typed workflow executor in this
  process, so the explicit mode is refused by name, never substituted.
- `crates/server/src/main.rs`: `--sd-family` (serve and generate) declares the
  family the automatic modes classify; the routing decision is logged and the
  chosen pipeline's `backend_id` reaches the manifest as before.
- `crates/server/src/routes/capabilities.rs`: native subset
  (`features.experimental_ash_sd`) and sd.cpp fallback facts
  (`features.vae_clip`, `features.controlnet`, `determinism.backends[sd]`) are
  derived from one split helper, never one merged flag. No new DTO field: the
  wire contract is unchanged.

**Observable acceptance:**

- `--sd-backend ash-sd` in a build without `ash-sd` still fails at CLI parse;
  strict-ash routing with Ash unadmitted returns
  `strict_ash_unavailable` naming the family and never returns sd.cpp.
- `--sd-backend sd-cpp` stays sd.cpp even when Ash is admitted.
- `--sd-backend automatic-priority --sd-family sdxl` prefers Ash only when
  admitted, else sd.cpp; `--sd-backend automatic-non-priority` (or any
  non-priority family) selects sd.cpp and never constructs Ash.
- Automatic modes never return ComfyUI even when a pinned workflow would be
  available; explicit ComfyUI requires it.
- Capabilities report the native subset and the sd.cpp fallback separately.

**Exact focused commands:**

```
CARGO_TARGET_DIR=/tmp/cargo-ash-buildout LIBCLANG_PATH=/usr/lib/llvm/23/lib64 \
  cargo test --locked -p honkbox-server --no-default-features --bin honkbox sd_routing
CARGO_TARGET_DIR=/tmp/cargo-ash-buildout LIBCLANG_PATH=/usr/lib/llvm/23/lib64 \
  cargo test --locked -p honkbox-server --no-default-features --test capabilities native_subset_and_fallback
CARGO_TARGET_DIR=/tmp/cargo-ash-buildout LIBCLANG_PATH=/usr/lib/llvm/23/lib64 \
  cargo test --locked -p honkbox-server --no-default-features --test ash_promotion
```

**Dependencies:**

- `epic-sd-native-backend` shared substrate; the six family tickets consume
  this router. No dependency on a specific family implementation.

**Non-goals:**

- Implementing any family, a ComfyUI workflow executor, per-request pipeline
  switching, or a new `SdPipeline`.
- New HTTP routes or a new capability DTO field.
- Any GPU test, real-model inference, or model download.
