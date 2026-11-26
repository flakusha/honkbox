# TASK: Host-math diffusion schedulers (Euler-a, DPM++-2M) with upstream parity

Status: done (2026-11-29; branch `feat/next-llm-sd-cuts`)
Priority: P2
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: Euler-a and DPM++-2M step updates exist as pure-host f32 functions next to `DdimStep`, matched to 1e-5 against source-cited upstream equations on fixed latents and predictions with no new kernels.
Verification: `cargo test --locked -p honkbox-ash-backend --features ash-compute sampler::tests::`
Links: `.tmp/research/sdcpp-upstream-patterns-2026-11-25.md` §6.1, `crates/ash-backend/src/ddim_sampler.rs`, `crates/ash-backend/src/sampler.rs`
Resources: synthetic latents/predictions only; no GPU, no checkpoint, no download

## Attribution

Scheduler split from `leejet/stable-diffusion.cpp` (MIT — schedule math on host in the denoiser/sampler surface, backbone on device). Method: white-room with numeric cross-check against the upstream `sample_euler_ancestral` / `sample_dpmpp_2m` equations in `vendor/diffusion-rs/sys/stable-diffusion.cpp/src/runtime/denoiser.hpp`; pinned golden vectors come from those documented formulas, not from a model-bearing diffusion-rs execution (no model-free step API exists). No upstream source text is imported; MIT would permit verbatim reuse with notice.

## Change

- Add Euler-a and DPM++-2M step updates as pure-host f32 functions next to `DdimStep`.
- Pin golden vectors from the upstream step equations on fixed latents and predictions (CPU-only); executable diffusion-rs comparison needs a model-free step API and stays out of scope.
- Scheduler choice becomes a request parameter only after two schedulers agree with upstream to 1e-5. No new kernels.

## Acceptance criteria

- [x] Both schedulers match the source-cited upstream equations to 1e-5 on fixed fixtures.
- [x] No Vulkan kernel, checkpoint, download, or new dependency introduced.
- [x] Single-scheduler behavior is unchanged until the parameter gates open.

git issue: e28ff13

## Verification (2026-11-29)

- `cargo test --locked -p honkbox-ash-backend --features ash-compute sampler::tests::`: 9/9 pass (Euler-a eta=0 / eta=1 / terminal, error cases; DPM++-2M first / second / terminal, error cases; existing DDIM cases).
- Host-only additions in `crates/ash-backend/src/sampler.rs`; no kernel, route, DTO, dependency or scheduler-selection parameter changed.
- `cargo fmt --all -- --check` shows no diff in the touched files; pre-existing unrelated `generation.rs` parse failure and `routes.rs` ordering drift remain owned by other lanes.
- Parity limitation: vendored diffusion-rs exposes full generation only; goldens are pinned from its documented step equations rather than an executable model-free sampler API.
