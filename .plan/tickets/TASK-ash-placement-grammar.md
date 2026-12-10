# TASK: Ash per-module placement grammar

Status: done
Priority: P3
Epic: epic-full-ai-cycle
Owner: ash-core-lane
Acceptance: `te=`/`vae=`/`diffusion=`/`all=` placement grammar parses and records the requested/admitted/residency triple, with 409 on unknown module and single-device behavior unchanged without the grammar
Verification: `cargo test --locked -p honkbox-server placement_grammar`
Links: `.tmp/research/ash-extended-fields-2026-11-25.md` §3, `TASK-device-selection-rank-review.md` (sibling, not duplicate — this adds the grammar and recorded triple under that ranking policy), https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/guides/backend.md, https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/development/backend_probe.md
Resources: CPU-only fixtures; no GPU, no weights, no downloads

## Change

- Accept per-module placement assignments (`te=<device>`, `vae=<device>`, `diffusion=<device>`, `all=<device>` shorthand); keys unique, unknown module → 409 with the offending key named.
- Record the triple per job: requested (parsed grammar), admitted (single-device policy grant), residency (existing lease kind vocabulary).
- Multi-device spreads parse but admission pins to one device (records request, admits the diffusion device, spills nothing — single-device invariant holds). Without the grammar, single-device admission is byte-for-byte unchanged.

## Acceptance criteria

- [x] Grammar assignments parse and the recorded triple round-trips per job.
- [x] Unknown module returns 409 naming the module.
- [x] Multi-device request is recorded but admitted to one device with no spill.
- [x] Requests without the grammar follow the exact pre-existing admission path. [UNKNOWN] capacity-estimate constants pending measurement.

Licensing: neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license. No weights involved; any operator-supplied weights stay gated on the operator's own license review.


git issue: 0a0637c

## Outcome

Status: done — verified 2026-12-10: `cargo test --locked -p honkbox-sd-core placement` EXIT 0 (7 passed); `cargo test --locked -p honkbox-server --bin honkbox placement` EXIT 0 (6 placement_grammar tests passed; full-target run blocked only by /tmp-full linker Bus errors on unrelated integration targets).

- The pure grammar and its record live in `crates/sd-core`: `src/placement.rs` (`PlacementModule` te/vae/diffusion, `PlacementDevice` cpu/vulkan0/cuda0, `PlacementPlan::parse`, `PlacementPlan::admit_single_device`, `PlacementError` whose `code()` is the wire vocabulary `placement_unknown_module` / `placement_duplicate_module` / `placement_unknown_device` / `placement_malformed` / `placement_device_unavailable`), `src/placement/record.rs` (`PlacementAdmission::admit` before any lease exists, `PlacementRecord` = the requested/admitted/residency triple with `to_json`/`from_json`), tests in `src/placement/tests.rs`.
- Server wiring is isolated in one new file, `crates/server/src/routes/placement_grammar.rs`: header `X-Honkbox-Placement`, `parse_request` (absent or blank header -> `Ok(None)`, every refusal a 409 with a stable code), `home_device` for the startup backend id (`stub`/`sd-cpp-cpu` -> cpu, `sd-cpp-vulkan`/`ash-sd` -> vulkan0, any other backend -> `placement_unsupported`), and the `placement` bundle annotation. `images_generate.rs` / `images_edit.rs` gained the pre-admission gate as their first statement (a refused placement takes no lease, registers no job and carries no job id header) and extend the bundle annotations with the triple.
- Decision: an explicit `diffusion=` / `all=` naming a device other than the one this process runs its SD pipeline on is refused (`placement_device_unavailable`) instead of being re-pinned, because "admits the diffusion device" cannot be honoured by a single-device process. `te=` / `vae` spreads are recorded as requested and admitted on the home device with no spill.
- `[UNKNOWN]` capacity-estimate constants stay pending measurement; without the header the admission path is byte-for-byte the pre-existing one.

### Finalization commands

```sh
cargo test --locked -p honkbox-sd-core placement
cargo test --locked -p honkbox-server placement_grammar
cargo clippy --locked -p honkbox-sd-core -p honkbox-server --all-targets -- -D warnings
```

### Known risks

- Compiled and executed 2026-12-10 (see Outcome); clippy on touched files not re-verified in the finalizing lane (target-dir contention).
- The grammar rides the honkbox-side `X-Honkbox-Placement` request header; no upstream flag spelling is claimed.
- The gate is the first statement of both routes, so a request that is wrong in both placement and body now reports the placement refusal first.
- The route-level test builds an `AppConfig` around the stub workers (the shape `routes/tokenize.rs` uses); on the `stub` backend the home device is `cpu`.
- A source cross-check after the first lane commit (`e30f270`) found the route-level test harness constructing `AppConfig` without its `embed` field and reading response headers through the field instead of the repo's `headers()` accessor. A follow-up commit in this lane fixes both, so `e30f270` alone does not compile the server test target.
