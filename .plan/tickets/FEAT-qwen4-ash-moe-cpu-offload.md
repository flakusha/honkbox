# FEAT: Qwen4 routed-expert CPU offload for Ash

Status: done
Priority: P1
Epic: epic-qwen4-support
Owner: unassigned
Acceptance: a configurable suffix of Qwen4 MoE layers executes selected routed experts on CPU from packed host-resident GGUF weights while dense tensors and the shared expert keep their planned device placement; numerics match the Vulkan/CPU proofs and admission charges host and device bytes exactly once.
Verification:
- `cargo check --locked -p honkbox-ash-backend --features ash-llm --all-targets` EXIT 0.
- `cargo test --locked -p honkbox-ash-backend --features ash-llm qwen4` EXIT 0: 46 qwen4 lib tests passed / 0 failed (6 CPU-offload tests among them), 6 integration tests passed / 0 failed / 1 ignored.
- `cargo test --locked -p honkbox-residency` EXIT 0: 76 + 2 tests passed / 0 failed (the offloaded-bytes conservation contract).
- `cargo fmt --all -- --check` EXIT 0.
- `cargo clippy --locked -p honkbox-ash-backend --features ash-llm --all-targets -- -D warnings` EXIT 0.
- No GPU was available or used: no Vulkan device test, no real weights, no download.
Links: `.tmp/research/ash-moe-engram-cpu-offload-2026-12-11.md`; `FEAT-qwen4-ash-moe-shared-sigmoid.md` (routing/Vulkan baseline); `FEAT-qwen4-ash-ple-ngram-table.md` (shared sparse host-weight reader); `crates/ash-backend/src/llm/moe_expert_dispatch.rs`; `crates/residency/src/memory_demand.rs`
Resources: synthetic small expert tensors only; no checkpoint download, GPU requirement, real-model availability or throughput claim

## Change

- Reuse the sparse host-weight reader from the PLE ticket for checked `u64`
  row/range reads of packed expert matrices into bounded reusable staging;
  never materialize the complete routed-expert set as f32.
- Add an internal `cpu_moe_layers` placement policy equivalent to upstream
  `--n-cpu-moe`: zero preserves the all-device path; N offloads routed experts
  in the last N MoE layers. Dense layers and shared experts are unaffected.
- After top-8 routing, group token rows by unique selected expert, read and
  dequantize only the required gate/up/down matrices, execute the landed
  expert-FFN semantics on CPU, apply the sigmoid output gate and combine.
- Charge packed host weights to RAM, device-resident weights to VRAM, and
  activation/dequantization scratch to its actual owner through
  `MemoryDemand::with_offloaded_bytes`; release staging and leases on every
  error path.

## Acceptance criteria

- [x] A synthetic mixed dense/MoE decode with `cpu_moe_layers = 0`, one and all MoE layers produces equivalent outputs within the existing documented tolerance.
  (`qwen4_cpu_moe_mixed_placement_matches_the_device_path`: a 3-layer model with
  one dense layer and two top-2 MoE layers runs `prefill` for 0/1/2 offloaded
  layers and matches the all-device reference within 1e-5.)
- [x] Only unique selected experts are read per layer/batch; repeated selections share staged weights and no whole-model f32 allocation occurs.
  (`qwen4_cpu_moe_reads_only_unique_experts`: three identical token rows give 6
  selections but 2 expert reads; staging is one expert's payload and does not
  change with the expert count (2 vs 6 experts), while the packed set does.)
- [x] Packed host bytes and device bytes are conserved with no double count; staging has a stated bound independent of total expert count.
  (`qwen4_cpu_moe_demand_conserves_host_and_device_bytes`: `ram_bytes` equals
  the packed payload, `weights_bytes` equals router + shared, and
  `vram_total + ram_total` equals the un-offloaded total. Staging is
  `HostExperts::staging_bytes()` = one expert's three row payloads.)
- [x] Unsupported quantization or an impossible memory budget returns a named error without silently switching backends or partially retaining a lease.
  (`qwen4_cpu_moe_refuses_unsupported_quantization`: Q8_0 rows are a named
  "unsupported" error. `qwen4_cpu_moe_admission_refuses_named_errors_without_state`:
  VRAM and host-RAM budget refusals are named, and the same layer still runs
  afterwards because nothing is retained.)
- [x] No hot-expert LRU, heat profile, persistent cache or dynamic migration is added; those require a later measured GPU-cache ticket.
  (No such code exists: each call stages one expert and drops its staging;
  there is no cache or migration state in `moe_offload`.)

## Landed

- `crates/ash-backend/src/llm/qwen4/moe_offload.rs` (+ `moe_offload/tests.rs`):
  - `CpuMoePolicy { cpu_moe_layers }` with `validate(moe_layers)` and
    `offloads(ordinal, moe_layers)` (last N MoE layers only).
  - `HostExperts::open` maps `ffn_{gate,up,down}_exps.weight` through
    `SparseRows` with per-matrix row widths; `read_expert` reads only that
    expert's consecutive rows and dequantizes them into one f32 expert.
  - `apply_hosted` routes every token row, sorts selections by
    `(expert, row)`, stages each unique expert once and applies the landed
    expert FFN with the sigmoid route weight, then adds the shared expert.
  - `memory_demand`/`admit` charge packed host bytes to RAM exactly once via
    `MemoryDemand::with_offloaded_bytes`, device weights to VRAM and staging
    to scratch; budgets are refused by name.
- `crates/ash-backend/src/llm/qwen4.rs`: `Qwen4MoeWeights.host` (boxed sparse
  host store, mutually exclusive with resident f32 experts), host-aware
  validation and `memory_demand`, and `Qwen4FfnWeights::apply_rows` so
  `prefill` hands whole token batches to the grouped host path.
- `crates/ash-backend/src/checkpoint/gguf_dequant.rs`: `row_block`, the shared
  dtype-to-block table used by `decode_gguf_row` and the sparse host reader.
- Reference: vendored llama.cpp 1c2adc75f (`--n-cpu-moe` placement and
  `TENSOR_READ_LAZY` row reads) as recorded in the research document.

## Deferred

- Device-side return of the CPU expert result and any Vulkan test: no GPU in
  this lane; the placement equivalence is proven on CPU only.
- Loader wiring for a real checkpoint (`cpu_moe_layers` has no config source
  yet): the Qwen4 loader still materializes f32 experts with `host: None`.
- Real-weight and throughput evidence: `#[ignore]`d with the no-GPU reason;
  the +22% upstream MTP/spec claim is never cited as honkbox-measured.

## Verified (2026-12-15, lane qwen4-qsa-fin-15)

- `cargo fmt --all -- --check` → EXIT 0.
- `cargo check --locked -p honkbox-ash-backend --features ash-llm` → EXIT 0.
- `cargo test --locked -p honkbox-ash-backend --features ash-llm qwen4` → EXIT 0:
  46 lib tests passed / 0 failed (6 CPU-offload tests among them);
  `ash_qwen4_pipeline` 6 passed / 0 failed / 1 ignored.
- `cargo test --locked -p honkbox-residency` → EXIT 0: 76 passed / 0 failed
  plus 2 passed / 0 failed.
- Rebased onto master `4ad36e9d` (5 behind, clean rebase); gates rerun on the rebased tip.
- Still deferred as recorded above: no GPU/Vulkan test, no real checkpoint, no throughput claim.
