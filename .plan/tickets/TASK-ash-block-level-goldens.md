# TASK: Block-level goldens with first-divergence reporting

Status: done (2026-11-29)
Priority: P1
Epic: epic-ash-native-families
Owner: honkbox-loop-good (lane feat/ash-block-goldens)
Acceptance: the parity harness dumps per-block tensor hashes behind an env flag, checks in goldens for the stub graph, and on mismatch reports the first diverging block; UNet growth proceeds one gated level at a time.
Verification: `cargo test --locked -p honkbox-sd-core`, `cargo test --locked -p honkbox-ash-backend`, `cargo test --locked -p honkbox-ash-backend --features ash-sd --test block_goldens`
Links: `.tmp/research/sdcpp-upstream-patterns-2026-11-25.md` §6.2 and §6.3, `TASK-ash-verification-gates.md`, `crates/sd-core/tests/parity.rs`, `crates/ash-backend/src/unet_real.rs`
Resources: per-test tmp dirs; canonical checkpoint fixture is owner-supplied, never downloaded

## Attribution

Localization practice synthesized from upstream `leejet/stable-diffusion.cpp` (MIT) backend-verification needs and the honkbox reduced-topology risk in `unet_real`. Method: white-room. Harness change and goldens are honkbox-original; no upstream code copied.

## Design

- Hashes are computed in the harness (`crates/ash-backend/tests/block_goldens.rs`), never in production code. `UnetReal::predict_tapped` reports every block output through a `BlockTap`; `src/unet_blocks.rs` owns the block plan (`REDUCED_BLOCKS`: name + output shape), the growth ladder (`GrowthLevel::LADDER` / `LANDED`) and the `BlockCursor` that takes block names from the plan, so a call site cannot name a block.
- Hash function: SHA-256 (`sha2`, already a dev-dependency) over the little-endian `f32` bytes of one block output, lowercase hex. Exact fingerprints: they gate bit-identical producers (the CPU stub graph, CPU references, repeat runs on one device). GPU-vs-CPU numerics keep the tolerance of `ash_reduced_parity`.
- Golden file: `crates/ash-backend/tests/fixtures/block-goldens.txt`, text, one section per growth level: `level <name>`, one `input <kind> <digest>` per synthetic input (stub checkpoint, latent, context, timestep, stub seed), then `block <name> <len> <sha256>` in execution order. The file's own SHA-256 is the `GOLDEN_SHA256` constant in the test.
- Stub graph: a CPU stand-in in the test target that walks a level's plan with exact integer arithmetic. Outputs are bit-identical on every platform, and a perturbed block changes every later block.
- Env flag: `ASH_DUMP_BLOCK_HASHES=<path>` writes the candidate golden (bless, read the diff, copy, update `GOLDEN_SHA256`). The device run writes `<path>.device` and is never a check-in candidate.
- First divergence: trace and golden section are walked in lockstep; the first index whose name, length or hash differs, or that is missing on either side, is reported as `level "<level>": first diverging block <i>/<n> "<name>"` with the run and golden values.
- Per-level keying fails closed: `LANDED` must be a prefix of `LADDER`; every landed level needs a golden section whose inputs and blocks match; a golden for an unlanded level is rejected. Landing a level or a block without regenerating the golden fails the CPU test.
- Fixtures are synthetic only: the stub checkpoint is built in code and its digest is recorded in the golden; no download, network or checkpoint file. Anything needing a device stays `#[ignore]`.

## Change

- Dump per-block tensor hashes behind an env flag (example `ASH_DUMP_BLOCK_HASHES`); check in goldens for the stub graph.
- On mismatch, report the first diverging block. Every future kernel lands with its golden already in the file.
- UNet growth order: one level at a time (second cross-attention layer, then full down/up depth), each level gated by its block-golden before the next begins. `unet_traversal` already composes levels; no parallel graph work.
- Blocking fixture (canonical checkpoint, prompt, seed) is owner-supplied with recorded SHA-256 and license; never downloaded by the harness.

## Acceptance criteria

- [x] A deliberately perturbed block is reported as the first divergence by name — `tests/block_goldens/reduced.rs::a_perturbed_block_is_reported_as_the_first_divergence_by_name` and `tests/block_goldens/harness.rs::first_divergence_is_the_first_block_that_differs`.
- [x] No growth level lands without its block-golden passing — `tests/block_goldens/reduced.rs::no_growth_level_lands_without_its_block_golden`, `...::a_planned_block_without_its_golden_entry_fails_closed` and `tests/block_goldens/harness.rs::gate_passes_only_for_a_prefix_of_landed_levels_with_matching_goldens`.
- [x] No checkpoint download, network, or unrecorded artifact in any test — `tests/block_goldens.rs::golden_file_is_the_recorded_artifact` and `tests/block_goldens/reduced.rs::stub_checkpoint_loads_through_the_real_loader_and_is_the_recorded_fixture`; every fixture is built in code, the device trace is `#[ignore]`.


git issue: 63d996d
