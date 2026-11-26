//! Block goldens of the real plan: the checked-in file gates every landed
//! growth level, and the stub graph walking that plan is what it pins.

use crate::checkpoint::{REDUCED_CHECKPOINT, TempCheckpoint, reduced_inputs};
use crate::harness::{
    BlockOutput, BlockTrace, Divergence, GoldenLevel, Input, Recorder, bytes_hash, candidate,
    compare_level, first_divergence, gate, tensor_hash,
};
use crate::stub::{self, Perturb};
use honkbox_ash_backend::VkError;
use honkbox_ash_backend::checkpoint::CheckpointMap;
use honkbox_ash_backend::device::VulkanDevice;
use honkbox_ash_backend::unet_real::blocks::{GrowthLevel, PlanBlock};
use honkbox_ash_backend::unet_real::{UnetReal, UnetRealWeights};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::LazyLock;

/// Plan position of the landed cross-attention layer.
const CROSS_ATTENTION: usize = 9;
const STUB_SEED: u64 = 7;

/// `(name, elements)` of every block of `plan` at the stub side.
fn schedule(plan: &[PlanBlock]) -> Vec<(&str, usize)> {
    plan.iter()
        .map(|block| (block.name, block.shape.elements(stub::SIDE)))
        .collect()
}

/// Synthetic inputs every reduced-level run shares: the stub checkpoint,
/// latent, context, timestep and the stub graph's seed.
static INPUTS: LazyLock<Vec<Input>> = LazyLock::new(|| {
    let (latent, context, timestep) = reduced_inputs();
    vec![
        ("checkpoint".to_owned(), bytes_hash(&REDUCED_CHECKPOINT)),
        ("latent".to_owned(), tensor_hash(&latent)),
        ("context".to_owned(), tensor_hash(&context)),
        ("timestep".to_owned(), timestep.to_string()),
        ("stub-seed".to_owned(), STUB_SEED.to_string()),
    ]
});

/// The ladder level named `name`.
fn ladder_level(name: &str) -> GrowthLevel {
    GrowthLevel::LADDER
        .iter()
        .copied()
        .find(|level| level.name() == name)
        .expect("ladder level")
}

fn ladder() -> Vec<&'static str> {
    GrowthLevel::LADDER
        .iter()
        .map(|level| level.name())
        .collect()
}

fn landed() -> Vec<&'static str> {
    GrowthLevel::LANDED
        .iter()
        .map(|level| level.name())
        .collect()
}

/// A recorder preloaded with the shared inputs.
fn recorder() -> Recorder {
    Recorder {
        trace: BlockTrace {
            inputs: INPUTS.clone(),
            blocks: Vec::new(),
        },
    }
}

/// Stub-graph run of `level`, wrong at `perturb` if any.
fn stub_run(level: GrowthLevel, perturb: Perturb) -> BlockTrace {
    let mut recorder = recorder();
    stub::walk(
        &schedule(level.blocks()),
        STUB_SEED,
        perturb,
        recorder.tap(),
    );
    recorder.trace
}

/// The faithful stub run of the ladder level named `name`.
fn stub_run_named(name: &str) -> BlockTrace {
    stub_run(ladder_level(name), Perturb::NONE)
}

#[test]
fn stub_graph_goldens_gate_every_landed_level() {
    let traces: Vec<(&str, BlockTrace)> = GrowthLevel::LANDED
        .iter()
        .map(|level| (level.name(), stub_run(*level, Perturb::NONE)))
        .collect();
    crate::dump_candidate(&traces);
    let run = |name: &str| {
        traces
            .iter()
            .find(|(level, _)| *level == name)
            .map(|(_, trace)| trace.clone())
            .expect("landed level has a trace")
    };
    let file = crate::load_goldens();
    gate(&file, &ladder(), &landed(), &run).unwrap_or_else(|divergence| panic!("{divergence}"));
}

#[test]
fn a_perturbed_block_is_reported_as_the_first_divergence_by_name() {
    let reduced = GrowthLevel::Reduced;
    let golden = crate::load_goldens()
        .get(reduced.name())
        .expect("reduced golden")
        .clone();
    let faithful = stub_run(reduced, Perturb::NONE);
    assert_eq!(compare_level(reduced.name(), &faithful, &golden), Ok(()));
    let plan = reduced.blocks();
    for (index, block) in plan.iter().enumerate() {
        let perturbed = stub_run(reduced, Perturb::block(index));
        let divergence = compare_level(reduced.name(), &perturbed, &golden)
            .expect_err("a perturbed block must diverge");
        assert_eq!(
            divergence,
            Divergence::Block {
                level: reduced.name().to_owned(),
                index,
                of: plan.len(),
                actual: Some(perturbed.blocks[index].clone()),
                golden: Some(golden.blocks[index].clone()),
            }
        );
        assert_eq!(
            &perturbed.blocks[..index],
            &golden.blocks[..index],
            "blocks before {index} still match"
        );
        assert_eq!(
            divergence.to_string(),
            format!(
                "level \"reduced\": first diverging block {}/{} \"{}\": run len={} hash={}, golden len={} hash={}",
                index + 1,
                plan.len(),
                block.name,
                perturbed.blocks[index].len,
                perturbed.blocks[index].hash,
                golden.blocks[index].len,
                golden.blocks[index].hash
            )
        );
        if index + 1 < plan.len() {
            assert_ne!(
                perturbed.blocks[index + 1].hash,
                golden.blocks[index + 1].hash,
                "later blocks diverge too; only the first is reported"
            );
        }
    }
    let cross = stub_run(reduced, Perturb::block(CROSS_ATTENTION));
    let report = compare_level(reduced.name(), &cross, &golden)
        .expect_err("a perturbed cross-attention layer must diverge")
        .to_string();
    assert!(
        report.starts_with(
            "level \"reduced\": first diverging block 10/16 \"middle_block.1.transformer_blocks.0.attn2\": run len=1280 hash="
        ),
        "{report}"
    );
}

#[test]
fn no_growth_level_lands_without_its_block_golden() {
    let file = crate::load_goldens();
    for level in GrowthLevel::LANDED {
        assert!(
            file.get(level.name()).is_some(),
            "landed level {} has a golden",
            level.name()
        );
    }
    let next = GrowthLevel::LADDER
        .get(GrowthLevel::LANDED.len())
        .expect("the ladder has an unlanded level");
    assert!(next.blocks().is_empty(), "{} has not landed", next.name());
    assert!(
        file.get(next.name()).is_none(),
        "a golden for unlanded level {} is checked in before the level",
        next.name()
    );

    // Landing the next level without its golden fails closed, naming the level.
    let mut premature_landing = landed();
    premature_landing.push(next.name());
    let missing = gate(&file, &ladder(), &premature_landing, &stub_run_named)
        .expect_err("no golden for the next level");
    assert_eq!(
        missing,
        Divergence::MissingLevel {
            level: next.name().to_owned()
        }
    );
    assert_eq!(
        missing.to_string(),
        format!(
            "level \"{}\": no block golden is checked in; a level lands only with its golden",
            next.name()
        )
    );

    // A golden checked in before its level lands is rejected.
    let mut premature_golden = file.clone();
    premature_golden.levels.push(GoldenLevel::from_trace(
        next.name(),
        &stub_run(*next, Perturb::NONE),
    ));
    let unexpected = gate(&premature_golden, &ladder(), &landed(), &stub_run_named)
        .expect_err("golden before level");
    assert_eq!(
        unexpected,
        Divergence::UnexpectedLevel {
            level: next.name().to_owned()
        }
    );
}

#[test]
fn a_planned_block_without_its_golden_entry_fails_closed() {
    let reduced = GrowthLevel::Reduced;
    let golden = crate::load_goldens()
        .get(reduced.name())
        .expect("reduced golden")
        .clone();
    let report = |trace: &BlockTrace| {
        compare_level(reduced.name(), trace, &golden)
            .map_err(|divergence| divergence.to_string())
            .expect_err("must diverge")
    };

    // A block landed in the plan without its golden entry.
    let mut grown = stub_run(reduced, Perturb::NONE);
    grown.blocks.insert(
        CROSS_ATTENTION,
        BlockOutput {
            name: "middle_block.1.transformer_blocks.1.attn2".to_owned(),
            len: 1280,
            hash: tensor_hash(&[1.0]),
        },
    );
    assert_eq!(
        report(&grown),
        "level \"reduced\": first diverging block 10/17 run \"middle_block.1.transformer_blocks.1.attn2\" but the golden lists \"middle_block.1.transformer_blocks.0.attn2\""
    );

    // A golden entry the run no longer reports.
    let mut shrunk = stub_run(reduced, Perturb::NONE);
    shrunk.blocks.remove(CROSS_ATTENTION);
    assert_eq!(
        report(&shrunk),
        "level \"reduced\": first diverging block 10/16 run \"middle_block.2\" but the golden lists \"middle_block.1.transformer_blocks.0.attn2\""
    );

    // A changed synthetic input is reported before any block.
    let mut reseeded = stub_run(reduced, Perturb::NONE);
    reseeded.inputs[4].1 = "8".to_owned();
    assert_eq!(
        report(&reseeded),
        "level \"reduced\": synthetic input \"stub-seed\" is 8, the golden pins 7"
    );
}

#[test]
fn stub_checkpoint_loads_through_the_real_loader_and_is_the_recorded_fixture() {
    let file = crate::load_goldens();
    let golden = file
        .get(GrowthLevel::Reduced.name())
        .expect("reduced golden");
    assert_eq!(
        golden.inputs,
        INPUTS.as_slice(),
        "the golden pins the synthetic checkpoint and inputs"
    );
    let file = TempCheckpoint::write(&REDUCED_CHECKPOINT);
    let map = CheckpointMap::read(file.path()).expect("stub checkpoint header");
    UnetRealWeights::load(&map, file.path()).expect("the reduced graph loads the stub checkpoint");
}

fn device() -> Option<Arc<VulkanDevice>> {
    match VulkanDevice::headless() {
        Ok(device) => Some(Arc::new(device)),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping the device block trace: no usable Vulkan device");
            None
        }
        Err(error) => panic!("vulkan initialization failed: {error}"),
    }
}

/// Run the real reduced graph once, recording every block output.
fn device_run(
    unet: &UnetReal,
    weights: &UnetRealWeights,
    latent: &[f32],
    timestep: usize,
    context: &[f32],
) -> BlockTrace {
    let mut recorder = recorder();
    unet.predict_tapped(latent, timestep, context, weights, &mut recorder.tap())
        .expect("reduced predict");
    recorder.trace
}

#[test]
#[ignore = "needs a Vulkan device: runs the real reduced graph; CPU-only lanes never execute it"]
fn reduced_graph_on_device_reports_planned_shapes_and_repeats() {
    let Some(device) = device() else {
        return;
    };
    let file = TempCheckpoint::write(&REDUCED_CHECKPOINT);
    let map = CheckpointMap::read(file.path()).expect("stub checkpoint header");
    let weights = UnetRealWeights::load(&map, file.path()).expect("stub checkpoint weights");
    let unet = UnetReal::new(device).expect("unet pipelines");
    let (latent, context, timestep) = reduced_inputs();
    let run = || device_run(&unet, &weights, &latent, timestep, &context);
    let first = run();
    let second = run();
    let name = GrowthLevel::Reduced.name();

    // Sizes are device-independent: the real graph must report what the plan says.
    let reported: Vec<(&str, usize)> = first
        .blocks
        .iter()
        .map(|block| (block.name.as_str(), block.len))
        .collect();
    assert_eq!(reported, schedule(GrowthLevel::Reduced.blocks()));
    assert_eq!(
        first.blocks.last().map(|block| block.len),
        Some(latent.len())
    );

    // Hashes are exact fingerprints of one device: a repeat run reproduces them.
    if let Some(divergence) = first_divergence(name, &second.blocks, &first.blocks) {
        panic!("the device run does not repeat: {divergence}");
    }
    if let Some(path) = crate::dump_path() {
        let path = PathBuf::from(format!("{}.device", path.display()));
        std::fs::write(&path, candidate(&[(name, first.clone())]))
            .unwrap_or_else(|error| panic!("cannot write {}: {error}", path.display()));
    }
}
