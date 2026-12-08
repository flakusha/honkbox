use super::*;
use crate::dit::DitBlockWeights;
use crate::moss_image::{MossTextWeights, negative_skip_layers};

fn vec_of(len: usize, value: f32) -> Vec<f32> {
    vec![value; len]
}

fn tiny() -> (MossTinyConfig, MossTinyWeights) {
    let spec = MossTinyConfig {
        width: 64,
        heads: 4,
        head_dim: 16,
        ffn_width: 128,
        freq_dim: 16,
        height: 2,
        width_sites: 2,
        latent_channels: 64,
    };
    let text = || MossTextWeights {
        qkv: vec_of(64 * 192, 0.01),
        out: vec_of(64 * 64, 0.01),
        ffn: vec_of(64 * 256, 0.01),
        ffn_down: vec_of(128 * 64, 0.01),
    };
    let weights = MossTinyWeights {
        time0: vec_of(16 * 64, 0.02),
        time2: vec_of(64 * 64, 0.02),
        head: vec_of(64 * 128, 0.01),
        text: [text(), text()],
        block: DitBlockWeights {
            ada: vec_of(64 * 384, 0.01),
            qkv: vec_of(64 * 192, 0.02),
            qk_gain: vec_of(16, 1.0),
            out: vec_of(64 * 64, 0.02),
            ffn: vec_of(64 * 256, 0.01),
            ffn_down: vec_of(128 * 64, 0.01),
        },
        final_linear: vec_of(64 * 64, 0.01),
    };
    (spec, weights)
}

fn stacked(depth: usize) -> MossStackWeights {
    let (_, base) = tiny();
    MossStackWeights {
        time0: base.time0,
        time2: base.time2,
        head: base.head,
        text: base.text,
        blocks: (0..depth)
            .map(|_| DitBlockWeights {
                ada: vec_of(64 * 384, 0.01),
                qkv: vec_of(64 * 192, 0.02),
                qk_gain: vec_of(16, 1.0),
                out: vec_of(64 * 64, 0.02),
                ffn: vec_of(64 * 256, 0.01),
                ffn_down: vec_of(128 * 64, 0.01),
            })
            .collect(),
        latent_in: vec_of(64 * 64, 0.01),
        final_linear: vec_of(64 * 64, 0.01),
    }
}

#[test]
fn moss_flow_pipeline_defaults_and_branch_policy() {
    assert_eq!(
        MossFlowConfig::default(),
        MossFlowConfig {
            steps: 50,
            shift: 5.0,
            cfg: 3.0,
        }
    );
    assert_eq!(layer_plan(42, &[]).expect("positive").len(), 42);
    let negative = layer_plan(42, &negative_skip_layers()).expect("negative");
    assert_eq!(negative.len(), 41);
    assert!(!negative.contains(&22));
    let depth23 = layer_plan(23, &negative_skip_layers()).expect("depth 23");
    assert_eq!(depth23.len(), 22);
    assert!(!depth23.contains(&22));
    let (positive, omitted) = branch_plan(1.0, 42, &negative_skip_layers()).expect("cfg 1");
    assert_eq!(positive.len(), 42);
    assert_eq!(omitted.len(), 0);
    assert!(layer_plan(23, &[23]).is_err());
}

#[test]
fn moss_flow_pipeline_cfg_is_post_prediction_and_cfg_one_omits_negative() {
    let (spec, weights) = tiny();
    let latent = vec_of(4 * 64, 0.5);
    let positive = vec_of(3 * 64, -0.25);
    let negative = vec_of(3 * 64, 0.25);
    let config = MossFlowConfig {
        steps: 3,
        shift: 5.0,
        cfg: 3.0,
    };
    let (out, trace) = run_flow(
        &latent,
        &positive,
        &negative,
        &spec,
        &weights,
        &config,
        &[],
        |_| false,
    )
    .expect("cfg 3 flow");
    assert!(out.iter().all(|value| value.is_finite()));
    assert_eq!(trace.steps, 2);
    assert_eq!(trace.positive_calls, 2);
    assert_eq!(trace.negative_calls, 2);

    let single = MossFlowConfig { cfg: 1.0, ..config };
    let (_, single_trace) = run_flow(
        &latent,
        &positive,
        &negative,
        &spec,
        &weights,
        &single,
        &[],
        |_| false,
    )
    .expect("cfg 1 flow");
    assert_eq!(single_trace.negative_calls, 0);

    let conditional =
        single_block(&latent, &positive, 0.5, &[], &spec, &weights).expect("conditional velocity");
    let unconditional = single_block(&latent, &negative, 0.5, &[], &spec, &weights)
        .expect("unconditional velocity");
    let blended = blend_cpu(&conditional, &unconditional, 3.0).expect("cfg blend");
    assert_ne!(blended, conditional);
    assert_ne!(blended, unconditional);
}

#[test]
fn moss_flow_pipeline_cancellation_and_byte_plan_refusal() {
    let (spec, weights) = tiny();
    let latent = vec_of(4 * 64, 0.5);
    let text = vec_of(3 * 64, -0.25);
    let config = MossFlowConfig {
        steps: 3,
        shift: 5.0,
        cfg: 3.0,
    };
    let error = run_flow(
        &latent,
        &text,
        &text,
        &spec,
        &weights,
        &config,
        &[],
        |step| step == 1,
    )
    .unwrap_err();
    assert_eq!(error, VkError::Timeout { op: "moss_flow" });
    let required = byte_plan(64, 42, 64, u64::MAX).expect("byte plan");
    assert_eq!(required, (64 * 64 * 14 * 42 + 64 * 64) * 4);
    assert!(byte_plan(64, 42, 64, required).is_ok());
    let refused = byte_plan(64, 42, 64, required - 1).unwrap_err();
    assert!(matches!(
        refused,
        VkError::InsufficientCapacity {
            capability: "moss_component_bytes",
            ..
        }
    ));
}

#[test]
fn moss_flow_pipeline_stacks_42_layers_with_negative_skip() {
    let (spec, _) = tiny();
    let weights = stacked(42);
    let latent = vec_of(4 * 64, 0.5);
    let positive = vec_of(3 * 64, -0.25);
    let negative = vec_of(3 * 64, 0.25);
    let config = MossFlowConfig {
        steps: 2,
        shift: 5.0,
        cfg: 3.0,
    };
    let (out, trace) = run_stacked_flow(
        &latent,
        &positive,
        &negative,
        &spec,
        &weights,
        &config,
        &negative_skip_layers(),
        |_| false,
    )
    .expect("42-layer flow");
    assert!(out.iter().all(|value| value.is_finite()));
    assert_eq!(trace.steps, 1);
    assert_eq!(trace.layers_positive, 42);
    assert_eq!(trace.layers_negative, 41);

    let single = MossFlowConfig { cfg: 1.0, ..config };
    let (_, trace_one) = run_stacked_flow(
        &latent,
        &positive,
        &negative,
        &spec,
        &weights,
        &single,
        &negative_skip_layers(),
        |_| false,
    )
    .expect("cfg 1 flow");
    assert_eq!(trace_one.layers_positive, 42);
    assert_eq!(trace_one.layers_negative, 0);
    assert_eq!(trace_one.negative_calls, 0);

    let error = run_stacked_flow(
        &latent,
        &positive,
        &negative,
        &spec,
        &weights,
        &config,
        &[42],
        |_| false,
    )
    .unwrap_err();
    assert!(error.to_string().contains("skip"));
}
