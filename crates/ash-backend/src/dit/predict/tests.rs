use super::*;

fn weights() -> FlowPredictorWeights {
    FlowPredictorWeights {
        embed: vec![0.0; 8],
        embed_bias: vec![0.0; 4],
        sigma_mlp_1: vec![0.0; 16],
        sigma_mlp_2: vec![0.0; 16],
        block: DitBlockWeights {
            ada: vec![0.0; 96],
            qkv: vec![0.01; 48],
            qk_gain: vec![1.0, 1.0],
            out: vec![0.0; 16],
            ffn: vec![0.01; 32],
            ffn_down: vec![0.0; 16],
        },
        head: vec![0.0; 8],
        head_bias: vec![0.0; 2],
    }
}

fn spec() -> FlowDitSpec {
    FlowDitSpec {
        width: 4,
        heads: 2,
        head_dim: 2,
        ffn_width: 4,
        patch_volume: 2,
        latent_channels: 1,
        axes: PositionAxes::Image {
            height: 1,
            width: 2,
        },
    }
}

#[test]
fn flow_dit_substrate_predictor_zero_velocity_preserves_latent() {
    let predictor = FlowPredictor::new(spec(), &[1, 2], weights()).unwrap();
    let latent = [0.25_f32, -0.5, 0.75, -1.0];
    let velocity = predictor.velocity(&latent, 0.5, &[0.0; 4]).unwrap();
    assert!(velocity.iter().all(|value| *value == 0.0));
    let stepped = predictor.step(&latent, 0.5, 0.25, &[0.0; 4]).unwrap();
    assert_eq!(stepped, latent);
}

#[test]
fn flow_dit_substrate_predictor_rejects_bad_geometry_by_name() {
    let error = FlowPredictor::new(spec(), &[1, 1], weights())
        .unwrap_err()
        .to_string();
    assert!(error.contains("patch_volume"), "{error}");
}
