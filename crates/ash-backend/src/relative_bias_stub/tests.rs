// Reference tables are hand-computed literals; no f64 round-trip here.
use super::*;

fn refusal<T>(result: Result<T, RelativeBiasError>) -> RelativeBiasError {
    match result {
        Err(error) => error,
        Ok(_) => panic!("expected a named refusal, got Ok"),
    }
}

#[test]
fn slopes_are_exact_powers_of_two() {
    assert_eq!(alibi_slopes(4).unwrap(), vec![0.5, 0.25, 0.125, 0.0625]);
    assert_eq!(alibi_slopes(1).unwrap(), vec![0.5]);
}

#[test]
fn causal_bias_matches_hand_computed_four_token_case() {
    // Hand-computed reference for seq=4, heads=2 (slopes 1/2, 1/4).
    // Row i, column j: j > i is excluded; otherwise -(slope * (i - j)).
    let expected = vec![
        // head 0, slope 1/2
        0.0,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        -0.5,
        0.0,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        -1.0,
        -0.5,
        0.0,
        f32::NEG_INFINITY,
        -1.5,
        -1.0,
        -0.5,
        0.0,
        // head 1, slope 1/4
        0.0,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        -0.25,
        0.0,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        -0.5,
        -0.25,
        0.0,
        f32::NEG_INFINITY,
        -0.75,
        -0.5,
        -0.25,
        0.0,
    ];
    let slopes = alibi_slopes(2).unwrap();
    assert_eq!(alibi_bias(&slopes, 4, 4).unwrap(), expected);
}

#[test]
fn bucketed_bias_clips_symmetric_distance_at_last_bucket() {
    // seq_q=3, seq_k=5 with four bias values. Distances 3 and 4 both
    // clip to bucket index 3.
    let expected = vec![
        0.1, 0.2, 0.3, 0.4, 0.4, // row 0: distances 0,1,2,3,4
        0.2, 0.1, 0.2, 0.3, 0.4, // row 1: distances 1,0,1,2,3
        0.3, 0.2, 0.1, 0.2, 0.3, // row 2: distances 2,1,0,1,2
    ];
    assert_eq!(
        bucketed_bias(3, 5, &[0.1, 0.2, 0.3, 0.4]).unwrap(),
        expected
    );
}

#[test]
fn single_bucket_covers_every_distance() {
    assert_eq!(bucketed_bias(2, 3, &[0.75]).unwrap(), vec![0.75; 6]);
}

#[test]
fn composition_adds_bias_and_preserves_exclusion() {
    let composed = compose_additive_mask(
        &[1.0, 2.0, 3.0, 4.0],
        &[0.0, f32::NEG_INFINITY, 5.0, f32::NEG_INFINITY],
    )
    .unwrap();
    assert_eq!(
        composed,
        vec![1.0, f32::NEG_INFINITY, 8.0, f32::NEG_INFINITY]
    );
}

#[test]
fn composition_keeps_alibi_causal_exclusion() {
    let slopes = alibi_slopes(1).unwrap();
    let bias = alibi_bias(&slopes, 2, 2).unwrap();
    let mask = vec![0.0, f32::NEG_INFINITY, 0.0, 0.0];
    assert_eq!(
        compose_additive_mask(&bias, &mask).unwrap(),
        vec![0.0, f32::NEG_INFINITY, -0.5, 0.0]
    );
}

#[test]
fn malformed_inputs_are_named_refusals() {
    assert_eq!(refusal(alibi_slopes(0)), RelativeBiasError::ZeroHeads);
    assert_eq!(
        refusal(alibi_slopes(MAX_HEADS + 1)),
        RelativeBiasError::TooManyHeads {
            heads: MAX_HEADS + 1
        }
    );
    assert_eq!(
        refusal(alibi_bias(&[f32::NAN], 1, 1)),
        RelativeBiasError::NonFinite { field: "slopes" }
    );
    assert_eq!(
        refusal(alibi_bias(&[f32::INFINITY], 2, 2)),
        RelativeBiasError::NonFinite { field: "slopes" }
    );
    assert_eq!(
        refusal(alibi_bias(&[0.5], 2, 3)),
        RelativeBiasError::QueryKeyLengthMismatch { seq_q: 2, seq_k: 3 }
    );
    assert_eq!(
        refusal(bucketed_bias(2, 2, &[])),
        RelativeBiasError::InvalidBuckets { buckets: 0 }
    );
    assert_eq!(
        refusal(bucketed_bias(2, 2, &[f32::NAN])),
        RelativeBiasError::NonFinite {
            field: "bias_values"
        }
    );
    assert_eq!(
        refusal(compose_additive_mask(&[1.0], &[1.0, 2.0])),
        RelativeBiasError::LengthMismatch {
            actual: 2,
            expected: 1
        }
    );
}

#[test]
fn refusal_converts_to_vk_device_error() {
    let converted: VkError = RelativeBiasError::ZeroHeads.into();
    assert_eq!(
        converted,
        VkError::Device("relative_bias: heads must be non-zero".into())
    );
}
