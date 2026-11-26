use std::borrow::Cow;

use super::*;

fn conditioning(width: usize, rows: usize, hidden: Vec<f32>) -> MossConditioning<'static> {
    MossConditioning {
        token_ids: vec![7; rows],
        hidden: Cow::Owned(hidden),
        mask: vec![true; rows * rows],
        rows,
        width,
    }
}

fn bound() -> MossConditioningConsumer {
    MossConditioningConsumer::bind(
        MossConditioningSpec {
            text_width: 2,
            max_tokens: 4,
        },
        2,
    )
    .expect("valid binding")
}

fn assert_device(error: VkError, fragment: &str) {
    match error {
        VkError::Device(message) => assert!(
            message.contains(fragment),
            "unexpected error: {message}; expected {fragment}"
        ),
        other => panic!("expected VkError::Device, got {other:?}"),
    }
}

#[test]
fn refuses_conditioning_width_outside_binding() {
    let error = bound()
        .project(&conditioning(3, 1, vec![1.0, 2.0, 3.0]), &[1.0; 6])
        .expect_err("mismatched width must fail");
    assert_device(error, "does not match bound text width");
}

#[test]
fn projects_bound_rows_in_row_major_order() {
    let output = bound()
        .project(
            &conditioning(2, 2, vec![1.0, 2.0, 3.0, 4.0]),
            &[1.0, 0.0, 0.0, 1.0],
        )
        .expect("bound rows project");
    assert_eq!(output, vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn refuses_non_finite_conditioning_values() {
    let error = bound()
        .project(
            &conditioning(2, 1, vec![1.0, f32::NAN]),
            &[1.0, 0.0, 0.0, 1.0],
        )
        .expect_err("non-finite hidden state must fail");
    assert_device(error, "must be finite");
}

#[test]
fn refuses_empty_conditioning() {
    let error = bound()
        .project(&conditioning(2, 0, Vec::new()), &[1.0, 0.0, 0.0, 1.0])
        .expect_err("no rows must fail");
    assert_device(error, "no rows");
}

#[test]
fn repeated_projection_is_bit_stable() {
    let input = conditioning(2, 2, vec![0.25, -1.5, 4.0, 0.5]);
    let weights = [0.5, -0.25, 1.0, 2.0];
    let first = bound().project(&input, &weights).expect("first projection");
    let second = bound()
        .project(&input, &weights)
        .expect("second projection");
    assert_eq!(first, second);
    assert_eq!(first, vec![-1.375, -3.0625, 2.5, 0.0]);
}
