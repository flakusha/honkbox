//! Deterministic, device-free tests for the disconnected MOSS consumer stub.
#![cfg(feature = "ash-compute")]

pub use honkbox_ash_backend::VkError;
pub mod moss_conditioning {
    //! Crate-root aliases used by the path-included disconnected source module.
    pub use honkbox_ash_backend::moss_conditioning::{
        MOSS_TEXT_WIDTH, MossConditioning, MossConditioningSpec,
    };
}

#[path = "../src/moss_consumer_stub.rs"]
mod moss_consumer_stub;

use moss_conditioning::{MOSS_TEXT_WIDTH, MossConditioning, MossConditioningSpec};
use moss_consumer_stub::MossConditioningConsumer;
use std::borrow::Cow;

fn conditioning() -> MossConditioning<'static> {
    MossConditioning {
        token_ids: vec![11, 12],
        hidden: Cow::Owned(vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ]),
        mask: vec![true, false, false, true, true, false, false, false, false],
        rows: 3,
        width: 4,
    }
}

fn spec() -> MossConditioningSpec {
    MossConditioningSpec {
        text_width: 4,
        max_tokens: 3,
    }
}

#[test]
fn projects_rows_at_the_bound_flow_width_deterministically() {
    let consumer = MossConditioningConsumer::bind(spec(), 2).expect("bind");
    let bound = conditioning();
    let projection = [1.0_f32, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, -1.0];

    let first = consumer
        .project(&bound, &projection)
        .expect("first projection");
    let second = consumer
        .project(&bound, &projection)
        .expect("second projection");
    assert_eq!(first, vec![12.0, 1.0, 28.0, 5.0, 44.0, 9.0]);
    assert_eq!(first, second);
    assert_eq!(first.len(), bound.rows * 2);
    assert_eq!(bound.valid_tokens(), 2);
    assert!(bound.visible(0, 0));
    assert!(bound.visible(1, 0));
    assert!(!bound.visible(1, 2));
    assert!(!bound.visible(2, 0));
}

#[test]
fn binds_the_real_moss_text_width_and_refuses_invalid_geometry() {
    let consumer = MossConditioningConsumer::bind(MossConditioningSpec::default(), MOSS_TEXT_WIDTH)
        .expect("real-width binding");
    let mut bound = conditioning();
    bound.width = MOSS_TEXT_WIDTH;
    bound.hidden = Cow::Owned(vec![0.0; bound.rows * MOSS_TEXT_WIDTH]);
    let projection = vec![0.0; MOSS_TEXT_WIDTH * MOSS_TEXT_WIDTH];
    let projected = consumer
        .project(&bound, &projection)
        .expect("identity-zero projection");
    assert_eq!(projected, vec![0.0; bound.rows * MOSS_TEXT_WIDTH]);

    assert!(
        MossConditioningConsumer::bind(
            MossConditioningSpec {
                text_width: 0,
                max_tokens: 3
            },
            2,
        )
        .is_err()
    );
    assert!(
        MossConditioningConsumer::bind(
            MossConditioningSpec {
                text_width: 4,
                max_tokens: 0
            },
            2,
        )
        .is_err()
    );
    assert!(MossConditioningConsumer::bind(spec(), 0).is_err());
    assert!(
        MossConditioningConsumer::bind(
            MossConditioningSpec {
                text_width: usize::MAX,
                max_tokens: 3
            },
            2,
        )
        .is_err()
    );
}

#[test]
fn refuses_source_width_token_row_mask_and_projection_mismatches() {
    let consumer = MossConditioningConsumer::bind(spec(), 2).expect("bind");
    let projection = [1.0_f32; 9];

    let mut wrong_width = conditioning();
    wrong_width.width = 5;
    assert!(consumer.project(&wrong_width, &projection).is_err());

    let mut no_tokens = conditioning();
    no_tokens.token_ids.clear();
    assert!(consumer.project(&no_tokens, &projection).is_err());

    let mut too_many_tokens = conditioning();
    too_many_tokens.token_ids.extend([13, 14]);
    assert!(consumer.project(&too_many_tokens, &projection).is_err());

    let mut too_many_rows = conditioning();
    too_many_rows.rows = 4;
    assert!(consumer.project(&too_many_rows, &projection).is_err());

    let mut short_hidden = conditioning();
    short_hidden.hidden.to_mut().pop();
    assert!(consumer.project(&short_hidden, &projection).is_err());

    let mut short_mask = conditioning();
    short_mask.mask.pop();
    assert!(consumer.project(&short_mask, &projection).is_err());

    let bound = conditioning();
    assert!(consumer.project(&bound, &projection[..7]).is_err());
    assert!(consumer.project(&bound, &projection[..9]).is_err());
}

#[test]
fn refuses_nonfinite_inputs_and_projected_overflow() {
    let consumer = MossConditioningConsumer::bind(spec(), 2).expect("bind");
    let projection = [1.0_f32; 8];
    let mut nonfinite_hidden = conditioning();
    nonfinite_hidden.hidden.to_mut()[0] = f32::NAN;
    assert!(consumer.project(&nonfinite_hidden, &projection).is_err());

    let mut nonfinite_projection = projection;
    nonfinite_projection[0] = f32::INFINITY;
    assert!(
        consumer
            .project(&conditioning(), &nonfinite_projection)
            .is_err()
    );

    let mut overflow = conditioning();
    overflow.hidden = Cow::Owned(vec![f32::MAX; 12]);
    assert!(consumer.project(&overflow, &projection).is_err());
}
