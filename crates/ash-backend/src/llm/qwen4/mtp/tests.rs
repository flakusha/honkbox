//! Synthetic CPU proofs for the MTP draft layer: named refusal without a
//! sidecar, draft/verify agreement with greedy target decode, recorded
//! acceptance counters and request isolation.

use super::super::tests::{
    attention_weights, dense_weights, expert, geometry, hc_weights, indexer_weights, matmul, values,
};
use super::super::{
    Qwen4DenseWeights, Qwen4FfnWeights, Qwen4Geometry, Qwen4LayerWeights, Qwen4State,
    project_logits,
};
use super::{
    DEFAULT_MTP_ROPE_THETA, DraftVerify, MtpAdmission, MtpPolicy, MtpState, MtpWeights, argmax,
    draft_and_verify, draft_and_verify_gpu,
};
use honkbox_llm_worker::RequestCancel;

fn mtp_weights(geometry: &Qwen4Geometry) -> MtpWeights {
    MtpWeights {
        enorm: vec![1.0; geometry.hidden],
        hnorm: vec![1.0; geometry.hc_dim()],
        eh_proj: values(2 * geometry.hidden * geometry.hidden, 71),
        hc_head: hc_weights(geometry, 72, false),
        layer: Qwen4LayerWeights {
            hc_attn: hc_weights(geometry, 73, true),
            hc_ffn: hc_weights(geometry, 75, true),
            gdn: None,
            gdn_dims: None,
            attention: Some(attention_weights(geometry)),
            indexer: Some(indexer_weights(geometry)),
            ffn: Qwen4FfnWeights::Dense(expert(geometry, 77)),
            ple: None,
        },
        theta: DEFAULT_MTP_ROPE_THETA,
    }
}

pub(crate) fn mtp_model(geometry: &Qwen4Geometry) -> Qwen4DenseWeights {
    let mut weights = dense_weights(geometry);
    weights.mtp = Some(mtp_weights(geometry));
    weights
}

/// Decode `prefix` into `state` and return the last hidden row.
fn prime(
    state: &mut Qwen4State,
    prefix: &[u32],
    geometry: &Qwen4Geometry,
    weights: &Qwen4DenseWeights,
    cancel: &RequestCancel,
) -> Vec<f32> {
    let mut hidden = Vec::new();
    for &token in prefix {
        hidden = state
            .decode_token(token, geometry, weights, cancel)
            .expect("decode");
    }
    hidden
}

fn next_token(hidden: &[f32], geometry: &Qwen4Geometry, weights: &Qwen4DenseWeights) -> u32 {
    let logits = project_logits(hidden, geometry, weights).expect("logits");
    u32::try_from(argmax(&logits)).expect("token")
}

#[test]
fn qwen4_mtp_policy_refuses_without_the_draft_sidecar() {
    let geometry = geometry();
    let plain = dense_weights(&geometry);
    assert_eq!(
        MtpPolicy { n_draft_max: 3 }.admit(&plain),
        MtpAdmission::Refused(
            "qwen4 MTP draft sidecar missing: the checkpoint has no nextn draft block".to_owned()
        )
    );
    assert!(MtpState::new(&geometry, &plain).is_err());

    let weights = mtp_model(&geometry);
    assert_eq!(
        MtpPolicy { n_draft_max: 3 }.admit(&weights),
        MtpAdmission::Accepted { n_draft: 3 }
    );
    assert_eq!(
        MtpPolicy { n_draft_max: 0 }.admit(&weights),
        MtpAdmission::Refused("n_draft_max must be at least 1".to_owned())
    );

    // A zero depth is a loud error from the draft entry point too.
    let cancel = RequestCancel::new();
    let mut target = Qwen4State::new(&geometry, &weights).expect("target");
    let hidden = prime(&mut target, &[1], &geometry, &weights, &cancel);
    let mut draft = MtpState::new(&geometry, &weights).expect("draft state");
    let error = draft_and_verify(
        &mut target,
        &mut draft,
        MtpPolicy { n_draft_max: 0 },
        &hidden,
        1,
        &geometry,
        &weights,
        &cancel,
    )
    .expect_err("zero depth must be refused");
    assert!(format!("{error}").contains("n_draft_max"), "{error}");
}

#[test]
fn qwen4_mtp_weights_are_validated() {
    let geometry = geometry();
    mtp_weights(&geometry).validate(&geometry).expect("valid");

    let mut bad = mtp_weights(&geometry);
    bad.theta = 0.0;
    assert!(bad.validate(&geometry).is_err());

    let mut bad = mtp_weights(&geometry);
    bad.layer.attention = None;
    assert!(bad.validate(&geometry).is_err());

    let mut bad = mtp_weights(&geometry);
    bad.hnorm.truncate(1);
    assert!(bad.validate(&geometry).is_err());

    let mut bad = mtp_weights(&geometry);
    bad.hc_head.inject = vec![1.0; geometry.hc_count * geometry.hc_dim()];
    assert!(bad.validate(&geometry).is_err());
}

#[test]
fn qwen4_mtp_drafts_are_verified_against_the_greedy_target() {
    let geometry = geometry();
    let weights = mtp_model(&geometry);
    let cancel = RequestCancel::new();
    let policy = MtpPolicy { n_draft_max: 3 };
    let mut target = Qwen4State::new(&geometry, &weights).expect("target");
    let hidden = prime(&mut target, &[1, 2], &geometry, &weights, &cancel);
    let mut draft = MtpState::new(&geometry, &weights).expect("draft state");

    let outcome = draft_and_verify(
        &mut target,
        &mut draft,
        policy,
        &hidden,
        2,
        &geometry,
        &weights,
        &cancel,
    )
    .expect("draft and verify");
    assert_eq!(outcome.drafted.len(), 3);
    assert!(outcome.accepted.len() <= outcome.drafted.len());
    assert_eq!(
        &outcome.accepted[..],
        &outcome.drafted[..outcome.accepted.len()],
        "accepted tokens must be a prefix of the drafts"
    );
    assert!((0.0..=1.0).contains(&outcome.acceptance()));

    // The accepted prefix is exactly the target's plain greedy continuation.
    let mut plain = Qwen4State::new(&geometry, &weights).expect("plain");
    let mut plain_hidden = prime(&mut plain, &[1, 2], &geometry, &weights, &cancel);
    let mut greedy = Vec::new();
    for _ in 0..outcome.drafted.len() {
        let next = next_token(&plain_hidden, &geometry, &weights);
        greedy.push(next);
        plain_hidden = plain
            .decode_token(next, &geometry, &weights, &cancel)
            .expect("decode");
    }
    let common = greedy
        .iter()
        .zip(&outcome.drafted)
        .take_while(|(target, draft)| target == draft)
        .count();
    assert_eq!(
        common,
        outcome.accepted.len(),
        "accepted must be the longest agreeing prefix"
    );
    assert_eq!(&greedy[..common], &outcome.accepted[..]);
    assert_eq!(target.len(), plain.len());

    // A second step keeps agreeing: no draft state leaks into the target.
    let anchor = *outcome.accepted.last().unwrap_or(&2);
    let second = draft_and_verify(
        &mut target,
        &mut draft,
        policy,
        &outcome.hidden,
        anchor,
        &geometry,
        &weights,
        &cancel,
    )
    .expect("second draft");
    let mut greedy = Vec::new();
    for _ in 0..second.accepted.len() {
        let next = next_token(&plain_hidden, &geometry, &weights);
        greedy.push(next);
        plain_hidden = plain
            .decode_token(next, &geometry, &weights, &cancel)
            .expect("decode");
    }
    assert_eq!(greedy, second.accepted);
    assert_eq!(target.len(), plain.len());
}

/// Compare rows bit for bit: adoption must reproduce the re-decode exactly,
/// not merely within a tolerance.
fn bits_eq(actual: &[f32], expected: &[f32], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), e.to_bits(), "{what}[{index}]: {a} vs {e}");
    }
}

/// Probe adoption must be bit-identical to the old commit path: the rows the
/// in-place verify collects are exactly the rows a chunk re-decode of the
/// accepted prefix produces, and rewinding the adopted state to the anchor
/// reproduces the same continuation bit for bit.
#[test]
fn qwen4_mtp_adoption_is_bit_identical_to_redecode() {
    let geometry = geometry();
    let weights = mtp_model(&geometry);
    let cancel = RequestCancel::new();
    let policy = MtpPolicy { n_draft_max: 3 };
    for prefix in [&[0_u32][..], &[1][..], &[1, 2][..]] {
        let mut target = Qwen4State::new(&geometry, &weights).expect("target");
        let hidden = prime(&mut target, prefix, &geometry, &weights, &cancel);
        let anchor = target.len();
        let anchor_token = *prefix.last().expect("prefix");
        // The anchor state is the pre-step state the reference commit starts
        // from, including exact rewind snapshots.
        let anchor_state = target.copy();
        let mut draft = MtpState::new(&geometry, &weights).expect("draft state");
        let outcome = draft_and_verify(
            &mut target,
            &mut draft,
            policy,
            &hidden,
            anchor_token,
            &geometry,
            &weights,
            &cancel,
        )
        .expect("draft and verify");
        assert_eq!(target.len(), anchor + outcome.accepted.len());

        // The old commit path: one chunk decode of the accepted prefix.
        let mut reference = anchor_state;
        let committed = if outcome.accepted.is_empty() {
            Vec::new()
        } else {
            reference
                .decode_chunk(&outcome.accepted, &geometry, &weights, &cancel)
                .expect("commit")
        };
        assert_eq!(reference.len(), target.len());
        assert_eq!(
            committed.len(),
            outcome.accepted_hidden.len() * geometry.hidden
        );
        for (row, (adopted, expected)) in outcome
            .accepted_hidden
            .iter()
            .zip(committed.chunks(geometry.hidden))
            .enumerate()
        {
            bits_eq(
                adopted,
                expected,
                &format!("prefix {prefix:?} row {row} hidden"),
            );
            let adopted_logits = project_logits(adopted, &geometry, &weights).expect("logits");
            let expected_logits = project_logits(expected, &geometry, &weights).expect("logits");
            bits_eq(
                &adopted_logits,
                &expected_logits,
                &format!("prefix {prefix:?} row {row} logits"),
            );
        }
        let last = outcome
            .accepted_hidden
            .last()
            .cloned()
            .unwrap_or_else(|| hidden.clone());
        bits_eq(&outcome.hidden, &last, "last hidden");

        // Mid-chunk rewind exactness: rewind to the anchor, replay the
        // accepted prefix and compare the next hidden row bit for bit.
        let mut rewound = target.copy();
        rewound.rewind(anchor).expect("rewind");
        for &token in &outcome.accepted {
            rewound
                .decode_token(token, &geometry, &weights, &cancel)
                .expect("replay");
        }
        let replayed = rewound
            .decode_token(0, &geometry, &weights, &cancel)
            .expect("replay probe");
        let mut adopted = target.copy();
        let expected = adopted
            .decode_token(0, &geometry, &weights, &cancel)
            .expect("adopted probe");
        bits_eq(&replayed, &expected, "continuation after rewind");
    }
}

#[test]
fn qwen4_mtp_acceptance_rate_is_recorded() {
    let geometry = geometry();
    let weights = mtp_model(&geometry);
    let cancel = RequestCancel::new();
    let policy = MtpPolicy { n_draft_max: 3 };

    // Golden agreeing step: the drafts match the target, so all are accepted.
    let mut target = Qwen4State::new(&geometry, &weights).expect("target");
    let hidden = prime(&mut target, &[0], &geometry, &weights, &cancel);
    let mut draft = MtpState::new(&geometry, &weights).expect("draft state");
    let agreeing = draft_and_verify(
        &mut target,
        &mut draft,
        policy,
        &hidden,
        0,
        &geometry,
        &weights,
        &cancel,
    )
    .expect("draft");
    assert_eq!((agreeing.drafted.len(), agreeing.accepted.len()), (3, 3));
    assert_eq!(agreeing.acceptance(), 1.0);

    // Golden disagreeing step: the first draft is already wrong, none are accepted.
    let mut target = Qwen4State::new(&geometry, &weights).expect("target");
    let hidden = prime(&mut target, &[1], &geometry, &weights, &cancel);
    let mut draft = MtpState::new(&geometry, &weights).expect("draft state");
    let disagreeing = draft_and_verify(
        &mut target,
        &mut draft,
        policy,
        &hidden,
        1,
        &geometry,
        &weights,
        &cancel,
    )
    .expect("draft");
    assert_eq!(
        (disagreeing.drafted.len(), disagreeing.accepted.len()),
        (3, 0)
    );
    assert_eq!(disagreeing.acceptance(), 0.0);
}

#[test]
fn qwen4_mtp_requests_are_isolated() {
    let geometry = geometry();
    let weights = mtp_model(&geometry);
    let cancel = RequestCancel::new();
    let policy = MtpPolicy { n_draft_max: 2 };
    let step = |target: &mut Qwen4State, draft: &mut MtpState, hidden: &[f32], token: u32| {
        draft_and_verify(
            target, draft, policy, hidden, token, &geometry, &weights, &cancel,
        )
        .expect("draft")
    };

    let mut a_target = Qwen4State::new(&geometry, &weights).expect("a target");
    let mut b_target = Qwen4State::new(&geometry, &weights).expect("b target");
    let a_hidden = prime(&mut a_target, &[1], &geometry, &weights, &cancel);
    let b_hidden = prime(&mut b_target, &[1], &geometry, &weights, &cancel);
    let mut a_draft = MtpState::new(&geometry, &weights).expect("a draft");
    let mut b_draft = MtpState::new(&geometry, &weights).expect("b draft");
    let a_first = step(&mut a_target, &mut a_draft, &a_hidden, 1);
    let b_first = step(&mut b_target, &mut b_draft, &b_hidden, 1);
    let anchor = *a_first.accepted.last().unwrap_or(&1);
    let _a_second = step(&mut a_target, &mut a_draft, &a_first.hidden, anchor);

    // The same request started fresh must see exactly b's first outcome: a's
    // later steps cannot touch b's caches or streams.
    let mut fresh_target = Qwen4State::new(&geometry, &weights).expect("fresh target");
    let fresh_hidden = prime(&mut fresh_target, &[1], &geometry, &weights, &cancel);
    let mut fresh_draft = MtpState::new(&geometry, &weights).expect("fresh draft");
    let b_fresh = step(&mut fresh_target, &mut fresh_draft, &fresh_hidden, 1);
    assert_eq!(b_first, b_fresh);
    assert_eq!(b_target.len(), fresh_target.len());

    // Drafts are non-empty and bounded by the policy depth.
    let DraftVerify { drafted, .. } = a_first;
    assert_eq!(drafted.len(), 2);
}

#[test]
fn qwen4_mtp_gpu_twin_matches_cpu_oracle() {
    let Some(matmul) = matmul() else { return };
    let geometry = geometry();
    let weights = mtp_model(&geometry);
    let cancel = RequestCancel::new();
    let policy = MtpPolicy { n_draft_max: 3 };
    let run = |gpu: bool| {
        let mut target = Qwen4State::new(&geometry, &weights).expect("target");
        let hidden = prime(&mut target, &[1, 2], &geometry, &weights, &cancel);
        let mut draft = MtpState::new(&geometry, &weights).expect("draft");
        if gpu {
            draft_and_verify_gpu(
                &mut target,
                &mut draft,
                policy,
                &hidden,
                2,
                &geometry,
                &weights,
                &cancel,
                &matmul,
            )
            .expect("gpu")
        } else {
            draft_and_verify(
                &mut target,
                &mut draft,
                policy,
                &hidden,
                2,
                &geometry,
                &weights,
                &cancel,
            )
            .expect("cpu")
        }
    };
    let expected = run(false);
    let actual = run(true);
    assert_eq!(actual.drafted, expected.drafted);
    assert_eq!(actual.accepted, expected.accepted);
    assert_eq!(actual.hidden.len(), expected.hidden.len());
    for (index, (actual, expected)) in actual.hidden.iter().zip(&expected.hidden).enumerate() {
        assert!(
            (actual - expected).abs() <= 1.0e-3,
            "index {index}: {actual} vs {expected}"
        );
    }
}
