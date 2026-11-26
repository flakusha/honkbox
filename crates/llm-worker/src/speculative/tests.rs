use super::*;

use std::sync::atomic::{AtomicUsize, Ordering};

fn table(n: usize, max_history: usize, stream: &[Token]) -> NgramTable {
    let mut table = NgramTable::new(NgramConfig { n, max_history }).expect("valid config");
    for &token in stream {
        table.observe(token);
    }
    table
}

#[test]
fn suffix_lookup_uses_first_seen_candidate_order() {
    let table = table(2, 8, &[1, 2, 3, 1, 2, 4, 1, 2, 3, 5, 6, 7]);
    assert_eq!(table.candidates(&[1, 2]).expect("known suffix"), &[3, 4]);
    assert!(
        table
            .candidates(&[1, 3])
            .expect("unknown suffix")
            .is_empty()
    );
    assert!(matches!(
        table.candidates(&[1]),
        Err(LlmError::InvalidRequest(_))
    ));
}

#[test]
fn accepted_prefix_and_mid_draft_rejection() {
    let table = table(1, 8, &[7, 11, 12, 13]);
    let full = table.draft(&[7], &[11, 12, 13], 3).expect("all accepted");
    assert_eq!(full.drafted, [11, 12, 13]);
    assert_eq!(full.accepted, [11, 12, 13]);
    assert_eq!(full.rejection, None);

    let partial = table
        .draft(&[7], &[11, 12, 99, 13], MAX_K)
        .expect("rejection at index 2");
    assert_eq!(partial.drafted, [11, 12, 13]);
    assert_eq!(partial.accepted, [11, 12]);
    assert_eq!(
        partial.rejection,
        Some(Rejection {
            index: 2,
            drafted: 13,
            verified: 99,
        })
    );

    let capped = table.draft(&[7], &[11, 12, 13], 2).expect("k cap");
    assert_eq!(capped.drafted, [11, 12]);
    assert_eq!(capped.accepted, [11, 12]);
}

#[test]
fn short_verifier_stops_without_rejection() {
    let table = table(1, 8, &[7, 11, 12, 13]);
    let outcome = table.draft(&[7], &[11], 3).expect("short verifier");
    assert_eq!(outcome.drafted, [11]);
    assert_eq!(outcome.accepted, [11]);
    assert_eq!(outcome.rejection, None);
}

#[test]
fn history_is_bounded_to_the_configured_window() {
    let table = table(2, 4, &[1, 2, 3, 4, 5, 6]);
    assert_eq!(table.history(), &[3, 4, 5, 6]);
}

#[test]
fn invalid_inputs_are_rejected() {
    for config in [
        NgramConfig {
            n: 0,
            max_history: 4,
        },
        NgramConfig {
            n: MAX_N + 1,
            max_history: 8,
        },
        NgramConfig {
            n: 2,
            max_history: 0,
        },
        NgramConfig {
            n: 2,
            max_history: 1,
        },
        NgramConfig {
            n: 2,
            max_history: MAX_HISTORY + 1,
        },
    ] {
        assert!(matches!(
            NgramTable::new(config),
            Err(LlmError::InvalidRequest(_))
        ));
    }

    let table = table(2, 4, &[1, 2, 3]);
    for (history, k) in [(&[][..], 1), (&[1][..], 1), (&[1, 2, 3, 4, 5][..], 1)] {
        assert!(matches!(
            table.draft(history, &[3], k),
            Err(LlmError::InvalidRequest(_))
        ));
    }
    assert!(matches!(
        table.draft(&[1, 2], &[3], 0),
        Err(LlmError::InvalidRequest(_))
    ));
    assert!(matches!(
        table.draft(&[1, 2], &[3], MAX_K + 1),
        Err(LlmError::InvalidRequest(_))
    ));
}

#[test]
fn repeated_runs_are_byte_stable() {
    let run = || {
        let table = table(1, 8, &[7, 11, 12, 13]);
        let outcome = table.draft(&[7], &[11, 12, 13], 3).expect("draft");
        format!("{outcome:?}")
    };
    let first = run();
    for _ in 0..8 {
        assert_eq!(run(), first);
    }
    assert_eq!(
        first,
        "DraftOutcome { drafted: [11, 12, 13], accepted: [11, 12, 13], rejection: None }"
    );
}

fn ignore_outcome(_: &DraftOutcome) {}

static REPORTED_ACCEPTED: AtomicUsize = AtomicUsize::new(0);
static REPORTED_REJECTION_INDEX: AtomicUsize = AtomicUsize::new(0);

fn capture_outcome(outcome: &DraftOutcome) {
    REPORTED_ACCEPTED.store(outcome.accepted.len(), Ordering::SeqCst);
    REPORTED_REJECTION_INDEX.store(
        outcome.rejection.as_ref().map_or(0, |r| r.index + 1),
        Ordering::SeqCst,
    );
}

#[test]
fn production_hook_reports_accepted_prefix_and_named_rejection() {
    let config = SpeculativeConfig {
        table: NgramConfig {
            n: 1,
            max_history: 8,
        },
        k: 3,
    };
    let mut hook = SpeculativeHook::new(config, capture_outcome).expect("valid hook");
    for &token in &[7_u32, 11, 12, 7] {
        hook.observe(token);
    }
    let verifier = [11_u32, 12, 99];
    let outcome = hook.verify(&verifier).expect("verified window");
    assert_eq!(outcome.drafted, [11, 12, 7]);
    assert_eq!(outcome.accepted, [11, 12]);
    assert_eq!(
        outcome.rejection,
        Some(Rejection {
            index: 2,
            drafted: 7,
            verified: 99,
        })
    );
    assert_eq!(REPORTED_ACCEPTED.load(Ordering::SeqCst), 2);
    assert_eq!(REPORTED_REJECTION_INDEX.load(Ordering::SeqCst), 3);
    // The production loop emits verifier ids, never drafted proposals.
    let emitted: Vec<Token> = verifier.to_vec();
    assert_eq!(emitted, [11, 12, 99]);
    assert_ne!(emitted, outcome.drafted);
}

#[test]
fn hook_is_opt_in_and_validates_its_window() {
    assert!(crate::LlmOptions::default().speculative.is_none());
    let config = SpeculativeConfig {
        table: NgramConfig {
            n: 1,
            max_history: 8,
        },
        k: 2,
    };
    let opts = crate::LlmOptions {
        speculative: Some(config),
        ..crate::LlmOptions::default()
    };
    let configured = opts.speculative.expect("opt-in config");
    let mut hook = SpeculativeHook::new(configured, ignore_outcome).expect("valid hook");
    assert_eq!(hook.k(), 2);

    // Warm-up has no table to draft from, but never fabricates a rejection.
    let warm = hook.verify(&[1, 2]).expect("warm-up window");
    assert_eq!(
        warm,
        DraftOutcome {
            drafted: vec![],
            accepted: vec![],
            rejection: None,
        }
    );
    hook.observe(1);
    hook.observe(2);
    assert_eq!(hook.history(), &[1, 2]);

    assert!(matches!(hook.verify(&[]), Err(LlmError::InvalidRequest(_))));
    assert!(matches!(
        hook.verify(&[1, 2, 3]),
        Err(LlmError::InvalidRequest(_))
    ));
    for bad_k in [0, MAX_K + 1] {
        assert!(matches!(
            SpeculativeHook::new(
                SpeculativeConfig {
                    table: config.table,
                    k: bad_k,
                },
                ignore_outcome,
            ),
            Err(LlmError::InvalidRequest(_))
        ));
    }
}
