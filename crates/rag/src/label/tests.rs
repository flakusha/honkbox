//! The label is a function of the answer backend and the matching evidence.

use super::{
    LABEL_EVALUATED_FAILED, LABEL_EVALUATED_PASSED, LABEL_STUB, LABEL_UNEVALUATED, evidence_label,
    is_stub,
};
use crate::eval::EvalGate;

#[test]
fn stub_identities_are_recognized_by_prefix() {
    assert!(is_stub("stub-llm"));
    assert!(is_stub("stub-embed"));
    assert!(is_stub("stub-rerank"));
    assert!(!is_stub("llama-cpp-vulkan"));
    assert!(!is_stub(""));
}

#[test]
fn a_stub_answer_is_labelled_stub_whatever_the_evidence() {
    for gate in [None, Some(EvalGate::Passed), Some(EvalGate::Failed)] {
        assert_eq!(evidence_label(true, gate), LABEL_STUB);
    }
}

#[test]
fn a_real_answer_is_labelled_by_the_matching_verdict() {
    assert_eq!(evidence_label(false, None), LABEL_UNEVALUATED);
    assert_eq!(
        evidence_label(false, Some(EvalGate::NotEvaluated)),
        LABEL_UNEVALUATED
    );
    assert_eq!(
        evidence_label(false, Some(EvalGate::Passed)),
        LABEL_EVALUATED_PASSED
    );
    assert_eq!(
        evidence_label(false, Some(EvalGate::Failed)),
        LABEL_EVALUATED_FAILED
    );
}
