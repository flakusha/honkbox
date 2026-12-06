//! The honest label every answer carries: `stub` when a stub backend
//! answered, `unevaluated` until a matching eval passed, and the verdict
//! otherwise.

use crate::eval::EvalGate;

/// A stub model answered: the text is a placeholder, not model output.
pub const LABEL_STUB: &str = "stub";
/// No eval evidence matches the configured embedder and reranker.
pub const LABEL_UNEVALUATED: &str = "unevaluated";
/// The matching reranker passed the labelled local eval gate.
pub const LABEL_EVALUATED_PASSED: &str = "evaluated:passed";
/// The matching reranker ran the labelled local eval and failed it.
pub const LABEL_EVALUATED_FAILED: &str = "evaluated:failed";

/// Every stub backend identity starts with this prefix.
pub const STUB_PREFIX: &str = "stub-";

/// Whether `identity` (a backend or reranker id) names a stub.
#[must_use]
pub fn is_stub(identity: &str) -> bool {
    identity.starts_with(STUB_PREFIX)
}

/// The label for an answer: `stub` whenever a stub backend produced it,
/// whatever any eval says; otherwise the eval verdict that matches the
/// configured reranker and embedder, or `unevaluated` when none does.
#[must_use]
pub fn evidence_label(stub: bool, gate: Option<EvalGate>) -> &'static str {
    if stub {
        LABEL_STUB
    } else {
        match gate {
            Some(EvalGate::Passed) => LABEL_EVALUATED_PASSED,
            Some(EvalGate::Failed) => LABEL_EVALUATED_FAILED,
            Some(EvalGate::NotEvaluated) | None => LABEL_UNEVALUATED,
        }
    }
}

#[cfg(test)]
mod tests;
