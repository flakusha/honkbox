//! The gate over the builtin suite with the stub seams, metric math, verdict
//! rules and suite validation.

use std::time::Duration;

use super::suite::{BUILTIN, LabelledQuery, Suite};
use super::{
    EvalGate, EvalReport, EvalStage, Metrics, RERANK_LATENCY_BUDGET_MS, evaluate, gate, ideal,
    validate_suite,
};
use crate::seams::{Embedder, HashEmbedder, Reranker, StubReranker};

fn stub_eval(reranker: Option<&StubReranker>) -> EvalReport {
    let embedder = HashEmbedder::default();
    evaluate(
        &BUILTIN,
        |texts| embedder.embed(texts),
        reranker.map(|reranker| reranker as &dyn Reranker),
        embedder.identity(),
    )
    .unwrap()
}

#[test]
fn the_builtin_suite_is_complete_and_valid() {
    assert_eq!(BUILTIN.name, "honkbox-rag-v1");
    assert_eq!(BUILTIN.documents.len(), 16);
    assert_eq!(BUILTIN.queries.len(), 30);
    let mut ids: Vec<&str> = BUILTIN.queries.iter().map(|query| query.id).collect();
    ids.sort_unstable();
    assert_eq!(ids.len(), 30);
    assert!(validate_suite(&BUILTIN).is_ok());
    let graded: Vec<&str> = BUILTIN
        .queries
        .iter()
        .flat_map(|query| query.grades.iter().map(|(id, _)| *id))
        .collect();
    for document in &BUILTIN.documents {
        assert!(graded.contains(&document.id.as_str()), "{}", document.id);
    }
}

#[test]
fn the_stub_seams_produce_a_deterministic_report() {
    let first = stub_eval(Some(&StubReranker));
    let second = stub_eval(Some(&StubReranker));
    assert_eq!(first.queries, 30);
    assert_eq!(first.suite, "honkbox-rag-v1");
    assert_eq!(first.reranker.as_deref(), Some("stub-rerank"));
    assert_eq!(first.embedding, HashEmbedder::default().identity());
    assert_eq!(first.gate, second.gate);
    assert_eq!(first.gate, gate(first.hybrid, first.rerank));
    for (left, right) in [
        (first.hybrid, second.hybrid),
        (
            first.rerank.expect("rerank"),
            second.rerank.expect("rerank"),
        ),
    ] {
        assert!((left.recall_at_10 - right.recall_at_10).abs() < 1e-9);
        assert!((left.ndcg_at_10 - right.ndcg_at_10).abs() < 1e-9);
    }
    assert!(first.hybrid.mean_latency_ms > 0.0);
}

#[test]
fn hybrid_retrieval_finds_the_graded_documents() {
    // A broken tokenizer, ranker or fuser drops this below the bar.
    assert!(stub_eval(None).hybrid.recall_at_10 >= 0.9);
}

#[test]
fn evidence_applies_only_to_the_configuration_it_judged() {
    let report = stub_eval(Some(&StubReranker));
    let identity = HashEmbedder::default().identity();
    assert_eq!(
        report.applies(Some("stub-rerank"), &identity),
        Some(report.gate)
    );
    assert_eq!(report.applies(None, &identity), Some(report.gate));
    assert_eq!(report.applies(Some("another-reranker"), &identity), None);
    let other = crate::seams::EmbedderIdentity {
        model: "another-embedder".to_owned(),
        backend: "llama-cpp-embed-vulkan".to_owned(),
    };
    assert_eq!(report.applies(Some("stub-rerank"), &other), None);
}

#[test]
fn without_a_reranker_nothing_is_evaluated() {
    let report = stub_eval(None);
    assert_eq!(report.gate, EvalGate::NotEvaluated);
    assert_eq!(report.rerank, None);
    assert_eq!(report.reranker, None);
}

#[test]
fn invalid_suites_are_refused_by_name() {
    let code = |suite: &Suite| {
        evaluate(
            suite,
            |_texts| Ok(Vec::new()),
            None,
            HashEmbedder::default().identity(),
        )
        .unwrap_err()
        .code()
    };
    let labelled =
        |id: &'static str, query: &'static str, grades: &'static [(&'static str, u8)]| {
            LabelledQuery { id, query, grades }
        };
    let suite = |queries: Vec<LabelledQuery>| Suite {
        queries,
        ..BUILTIN.clone()
    };
    let queries = || BUILTIN.queries.clone();
    let problem = "rag_invalid_parameter";

    let mut unknown = queries();
    unknown[0].grades = &[("no-such-document", 3)];
    assert_eq!(code(&suite(unknown)), problem);
    assert_eq!(code(&suite(queries()[..29].to_vec())), problem);
    let mut many = queries();
    many.extend((0..21).map(|_| labelled("extra", "q", &[("rust-ownership", 1)])));
    assert_eq!(code(&suite(many)), "rag_invalid_parameter");
    let mut ungraded = queries();
    ungraded[0].grades = &[("rust-ownership", 0)];
    assert_eq!(code(&suite(ungraded)), problem);
    let mut overgraded = queries();
    overgraded[0].grades = &[("rust-ownership", 4)];
    assert_eq!(code(&suite(overgraded)), problem);
    let mut duplicate = queries();
    duplicate[1].id = duplicate[0].id;
    assert_eq!(code(&suite(duplicate)), problem);
    let mut blank = queries();
    blank[0].query = "  ";
    assert_eq!(code(&suite(blank)), problem);
}

#[test]
fn metrics_match_the_textbook() {
    let mut metrics = Metrics::default();
    let grades = [("a", 3), ("b", 1)];
    metrics.observe(
        &["a".to_owned(), "b".to_owned(), "x".to_owned()],
        &grades,
        Duration::from_millis(4),
    );
    metrics.observe(
        &["x".to_owned(), "a".to_owned()],
        &grades,
        Duration::from_millis(8),
    );
    let stage = metrics.stage();
    let idcg = 3.0 + 1.0 / 3.0f64.log2();
    let first = (3.0 + 1.0 / 3.0f64.log2()) / idcg;
    let second = (3.0 / 3.0f64.log2()) / idcg;
    assert!((stage.recall_at_10 - 0.75).abs() < 1e-12);
    assert!((stage.ndcg_at_10 - f64::midpoint(first, second)).abs() < 1e-12);
    assert!((stage.mean_latency_ms - 6.0).abs() < 1e-9);
    assert_eq!(ideal(&[("a", 1), ("b", 3), ("c", 0)]), [3, 1]);
}

#[test]
fn the_verdict_needs_kept_metrics_an_improvement_and_the_latency_budget() {
    let base = EvalStage {
        recall_at_10: 0.8,
        ndcg_at_10: 0.6,
        mean_latency_ms: 10.0,
    };
    assert_eq!(gate(base, None), EvalGate::NotEvaluated);
    let better = EvalStage {
        recall_at_10: 0.9,
        ndcg_at_10: 0.7,
        mean_latency_ms: 400.0,
    };
    assert_eq!(gate(base, Some(better)), EvalGate::Passed);
    let unchanged = EvalStage {
        mean_latency_ms: 400.0,
        ..base
    };
    assert_eq!(gate(base, Some(unchanged)), EvalGate::Failed);
    let recall_loss = EvalStage {
        recall_at_10: 0.7,
        ndcg_at_10: 0.8,
        mean_latency_ms: 400.0,
    };
    assert_eq!(gate(base, Some(recall_loss)), EvalGate::Failed);
    let at_budget = EvalStage {
        mean_latency_ms: 10.0 + RERANK_LATENCY_BUDGET_MS,
        ..better
    };
    assert_eq!(gate(base, Some(at_budget)), EvalGate::Passed);
    let too_slow = EvalStage {
        mean_latency_ms: 10.0 + RERANK_LATENCY_BUDGET_MS + 1.0,
        ..better
    };
    assert_eq!(gate(base, Some(too_slow)), EvalGate::Failed);
}
