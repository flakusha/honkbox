//! Retrieval → rerank → cited context over the stub seams, plus request
//! validation, rerank resolution and labels.

use super::{
    Citation, Context, ContextBudget, MAX_ANSWER_TOKENS, MAX_QUERY_CHARS, TOP_K_MAX, finalize,
    prepare, resolve_rerank, validate_limits, validate_query,
};
use crate::build::IndexBuilder;
use crate::chunk::Document;
use crate::eval::EvalGate;
use crate::index::Index;
use crate::label::{LABEL_EVALUATED_FAILED, LABEL_EVALUATED_PASSED, LABEL_STUB, LABEL_UNEVALUATED};
use crate::pipeline::PipelineVersions;
use crate::prompts::{Answer, DEFAULT_BUDGET, Passage, SYSTEM_PROMPT, passage_block};
use crate::records::Retrieved;
use crate::seams::{Answerer, Embedder, HashEmbedder, Reranker, StubAnswerer, StubReranker};
use crate::search::CANDIDATE_POOL;

fn index() -> Index {
    let documents = vec![
        Document {
            id: "rust".to_owned(),
            source: "mem://rust".to_owned(),
            text: "Ownership moves a value into a function. The borrow checker rejects \
                   any later use of a moved value."
                .to_owned(),
        },
        Document {
            id: "salvo".to_owned(),
            source: "mem://salvo".to_owned(),
            text: "Salvo routes a request to a handler. Middleware wraps a router and \
                   runs for every route under it."
                .to_owned(),
        },
        Document {
            id: "vulkan".to_owned(),
            source: "mem://vulkan".to_owned(),
            text: "Vulkan executes work by submitting command buffers to a queue. \
                   Every queue belongs to a queue family."
                .to_owned(),
        },
    ];
    let embedder = HashEmbedder::default();
    let pipeline = PipelineVersions::new(embedder.identity());
    let mut builder = IndexBuilder::new("notes", pipeline, documents).unwrap();
    while let Some(batch) = builder.next_batch() {
        builder.push(embedder.embed(&batch).unwrap()).unwrap();
    }
    builder.finish().unwrap()
}

fn hits(index: &Index, query: &str) -> Vec<Retrieved> {
    let embedder = HashEmbedder::default();
    let mut vector = embedder.embed(&[query.to_owned()]).unwrap().remove(0);
    index.normalize_query(&mut vector).unwrap();
    index.search(query, &vector, CANDIDATE_POOL).unwrap()
}

fn retrieve(
    index: &Index,
    query: &str,
    reranked: bool,
    top_k: usize,
    budget: ContextBudget,
) -> Context {
    let hits = hits(index, query);
    let scores = reranked.then(|| {
        StubReranker
            .score(query, &index.candidate_texts(&hits))
            .unwrap()
    });
    prepare(index, query, hits, scores.as_deref(), top_k, 64, budget).unwrap()
}

fn chunk_text(index: &Index, citation: &Citation) -> String {
    index
        .chunks()
        .iter()
        .find(|stored| stored.chunk.id == citation.chunk_id)
        .unwrap()
        .chunk
        .text
        .clone()
}

#[test]
fn the_answer_carries_chunk_citations_and_the_stub_label() {
    let index = index();
    let context = retrieve(
        &index,
        "borrow checker moved value",
        true,
        5,
        DEFAULT_BUDGET,
    );
    assert!(context.reranked);
    assert_eq!(context.citations.len(), 2);
    let first = &context.citations[0];
    assert_eq!(first.rank, 1);
    assert_eq!(first.chunk_id, "rust#0");
    assert_eq!(first.document_id, "rust");
    assert_eq!(first.source, "mem://rust");
    assert_eq!(first.ordinal, 0);
    assert!(
        context
            .citations
            .iter()
            .all(|citation| citation.in_context && citation.excluded_reason.is_none())
    );
    let prompt = context.prompt.clone();
    let answer = StubAnswerer.answer(&prompt).unwrap();
    let outcome = finalize(context, None, Some(answer));
    assert_eq!(outcome.label, LABEL_STUB);
    assert_eq!(outcome.cited, [1, 2]);
    assert_eq!(outcome.answer.unwrap().backend, "stub-answer");
    assert_eq!(outcome.citations[0].chunk_id, "rust#0");
    assert!(outcome.reranked);
}

#[test]
fn the_prompt_carries_every_cited_chunk_as_data() {
    let index = index();
    let context = retrieve(
        &index,
        "queue family command buffers",
        false,
        5,
        DEFAULT_BUDGET,
    );
    assert_eq!(context.citations[0].document_id, "vulkan");
    assert_eq!(context.prompt.system, SYSTEM_PROMPT);
    assert_eq!(
        usize::try_from(context.prompt.passages).unwrap(),
        context.citations.len()
    );
    for citation in &context.citations {
        let text = chunk_text(&index, citation);
        assert!(
            context
                .prompt
                .user
                .contains(&format!("[{}] {}\n", citation.rank, citation.chunk_id))
        );
        assert!(context.prompt.user.contains(&text));
        assert_eq!(
            citation.char_end - citation.char_start,
            text.chars().count()
        );
    }
}

#[test]
fn reranker_scores_reorder_citations_and_replace_their_scores() {
    let index = index();
    let hits = hits(&index, "handler middleware router");
    let scores: Vec<f32> = hits
        .iter()
        .map(|hit| if hit.document_id == "salvo" { 1.0 } else { 0.0 })
        .collect();
    let context = prepare(
        &index,
        "handler middleware router",
        hits,
        Some(&scores),
        5,
        8,
        DEFAULT_BUDGET,
    )
    .unwrap();
    assert_eq!(context.citations[0].document_id, "salvo");
    assert!((context.citations[0].score - 1.0).abs() < 1e-9);
    let scores: Vec<f32> = context
        .citations
        .iter()
        .map(|citation| citation.score)
        .collect();
    assert!(scores.windows(2).all(|pair| pair[0] >= pair[1]));
}

#[test]
fn top_k_bounds_the_citations() {
    let context = retrieve(&index(), "borrow checker", false, 1, DEFAULT_BUDGET);
    assert_eq!(context.citations.len(), 1);
    assert!(!context.reranked);
}

#[test]
fn chunks_left_out_of_the_prompt_keep_their_identity_and_name_the_reason() {
    let index = index();
    let query = "borrow checker routes command buffers";
    let full = retrieve(&index, query, false, 5, DEFAULT_BUDGET);
    let nonce = crate::prompts::passage_nonce(index.id(), query, &full.citations[0].chunk_id);
    let first = passage_block(
        &Passage {
            number: 1,
            chunk_id: &full.citations[0].chunk_id,
            text: &chunk_text(&index, &full.citations[0]),
        },
        &nonce,
    )
    .chars()
    .count();
    let budget = ContextBudget {
        max_context_chars: first,
        max_prompt_chars: 16_000,
    };
    let context = retrieve(&index, query, false, 5, budget);
    assert!(context.citations.len() >= 2);
    assert_eq!(context.prompt.passages, 1);
    let (inside, outside) = (&context.citations[0], &context.citations[1]);
    assert!(inside.in_context);
    assert!(!outside.in_context);
    assert_eq!(outside.excluded_reason, Some("context_budget_exceeded"));
    assert_eq!(outside.chunk_id, full.citations[1].chunk_id);
    assert!(!context.prompt.user.contains(&outside.chunk_id));
}

#[test]
fn bad_requests_are_named_before_any_model_runs() {
    let code = |result: Result<(), crate::error::RagError>| result.unwrap_err().code();
    assert_eq!(code(validate_query("  \n\t")), "rag_invalid_query");
    assert_eq!(
        code(validate_query(&"q".repeat(MAX_QUERY_CHARS + 1))),
        "rag_invalid_query"
    );
    assert_eq!(validate_query(&"q".repeat(MAX_QUERY_CHARS)).unwrap(), ());
    assert_eq!(code(validate_limits(0, 8)), "rag_invalid_parameter");
    assert_eq!(
        code(validate_limits(TOP_K_MAX + 1, 8)),
        "rag_invalid_parameter"
    );
    assert_eq!(code(validate_limits(5, 0)), "rag_invalid_parameter");
    assert_eq!(
        code(validate_limits(5, MAX_ANSWER_TOKENS + 1)),
        "rag_invalid_parameter"
    );
    assert_eq!(validate_limits(TOP_K_MAX, MAX_ANSWER_TOKENS).unwrap(), ());
}

#[test]
fn rerank_is_resolved_from_the_request_the_evidence_and_the_reranker() {
    let stub = StubReranker;
    let passed = Some(EvalGate::Passed);
    let failed = Some(EvalGate::Failed);
    let unverified = Some(EvalGate::NotEvaluated);
    let resolved = |requested, gate, reranker| resolve_rerank(requested, gate, reranker).unwrap();
    assert!(resolved(None, passed, Some(&stub)));
    assert!(!resolved(None, failed, Some(&stub)));
    assert!(!resolved(None, unverified, Some(&stub)));
    assert!(!resolved(None, None, Some(&stub)));
    assert!(!resolved(Some(false), passed, Some(&stub)));
    assert!(resolved(Some(true), failed, Some(&stub)));
    assert!(!resolved(Some(false), passed, None));
    assert!(!resolved(None, passed, None));
    let error = resolve_rerank(Some(true), passed, None).unwrap_err();
    assert_eq!(error.code(), "rag_rerank_unavailable");
}

#[test]
fn a_real_answer_is_labelled_by_the_matching_evidence() {
    let index = index();
    let context = retrieve(&index, "borrow checker", false, 5, DEFAULT_BUDGET);
    let real = Answer {
        text: "Ownership moves the value [1], so later use is rejected.".to_owned(),
        backend: "llama-cpp-vulkan".to_owned(),
        tokens: 12,
    };
    let passed = finalize(context.clone(), Some(EvalGate::Passed), Some(real.clone()));
    assert_eq!(passed.label, LABEL_EVALUATED_PASSED);
    assert_eq!(passed.cited, [1]);
    let unverified = finalize(context, None, Some(real));
    assert_eq!(unverified.label, LABEL_UNEVALUATED);
    let unanswered = finalize(
        retrieve(&index, "queue", false, 5, DEFAULT_BUDGET),
        Some(EvalGate::Failed),
        None,
    );
    assert!(unanswered.answer.is_none());
    assert_eq!(unanswered.cited.len(), 0);
    assert_eq!(unanswered.label, LABEL_EVALUATED_FAILED);
}
