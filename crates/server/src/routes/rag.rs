//! `/v1/rag`: local retrieval-augmented generation over versioned indexes.
//!
//! The handlers drive [`honkbox_rag`]'s deterministic seams (hash embedder,
//! stub reranker and stub answerer) end to end. Answers carry the rag crate's
//! honesty label, so `stub` output is never presented as model output. The
//! index lives under `<data_dir>/rag/<id>/` and is written atomically.

use honkbox_api_types::{
    RagAnswer, RagCitation, RagEmbeddingIdentity, RagEvalGate, RagEvalReport, RagEvalRequest,
    RagEvalStage, RagIndexStatus, RagIngestRequest, RagIngestResponse, RagQueryRequest,
    RagQueryResponse,
};
use honkbox_rag::RagError;
use honkbox_rag::build::IndexBuilder;
use honkbox_rag::chunk::Document;
use honkbox_rag::engine;
use honkbox_rag::eval::{self, EvalGate, EvalReport};
use honkbox_rag::pipeline::PipelineVersions;
use honkbox_rag::prompts::DEFAULT_BUDGET;
use honkbox_rag::seams::{Answerer, Embedder, HashEmbedder, Reranker, StubAnswerer, StubReranker};
use honkbox_rag::search::CANDIDATE_POOL;
use honkbox_rag::store::{IndexStore, validate_id};
use salvo::http::StatusCode;
use salvo::prelude::Response;

use super::AppConfig;
use super::openai_constraints::{json_response, openai_error_response};

/// The local seams: no model download, no GPU lease, deterministic output.
fn embedder() -> HashEmbedder {
    HashEmbedder::default()
}

fn identity_dto(identity: &honkbox_rag::seams::EmbedderIdentity) -> RagEmbeddingIdentity {
    RagEmbeddingIdentity {
        model: identity.model.clone(),
        backend: identity.backend.clone(),
    }
}

/// Named error code + stable status for every rag failure.
fn error_response(error: &RagError) -> Response {
    let status = match error {
        RagError::InvalidIndexId(_)
        | RagError::InvalidDocument(_)
        | RagError::DuplicateDocument(_)
        | RagError::IngestTooLarge(_)
        | RagError::InvalidQuery(_)
        | RagError::InvalidParameter(_)
        | RagError::EmbeddingCountMismatch { .. }
        | RagError::EmbeddingDimensionMismatch { .. }
        | RagError::EmbeddingInvalid { .. }
        | RagError::RerankUnavailable(_) => StatusCode::BAD_REQUEST,
        RagError::IndexNotFound(_) => StatusCode::NOT_FOUND,
        RagError::IndexExists(_)
        | RagError::EmbeddingMismatch(_)
        | RagError::UnsupportedVersion(_) => StatusCode::CONFLICT,
        RagError::Cancelled => StatusCode::SERVICE_UNAVAILABLE,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    };
    let code = error.code();
    openai_error_response(status, error.detail(), Some(code))
}

fn bad_json(error: &serde_json::Error) -> Response {
    openai_error_response(
        StatusCode::BAD_REQUEST,
        format!("invalid JSON body: {error}"),
        Some("invalid_json_body"),
    )
}

fn no_data_dir() -> Response {
    openai_error_response(
        StatusCode::SERVICE_UNAVAILABLE,
        "no data dir configured: set --data-dir or HONKBOX_DATA_DIR".to_owned(),
        Some("rag_no_data_dir"),
    )
}

fn stage_dto(stage: &honkbox_rag::eval::EvalStage) -> RagEvalStage {
    RagEvalStage {
        recall_at_10: stage.recall_at_10,
        ndcg_at_10: stage.ndcg_at_10,
        mean_latency_ms: stage.mean_latency_ms,
    }
}

fn gate_dto(gate: EvalGate) -> RagEvalGate {
    match gate {
        EvalGate::NotEvaluated => RagEvalGate::NotEvaluated,
        EvalGate::Failed => RagEvalGate::Failed,
        EvalGate::Passed => RagEvalGate::Passed,
    }
}

fn report_dto(report: &EvalReport) -> RagEvalReport {
    RagEvalReport {
        suite: report.suite.clone(),
        queries: report.queries,
        embedding: identity_dto(&report.embedding),
        hybrid: stage_dto(&report.hybrid),
        rerank: report.rerank.as_ref().map(stage_dto),
        reranker: report.reranker.clone(),
        gate: gate_dto(report.gate),
    }
}

/// `POST /v1/rag/ingest`: chunk, embed in bounded batches and save a new
/// versioned index. An existing id is refused unless it is deleted first.
#[utoipa::path(
    post,
    path = "/v1/rag/ingest",
    request_body = RagIngestRequest,
    responses((status = 200, description = "Indexed document version", body = RagIngestResponse))
)]
pub(crate) fn post_ingest(config: &AppConfig, body: &[u8]) -> Response {
    let request: RagIngestRequest = match serde_json::from_slice(body) {
        Ok(request) => request,
        Err(error) => return bad_json(&error),
    };
    let Some(data_dir) = config.data_dir.as_deref() else {
        return no_data_dir();
    };
    if let Err(error) = validate_id(&request.index) {
        return error_response(&error);
    }
    let embedder = embedder();
    let identity = embedder.identity();
    let documents: Vec<Document> = request
        .documents
        .iter()
        .map(|document| Document {
            id: document.id.clone(),
            source: document.source.clone(),
            text: document.text.clone(),
        })
        .collect();
    let count = documents.len();
    let mut builder = match IndexBuilder::new(
        &request.index,
        PipelineVersions::new(identity.clone()),
        documents,
    ) {
        Ok(builder) => builder,
        Err(error) => return error_response(&error),
    };
    while let Some(texts) = builder.next_batch() {
        let vectors = match embedder.embed(&texts) {
            Ok(vectors) => vectors,
            Err(error) => return error_response(&error),
        };
        if let Err(error) = builder.push(vectors) {
            return error_response(&error);
        }
    }
    let index = match builder.finish() {
        Ok(index) => index,
        Err(error) => return error_response(&error),
    };
    let chunks = index.chunk_count();
    if let Err(error) = IndexStore::new(data_dir).save(&index, false) {
        return error_response(&error);
    }
    json_response(
        StatusCode::OK,
        RagIngestResponse {
            index: request.index,
            documents: count,
            chunks,
            embedding: identity_dto(&identity),
        },
    )
}

/// `POST /v1/rag/query`: hybrid retrieval, optional rerank, bounded prompt,
/// cited answer and the honesty label the answer deserves.
#[utoipa::path(
    post,
    path = "/v1/rag/query",
    request_body = RagQueryRequest,
    responses((status = 200, description = "Cited answer", body = RagQueryResponse))
)]
pub(crate) fn post_query(config: &AppConfig, body: &[u8]) -> Response {
    let request: RagQueryRequest = match serde_json::from_slice(body) {
        Ok(request) => request,
        Err(error) => return bad_json(&error),
    };
    let Some(data_dir) = config.data_dir.as_deref() else {
        return no_data_dir();
    };
    if let Err(error) = engine::validate_query(&request.query) {
        return error_response(&error);
    }
    let top_k = request.top_k.unwrap_or(engine::TOP_K_DEFAULT);
    let max_tokens = request.max_tokens.unwrap_or(engine::DEFAULT_ANSWER_TOKENS);
    if let Err(error) = engine::validate_limits(top_k, max_tokens) {
        return error_response(&error);
    }
    let store = IndexStore::new(data_dir);
    let index = match store.load(&request.index) {
        Ok(index) => index,
        Err(error) => return error_response(&error),
    };
    let embedder = embedder();
    let identity = embedder.identity();
    if let Err(error) = index.pipeline().matches_embedding(&identity) {
        return error_response(&error);
    }
    let reranker = StubReranker;
    let reranker_identity = reranker.identity();
    let gate = match store.evidence() {
        Ok(report) => {
            report.and_then(|report| report.applies(Some(reranker_identity.as_str()), &identity))
        }
        Err(error) => return error_response(&error),
    };
    let rerank_decision =
        match engine::resolve_rerank(request.rerank, gate, Some(&reranker as &dyn Reranker)) {
            Ok(decision) => decision,
            Err(error) => return error_response(&error),
        };
    let vectors = match embedder.embed(std::slice::from_ref(&request.query)) {
        Ok(vectors) => vectors,
        Err(error) => return error_response(&error),
    };
    if vectors.len() != 1 {
        return error_response(&RagError::EmbeddingCountMismatch {
            expected: 1,
            got: vectors.len(),
        });
    }
    let mut vector = vectors.into_iter().next().unwrap_or_default();
    if let Err(error) = index.normalize_query(&mut vector) {
        return error_response(&error);
    }
    let candidates = match index.search(&request.query, &vector, CANDIDATE_POOL) {
        Ok(candidates) => candidates,
        Err(error) => return error_response(&error),
    };
    let scores = if rerank_decision {
        match reranker.score(&request.query, &index.candidate_texts(&candidates)) {
            Ok(scores) => Some(scores),
            Err(error) => return error_response(&error),
        }
    } else {
        None
    };
    let context = match engine::prepare(
        &index,
        &request.query,
        candidates,
        scores.as_deref(),
        top_k,
        max_tokens,
        DEFAULT_BUDGET,
    ) {
        Ok(context) => context,
        Err(error) => return error_response(&error),
    };
    let answer = match StubAnswerer.answer(&context.prompt) {
        Ok(answer) => answer,
        Err(error) => return error_response(&error),
    };
    let outcome = engine::finalize(context, gate, Some(answer));
    query_response(request, outcome, &identity)
}

fn query_response(
    request: RagQueryRequest,
    outcome: engine::QueryOutcome,
    identity: &honkbox_rag::seams::EmbedderIdentity,
) -> Response {
    let answer = outcome.answer.map(|answer| RagAnswer {
        text: answer.text,
        backend: answer.backend,
        tokens: answer.tokens,
    });
    let citations = outcome
        .citations
        .into_iter()
        .map(|citation| RagCitation {
            rank: citation.rank,
            chunk_id: citation.chunk_id,
            document_id: citation.document_id,
            source: citation.source,
            ordinal: citation.ordinal,
            char_start: citation.char_start,
            char_end: citation.char_end,
            score: citation.score,
            in_context: citation.in_context,
            excluded_reason: citation.excluded_reason.map(str::to_owned),
        })
        .collect();
    json_response(
        StatusCode::OK,
        RagQueryResponse {
            index: request.index,
            query: request.query,
            citations,
            answer,
            cited: outcome.cited,
            label: outcome.label.to_owned(),
            reranked: outcome.reranked,
            embedding: identity_dto(identity),
        },
    )
}

/// `POST /v1/rag/eval`: run the labelled 30-query gate and store its evidence.
#[utoipa::path(
    post,
    path = "/v1/rag/eval",
    request_body = RagEvalRequest,
    responses((status = 200, description = "Evaluation evidence", body = RagEvalReport))
)]
pub(crate) fn post_eval(config: &AppConfig, body: &[u8]) -> Response {
    let request: RagEvalRequest = match serde_json::from_slice(body) {
        Ok(request) => request,
        Err(error) => return bad_json(&error),
    };
    let Some(data_dir) = config.data_dir.as_deref() else {
        return no_data_dir();
    };
    let embedder = embedder();
    let stub = StubReranker;
    let reranker: Option<&dyn Reranker> = if request.rerank { Some(&stub) } else { None };
    let report = match eval::evaluate(
        &eval::suite::BUILTIN,
        |texts| embedder.embed(texts),
        reranker,
        embedder.identity(),
    ) {
        Ok(report) => report,
        Err(error) => return error_response(&error),
    };
    if let Err(error) = IndexStore::new(data_dir).save_evidence(&report) {
        return error_response(&error);
    }
    json_response(StatusCode::OK, report_dto(&report))
}

/// `GET /v1/rag/indexes/{id}`: the stored version and pipeline identity.
#[utoipa::path(
    get,
    path = "/v1/rag/indexes/{id}",
    params(("id" = String, Path, description = "Index id")),
    responses((status = 200, description = "Stored index status", body = RagIndexStatus))
)]
pub(crate) async fn get_index(config: &AppConfig, id: String) -> Response {
    let Some(data_dir) = config.data_dir.as_deref().map(std::path::Path::to_path_buf) else {
        return no_data_dir();
    };
    // `load` reads the whole index from disk: blocking work, so it runs on
    // the blocking pool like the sibling ingest/query/eval handlers.
    let loaded = tokio::task::spawn_blocking(move || {
        IndexStore::new(&data_dir).load(&id).map(|index| {
            let pipeline = index.pipeline();
            RagIndexStatus {
                index: id,
                format_version: honkbox_rag::records::INDEX_FORMAT_VERSION,
                parser: pipeline.parser.clone(),
                chunker: pipeline.chunker.clone(),
                embedding: identity_dto(&pipeline.embedding),
                reranker: pipeline.reranker.clone(),
                documents: index.documents().len(),
                chunks: index.chunk_count(),
            }
        })
    })
    .await;
    let status = match loaded {
        Ok(Ok(status)) => status,
        Ok(Err(error)) => return error_response(&error),
        Err(error) => return error_response(&RagError::Io(error.to_string())),
    };
    json_response(StatusCode::OK, status)
}
