//! The labelled local eval gate. A reranker is enabled by default only
//! after it ran the builtin suite with the configured embedder and
//! (a) did not lose recall or `nDCG@10` against plain hybrid retrieval,
//! (b) improved at least one of them, and (c) added at most
//! [`RERANK_LATENCY_BUDGET_MS`] of mean latency per query. The report is the
//! evidence a later query reads; it names the embedder and reranker it
//! judged, so evidence for one configuration never labels another.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::build::{EMBED_BATCH, IndexBuilder};
use crate::error::RagError;
use crate::pipeline::PipelineVersions;
use crate::records::Retrieved;
use crate::seams::{self, EmbedderIdentity, Reranker};
use crate::search::CANDIDATE_POOL;

pub mod suite;

pub use suite::{LabelledQuery, Suite};

/// Fewest labelled queries a gate run accepts (the ticket's 30-50 band).
pub const MIN_EVAL_QUERIES: usize = 30;
/// Most labelled queries a gate run accepts.
pub const MAX_EVAL_QUERIES: usize = 50;
/// Added rerank latency (mean, per query) a passing gate tolerates.
pub const RERANK_LATENCY_BUDGET_MS: f64 = 500.0;
/// Rank cut the metrics are taken at (`recall@k`, `nDCG@10`).
const METRIC_K: usize = 10;
/// Highest relevance grade.
const GRADE_MAX: u8 = 3;
/// Id of the scratch index an eval builds in memory.
const EVAL_INDEX_ID: &str = "eval";

/// Verdict of one eval run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalGate {
    /// No reranker ran: hybrid retrieval was measured alone.
    NotEvaluated,
    /// The reranker ran and lost, or cost more latency than allowed.
    Failed,
    /// The reranker ran and met every condition.
    Passed,
}

/// Mean metrics of one retrieval stage.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalStage {
    /// Share of relevant documents found in the top 10.
    pub recall_at_10: f64,
    /// Normalized discounted cumulative gain of the top 10.
    pub ndcg_at_10: f64,
    /// Mean wall-clock time of one query, in milliseconds.
    pub mean_latency_ms: f64,
}

/// Evidence of one eval run (stored as `<data_dir>/rag/eval.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalReport {
    /// Name of the suite that was run.
    pub suite: String,
    /// Number of labelled queries.
    pub queries: usize,
    /// Embedder the suite ran with.
    pub embedding: EmbedderIdentity,
    /// Plain hybrid retrieval.
    pub hybrid: EvalStage,
    /// Hybrid retrieval plus the reranker (`None` when none ran).
    pub rerank: Option<EvalStage>,
    /// Reranker that ran (`None` when none did).
    pub reranker: Option<String>,
    /// Verdict.
    pub gate: EvalGate,
}

impl EvalReport {
    /// The verdict that applies to a server with `reranker` (its identity,
    /// `None` when it has none) and `embedding`, or `None` when this report
    /// judged another configuration.
    #[must_use]
    pub fn applies(
        &self,
        reranker: Option<&str>,
        embedding: &EmbedderIdentity,
    ) -> Option<EvalGate> {
        let reranker_matches = reranker.is_none_or(|id| self.reranker.as_deref() == Some(id));
        (self.embedding == *embedding && reranker_matches).then_some(self.gate)
    }
}

/// Run the gate: index the suite's documents with `embed`, embed every
/// question, then measure hybrid retrieval with and without `reranker`.
/// The scratch index never touches a data directory.
pub fn evaluate<E>(
    suite: &Suite,
    mut embed: E,
    reranker: Option<&dyn Reranker>,
    embedding: EmbedderIdentity,
) -> Result<EvalReport, RagError>
where
    E: FnMut(&[String]) -> Result<Vec<Vec<f32>>, RagError>,
{
    validate_suite(suite)?;
    let pipeline = PipelineVersions::new(embedding.clone())
        .with_reranker(reranker.map(super::seams::Reranker::identity));
    let mut builder = IndexBuilder::new(EVAL_INDEX_ID, pipeline, suite.documents.clone())?;
    while let Some(texts) = builder.next_batch() {
        builder.push(embed(&texts)?)?;
    }
    let index = builder.finish()?;
    let mut vectors = Vec::new();
    for batch in suite.queries.chunks(EMBED_BATCH) {
        let texts: Vec<String> = batch
            .iter()
            .map(|labelled| labelled.query.to_owned())
            .collect();
        vectors.extend(embed(&texts)?);
    }
    let (vectors, _, _) = seams::normalize_batch(
        vectors,
        suite.queries.len(),
        index.embedding_dim(),
        index.norm(),
    )?;
    let mut hybrid = Metrics::default();
    let mut rerank = Metrics::default();
    for (labelled, vector) in suite.queries.iter().zip(&vectors) {
        let start = Instant::now();
        let hits = index.search(labelled.query, vector, METRIC_K)?;
        hybrid.observe(&ranked_documents(&hits), labelled.grades, start.elapsed());
        if let Some(reranker) = reranker {
            let start = Instant::now();
            let mut candidates = index.search(labelled.query, vector, CANDIDATE_POOL)?;
            let scores = reranker.score(labelled.query, &index.candidate_texts(&candidates))?;
            index.rerank(&mut candidates, &scores)?;
            candidates.truncate(METRIC_K);
            rerank.observe(
                &ranked_documents(&candidates),
                labelled.grades,
                start.elapsed(),
            );
        }
    }
    let report = EvalReport {
        suite: suite.name.to_owned(),
        queries: suite.queries.len(),
        embedding,
        hybrid: hybrid.stage(),
        rerank: reranker.map(|_| rerank.stage()),
        reranker: reranker.map(super::seams::Reranker::identity),
        gate: EvalGate::NotEvaluated,
    };
    Ok(report.with_verdict())
}

impl EvalReport {
    /// The report with its verdict derived from the two stages.
    #[must_use]
    pub fn with_verdict(mut self) -> Self {
        self.gate = gate(self.hybrid, self.rerank);
        self
    }
}

/// The verdict: a reranker passes only when it keeps both metrics, improves
/// at least one, and stays inside the latency budget.
#[must_use]
pub fn gate(hybrid: EvalStage, rerank: Option<EvalStage>) -> EvalGate {
    let Some(rerank) = rerank else {
        return EvalGate::NotEvaluated;
    };
    let recall_kept = rerank.recall_at_10 >= hybrid.recall_at_10;
    let ndcg_kept = rerank.ndcg_at_10 >= hybrid.ndcg_at_10;
    let improved =
        rerank.recall_at_10 > hybrid.recall_at_10 || rerank.ndcg_at_10 > hybrid.ndcg_at_10;
    let affordable = rerank.mean_latency_ms - hybrid.mean_latency_ms <= RERANK_LATENCY_BUDGET_MS;
    if recall_kept && ndcg_kept && improved && affordable {
        EvalGate::Passed
    } else {
        EvalGate::Failed
    }
}

/// Document grades in the ideal order: positive grades, highest first.
fn ideal(grades: &[(&str, u8)]) -> Vec<u8> {
    let mut gains: Vec<u8> = grades
        .iter()
        .map(|(_, grade)| *grade)
        .filter(|grade| *grade > 0)
        .collect();
    gains.sort_unstable_by(|left, right| right.cmp(left));
    gains
}

fn grade_of(grades: &[(&str, u8)], document: &str) -> u8 {
    grades
        .iter()
        .find(|(id, _)| *id == document)
        .map_or(0, |(_, grade)| *grade)
}

fn discount(position: usize) -> f64 {
    f64::from(u32::try_from(position).unwrap_or(u32::MAX) + 2).log2()
}

/// A count as the f64 the metrics compute with (saturating).
fn as_f64(value: usize) -> f64 {
    f64::from(u32::try_from(value).unwrap_or(u32::MAX))
}

/// Document ids of a ranked chunk list, first occurrence only.
fn ranked_documents(hits: &[Retrieved]) -> Vec<String> {
    let mut ranked: Vec<String> = Vec::new();
    for hit in hits {
        if !ranked.contains(&hit.document_id) {
            ranked.push(hit.document_id.clone());
        }
    }
    ranked
}

#[derive(Debug, Default)]
struct Metrics {
    recall: f64,
    ndcg: f64,
    latency_ms: f64,
    queries: usize,
}

impl Metrics {
    fn observe(&mut self, ranked: &[String], grades: &[(&str, u8)], elapsed: Duration) {
        let ideal = ideal(grades);
        let dcg: f64 = ranked
            .iter()
            .take(METRIC_K)
            .enumerate()
            .map(|(position, document)| f64::from(grade_of(grades, document)) / discount(position))
            .sum();
        let idcg: f64 = ideal
            .iter()
            .take(METRIC_K)
            .enumerate()
            .map(|(position, gain)| f64::from(*gain) / discount(position))
            .sum();
        let found = ranked
            .iter()
            .take(METRIC_K)
            .filter(|document| grade_of(grades, document) > 0)
            .count();
        self.recall += as_f64(found) / as_f64(ideal.len());
        self.ndcg += if idcg > 0.0 { dcg / idcg } else { 0.0 };
        self.latency_ms += elapsed.as_secs_f64() * 1000.0;
        self.queries += 1;
    }

    fn stage(&self) -> EvalStage {
        let queries = as_f64(self.queries.max(1));
        EvalStage {
            recall_at_10: self.recall / queries,
            ndcg_at_10: self.ndcg / queries,
            mean_latency_ms: self.latency_ms / queries,
        }
    }
}

/// A suite is usable only with 30-50 distinct, non-blank questions whose
/// grades name known documents with grades in `1..=3`.
fn validate_suite(suite: &Suite) -> Result<(), RagError> {
    let count = suite.queries.len();
    if !(MIN_EVAL_QUERIES..=MAX_EVAL_QUERIES).contains(&count) {
        return Err(RagError::InvalidParameter(format!(
            "eval suite {:?} has {count} queries; the gate needs {MIN_EVAL_QUERIES}..={MAX_EVAL_QUERIES}",
            suite.name
        )));
    }
    let known: HashSet<&str> = suite
        .documents
        .iter()
        .map(|document| document.id.as_str())
        .collect();
    let mut ids = HashSet::new();
    for labelled in &suite.queries {
        let problem = if !ids.insert(labelled.id) {
            Some(format!("duplicate query id {:?}", labelled.id))
        } else if labelled.query.trim().is_empty() {
            Some(format!("query {:?} is blank", labelled.id))
        } else {
            bad_grades(labelled, &known)
        };
        if let Some(problem) = problem {
            return Err(RagError::InvalidParameter(format!(
                "eval suite {:?}: {problem}",
                suite.name
            )));
        }
    }
    Ok(())
}

fn bad_grades(labelled: &LabelledQuery, known: &HashSet<&str>) -> Option<String> {
    if labelled.grades.is_empty() {
        return Some(format!("query {:?} grades no document", labelled.id));
    }
    for &(document, grade) in labelled.grades {
        if !known.contains(document) {
            return Some(format!(
                "query {:?} grades unknown document {document:?}",
                labelled.id
            ));
        }
        if grade == 0 || grade > GRADE_MAX {
            return Some(format!(
                "query {:?} grades {document:?} {grade}; use 1..={GRADE_MAX}",
                labelled.id
            ));
        }
    }
    None
}

#[cfg(test)]
mod tests;
