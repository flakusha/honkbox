#![allow(dead_code, clippy::cast_lossless, clippy::needless_borrow)]
//! Offline perplexity / KLD scoreboard over dumped-logits JSONL fixtures.
//!
//! No model load, no GPU, no network: the default `honkbox perplexity` path
//! reads one JSONL fixture (one object per line: `step`, `correct` token id,
//! `base` and `candidate` `[[id, logit], ...]` lists over the SAME token
//! ids) and emits the full upstream stat set (mean PPL ± σ, KLD ± σ, ΔPPL,
//! mean/RMS Δp, same-top-p) as one JSONL scoreboard row. Rows accumulate in
//! a scoreboard file; the LLaMA-3-8B table in the upstream perplexity README
//! is the column pattern.
//!
//! KLD storage note: the fp16 base logit dumps this replaces at scale run
//! 11–37 GiB for LLaMA-2/3 sizes (llama.cpp `--kl-divergence-base`); only
//! tiny fixtures belong in CI. The live path (real dumps through `honkbox
//! logits`) is an opt-in `#[ignore]` test, never a CI gate.
//!
//! Flag vocabulary (mirrored from `tools/perplexity`, `tools/imatrix` and
//! `tools/quantize` READMEs; any future honkbox quant pipeline reuses these
//! verbatim): `--kl-divergence`, `--kl-divergence-base`, `--show-statistics`,
//! `--no-ppl`, `--output-frequency`, `--save-frequency`, `--in-file`,
//! `--nextn`, `--process-output`, `--allow-requantize` (with its quality-loss
//! warning), `--leave-output-tensor`, `--pure`, `--tensor-type`,
//! `--keep-split`, `--override-kv`. `--process-output` stays unmirrored in
//! the wrapper: its toggle semantics are unknown upstream.

use std::collections::BTreeSet;
use std::io::Write;
use std::path::{Path, PathBuf};

/// One fixture line: the step index, the true next token, and both logit
/// lists over the same token ids.
#[derive(Debug, serde::Deserialize)]
struct FixtureStep {
    step: u64,
    correct: u32,
    base: Vec<(u32, f64)>,
    candidate: Vec<(u32, f64)>,
}

/// Per-step scored values feeding the scoreboard aggregates.
#[derive(Debug)]
struct ScoredStep {
    ppl: f64,
    ppl_base: f64,
    kld: f64,
    delta_p: f64,
    top_same: bool,
}

/// Parse + score every fixture line. Errors name the line (`1`-based) so a
/// big fixture points at its bad row, never at a silent skip.
fn score_fixture_text(text: &str) -> Result<Vec<ScoredStep>, String> {
    let mut steps = Vec::new();
    let mut lines = 0;
    for (index, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        lines += 1;
        let step: FixtureStep = serde_json::from_str(line)
            .map_err(|err| format!("perplexity_bad_line:{}: {err}", index + 1))?;
        steps.push(score_step(&step).map_err(|err| format!("line {}: {err}", index + 1))?);
    }
    if lines == 0 {
        return Err("perplexity_empty_fixture: no fixture lines".to_owned());
    }
    Ok(steps)
}

/// Log-softmax over `(id, logit)` pairs, order preserved.
///
/// Subtracting the max logit before the log-sum-exp keeps the log
/// partition finite, and each returned log probability stays finite even
/// when its probability underflows to `0.0`.
fn log_softmax(logits: &[(u32, f64)]) -> Vec<(u32, f64)> {
    let max = logits
        .iter()
        .map(|(_, logit)| *logit)
        .fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = logits.iter().map(|(_, logit)| (logit - max).exp()).sum();
    let log_total = max + total.ln();
    logits
        .iter()
        .map(|(id, logit)| (*id, logit - log_total))
        .collect()
}

/// Argmax token id over `(id, score)` pairs; ties break to the lower id
/// (the `honkbox logits` convention), so the pick is deterministic on any
/// fixture. Scores are compared in log space (logits/log-probabilities).
fn argmax(scores: &[(u32, f64)]) -> u32 {
    let mut best: Option<(u32, f64)> = None;
    for (id, score) in scores {
        // Strictly better wins; a smaller id wins ties without float `==`.
        let replace = match best {
            None => true,
            Some((best_id, best_score)) => {
                *score > best_score || (*id < best_id && *score >= best_score)
            }
        };
        if replace {
            best = Some((*id, *score));
        }
    }
    best.map_or(0, |(id, _)| id)
}

/// Validate unique ids and finite logits, then return log-probabilities in
/// the same order.
fn distribution(logits: &[(u32, f64)], side: &str) -> Result<Vec<(u32, f64)>, String> {
    let ids: BTreeSet<u32> = logits.iter().map(|(id, _)| *id).collect();
    if ids.len() != logits.len() {
        return Err(format!("perplexity_duplicate_ids in {side} logits"));
    }
    for (_, logit) in logits {
        if !logit.is_finite() {
            return Err(format!("perplexity_non_finite_logit in {side} logits"));
        }
    }
    Ok(log_softmax(logits))
}

/// Score one fixture step: candidate/base PPL, KLD(P‖Q), Δp on the correct
/// token, and whether both distributions agree on top-1.
///
/// Everything is computed from log-probabilities (`log_softmax` with the
/// max-logit shift) and reported probabilities are `exp(log p)`, so a
/// logit far below the max whose probability underflows to `0.0` still
/// has a finite `log p`. Consequently:
/// - `ppl` / `ppl_base` are `1.0 / p`, so an underflowed correct-token
///   probability reports `inf` (the honest limit) and never `NaN`.
/// - `kld` sums `p * (log p - log q)`; a term whose `p` is numerically
///   zero contributes exactly `0.0`. Same-support inputs are enforced by
///   the check above, so `log q` is defined for every term with `p > 0`.
///   `kld` is finite for finite same-support fixtures whose
///   log-probability differences stay representable; the sum is not
///   clamped and can reach `+inf` for logits near `f64::MAX`.
/// - `delta_p` is `p_candidate - p_base`, always in `[-1, 1]`.
/// - `top_same` compares argmax in log space (over the finite logits)
///   using the existing lower-id tie break.
fn score_step(step: &FixtureStep) -> Result<ScoredStep, String> {
    let base = distribution(&step.base, "base")?;
    let candidate = distribution(&step.candidate, "candidate")?;
    let base_ids: BTreeSet<u32> = base.iter().map(|(id, _)| *id).collect();
    let candidate_ids: BTreeSet<u32> = candidate.iter().map(|(id, _)| *id).collect();
    if base_ids != candidate_ids {
        return Err(format!(
            "perplexity_support_mismatch: base covers {} ids, candidate covers {}",
            base_ids.len(),
            candidate_ids.len()
        ));
    }
    let log_prob = |dist: &[(u32, f64)]| {
        dist.iter()
            .find(|(id, _)| *id == step.correct)
            .map(|(_, log_prob)| *log_prob)
    };
    let Some(log_prob_base) = log_prob(&base) else {
        return Err(format!(
            "perplexity_missing_correct: token {} not in base logits",
            step.correct
        ));
    };
    let Some(log_prob_cand) = log_prob(&candidate) else {
        return Err(format!(
            "perplexity_missing_correct: token {} not in candidate logits",
            step.correct
        ));
    };
    let prob_base = log_prob_base.exp();
    let prob_cand = log_prob_cand.exp();
    let kld = base
        .iter()
        .map(|(id, log_prob_base)| {
            let p = log_prob_base.exp();
            if p <= 0.0 {
                return 0.0;
            }
            // `base_ids == candidate_ids` above guarantees this id exists.
            let log_prob_cand = candidate
                .iter()
                .find(|(other, _)| other == id)
                .map_or(0.0, |(_, log_prob)| *log_prob);
            p * (log_prob_base - log_prob_cand)
        })
        .sum();
    Ok(ScoredStep {
        // exp(log p) matches the old probability-space result on moderate
        // logits; an underflowed probability (p == 0.0) yields `inf` PPL.
        ppl: 1.0 / prob_cand,
        ppl_base: 1.0 / prob_base,
        kld,
        delta_p: prob_cand - prob_base,
        top_same: argmax(&step.candidate) == argmax(&step.base),
    })
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / f64::from(u32::try_from(values.len()).unwrap_or(u32::MAX))
}

/// Sample standard deviation (`n - 1`); a single step has no spread.
fn sample_std(values: &[f64], mean: f64) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let spread = u32::try_from(values.len() - 1).unwrap_or(u32::MAX);
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / f64::from(spread);
    variance.sqrt()
}

/// One scoreboard row: model/digest/quant/size plus the full upstream stat
/// set. `digest` is the sha256 of the scored fixture bytes (the offline
/// stand-in; the live path records the model file digest instead).
#[derive(Debug, Clone)]
pub struct ScoreboardRow {
    /// Scoreboard model label (`--label`, default: fixture file stem).
    pub model: String,
    /// sha256 hex of the fixture bytes (offline) or model file (live).
    pub digest: String,
    /// Quant label (`--quant`, default `"unknown"`).
    pub quant: String,
    /// Model size in bytes (`--size-bytes`, `0` = unknown).
    pub size_bytes: u64,
    /// Scored fixture steps.
    pub steps: u64,
    /// Mean candidate PPL ± sample σ.
    pub ppl_mean: f64,
    /// See `ppl_mean`.
    pub ppl_std: f64,
    /// Mean KLD(P‖Q) ± sample σ.
    pub kld_mean: f64,
    /// See `kld_mean`.
    pub kld_std: f64,
    /// Mean candidate-minus-base PPL.
    pub delta_ppl: f64,
    /// Mean candidate-minus-base correct-token probability.
    pub delta_p_mean: f64,
    /// RMS candidate-minus-base correct-token probability.
    pub delta_p_rms: f64,
    /// Fraction of steps where both distributions agree on top-1.
    pub same_top_p: f64,
}

impl ScoreboardRow {
    /// Single-line JSONL encoding (one row per line in the file).
    pub fn to_jsonl(&self) -> Result<String, String> {
        serde_json::to_string(&serde_json::json!({
            "model": self.model,
            "digest": self.digest,
            "quant": self.quant,
            "size_bytes": self.size_bytes,
            "steps": self.steps,
            "ppl_mean": self.ppl_mean,
            "ppl_std": self.ppl_std,
            "kld_mean": self.kld_mean,
            "kld_std": self.kld_std,
            "delta_ppl": self.delta_ppl,
            "delta_p_mean": self.delta_p_mean,
            "delta_p_rms": self.delta_p_rms,
            "same_top_p": self.same_top_p,
        }))
        .map_err(|err| format!("encode scoreboard row: {err}"))
    }
}

/// Summarize scored steps into a row's stat block. `steps` must be
/// non-empty (`score_fixture_text` guarantees it); means divide by the
/// step count.
fn summarize(
    model: String,
    digest: String,
    quant: String,
    size_bytes: u64,
    steps: &[ScoredStep],
) -> ScoreboardRow {
    debug_assert!(!steps.is_empty(), "summarize needs at least one step");
    let ppl: Vec<f64> = steps.iter().map(|step| step.ppl).collect();
    let kld: Vec<f64> = steps.iter().map(|step| step.kld).collect();
    let delta_ppl: Vec<f64> = steps.iter().map(|step| step.ppl - step.ppl_base).collect();
    let delta_p: Vec<f64> = steps.iter().map(|step| step.delta_p).collect();
    let ppl_mean = mean(&ppl);
    let kld_mean = mean(&kld);
    let same = steps.iter().filter(|step| step.top_same).count();
    let total = steps.len();
    ScoreboardRow {
        model,
        digest,
        quant,
        size_bytes,
        steps: u64::try_from(total).unwrap_or(u64::MAX),
        ppl_mean,
        ppl_std: sample_std(&ppl, ppl_mean),
        kld_mean,
        kld_std: sample_std(&kld, kld_mean),
        delta_ppl: mean(&delta_ppl),
        delta_p_mean: mean(&delta_p),
        delta_p_rms: mean(&delta_p.iter().map(|v| v * v).collect::<Vec<_>>()).sqrt(),
        same_top_p: u32::try_from(same).unwrap_or(u32::MAX) as f64
            / u32::try_from(total.max(1)).unwrap_or(1) as f64,
    }
}

/// Score a fixture file into a row: parse, summarize, hash the exact bytes
/// scored. Pure computation — no model, no GPU, no network.
pub fn score_file(
    path: &Path,
    model: String,
    quant: String,
    size_bytes: u64,
) -> Result<ScoreboardRow, String> {
    let bytes = std::fs::read(path).map_err(|err| format!("read {}: {err}", path.display()))?;
    let text = std::str::from_utf8(&bytes)
        .map_err(|_| format!("{} is not UTF-8 JSONL", path.display()))?;
    let steps = score_fixture_text(&text)?;
    let digest = crate::job_journal::hash_parts(&[bytes.as_slice()]);
    Ok(summarize(model, digest, quant, size_bytes, &steps))
}

/// Row identity shared by both offline entry points (`--from-logits`
/// scores a fixture file; `--from-dumps` pairs two dumps first).
pub struct RowMeta {
    pub label: Option<String>,
    pub quant: Option<String>,
    pub size_bytes: Option<u64>,
    pub scoreboard: Option<PathBuf>,
}

/// Offline `honkbox perplexity` branch: score, print the row, and append it
/// to the scoreboard file when one is named.
pub fn run_offline(
    from_logits: &Path,
    meta: RowMeta,
    stdout: &mut dyn Write,
) -> Result<(), String> {
    let model = meta.label.unwrap_or_else(|| {
        from_logits.file_stem().map_or_else(
            || from_logits.display().to_string(),
            |stem| stem.to_string_lossy().into_owned(),
        )
    });
    let row = score_file(
        from_logits,
        model,
        meta.quant.unwrap_or_else(|| "unknown".to_owned()),
        meta.size_bytes.unwrap_or(0),
    )?;
    print_row(&row, meta.scoreboard.as_deref(), stdout)
}

/// Offline `--from-dumps` branch: pair two real `honkbox logits --out`
/// dumps (same prompt) plus a token-id file (one id per line), then score.
/// This is the non-test caller that keeps `fixture_from_dumps` live.
pub fn run_pair(
    base_path: &Path,
    candidate_path: &Path,
    tokens_path: &Path,
    meta: RowMeta,
    stdout: &mut dyn Write,
) -> Result<(), String> {
    let base = std::fs::read_to_string(base_path)
        .map_err(|err| format!("read {}: {err}", base_path.display()))?;
    let candidate = std::fs::read_to_string(candidate_path)
        .map_err(|err| format!("read {}: {err}", candidate_path.display()))?;
    let raw = std::fs::read_to_string(tokens_path)
        .map_err(|err| format!("read {}: {err}", tokens_path.display()))?;
    let mut ids = Vec::new();
    for (index, line) in raw.lines().enumerate() {
        let id = line.trim();
        if id.is_empty() {
            continue;
        }
        ids.push(
            id.parse::<u64>()
                .map_err(|_| format!("perplexity_bad_token:{}: {id:?}", index + 1))?,
        );
    }
    let lines = fixture_from_dumps(&base, &candidate, &ids)?;
    let digest =
        crate::job_journal::hash_parts(&[base.as_bytes(), candidate.as_bytes(), raw.as_bytes()]);
    let row = summarize(
        meta.label.unwrap_or_else(|| {
            base_path.file_stem().map_or_else(
                || base_path.display().to_string(),
                |stem| stem.to_string_lossy().into_owned(),
            )
        }),
        digest,
        meta.quant.unwrap_or_else(|| "unknown".to_owned()),
        meta.size_bytes.unwrap_or(0),
        &score_fixture_text(&lines)?,
    );
    print_row(&row, meta.scoreboard.as_deref(), stdout)
}

/// Print one scoreboard row, appending it to the scoreboard file when one
/// is named. The appended bytes match stdout exactly.
fn print_row(
    row: &ScoreboardRow,
    scoreboard: Option<&Path>,
    stdout: &mut dyn Write,
) -> Result<(), String> {
    let line = row.to_jsonl()?;
    stdout
        .write_all(line.as_bytes())
        .and_then(|()| stdout.write_all(b"\n"))
        .map_err(|err| format!("write stdout: {err}"))?;
    if let Some(path) = scoreboard {
        use std::fs::OpenOptions;
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .and_then(|mut file| {
                file.write_all(line.as_bytes())?;
                file.write_all(b"\n")
            })
            .map_err(|err| format!("append {}: {err}", path.display()))?;
    }
    Ok(())
}

/// Build fixture lines from two real `honkbox logits` dumps (same prompt)
/// plus the true next-token ids, one per dump step. The dumps carry top-k
/// only: a correct id outside every top-k is the honest
/// `perplexity_missing_correct` error, never a silent PPL.
pub fn fixture_from_dumps(
    base_json: &str,
    candidate_json: &str,
    correct: &[u64],
) -> Result<String, String> {
    fn steps(document: &str, side: &str) -> Result<Vec<serde_json::Value>, String> {
        let parsed: serde_json::Value = serde_json::from_str(document)
            .map_err(|err| format!("perplexity_bad_dump ({side}): {err}"))?;
        parsed
            .get("steps")
            .and_then(serde_json::Value::as_array)
            .cloned()
            .ok_or_else(|| format!("perplexity_bad_dump ({side}): no `steps` array"))
    }
    let base_steps = steps(base_json, "base")?;
    let candidate_steps = steps(candidate_json, "candidate")?;
    if base_steps.len() != candidate_steps.len() {
        return Err(format!(
            "perplexity_step_mismatch: base has {} steps, candidate has {}",
            base_steps.len(),
            candidate_steps.len()
        ));
    }
    if correct.len() != base_steps.len() {
        return Err(format!(
            "perplexity_step_mismatch: {} correct ids for {} steps",
            correct.len(),
            base_steps.len()
        ));
    }
    let mut lines = String::new();
    for (index, ((base, candidate), token)) in base_steps
        .iter()
        .zip(candidate_steps.iter())
        .zip(correct.iter())
        .enumerate()
    {
        let line = serde_json::json!({
            "step": index,
            "correct": token,
            "base": base.get("top_k"),
            "candidate": candidate.get("top_k"),
        });
        lines.push_str(&line.to_string());
        lines.push('\n');
    }
    Ok(lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two-step symmetric fixture; every stat hand-computed (see module).
    const TINY: &str = concat!(
        "{\"step\":0,\"correct\":1,\"base\":[[0,0.0],[1,0.0]],\"candidate\":[[0,0.0],[1,0.6931471805599453]]}\n",
        "{\"step\":1,\"correct\":0,\"base\":[[0,0.0],[1,0.0]],\"candidate\":[[0,0.6931471805599453],[1,0.0]]}\n",
    );

    const KLD: f64 = 0.058_891_517_828_191_75;

    fn scored() -> Vec<ScoredStep> {
        score_fixture_text(TINY).expect("tiny fixture scores")
    }

    #[test]
    fn tiny_fixture_scores_match_hand_computation() {
        let row = summarize(
            "tiny".to_owned(),
            "digest".to_owned(),
            "Q4_K_M".to_owned(),
            0,
            &scored(),
        );
        assert!((row.ppl_mean - 1.5).abs() < 1e-12, "ppl {}", row.ppl_mean);
        assert!(row.ppl_std.abs() < 1e-12, "std {}", row.ppl_std);
        assert!((row.kld_mean - KLD).abs() < 1e-12, "kld {}", row.kld_mean);
        assert!(row.kld_std.abs() < 1e-12, "std {}", row.kld_std);
        assert!(
            (row.delta_ppl + 0.5).abs() < 1e-12,
            "dppl {}",
            row.delta_ppl
        );
        assert!(
            (row.delta_p_mean - 1.0 / 6.0).abs() < 1e-12,
            "dp {}",
            row.delta_p_mean
        );
        assert!(
            (row.delta_p_rms - 1.0 / 6.0).abs() < 1e-12,
            "rms {}",
            row.delta_p_rms
        );
        assert!(
            (row.same_top_p - 0.5).abs() < 1e-12,
            "top {}",
            row.same_top_p
        );
        assert_eq!(row.steps, 2);
    }

    #[test]
    fn single_step_has_zero_spread() {
        let one = score_fixture_text(
            "{\"step\":0,\"correct\":1,\"base\":[[0,0.0],[1,0.0]],\"candidate\":[[0,0.0],[1,0.0]]}\n",
        )
        .expect("one step scores");
        let row = summarize("one".to_owned(), "d".to_owned(), "q".to_owned(), 0, &one);
        assert!((row.ppl_mean - 2.0).abs() < 1e-12, "ppl {}", row.ppl_mean);
        assert!(row.ppl_std.abs() < 1e-12, "std {}", row.ppl_std);
        assert!(row.kld_mean.abs() < 1e-12, "kld {}", row.kld_mean);
        assert!(
            (row.same_top_p - 1.0).abs() < 1e-12,
            "top {}",
            row.same_top_p
        );
    }

    #[test]
    fn extreme_negative_logits_keep_kld_finite() {
        let steps = score_fixture_text(concat!(
            "{\"step\":0,\"correct\":1,\"base\":[[0,0.0],[1,-1000.0]],\"candidate\":[[0,-1000.0],[1,0.0]]}\n",
            "{\"step\":1,\"correct\":0,\"base\":[[0,0.0],[1,-1000.0]],\"candidate\":[[0,0.0],[1,-1000.0]]}\n",
        ))
        .expect("extreme fixture scores");
        assert!(steps[0].kld.is_finite(), "kld {}", steps[0].kld);
        assert!(steps[0].kld > 0.0, "kld {}", steps[0].kld);
        assert!(steps[1].kld.is_finite(), "kld {}", steps[1].kld);
        assert!(steps[1].kld.abs() < 1e-12, "kld {}", steps[1].kld);
    }

    #[test]
    fn underflowed_base_probability_reports_inf_ppl_not_nan() {
        let steps = score_fixture_text(
            "{\"step\":0,\"correct\":1,\"base\":[[0,0.0],[1,-1000.0]],\"candidate\":[[0,0.0],[1,0.0]]}\n",
        )
        .expect("underflow fixture scores");
        let step = &steps[0];
        assert!(step.kld.is_finite(), "kld {}", step.kld);
        assert!(!step.ppl.is_nan(), "ppl {}", step.ppl);
        assert!(
            step.ppl_base.is_infinite() && step.ppl_base > 0.0,
            "ppl_base {}",
            step.ppl_base
        );
        assert!(step.delta_p.is_finite(), "delta_p {}", step.delta_p);
        assert!(step.top_same, "both distributions top id 0");
    }

    #[test]
    fn empty_fixture_is_a_named_error() {
        assert!(score_fixture_text("").is_err());
        assert!(score_fixture_text("  \n").is_err());
    }

    #[test]
    fn bad_line_names_its_number() {
        let err = score_fixture_text(
            "{\"step\":0,\"correct\":0,\"base\":[[0,0.0]],\"candidate\":[[0,0.0]]}\nnope\n",
        )
        .expect_err("second line is malformed");
        assert!(err.contains("perplexity_bad_line:2"), "{err}");
    }

    #[test]
    fn mismatched_support_is_a_named_error() {
        let err = score_fixture_text(
            "{\"step\":0,\"correct\":0,\"base\":[[0,0.0]],\"candidate\":[[0,0.0],[1,0.0]]}\n",
        )
        .expect_err("support differs");
        assert!(err.contains("perplexity_support_mismatch"), "{err}");
    }

    #[test]
    fn missing_correct_is_a_named_error() {
        let err = score_fixture_text(
            "{\"step\":0,\"correct\":7,\"base\":[[0,0.0]],\"candidate\":[[0,0.0]]}\n",
        )
        .expect_err("correct id absent");
        assert!(err.contains("perplexity_missing_correct"), "{err}");
    }

    #[test]
    fn row_encodes_single_line_jsonl() {
        let row = summarize(
            "m".to_owned(),
            "d".to_owned(),
            "q".to_owned(),
            42,
            &scored(),
        );
        let line = row.to_jsonl().expect("encodes");
        assert!(!line.contains('\n'), "one row per line");
        let parsed: serde_json::Value = serde_json::from_str(&line).expect("parses back");
        assert_eq!(parsed["model"], "m");
        assert_eq!(parsed["steps"], serde_json::json!(2));
        assert_eq!(parsed["size_bytes"], serde_json::json!(42));
    }

    #[test]
    fn dumps_pair_into_fixture_lines() {
        let dump = "{\"steps\":[{\"sampled\":1,\"top_k\":[[0,0.0],[1,0.0]]}]}";
        let lines = fixture_from_dumps(dump, dump, &[1]).expect("pairs");
        let step: serde_json::Value = serde_json::from_str(lines.trim()).expect("one line");
        assert_eq!(step["correct"], serde_json::json!(1));
        assert_eq!(step["base"], step["candidate"]);
    }

    /// Live path (opt-in, never CI): real `honkbox logits` dumps for the
    /// same prompt plus the true next-token ids (one per line), scored
    /// through the real pipeline. Needs a built model + dumps on disk.
    #[test]
    #[ignore = "requires a real llama-server binary"]
    fn live_pair_scores_through_real_dumps() {
        let base_path =
            std::env::var("HONKBOX_PERPLEXITY_BASE").expect("set HONKBOX_PERPLEXITY_BASE");
        let candidate_path = std::env::var("HONKBOX_PERPLEXITY_CANDIDATE")
            .expect("set HONKBOX_PERPLEXITY_CANDIDATE");
        let tokens_path =
            std::env::var("HONKBOX_PERPLEXITY_TOKENS").expect("set HONKBOX_PERPLEXITY_TOKENS");
        let base = std::fs::read_to_string(base_path).expect("read base dump");
        let candidate = std::fs::read_to_string(candidate_path).expect("read candidate dump");
        let tokens: Vec<u64> = std::fs::read_to_string(tokens_path)
            .expect("read tokens")
            .lines()
            .map(|line| line.trim().parse().expect("token id per line"))
            .collect();
        let fixture = fixture_from_dumps(&base, &candidate, &tokens).expect("pair dumps");
        let steps = score_fixture_text(&fixture).expect("score live fixture");
        assert!(!steps.is_empty(), "live dumps score at least one step");
        let row = summarize(
            "live".to_owned(),
            crate::job_journal::hash_parts(&[fixture.as_bytes()]),
            "live".to_owned(),
            0,
            &steps,
        );
        assert!(row.ppl_mean.is_finite() && row.ppl_mean > 0.0);
        assert!(row.kld_mean.is_finite());
    }
}
