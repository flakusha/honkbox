//! Per-tensor goldens and the first-divergence report of the second
//! cross-attention growth level (`G2`). Every stored tensor of the synthetic
//! CPU reference is checked against the checked-in record (shape, dtype,
//! SHA-256 of the little-endian `f32` bytes, mean, standard deviation, absolute
//! maximum, first eight of the first row), the level's executor is held to an
//! independent f64 transcription at a reduced geometry, and a perturbed tensor
//! or block is named as the first divergence. Real-weight goldens wait for the
//! operator-supplied checkpoint digest; nothing is downloaded.

#![cfg(feature = "ash-sd")]
// ponytail: synthetic fixtures widen integer counts for reference statistics.
#![allow(clippy::cast_precision_loss)]

use honkbox_ash_backend::VkError;
use honkbox_ash_backend::second_crossattn::{
    CrossWeights, G2Geometry, SD15_MID, SECOND_CROSSATTN_BLOCKS, SecondCrossWeights, TENSOR_COUNT,
    TENSORS, UpProjection, mirror_up_projection, run_level, second_cross_attention,
};
use sha2::{Digest, Sha256};

/// Checked-in record of the synthetic CPU reference.
const GOLDEN: &str = include_str!("fixtures/second-crossattn-goldens.txt");
/// Seed of the synthetic stream.
const SEED: u64 = 20_261_205;
/// Scaled tolerance of the recorded statistics: sums in stream order.
const TOL: f64 = 1e-12;
/// Scaled tolerance of the reduced-geometry executor check.
const RUN_TOL: f64 = 1e-4;
/// Reduced site: two heads of four, five context tokens of six channels.
const TINY: G2Geometry = G2Geometry {
    dim: 8,
    context_dim: 6,
    context_rows: 5,
    heads: 2,
};

#[derive(Debug, Clone)]
struct GoldenTensor {
    key: String,
    shape: Vec<usize>,
    dtype: String,
    sha256: String,
    mean: f64,
    std: f64,
    absmax: f64,
    first_row: Vec<f64>,
}

#[derive(Debug)]
struct Golden {
    header: Vec<String>,
    blocks: Vec<String>,
    tensors: Vec<GoldenTensor>,
}

fn parse_golden(text: &str) -> Golden {
    let mut golden = Golden {
        header: Vec::new(),
        blocks: Vec::new(),
        tensors: Vec::new(),
    };
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts[0] {
            "block" => golden.blocks.push(parts[1].to_owned()),
            "tensor" => golden.tensors.push(GoldenTensor {
                key: parts[1].to_owned(),
                shape: parts[2]
                    .split('x')
                    .map(|side| side.parse().expect("shape"))
                    .collect(),
                dtype: parts[3].to_owned(),
                sha256: parts[4].to_owned(),
                mean: parts[5].parse().expect("mean"),
                std: parts[6].parse().expect("std"),
                absmax: parts[7].parse().expect("absmax"),
                first_row: parts[8..16]
                    .iter()
                    .map(|value| value.parse().expect("first row"))
                    .collect(),
            }),
            _ => golden.header.push(line.to_owned()),
        }
    }
    golden
}

struct Record {
    sha256: String,
    mean: f64,
    std: f64,
    absmax: f64,
    first_row: Vec<f64>,
}

/// SHA-256 over the little-endian `f32` bytes, and statistics summed in
/// stream order.
fn record(values: &[f32]) -> Record {
    let mut hasher = Sha256::new();
    let mut bytes = Vec::with_capacity(65_536 * 4);
    for chunk in values.chunks(65_536) {
        bytes.clear();
        for value in chunk {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        hasher.update(&bytes);
    }
    let sha256 = hasher
        .finalize()
        .iter()
        .fold(String::with_capacity(64), |mut hex, byte| {
            use std::fmt::Write as _;
            let _ = write!(hex, "{byte:02x}");
            hex
        });
    let count = values.len() as f64;
    let mean = values.iter().map(|&value| f64::from(value)).sum::<f64>() / count;
    let spread = values
        .iter()
        .map(|&value| {
            let centered = f64::from(value) - mean;
            centered * centered
        })
        .sum::<f64>()
        / count;
    Record {
        sha256,
        mean,
        std: spread.sqrt(),
        absmax: values
            .iter()
            .map(|&value| f64::from(value).abs())
            .fold(0.0_f64, f64::max),
        first_row: values
            .iter()
            .take(8)
            .map(|&value| f64::from(value))
            .collect(),
    }
}

/// Walk the run and the golden in lockstep; name the first tensor whose key,
/// digest or statistics differ, or that has no record.
fn first_divergence<'a>(
    run: impl ExactSizeIterator<Item = (&'a str, &'a [f32])>,
    golden: &[GoldenTensor],
) -> Option<String> {
    let total = run.len();
    for (index, (key, values)) in run.enumerate() {
        let Some(want) = golden.get(index) else {
            return Some(format!(
                "level \"second-cross-attn\": tensor {index} \"{key}\" has no golden"
            ));
        };
        if want.key != key {
            return Some(format!(
                "level \"second-cross-attn\": tensor {index} is \"{key}\", golden \"{}\"",
                want.key
            ));
        }
        let got = record(values);
        let near = |run: f64, golden: f64| (run - golden).abs() <= TOL * (1.0 + golden.abs());
        let detail = if got.sha256 != want.sha256 {
            Some(format!(
                "sha256: run {} vs golden {}",
                got.sha256, want.sha256
            ))
        } else if !near(got.mean, want.mean) {
            Some(format!("mean: run {} vs golden {}", got.mean, want.mean))
        } else if !near(got.std, want.std) {
            Some(format!("std: run {} vs golden {}", got.std, want.std))
        } else if !near(got.absmax, want.absmax) {
            Some(format!(
                "absmax: run {} vs golden {}",
                got.absmax, want.absmax
            ))
        } else if got.first_row.len() != want.first_row.len()
            || got
                .first_row
                .iter()
                .zip(&want.first_row)
                .any(|(run, golden)| (run - golden).abs() > 1e-9)
        {
            Some(format!(
                "first_row: run {:?} vs golden {:?}",
                got.first_row, want.first_row
            ))
        } else {
            None
        };
        if let Some(detail) = detail {
            return Some(format!(
                "level \"second-cross-attn\": first diverging tensor {index}/{total} \"{key}\" ({detail})"
            ));
        }
    }
    (golden.len() != total).then(|| {
        format!(
            "level \"second-cross-attn\": run has {total} tensors but the golden has {}",
            golden.len()
        )
    })
}

fn expected_shape(index: usize, geometry: G2Geometry) -> Vec<usize> {
    let dim = geometry.dim;
    match index {
        1 | 5 | 7 => vec![dim],
        2 => vec![2 * dim, geometry.context_dim],
        3 => vec![2 * dim],
        _ => vec![dim, dim],
    }
}

fn assert_close(label: &str, actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (index, (value, want)) in actual.iter().zip(expected).enumerate() {
        let error = (f64::from(*value) - want).abs();
        assert!(
            error <= RUN_TOL * (1.0 + want.abs()),
            "{label}[{index}]: {value} vs {want} (error {error})"
        );
    }
}

fn assert_refused<T: std::fmt::Debug>(result: Result<T, VkError>, field: &str) {
    let error = result.unwrap_err().to_string();
    assert!(error.contains(field), "wanted {field}: {error}");
}

/// Deterministic signed fixture values in `[-1, 1)` from `splitmix64`.
fn draw(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*seed >> 40) as f32 / 8_388_608.0 - 1.0
}

fn fixture(seed: &mut u64, count: usize) -> Vec<f32> {
    (0..count).map(|_| draw(seed)).collect()
}

fn to64(values: &[f32]) -> Vec<f64> {
    values.iter().map(|&value| f64::from(value)).collect()
}

/// f64 `[rows, inner]` by `[inner, cols]` product in the stored layout.
fn mat(rows: &[f64], weight: &[f64], inner: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows.len() / inner * cols];
    for row in 0..rows.len() / inner {
        for col in 0..cols {
            out[row * cols + col] = (0..inner)
                .map(|k| rows[row * inner + k] * weight[k * cols + col])
                .sum();
        }
    }
    out
}

/// Independent f64 transcription of both members at `TINY`.
fn reference_level(
    hidden: &[f64],
    context: &[f64],
    weights: &SecondCrossWeights,
) -> (Vec<f64>, Vec<f64>) {
    let (dim, context_dim, rows, heads) =
        (TINY.dim, TINY.context_dim, TINY.context_rows, TINY.heads);
    let head_dim = dim / heads;
    let tokens = hidden.len() / dim;
    let mut query = mat(hidden, &to64(&weights.down.wq), dim, dim);
    for (index, value) in query.iter_mut().enumerate() {
        *value += f64::from(weights.down.bq[index % dim]);
    }
    let split = dim * context_dim;
    let fused = to64(&weights.down.wkv);
    let mut key = mat(context, &fused[..split], context_dim, dim);
    let mut value = mat(context, &fused[split..], context_dim, dim);
    for row in 0..rows {
        for column in 0..dim {
            key[row * dim + column] += f64::from(weights.down.bkv[column]);
            value[row * dim + column] += f64::from(weights.down.bkv[dim + column]);
        }
    }
    let mut attended = vec![0.0_f64; tokens * dim];
    for token in 0..tokens {
        for head in 0..heads {
            let base = head * head_dim;
            let scores: Vec<f64> = (0..rows)
                .map(|row| {
                    (0..head_dim)
                        .map(|d| query[token * dim + base + d] * key[row * dim + base + d])
                        .sum::<f64>()
                        / (head_dim as f64).sqrt()
                })
                .collect();
            let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mixture: Vec<f64> = scores.iter().map(|score| (score - peak).exp()).collect();
            let total: f64 = mixture.iter().sum();
            for d in 0..head_dim {
                attended[token * dim + base + d] = (0..rows)
                    .map(|row| mixture[row] / total * value[row * dim + base + d])
                    .sum();
            }
        }
    }
    let mut down = mat(&attended, &to64(&weights.down.wo), dim, dim);
    for (index, slot) in down.iter_mut().enumerate() {
        *slot += f64::from(weights.down.bo[index % dim]) + hidden[index];
    }
    let mut up = mat(&down, &to64(&weights.up.weight), dim, dim);
    for (index, slot) in up.iter_mut().enumerate() {
        *slot += f64::from(weights.up.bias[index % dim]);
    }
    (down, up)
}

/// Index of the first block whose name or values differ between two traces.
fn first_diverging_block(
    run: &[(String, Vec<f32>)],
    reference: &[(String, Vec<f32>)],
) -> Option<usize> {
    for (index, ((name, values), (want_name, want))) in run.iter().zip(reference).enumerate() {
        if name != want_name || values != want {
            return Some(index);
        }
    }
    (run.len() != reference.len()).then_some(run.len().min(reference.len()))
}

fn trace(hidden: &[f32], context: &[f32], weights: &SecondCrossWeights) -> Vec<(String, Vec<f32>)> {
    let mut trace = Vec::new();
    run_level(hidden, context, weights, TINY, &mut |name, values| {
        trace.push((name.to_owned(), values.to_vec()));
    })
    .unwrap();
    trace
}

#[test]
fn second_crossattn_goldens_record_every_stored_tensor_of_the_cpu_reference() {
    let golden = parse_golden(GOLDEN);
    let weights = SecondCrossWeights::synthetic(SEED, SD15_MID);
    weights.validate(SD15_MID).unwrap();

    // The golden's plan is the level's plan, tensor by tensor.
    let plan: Vec<&str> = SECOND_CROSSATTN_BLOCKS
        .iter()
        .map(|block| block.name)
        .collect();
    assert_eq!(golden.blocks, plan);
    assert_eq!(golden.tensors.len(), TENSOR_COUNT);
    for (index, (record, (key, _))) in golden.tensors.iter().zip(TENSORS).enumerate() {
        assert_eq!(record.key, key, "tensor {index}");
        assert_eq!(record.shape, expected_shape(index, SD15_MID), "{key}");
        assert_eq!(record.dtype, "f32", "{key}");
        assert_eq!(record.sha256.len(), 64, "{key}");
    }
    // Provenance of the record: CPU random mode, the seed, the canonical
    // prompt and the still pending operator-supplied reference digest.
    for line in [
        "level second-cross-attn",
        "rng cpu",
        "generator splitmix64-low-24",
        "seed 20261205",
        "checkpoint_sha256 pending-operator-digest",
    ] {
        assert!(golden.header.iter().any(|header| header == line), "{line}");
    }
    assert!(
        golden
            .header
            .iter()
            .any(|header| header.starts_with("prompt "))
    );
    if let Some(report) = first_divergence(weights.tensors().into_iter(), &golden.tensors) {
        panic!("{report}");
    }
}

#[test]
fn second_crossattn_perturbed_tensor_is_the_reported_first_divergence() {
    let golden = parse_golden(GOLDEN);
    let mut perturbed = SecondCrossWeights::synthetic(SEED, SD15_MID);
    perturbed.down.wo[3] += 1.0;
    let report = first_divergence(perturbed.tensors().into_iter(), &golden.tensors)
        .expect("a perturbed tensor diverges");
    assert!(
        report.contains("first diverging tensor 4/8 \"down.wo\" (sha256: "),
        "{report}"
    );

    // The earlier of two perturbed tensors is named.
    perturbed.down.bq[0] += 1.0;
    let report = first_divergence(perturbed.tensors().into_iter(), &golden.tensors)
        .expect("a perturbed tensor diverges");
    assert!(
        report.contains("first diverging tensor 1/8 \"down.bq\""),
        "{report}"
    );

    // The last tensor of the level is still reached and named.
    let mut last = SecondCrossWeights::synthetic(SEED, SD15_MID);
    let end = last.up.bias.len() - 1;
    last.up.bias[end] += 0.5;
    let report = first_divergence(last.tensors().into_iter(), &golden.tensors)
        .expect("a perturbed tensor diverges");
    assert!(
        report.contains("first diverging tensor 7/8 \"up.bias\""),
        "{report}"
    );

    // A tensor without a record is reported by name.
    let weights = SecondCrossWeights::synthetic(SEED, SD15_MID);
    let short = &golden.tensors[..TENSOR_COUNT - 1];
    let report =
        first_divergence(weights.tensors().into_iter(), short).expect("a missing record diverges");
    assert!(
        report.contains("tensor 7 \"up.bias\" has no golden"),
        "{report}"
    );
}

#[test]
fn second_crossattn_level_matches_independent_f64_reference() {
    let weights = SecondCrossWeights::synthetic(7, TINY);
    let mut seed = 11;
    let hidden = fixture(&mut seed, 3 * TINY.dim);
    let context = fixture(&mut seed, TINY.context_rows * TINY.context_dim);

    let reference = trace(&hidden, &context, &weights);
    let plan: Vec<String> = SECOND_CROSSATTN_BLOCKS
        .iter()
        .map(|block| block.name.to_owned())
        .collect();
    let names: Vec<String> = reference.iter().map(|(name, _)| name.clone()).collect();
    assert_eq!(names, plan);
    let (down, up) = reference_level(&to64(&hidden), &to64(&context), &weights);
    assert_close("second cross-attention", &reference[0].1, &down);
    assert_close("mirror up-projection", &reference[1].1, &up);
    assert_ne!(reference[0].1, hidden);

    // Zero down tensors make the attention an identity and a unit mirror
    // projection preserves it: the level is then the identity end to end.
    let (dim, split) = (TINY.dim, TINY.dim * TINY.context_dim);
    let mut unit = vec![0.0; dim * dim];
    for diagonal in 0..dim {
        unit[diagonal * dim + diagonal] = 1.0;
    }
    let identity = SecondCrossWeights {
        down: CrossWeights {
            wq: vec![0.0; dim * dim],
            bq: vec![0.0; dim],
            wkv: vec![0.0; 2 * split],
            bkv: vec![0.0; 2 * dim],
            wo: vec![0.0; dim * dim],
            bo: vec![0.0; dim],
        },
        up: UpProjection {
            weight: unit,
            bias: vec![0.0; dim],
        },
    };
    assert_eq!(trace(&hidden, &context, &identity)[1].1, hidden);

    // First-diverging block: a down edit moves block 0, an up edit only block 1.
    let mut down_edit = weights.clone();
    down_edit.down.wo[0] += 0.5;
    assert_eq!(
        first_diverging_block(&trace(&hidden, &context, &down_edit), &reference),
        Some(0)
    );
    let mut up_edit = weights.clone();
    up_edit.up.bias[0] += 0.25;
    assert_eq!(
        first_diverging_block(&trace(&hidden, &context, &up_edit), &reference),
        Some(1)
    );
    assert_eq!(
        first_diverging_block(&trace(&hidden, &context, &weights), &reference),
        None
    );
}

#[test]
fn second_crossattn_refusals_name_the_offending_tensor() {
    let weights = SecondCrossWeights::synthetic(3, TINY);
    let hidden = vec![0.25; 2 * TINY.dim];
    let context = vec![0.5; TINY.context_rows * TINY.context_dim];
    let hidden_rule = "hidden length must be a non-zero multiple of 8";
    assert_refused(
        weights.validate(G2Geometry { heads: 3, ..TINY }),
        "heads must be non-zero and divide dim",
    );
    let mut clipped = weights.clone();
    clipped.down.wq.pop();
    assert_refused(clipped.validate(TINY), "down.wq length 63 must be 64");
    let mut infinite = weights.clone();
    infinite.up.bias[0] = f32::NAN;
    assert_refused(infinite.validate(TINY), "up.bias must be finite");
    assert_refused(
        second_cross_attention(&hidden[..TINY.dim - 1], &context, &weights.down, TINY),
        hidden_rule,
    );
    assert_refused(
        second_cross_attention(&hidden, &context[..context.len() - 1], &weights.down, TINY),
        "context length 29 must be 30",
    );
    assert_refused(
        mirror_up_projection(&[], &weights.up, TINY.dim),
        hidden_rule,
    );
    assert_refused(
        mirror_up_projection(&hidden, &weights.up, 0),
        "geometry widths must be non-zero",
    );
}
