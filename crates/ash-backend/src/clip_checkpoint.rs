//! SD 1.5 CLIP text-tower tensors → [`ClipTextEncoderWeights`].
//!
//! Checkpoints store linear weights `[out, in]`; the local matmuls expect
//! `[in, out]`, so matrices are transposed once at load time. Linear biases
//! and the final layer norm are loaded too: the latter feeds the encoder’s
//! all-token final norm, the former the bias-aware blocks and EOS pooling view.

use crate::{
    checkpoint::CheckpointMap,
    text_encoder::{ClipPooling, ClipTextEncoderWeights},
    transformer::{TransformerBias, TransformerWeights},
    unet_checkpoint::load_tensor,
};
use std::io;
use std::path::Path;

const PREFIX: &str = "cond_stage_model.transformer.text_model.";

/// Geometry of the text tower to load.
#[derive(Debug, Clone, Copy)]
pub struct ClipGeometry {
    /// Token embedding vocabulary rows.
    pub vocab: usize,
    /// Position embedding rows (prompt capacity).
    pub tokens: usize,
    /// Hidden width.
    pub dim: usize,
    /// MLP expansion width.
    pub ffn_hidden: usize,
    /// Number of encoder blocks.
    pub layers: usize,
    /// Attention heads per encoder block.
    pub heads: usize,
}

/// SD 1.5 text tower geometry (CLIP ViT-L/14, 77 tokens).
pub const SD15_CLIP: ClipGeometry = ClipGeometry {
    vocab: 49408,
    tokens: 77,
    dim: 768,
    ffn_hidden: 3072,
    layers: 12,
    heads: 12,
};

fn name(suffix: &str) -> String {
    // Single-file SD 1.5 nests transformer layers under `encoder.`.
    if suffix.starts_with("layers.") {
        format!("{PREFIX}encoder.{suffix}")
    } else {
        format!("{PREFIX}{suffix}")
    }
}

/// Required tensor names and shapes for one text tower.
pub fn required_tensors(geometry: ClipGeometry) -> Vec<(String, Vec<usize>)> {
    let mut out = vec![
        (
            name("embeddings.token_embedding.weight"),
            vec![geometry.vocab, geometry.dim],
        ),
        (
            name("embeddings.position_embedding.weight"),
            vec![geometry.tokens, geometry.dim],
        ),
    ];
    for index in 0..geometry.layers {
        for kind in ["q", "k", "v", "out"] {
            out.push((
                name(&format!("layers.{index}.self_attn.{kind}_proj.weight")),
                vec![geometry.dim, geometry.dim],
            ));
            out.push((
                name(&format!("layers.{index}.self_attn.{kind}_proj.bias")),
                vec![geometry.dim],
            ));
        }
        out.push((
            name(&format!("layers.{index}.mlp.fc1.weight")),
            vec![geometry.ffn_hidden, geometry.dim],
        ));
        out.push((
            name(&format!("layers.{index}.mlp.fc1.bias")),
            vec![geometry.ffn_hidden],
        ));
        out.push((
            name(&format!("layers.{index}.mlp.fc2.weight")),
            vec![geometry.dim, geometry.ffn_hidden],
        ));
        out.push((
            name(&format!("layers.{index}.mlp.fc2.bias")),
            vec![geometry.dim],
        ));
        for number in 1..=2 {
            out.push((
                name(&format!("layers.{index}.layer_norm{number}.weight")),
                vec![geometry.dim],
            ));
            out.push((
                name(&format!("layers.{index}.layer_norm{number}.bias")),
                vec![geometry.dim],
            ));
        }
    }
    out.push((name("final_layer_norm.weight"), vec![geometry.dim]));
    out.push((name("final_layer_norm.bias"), vec![geometry.dim]));
    out
}

/// Missing or wrongly shaped CLIP tensors in a checkpoint header.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ClipAudit {
    /// Required names absent from the header.
    pub missing: Vec<String>,
    /// Required names present with an unexpected shape.
    pub wrong_shape: Vec<String>,
}

impl ClipAudit {
    /// True when every required tensor is present with the expected shape.
    pub fn is_ready(&self) -> bool {
        self.missing.is_empty() && self.wrong_shape.is_empty()
    }
}

/// Inspect CLIP tensor metadata only; no payload is read.
pub fn audit(map: &CheckpointMap, geometry: ClipGeometry) -> ClipAudit {
    let mut report = ClipAudit::default();
    for (key, shape) in required_tensors(geometry) {
        match map.get(&key) {
            None => report.missing.push(key),
            Some(meta) if meta.shape != shape => report.wrong_shape.push(key),
            Some(_) => {}
        }
    }
    report
}

fn transpose(values: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; values.len()];
    for row in 0..rows {
        for col in 0..cols {
            out[col * rows + row] = values[row * cols + col];
        }
    }
    out
}

fn load_matrix(
    map: &CheckpointMap,
    path: &Path,
    key: &str,
    out: usize,
    into: usize,
) -> io::Result<Vec<f32>> {
    Ok(transpose(
        &load_tensor(map, path, key, &[out, into])?,
        out,
        into,
    ))
}

/// Owned f32 tensors for one encoder block, already in local layout.
pub struct LayerTensors {
    /// Query projection `[dim, dim]`.
    pub query: Vec<f32>,
    /// Key projection `[dim, dim]`.
    pub key: Vec<f32>,
    /// Value projection `[dim, dim]`.
    pub value: Vec<f32>,
    /// Attention output projection `[dim, dim]`.
    pub output: Vec<f32>,
    /// MLP expansion `[dim, hidden]`.
    pub expand: Vec<f32>,
    /// MLP contraction `[hidden, dim]`.
    pub contract: Vec<f32>,
    /// Query projection bias `[dim]`.
    pub query_bias: Vec<f32>,
    /// Key projection bias `[dim]`.
    pub key_bias: Vec<f32>,
    /// Value projection bias `[dim]`.
    pub value_bias: Vec<f32>,
    /// Attention output projection bias `[dim]`.
    pub output_bias: Vec<f32>,
    /// MLP expansion bias `[hidden]`.
    pub expand_bias: Vec<f32>,
    /// MLP contraction bias `[dim]`.
    pub contract_bias: Vec<f32>,
    /// First layer-norm gain.
    pub norm1_gain: Vec<f32>,
    /// First layer-norm bias.
    pub norm1_bias: Vec<f32>,
    /// Second layer-norm gain.
    pub norm2_gain: Vec<f32>,
    /// Second layer-norm bias.
    pub norm2_bias: Vec<f32>,
}

fn load_layer(
    map: &CheckpointMap,
    path: &Path,
    index: usize,
    geometry: ClipGeometry,
) -> io::Result<LayerTensors> {
    let dim = geometry.dim;
    let hidden = geometry.ffn_hidden;
    let attn = |kind: &str| name(&format!("layers.{index}.self_attn.{kind}_proj.weight"));
    let attn_bias = |kind: &str| name(&format!("layers.{index}.self_attn.{kind}_proj.bias"));
    let norm =
        |number: usize, kind: &str| name(&format!("layers.{index}.layer_norm{number}.{kind}"));
    let first_norm_gain = norm(1, "weight");
    let first_norm_bias = norm(1, "bias");
    let second_norm_gain = norm(2, "weight");
    let second_norm_bias = norm(2, "bias");
    let q_key = attn("q");
    let k_key = attn("k");
    let v_key = attn("v");
    let o_key = attn("out");
    let fc1_key = name(&format!("layers.{index}.mlp.fc1.weight"));
    let fc2_key = name(&format!("layers.{index}.mlp.fc2.weight"));
    Ok(LayerTensors {
        query: load_matrix(map, path, &q_key, dim, dim)?,
        key: load_matrix(map, path, &k_key, dim, dim)?,
        value: load_matrix(map, path, &v_key, dim, dim)?,
        output: load_matrix(map, path, &o_key, dim, dim)?,
        expand: load_matrix(map, path, &fc1_key, hidden, dim)?,
        contract: load_matrix(map, path, &fc2_key, dim, hidden)?,
        query_bias: load_tensor(map, path, &attn_bias("q"), &[dim])?,
        key_bias: load_tensor(map, path, &attn_bias("k"), &[dim])?,
        value_bias: load_tensor(map, path, &attn_bias("v"), &[dim])?,
        output_bias: load_tensor(map, path, &attn_bias("out"), &[dim])?,
        expand_bias: load_tensor(
            map,
            path,
            &name(&format!("layers.{index}.mlp.fc1.bias")),
            &[hidden],
        )?,
        contract_bias: load_tensor(
            map,
            path,
            &name(&format!("layers.{index}.mlp.fc2.bias")),
            &[dim],
        )?,
        norm1_gain: load_tensor(map, path, &first_norm_gain, &[dim])?,
        norm1_bias: load_tensor(map, path, &first_norm_bias, &[dim])?,
        norm2_gain: load_tensor(map, path, &second_norm_gain, &[dim])?,
        norm2_bias: load_tensor(map, path, &second_norm_bias, &[dim])?,
    })
}

/// Owned f32 tensors for the whole text tower.
pub struct ClipTensors {
    token_table: Vec<f32>,
    position_table: Vec<f32>,
    layers: Vec<LayerTensors>,
    ffn_hidden: usize,
    eps: f32,
    final_norm_gain: Vec<f32>,
    final_norm_bias: Vec<f32>,
}

impl ClipTensors {
    /// Read and validate every declared tensor without touching payloads of
    /// unrelated model components.
    pub fn load(
        map: &CheckpointMap,
        path: &Path,
        geometry: ClipGeometry,
        eps: f32,
    ) -> io::Result<Self> {
        let token_key = name("embeddings.token_embedding.weight");
        let position_key = name("embeddings.position_embedding.weight");
        if geometry.vocab == 0
            || geometry.tokens == 0
            || geometry.dim == 0
            || geometry.ffn_hidden == 0
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "clip checkpoint: geometry must be non-zero",
            ));
        }
        let token_table = load_tensor(map, path, &token_key, &[geometry.vocab, geometry.dim])?;
        let position_table =
            load_tensor(map, path, &position_key, &[geometry.tokens, geometry.dim])?;
        let final_norm_gain =
            load_tensor(map, path, &name("final_layer_norm.weight"), &[geometry.dim])?;
        let final_norm_bias =
            load_tensor(map, path, &name("final_layer_norm.bias"), &[geometry.dim])?;
        let mut layers = Vec::with_capacity(geometry.layers);
        for index in 0..geometry.layers {
            layers.push(load_layer(map, path, index, geometry)?);
        }
        Ok(Self {
            token_table,
            position_table,
            layers,
            ffn_hidden: geometry.ffn_hidden,
            eps,
            final_norm_gain,
            final_norm_bias,
        })
    }

    /// Borrow the tensors as the encoder's weight bundle.
    pub fn weights(&self) -> ClipTextEncoderWeights<'_> {
        let blocks: Vec<TransformerWeights<'_>> = self
            .layers
            .iter()
            .map(|layer| TransformerWeights {
                wq: &layer.query,
                wk: &layer.key,
                wv: &layer.value,
                wo: &layer.output,
                w1: &layer.expand,
                w2: &layer.contract,
                norm1_gamma: &layer.norm1_gain,
                norm1_beta: &layer.norm1_bias,
                norm2_gamma: &layer.norm2_gain,
                norm2_beta: &layer.norm2_bias,
                eps: self.eps,
            })
            .collect();
        let biases: Vec<TransformerBias<'_>> = self
            .layers
            .iter()
            .map(|layer| TransformerBias {
                bq: Some(&layer.query_bias),
                bk: Some(&layer.key_bias),
                bv: Some(&layer.value_bias),
                bo: Some(&layer.output_bias),
                b1: Some(&layer.expand_bias),
                b2: Some(&layer.contract_bias),
            })
            .collect();
        ClipTextEncoderWeights {
            token_table: &self.token_table,
            position_table: &self.position_table,
            layers: blocks,
            biases,
            ffn_hidden: self.ffn_hidden,
            final_norm_gamma: &self.final_norm_gain,
            final_norm_beta: &self.final_norm_bias,
            final_norm_eps: self.eps,
        }
    }

    /// Final layer norm and EOS id for pooled conditioning.
    pub fn pooling(&self) -> ClipPooling<'_> {
        ClipPooling {
            gamma: &self.final_norm_gain,
            beta: &self.final_norm_bias,
            eps: self.eps,
            eos: 49407,
        }
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // checkpoint parsing tests assert literal reference weights
#[path = "clip_checkpoint/tests.rs"]
mod tests;
