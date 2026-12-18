//! GGUF loader for the Qwen4 (`qwen4exp`) skeleton.
//!
//! Reads one `general.architecture = "qwen4exp"` GGUF through the shared strict
//! [`GgufMap`] reader and derives [`Qwen4Geometry`] from `<arch>.*` metadata:
//! `block_count`, `full_attention_interval`, `hyper_connection.count`,
//! `hyper_connection.low_rank` and `rope.dimension_sections`. No layer count is
//! assumed, so the 48-layer preview and the 40-layer Qwen4-35B-A3B map through
//! the same code.
//!
//! Tensor roles follow the Qwen3.5 reference operator set (the reusable GDN and
//! attention math) plus the Qwen4 hyper-connection tensors:
//! `blk.<i>.hc_attn_{norm,down,up,inject}.weight`,
//! `blk.<i>.hc_ffn_{norm,down,up,inject}.weight`, and the final
//! `output_hc_{norm,down,up}.weight` mixer. A dense-FFN block carries
//! `ffn_gate`/`ffn_up`/`ffn_down`; a MoE block carries
//! `ffn_gate_inp`, `ffn_{gate,up,down}_exps` and the `*_shexp` shared expert.
//! Real qwen4exp checkpoints are operator-supplied and remain behind
//! `#[ignore]`d real-weight tests; this loader is proven on synthetic bundles.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::needless_range_loop,
    clippy::too_many_lines
)]

use crate::checkpoint::{GgufMap, GgufTensor, GgufValue, decode_gguf_tensor};
use crate::llm::qwen4::qsa::{QsaGeometry, QsaIndexerWeights};
use crate::llm::qwen4::{
    ARCHITECTURE, MropeSections, Qwen4BlockKind, Qwen4DenseWeights, Qwen4ExpertWeights,
    Qwen4FfnWeights, Qwen4Geometry, Qwen4HyperConnectionWeights, Qwen4LayerWeights,
    Qwen4MoeWeights,
    mtp::{DEFAULT_MTP_ROPE_THETA, MtpWeights},
    ple::{PleGeometry, PleTable, PleWeights},
};
use crate::llm::qwen35::GdnDims;
use crate::llm::qwen35::loader::Qwen35Tokenizer;
use crate::llm::qwen35::{Qwen35AttentionWeights, Qwen35GdnWeights, Qwen35Geometry};
use honkbox_llm_worker::LlmError;
use std::path::Path;

/// Largest `max_tokens` admitted; mirrors the Qwen3.5 reference cap kept for
/// the exact per-token rewind snapshots.
// The attention state addressable mask is `context^2` u32 elements, so the
// cap keeps `context * context` below `u32::MAX`.
pub const MAX_CONTEXT_TOKENS: usize = (1 << 16) - 1;

/// Geometry and f32 weights of one loaded Qwen4 skeleton.
#[derive(Debug)]
pub struct Qwen4Model {
    /// Validated metadata-derived geometry.
    pub geometry: Qwen4Geometry,
    /// Validated f32 weights.
    pub weights: Qwen4DenseWeights,
}

fn load_error(path: &Path, detail: impl std::fmt::Display) -> LlmError {
    LlmError::Load(format!("ash-llm {}: {detail}", path.display()))
}

fn missing(path: &Path, field: &str) -> LlmError {
    load_error(path, format!("metadata '{ARCHITECTURE}.{field}' missing"))
}

/// Read the tokenizer of a Qwen4 bundle, returning the shared
/// [`Qwen35Tokenizer`].
///
/// Qwen4 bundles carry the self-contained tokenizer keys
/// (`honkbox.ash.tokenizer` / `honkbox.ash.tokenizer_metadata`); the GGUF
/// `tokenizer.ggml.*` array path is the same shared Qwen3.5 profile. An
/// absent tokenizer is a named [`LlmError::Load`].
///
/// # Errors
///
/// [`LlmError::Load`] when no tokenizer is present or an asset is invalid.
pub fn read_tokenizer(map: &GgufMap, path: &Path) -> Result<Qwen35Tokenizer, LlmError> {
    crate::llm::qwen35::loader::read_tokenizer(map, path)
}

pub(super) fn tensor<'a>(
    path: &Path,
    map: &'a GgufMap,
    name: &str,
) -> Result<&'a GgufTensor, LlmError> {
    map.get(name)
        .ok_or_else(|| load_error(path, format!("tensor '{name}' missing")))
}

fn expect_shape(path: &Path, tensor: &GgufTensor, shape: &[usize]) -> Result<(), LlmError> {
    if tensor.shape == shape {
        Ok(())
    } else {
        Err(load_error(
            path,
            format!(
                "tensor '{}' has shape {:?}, expected {shape:?}",
                tensor.name, tensor.shape
            ),
        ))
    }
}

/// Decode one tensor to f32 in file (`ne`) order after an exact shape check.
pub(super) fn values(
    path: &Path,
    map: &GgufMap,
    name: &str,
    shape: &[usize],
) -> Result<Vec<f32>, LlmError> {
    let entry = tensor(path, map, name)?;
    expect_shape(path, entry, shape)?;
    let bytes = map
        .read_tensor(path, name)
        .map_err(|error| load_error(path, format!("tensor '{name}' read failed: {error}")))?;
    decode_gguf_tensor(&bytes, entry)
        .map_err(|error| load_error(path, format!("tensor '{name}' decode failed: {error}")))
}

/// `[in, out]` row-major projection: GGUF `ne = [in, out]` is `out`-major.
pub(super) fn matrix(
    path: &Path,
    map: &GgufMap,
    name: &str,
    input: usize,
    output: usize,
) -> Result<Vec<f32>, LlmError> {
    let file = values(path, map, name, &[input, output])?;
    let mut out = vec![0.0; file.len()];
    for row in 0..output {
        for column in 0..input {
            out[column * output + row] = file[row * input + column];
        }
    }
    Ok(out)
}

fn uint(map: &GgufMap, path: &Path, field: &str) -> Result<usize, LlmError> {
    optional_uint(map, path, field)?.ok_or_else(|| missing(path, field))
}

pub(super) fn optional_uint(
    map: &GgufMap,
    path: &Path,
    field: &str,
) -> Result<Option<usize>, LlmError> {
    map.arch_u64(field)
        .map_err(|error| load_error(path, error))?
        .map(|value| {
            usize::try_from(value).map_err(|_| load_error(path, format!("'{field}' exceeds usize")))
        })
        .transpose()
}

fn float(map: &GgufMap, path: &Path, field: &str) -> Result<f32, LlmError> {
    let key = format!("{ARCHITECTURE}.{field}");
    match map.get_metadata(&key) {
        Some(GgufValue::Float32(value)) => Ok(*value),
        Some(GgufValue::Float64(value)) => Ok(*value as f32),
        Some(_) => Err(load_error(
            path,
            format!("metadata '{key}': expected float"),
        )),
        None => Err(load_error(path, format!("metadata '{key}' missing"))),
    }
}

/// `rope.dimension_sections`: the first three entries are the mrope axes.
fn sections(path: &Path, map: &GgufMap) -> Result<MropeSections, LlmError> {
    let key = format!("{ARCHITECTURE}.rope.dimension_sections");
    match map.get_metadata(&key) {
        None => return Err(missing(path, "rope.dimension_sections")),
        Some(GgufValue::Array { .. }) => {}
        Some(_) => {
            return Err(load_error(
                path,
                format!("metadata '{key}': expected an array"),
            ));
        }
    }
    let entries = map
        .read_array(path, &key)
        .map_err(|error| load_error(path, error))?
        .ok_or_else(|| missing(path, "rope.dimension_sections"))?;
    let mut parts = Vec::with_capacity(entries.len());
    for entry in entries {
        match entry {
            GgufValue::Int32(value) if value >= 0 => parts.push(value as usize),
            GgufValue::Uint32(value) => parts.push(value as usize),
            other => {
                return Err(load_error(
                    path,
                    format!("metadata '{key}': expected non-negative integers, got {other:?}"),
                ));
            }
        }
    }
    if parts.len() < 3 {
        return Err(load_error(
            path,
            format!("metadata '{key}': expected at least three sections"),
        ));
    }
    Ok(MropeSections {
        time: parts[0],
        height: parts[1],
        width: parts[2],
    })
}

pub(super) fn hc_mixer(
    path: &Path,
    map: &GgufMap,
    prefix: &str,
    geometry: &Qwen4Geometry,
    with_inject: bool,
) -> Result<Qwen4HyperConnectionWeights, LlmError> {
    let hidden = geometry.hidden;
    let hc = geometry.hc_count;
    let hc_dim = geometry.hc_dim();
    let lowrank = geometry.hc_lowrank;
    // Real checkpoints fuse the down projection and the scatter inject
    // row-wise: `[hc_dim, lowrank + hc]`.
    let (down, inject) = if map.get(&format!("{prefix}_down_inject.weight")).is_some() {
        let width = lowrank
            .checked_add(hc)
            .ok_or_else(|| load_error(path, "hc down_inject width overflow"))?;
        let fused = matrix(
            path,
            map,
            &format!("{prefix}_down_inject.weight"),
            hc_dim,
            width,
        )?;
        let mut down = Vec::with_capacity(hc_dim * lowrank);
        let mut inject = Vec::with_capacity(hc_dim * hc);
        for row in 0..hc_dim {
            let base = row * width;
            down.extend_from_slice(&fused[base..base + lowrank]);
            inject.extend_from_slice(&fused[base + lowrank..base + width]);
        }
        (down, inject)
    } else {
        let down = matrix(path, map, &format!("{prefix}_down.weight"), hc_dim, lowrank)?;
        let inject = if with_inject {
            matrix(path, map, &format!("{prefix}_inject.weight"), hc_dim, hc)?
        } else {
            Vec::new()
        };
        (down, inject)
    };
    Ok(Qwen4HyperConnectionWeights {
        // `ne = [hidden, hc]` is already stream-major `[hc][hidden]` flat order;
        // real checkpoints store the same data flat as `[hc_dim]`.
        norm: {
            let name = format!("{prefix}_norm.weight");
            let shape = tensor(path, map, &name)?.shape.clone();
            let expected: &[usize] = if shape == [hc_dim] {
                &[hc_dim]
            } else {
                &[hidden, hc]
            };
            values(path, map, &name, expected)?
        },
        down,
        up: matrix(path, map, &format!("{prefix}_up.weight"), lowrank, hc_dim)?,
        inject,
    })
}

pub(super) fn gdn_layer(
    path: &Path,
    map: &GgufMap,
    index: usize,
    geometry: &Qwen35Geometry,
) -> Result<(Qwen35GdnWeights, GdnDims), LlmError> {
    if map
        .get(&format!("blk.{index}.attn_qkv_gate.weight"))
        .is_some()
    {
        return gdn_layer_weights(path, map, index);
    }
    let hidden = geometry.hidden;
    let channels = 3 * hidden;
    let conv_bias = match map.get(&format!("blk.{index}.ssm_conv1d.bias")) {
        Some(_) => values(
            path,
            map,
            &format!("blk.{index}.ssm_conv1d.bias"),
            &[channels],
        )?,
        None => vec![0.0; channels],
    };
    Ok((
        Qwen35GdnWeights {
            qkv: crate::llm::qwen35::ProjectionWeight::F32(matrix(
                path,
                map,
                &format!("blk.{index}.ssm_qkv.weight"),
                hidden,
                channels,
            )?),
            conv: values(
                path,
                map,
                &format!("blk.{index}.ssm_conv1d.weight"),
                &[geometry.gdn_kernel, channels],
            )?,
            conv_bias,
            gate: crate::llm::qwen35::ProjectionWeight::F32(matrix(
                path,
                map,
                &format!("blk.{index}.ssm_gate.weight"),
                hidden,
                hidden,
            )?),
            beta: crate::llm::qwen35::ProjectionWeight::F32(matrix(
                path,
                map,
                &format!("blk.{index}.ssm_beta.weight"),
                hidden,
                hidden,
            )?),
            alpha: crate::llm::qwen35::ProjectionWeight::F32(matrix(
                path,
                map,
                &format!("blk.{index}.ssm_alpha.weight"),
                hidden,
                hidden,
            )?),
            a: values(path, map, &format!("blk.{index}.ssm_a"), &[geometry.heads])?,
            dt: values(
                path,
                map,
                &format!("blk.{index}.ssm_dt.bias"),
                &[geometry.heads],
            )?,
            out: crate::llm::qwen35::ProjectionWeight::F32(matrix(
                path,
                map,
                &format!("blk.{index}.ssm_out.weight"),
                hidden,
                hidden,
            )?),
            norm: Vec::new(),
        },
        GdnDims::from_geometry(geometry),
    ))
}

/// GDN head layout from `ssm.*` metadata, when the file carries it.
pub(super) fn gdn_dims(path: &Path, map: &GgufMap) -> Result<Option<GdnDims>, LlmError> {
    let Some(head_dim) = optional_uint(map, path, "ssm.state_size")? else {
        return Ok(None);
    };
    Ok(Some(GdnDims {
        key_heads: uint(map, path, "ssm.group_count")?,
        value_heads: uint(map, path, "ssm.time_step_rank")?,
        key_head_dim: head_dim,
        value_head_dim: head_dim,
    }))
}

/// One real Qwen4 GDN layer in the reference (`qwen4exp`) layout.
///
/// Qwen4 GDN uses 16 key heads and 32 value heads of width 128, merged
/// `attn_qkv_gate` / `ssm_beta_alpha` projections and a gated RMS norm, so it
/// does not fit [`Qwen35GdnWeights`]. The real-model probe is its only user.
pub(crate) struct Qwen4GdnLayer {
    pub hidden: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub head_dim: usize,
    /// `[hidden, 2*key_dim + value_dim + value_dim]`: qkv rows then the z gate.
    pub qkv_gate: Vec<f32>,
    /// `[kernel, 2*key_dim + value_dim]` depthwise convolution.
    pub conv: Vec<f32>,
    pub dt: Vec<f32>,
    pub a: Vec<f32>,
    /// `[hidden, 2*v_heads]`: beta rows then alpha rows of every token.
    pub beta_alpha: Vec<f32>,
    /// `[head_dim]` gated-norm gamma.
    pub norm: Vec<f32>,
    /// `[value_dim, hidden]` output projection.
    pub out: Vec<f32>,
}

/// Load one real Qwen4 GDN layer without touching the rest of the model.
pub(crate) fn gdn_layer_real(
    path: &Path,
    map: &GgufMap,
    index: usize,
) -> Result<Qwen4GdnLayer, LlmError> {
    let hidden = uint(map, path, "embedding_length")?;
    let Some(dims) = gdn_dims(path, map)? else {
        return Err(missing(path, "ssm.state_size"));
    };
    let head_dim = dims.key_head_dim;
    let k_heads = dims.key_heads;
    let v_heads = dims.value_heads;
    let kernel = uint(map, path, "ssm.conv_kernel")?;
    let key_dim = k_heads * head_dim;
    let value_dim = v_heads * head_dim;
    let conv_dim = 2 * key_dim + value_dim;
    Ok(Qwen4GdnLayer {
        hidden,
        k_heads,
        v_heads,
        head_dim,
        qkv_gate: matrix(
            path,
            map,
            &format!("blk.{index}.attn_qkv_gate.weight"),
            hidden,
            conv_dim + value_dim,
        )?,
        conv: values(
            path,
            map,
            &format!("blk.{index}.ssm_conv1d.weight"),
            &[kernel, conv_dim],
        )?,
        dt: values(path, map, &format!("blk.{index}.ssm_dt.bias"), &[v_heads])?,
        a: values(path, map, &format!("blk.{index}.ssm_a"), &[v_heads])?,
        beta_alpha: matrix(
            path,
            map,
            &format!("blk.{index}.ssm_beta_alpha.weight"),
            hidden,
            2 * v_heads,
        )?,
        norm: values(
            path,
            map,
            &format!("blk.{index}.ssm_norm.weight"),
            &[head_dim],
        )?,
        out: matrix(
            path,
            map,
            &format!("blk.{index}.ssm_out.weight"),
            value_dim,
            hidden,
        )?,
    })
}

/// Split every `[rows, wide]` row into the `[start, start + width)` columns.
fn columns(matrix: &[f32], rows: usize, wide: usize, start: usize, width: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * width);
    for row in 0..rows {
        let base = row * wide;
        out.extend_from_slice(&matrix[base + start..base + start + width]);
    }
    out
}

/// One real Qwen4 GDN layer split into the recurrence's weight layout.
///
/// Fused checkpoint tensors are split by their own shapes: `attn_qkv_gate`
/// rows carry the `[q|k|v]` convolution columns then the value-width gate,
/// and `ssm_beta_alpha` rows carry `beta` then `alpha`, one entry per value
/// head. The per-head state is `[key_head_dim, value_head_dim]` and every
/// value head reads key head `value_head % key_heads`.
pub(crate) fn gdn_layer_weights(
    path: &Path,
    map: &GgufMap,
    index: usize,
) -> Result<(Qwen35GdnWeights, GdnDims), LlmError> {
    let layer = gdn_layer_real(path, map, index)?;
    let hidden = layer.hidden;
    let head_dim = layer.head_dim;
    let key_heads = layer.k_heads;
    let value_heads = layer.v_heads;
    let key_dim = key_heads * head_dim;
    let value_dim = value_heads * head_dim;
    let conv_dim = 2 * key_dim + value_dim;
    let qkv_width = conv_dim + value_dim;
    let beta_alpha_width = 2 * value_heads;
    let qkv_gate = &layer.qkv_gate;
    let beta_alpha = &layer.beta_alpha;
    Ok((
        Qwen35GdnWeights {
            qkv: crate::llm::qwen35::ProjectionWeight::F32(columns(
                qkv_gate, hidden, qkv_width, 0, conv_dim,
            )),
            conv: layer.conv,
            conv_bias: vec![0.0; conv_dim],
            gate: crate::llm::qwen35::ProjectionWeight::F32(columns(
                qkv_gate, hidden, qkv_width, conv_dim, value_dim,
            )),
            beta: crate::llm::qwen35::ProjectionWeight::F32(columns(
                beta_alpha,
                hidden,
                beta_alpha_width,
                0,
                value_heads,
            )),
            alpha: crate::llm::qwen35::ProjectionWeight::F32(columns(
                beta_alpha,
                hidden,
                beta_alpha_width,
                value_heads,
                value_heads,
            )),
            a: layer.a,
            dt: layer.dt,
            out: crate::llm::qwen35::ProjectionWeight::F32(layer.out),
            norm: layer.norm,
        },
        GdnDims {
            key_heads,
            value_heads,
            key_head_dim: head_dim,
            value_head_dim: head_dim,
        },
    ))
}

/// One real QSA block from the split checkpoint tensors: `attn_q` rows carry
/// `[q | gate]`, `attn_k`/`attn_v` are separate projections, and
/// `attn_output` maps the gated query rows back to the residual.
pub(super) fn attention_layer(
    path: &Path,
    map: &GgufMap,
    index: usize,
    geometry: &Qwen4Geometry,
) -> Result<Qwen35AttentionWeights, LlmError> {
    let hidden = geometry.hidden;
    let q_width = geometry.q_width;
    let k_width = geometry.k_width;
    let v_width = geometry.v_width;
    let proj_width = q_width + k_width + v_width;
    let norm = |role: &str| {
        values(
            path,
            map,
            &format!("blk.{index}.{role}"),
            &[geometry.head_dim],
        )
    };
    let q_gate = matrix(
        path,
        map,
        &format!("blk.{index}.attn_q.weight"),
        hidden,
        2 * q_width,
    )?;
    let k = matrix(
        path,
        map,
        &format!("blk.{index}.attn_k.weight"),
        hidden,
        k_width,
    )?;
    let v = matrix(
        path,
        map,
        &format!("blk.{index}.attn_v.weight"),
        hidden,
        v_width,
    )?;
    let mut qkv = vec![0.0; hidden * proj_width];
    for row in 0..hidden {
        let source = row * 2 * q_width;
        let target = row * proj_width;
        qkv[target..target + q_width].copy_from_slice(&q_gate[source..source + q_width]);
        qkv[target + q_width..target + q_width + k_width]
            .copy_from_slice(&k[row * k_width..(row + 1) * k_width]);
        qkv[target + q_width + k_width..target + proj_width]
            .copy_from_slice(&v[row * v_width..(row + 1) * v_width]);
    }
    Ok(Qwen35AttentionWeights {
        qkv: crate::llm::qwen35::ProjectionWeight::F32(qkv),
        gate: crate::llm::qwen35::ProjectionWeight::F32(columns(
            &q_gate,
            hidden,
            2 * q_width,
            q_width,
            q_width,
        )),
        q_norm: norm("attn_q_norm.weight")?,
        k_norm: norm("attn_k_norm.weight")?,
        out: crate::llm::qwen35::ProjectionWeight::F32(matrix(
            path,
            map,
            &format!("blk.{index}.attn_output.weight"),
            q_width,
            hidden,
        )?),
    })
}

pub(super) fn indexer_layer(
    path: &Path,
    map: &GgufMap,
    index: usize,
    geometry: &Qwen4Geometry,
) -> Result<QsaIndexerWeights, LlmError> {
    let hidden = geometry.hidden;
    let qsa = &geometry.qsa;
    Ok(QsaIndexerWeights {
        q_proj: matrix(
            path,
            map,
            &format!("blk.{index}.indexer.q_proj.weight"),
            hidden,
            qsa.query_width(),
        )?,
        k_proj: matrix(
            path,
            map,
            &format!("blk.{index}.indexer.k_proj.weight"),
            hidden,
            qsa.head_dim,
        )?,
        q_norm: values(
            path,
            map,
            &format!("blk.{index}.indexer.q_norm.weight"),
            &[qsa.head_dim],
        )?,
        k_norm: values(
            path,
            map,
            &format!("blk.{index}.indexer.k_norm.weight"),
            &[qsa.head_dim],
        )?,
    })
}

/// Fuse file-major `gate` and `up` rows into row-major `[hidden, 2 * ffn]`.
fn fused_gate_up(
    path: &Path,
    map: &GgufMap,
    gate_name: &str,
    up_name: &str,
    hidden: usize,
    ffn: usize,
) -> Result<Vec<f32>, LlmError> {
    let gate = values(path, map, gate_name, &[hidden, ffn])?;
    let up = values(path, map, up_name, &[hidden, ffn])?;
    let mut fused = vec![0.0; hidden * 2 * ffn];
    for row in 0..ffn {
        for column in 0..hidden {
            let base = column * 2 * ffn;
            fused[base + row] = gate[row * hidden + column];
            fused[base + ffn + row] = up[row * hidden + column];
        }
    }
    Ok(fused)
}

pub(super) fn ffn_layer(
    path: &Path,
    map: &GgufMap,
    index: usize,
    geometry: &Qwen4Geometry,
    host_experts: bool,
    expert_cache_budget_bytes: usize,
) -> Result<Qwen4FfnWeights, LlmError> {
    let hidden = geometry.hidden;
    let ffn = geometry.ffn_width;
    let prefix = format!("blk.{index}.");
    if map.get(&format!("{prefix}ffn_gate_inp.weight")).is_none() {
        return Ok(Qwen4FfnWeights::Dense(Qwen4ExpertWeights {
            gate_up: fused_gate_up(
                path,
                map,
                &format!("{prefix}ffn_gate.weight"),
                &format!("{prefix}ffn_up.weight"),
                hidden,
                ffn,
            )?,
            down: matrix(path, map, &format!("{prefix}ffn_down.weight"), ffn, hidden)?,
        }));
    }
    let experts = tensor(path, map, &format!("{prefix}ffn_gate_inp.weight"))?.shape[1];
    let router = matrix(
        path,
        map,
        &format!("{prefix}ffn_gate_inp.weight"),
        hidden,
        experts,
    )?;
    if host_experts {
        let host = super::moe_offload::HostExperts::open(path, map, &prefix, geometry, experts)
            .map_err(|error| load_error(path, error))?
            .with_cache_budget(expert_cache_budget_bytes);
        return Ok(Qwen4FfnWeights::Moe(Qwen4MoeWeights {
            router,
            experts: Vec::new(),
            shared: shared_expert(path, map, &prefix, hidden, ffn)?,
            top_k: optional_uint(map, path, "expert_used_count")?.unwrap_or(1),
            host: Some(Box::new(host)),
        }));
    }
    let gate_exps = values(
        path,
        map,
        &format!("{prefix}ffn_gate_exps.weight"),
        &[hidden, ffn, experts],
    )?;
    let up_exps = values(
        path,
        map,
        &format!("{prefix}ffn_up_exps.weight"),
        &[hidden, ffn, experts],
    )?;
    let down_exps = values(
        path,
        map,
        &format!("{prefix}ffn_down_exps.weight"),
        &[ffn, hidden, experts],
    )?;
    let mut expert_rows = Vec::with_capacity(experts);
    for expert in 0..experts {
        let mut gate_up = vec![0.0; hidden * 2 * ffn];
        for input in 0..hidden {
            for output in 0..ffn {
                let source = input + output * hidden + expert * hidden * ffn;
                gate_up[input * 2 * ffn + output] = gate_exps[source];
                gate_up[input * 2 * ffn + ffn + output] = up_exps[source];
            }
        }
        let mut down = vec![0.0; ffn * hidden];
        for input in 0..ffn {
            for output in 0..hidden {
                down[input * hidden + output] =
                    down_exps[input + output * ffn + expert * ffn * hidden];
            }
        }
        expert_rows.push(Qwen4ExpertWeights { gate_up, down });
    }
    let shared = shared_expert(path, map, &prefix, hidden, ffn)?;
    let top_k = optional_uint(map, path, "expert_used_count")?.unwrap_or(1);
    Ok(Qwen4FfnWeights::Moe(Qwen4MoeWeights {
        router,
        experts: expert_rows,
        shared,
        top_k,
        host: None,
    }))
}

/// Non-negative metadata array (int32/int64/uint32/uint64 elements), narrowed
/// to `u64`; GGUF writers store plain integer lists as int32.
fn u64_array(path: &Path, map: &GgufMap, field: &str) -> Result<Vec<u64>, LlmError> {
    let key = format!("{ARCHITECTURE}.{field}");
    let entries = map
        .read_array(path, &key)
        .map_err(|error| load_error(path, error))?
        .ok_or_else(|| missing(path, field))?;
    entries
        .into_iter()
        .map(|entry| match entry {
            GgufValue::Int32(value) if value >= 0 => Ok(value as u64),
            GgufValue::Int64(value) if value >= 0 => Ok(value as u64),
            GgufValue::Uint32(value) => Ok(u64::from(value)),
            GgufValue::Uint64(value) => Ok(value),
            other => Err(load_error(
                path,
                format!("metadata '{key}': expected non-negative integers, got {other:?}"),
            )),
        })
        .collect()
}

/// The single PLE layer index from `ple.layers`, validated against the model.
fn ple_layer_index(
    path: &Path,
    map: &GgufMap,
    geometry: &Qwen4Geometry,
) -> Result<Option<usize>, LlmError> {
    let key = format!("{ARCHITECTURE}.ple.layers");
    let Some(entries) = map
        .read_array(path, &key)
        .map_err(|error| load_error(path, error))?
    else {
        return Ok(None);
    };
    let mut layers = Vec::with_capacity(entries.len());
    for entry in entries {
        let value = match entry {
            GgufValue::Int32(value) if value >= 0 => value as u64,
            GgufValue::Int64(value) if value >= 0 => value as u64,
            GgufValue::Uint32(value) => u64::from(value),
            GgufValue::Uint64(value) => value,
            other => {
                return Err(load_error(
                    path,
                    format!("metadata '{key}': expected layer indices, got {other:?}"),
                ));
            }
        };
        layers.push(usize::try_from(value).map_err(|_| {
            load_error(path, format!("metadata '{key}': layer index exceeds usize"))
        })?);
    }
    match layers.as_slice() {
        [] => Ok(None),
        [layer] => {
            if *layer >= geometry.layers {
                return Err(load_error(
                    path,
                    format!("metadata '{key}': PLE layer {layer} is out of range"),
                ));
            }
            if geometry.layer_kind(*layer) == Qwen4BlockKind::Qsa {
                return Err(load_error(
                    path,
                    format!("metadata '{key}': PLE layer {layer} must be linear-attention"),
                ));
            }
            Ok(Some(*layer))
        }
        many => Err(load_error(
            path,
            format!(
                "metadata '{key}': {} PLE layers, but only one is supported",
                many.len()
            ),
        )),
    }
}

/// PLE metadata: the single PLE layer index and its hash geometry, when the
/// file carries a PLE module. `ple.image_token_id` is not consumed: the text
/// path resets the n-gram window on EOS only.
pub(super) fn ple_spec(
    path: &Path,
    map: &GgufMap,
    geometry: &Qwen4Geometry,
) -> Result<Option<(usize, PleGeometry)>, LlmError> {
    let Some(layer) = ple_layer_index(path, map, geometry)? else {
        return Ok(None);
    };
    let offsets = u64_array(path, map, "ple.head_offsets")?;
    let vocab_sizes = u64_array(path, map, "ple.head_vocab_sizes")?;
    let narrow = |values: &[u64], field: &str| -> Result<Vec<u32>, LlmError> {
        values
            .iter()
            .map(|&value| {
                u32::try_from(value).map_err(|_| {
                    load_error(
                        path,
                        format!("metadata '{ARCHITECTURE}.{field}': does not fit u32"),
                    )
                })
            })
            .collect()
    };
    let eos = uint(map, path, "ple.eos_token_id")?;
    Ok(Some((
        layer,
        PleGeometry {
            ngram_size: uint(map, path, "ple.ngram_size")?,
            heads_per_ngram: uint(map, path, "ple.heads_per_ngram")?,
            conv_kernel: uint(map, path, "ple.conv_kernel")?,
            head_dim: uint(map, path, "embedding_length_per_layer_input")?,
            layer_multipliers: u64_array(path, map, "ple.layer_multipliers")?,
            head_offsets: narrow(&offsets, "ple.head_offsets")?,
            head_vocab_sizes: narrow(&vocab_sizes, "ple.head_vocab_sizes")?,
            eos_token: u32::try_from(eos).map_err(|_| {
                load_error(
                    path,
                    format!("metadata '{ARCHITECTURE}.ple.eos_token_id': exceeds u32"),
                )
            })?,
        },
    )))
}

/// Sparse PLE table plus this layer's convolution kernel.
fn ple_layer(
    path: &Path,
    map: &GgufMap,
    index: usize,
    geometry: &Qwen4Geometry,
    ple_geometry: &PleGeometry,
) -> Result<PleWeights, LlmError> {
    let table = PleTable::open(
        path,
        map,
        "per_layer_token_embd.weight",
        ple_geometry.clone(),
        geometry.hidden,
    )
    .map_err(|error| load_error(path, error))?;
    Ok(PleWeights {
        geometry: ple_geometry.clone(),
        table,
        conv: {
            let name = format!("blk.{index}.ple_conv1d.weight");
            // GGUF writers store this depthwise kernel with or without the
            // unit dimension: [kernel, hc_dim] or [kernel, 1, hc_dim].
            let shape = if tensor(path, map, &name)?.shape.len() == 2 {
                vec![ple_geometry.conv_kernel, geometry.hc_dim()]
            } else {
                vec![ple_geometry.conv_kernel, 1, geometry.hc_dim()]
            };
            values(path, map, &name, &shape)?
        },
    })
}

/// Optional MTP draft block: the extra QSA block at index `layers` plus its
/// `nextn` head tensors. The sidecar is present exactly when
/// `blk.<layers>.nextn.eh_proj.weight` exists; `mtp.rope_theta` defaults to
/// [`DEFAULT_MTP_ROPE_THETA`] (10M) when the file does not set it.
pub(super) fn mtp_layer(
    path: &Path,
    map: &GgufMap,
    geometry: &Qwen4Geometry,
) -> Result<Option<MtpWeights>, LlmError> {
    let index = geometry.layers;
    let prefix = format!("blk.{index}.");
    if map.get(&format!("{prefix}nextn.eh_proj.weight")).is_none() {
        return Ok(None);
    }
    let hidden = geometry.hidden;
    let key = format!("{ARCHITECTURE}.mtp.rope_theta");
    let theta = match map.get_metadata(&key) {
        None => DEFAULT_MTP_ROPE_THETA,
        Some(GgufValue::Float32(value)) => *value,
        Some(GgufValue::Float64(value)) => *value as f32,
        Some(_) => {
            return Err(load_error(
                path,
                format!("metadata '{key}': expected float"),
            ));
        }
    };
    Ok(Some(MtpWeights {
        enorm: values(path, map, &format!("{prefix}nextn.enorm.weight"), &[hidden])?,
        hnorm: values(
            path,
            map,
            &format!("{prefix}nextn.hnorm.weight"),
            &[hidden, geometry.hc_count],
        )?,
        eh_proj: matrix(
            path,
            map,
            &format!("{prefix}nextn.eh_proj.weight"),
            2 * hidden,
            hidden,
        )?,
        hc_head: hc_mixer(
            path,
            map,
            &format!("{prefix}nextn.hc_head"),
            geometry,
            false,
        )?,
        layer: Qwen4LayerWeights {
            hc_attn: hc_mixer(path, map, &format!("{prefix}hc_attn"), geometry, true)?,
            hc_ffn: hc_mixer(path, map, &format!("{prefix}hc_ffn"), geometry, true)?,
            gdn: None,
            gdn_dims: None,
            attention: Some(attention_layer(path, map, index, geometry)?),
            indexer: Some(indexer_layer(path, map, index, geometry)?),
            ffn: ffn_layer(path, map, index, geometry, false, 0)?,
            ple: None,
        },
        theta,
    }))
}

/// Geometry fields every layer and tensor shape check derives from metadata.
/// QSA compressor group: a scalar, or the per-layer `compress_ratios` array
/// (zero on non-QSA layers) whose repeated nonzero entry is the group.
fn compress_ratio(path: &Path, map: &GgufMap) -> Result<usize, LlmError> {
    let key = format!("{ARCHITECTURE}.attention.compress_ratios");
    match map.get_metadata(&key) {
        Some(GgufValue::Uint32(value)) => Ok(*value as usize),
        Some(GgufValue::Uint64(value)) => usize::try_from(*value)
            .map_err(|_| load_error(path, format!("metadata '{key}': exceeds usize"))),
        Some(GgufValue::Array { .. }) => {
            let entries = map
                .read_array(path, &key)
                .map_err(|error| load_error(path, error))?
                .ok_or_else(|| missing(path, "attention.compress_ratios"))?;
            let mut group = 0u64;
            for entry in entries {
                let value = match entry {
                    GgufValue::Int32(value) if value >= 0 => value as u64,
                    GgufValue::Int64(value) if value >= 0 => value as u64,
                    GgufValue::Uint32(value) => u64::from(value),
                    GgufValue::Uint64(value) => value,
                    other => {
                        return Err(load_error(
                            path,
                            format!("metadata '{key}': expected unsigned integers, got {other:?}"),
                        ));
                    }
                };
                group = group.max(value);
            }
            usize::try_from(group)
                .map_err(|_| load_error(path, format!("metadata '{key}': exceeds usize")))
        }
        Some(_) => Err(load_error(
            path,
            format!("metadata '{key}': expected uint32 or uint64"),
        )),
        None => Err(missing(path, "attention.compress_ratios")),
    }
}

pub(super) fn geometry(path: &Path, map: &GgufMap) -> Result<Qwen4Geometry, LlmError> {
    let head_dim = uint(map, path, "attention.key_length")?;
    let heads = uint(map, path, "attention.head_count")?;
    let kv_heads = uint(map, path, "attention.head_count_kv")?;
    let width = |heads: usize, dim: usize, field: &str| {
        heads
            .checked_mul(dim)
            .ok_or_else(|| load_error(path, format!("{field}: width overflow")))
    };
    let q_width = width(heads, head_dim, "q_width")?;
    // GGUF convention: an absent value head width matches the key head width.
    let value_dim = optional_uint(map, path, "attention.value_length")?.unwrap_or(head_dim);
    Ok(Qwen4Geometry {
        hidden: uint(map, path, "embedding_length")?,
        heads,
        kv_heads,
        head_dim,
        q_width,
        k_width: width(kv_heads, head_dim, "k_width")?,
        v_width: width(kv_heads, value_dim, "v_width")?,
        // Before GDN threading the recurrent inner width is the query width.
        gdn_inner: optional_uint(map, path, "ssm.inner_size")?.unwrap_or(q_width),
        rotary_dim: optional_uint(map, path, "rope.dimension_count")?.unwrap_or(head_dim),
        theta: float(map, path, "rope.freq_base")?,
        eps: float(map, path, "attention.layer_norm_rms_epsilon")?,
        gdn_kernel: uint(map, path, "ssm.conv_kernel")?,
        // MoE-only checkpoints carry no dense width: the experts' width is
        // the feed-forward width then.
        ffn_width: optional_uint(map, path, "feed_forward_length")?
            .or(optional_uint(map, path, "expert_feed_forward_length")?)
            .ok_or_else(|| missing(path, "feed_forward_length"))?,
        max_tokens: uint(map, path, "context_length")?.min(MAX_CONTEXT_TOKENS),
        // The MTP draft block is counted in `block_count` but runs as a
        // sidecar, never as a trunk layer.
        layers: uint(map, path, "block_count")?
            .checked_sub(optional_uint(map, path, "nextn_predict_layers")?.unwrap_or(0))
            .ok_or_else(|| load_error(path, "nextn_predict_layers exceeds block_count"))?,
        full_attention_interval: uint(map, path, "full_attention_interval")?,
        hc_count: uint(map, path, "hyper_connection.count")?,
        hc_lowrank: uint(map, path, "hyper_connection.low_rank")?,
        mrope_sections: sections(path, map)?,
        qsa: QsaGeometry {
            group: compress_ratio(path, map)?,
            top_k: uint(map, path, "attention.indexer.top_k")?,
            heads: uint(map, path, "attention.indexer.head_count")?,
            head_dim: uint(map, path, "attention.indexer.key_length")?,
        },
    })
}

/// Load one Qwen4 skeleton GGUF.
///
/// # Errors
///
/// [`LlmError::Load`] names the first missing/mistyped/misshapen metadata field
/// or tensor, any unsupported ggml dtype, and a foreign architecture.
pub fn load(path: &Path) -> Result<Qwen4Model, LlmError> {
    let map = GgufMap::read(path).map_err(|error| load_error(path, error))?;
    if map.architecture() != ARCHITECTURE {
        return Err(load_error(
            path,
            format!(
                "architecture '{}' is not '{ARCHITECTURE}'",
                map.architecture()
            ),
        ));
    }
    let geometry = geometry(path, &map)?;
    geometry
        .validate()
        .map_err(|error| load_error(path, error))?;
    let hidden = geometry.hidden;
    let vocab = tensor(path, &map, "token_embd.weight")?.shape[1];
    let output_head = match map.get("output.weight") {
        Some(_) => Some(matrix(path, &map, "output.weight", hidden, vocab)?),
        None => None,
    };
    let ple_spec = ple_spec(path, &map, &geometry)?;
    let mtp = mtp_layer(path, &map, &geometry)?;
    let mut layers = Vec::with_capacity(geometry.layers);
    for index in 0..geometry.layers {
        let qsa = geometry.layer_kind(index) == Qwen4BlockKind::Qsa;
        let prefix = format!("blk.{index}.");
        let (gdn, gdn_dims) = if qsa {
            (None, None)
        } else {
            let (gdn, dims) = gdn_layer(path, &map, index, &geometry.hybrid_geometry())?;
            (Some(gdn), Some(dims))
        };
        layers.push(Qwen4LayerWeights {
            hc_attn: hc_mixer(path, &map, &format!("{prefix}hc_attn"), &geometry, true)?,
            hc_ffn: hc_mixer(path, &map, &format!("{prefix}hc_ffn"), &geometry, true)?,
            gdn,
            gdn_dims,
            attention: qsa
                .then(|| attention_layer(path, &map, index, &geometry))
                .transpose()?,
            indexer: qsa
                .then(|| indexer_layer(path, &map, index, &geometry))
                .transpose()?,
            ffn: ffn_layer(path, &map, index, &geometry, false, 0)?,
            ple: match &ple_spec {
                Some((layer, ple_geometry)) if *layer == index => {
                    Some(ple_layer(path, &map, index, &geometry, ple_geometry)?)
                }
                _ => None,
            },
        });
    }
    Ok(Qwen4Model {
        geometry,
        weights: Qwen4DenseWeights {
            embedding: values(path, &map, "token_embd.weight", &[hidden, vocab])?,
            layers: layers.into(),
            hc_head: hc_mixer(path, &map, "output_hc", &geometry, false)?,
            output_head,
            mtp,
        },
    })
}

/// The always-on shared expert of a MoE block.
fn shared_expert(
    path: &Path,
    map: &GgufMap,
    prefix: &str,
    hidden: usize,
    ffn: usize,
) -> Result<Qwen4ExpertWeights, LlmError> {
    Ok(Qwen4ExpertWeights {
        gate_up: fused_gate_up(
            path,
            map,
            &format!("{prefix}ffn_gate_shexp.weight"),
            &format!("{prefix}ffn_up_shexp.weight"),
            hidden,
            ffn,
        )?,
        down: matrix(
            path,
            map,
            &format!("{prefix}ffn_down_shexp.weight"),
            ffn,
            hidden,
        )?,
    })
}

/// Options controlling Qwen4 lazy-load construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4LoadOptions {
    /// Dequantized host-expert cache budget in bytes. `0` disables caching
    /// (default), preserving one-expert-at-a-time staging.
    pub host_expert_cache_bytes: usize,
    /// Materialize the MTP draft sidecar and enable MTP drafting for the
    /// loaded pipeline. Default: false (draft-only weights stay unread).
    pub mtp: bool,
}

impl Default for Qwen4LoadOptions {
    fn default() -> Self {
        Self {
            host_expert_cache_bytes: super::moe_offload::DEFAULT_EXPERT_CACHE_BYTES,
            mtp: false,
        }
    }
}

/// Load a Qwen4 checkpoint with layer-at-a-time residency: only the tensor
/// tables, the shared tensors and one block at a time are in memory.
///
/// # Errors
///
/// [`LlmError::Load`] for any metadata or shared-tensor rejection; block
/// tensors are validated when the forward pass materializes them.
pub fn load_lazy(path: &Path) -> Result<Qwen4Model, LlmError> {
    load_lazy_with_options(path, Qwen4LoadOptions::default())
}

/// Load a Qwen4 checkpoint with layer-at-a-time residency and explicit load
/// options (for example host-expert cache budget or MTP sidecar materialization).
///
/// # Errors
///
/// [`LlmError::Load`] for any metadata or shared-tensor rejection; block
/// tensors are validated when the forward pass materializes them.
pub fn load_lazy_with_options(
    path: &Path,
    options: Qwen4LoadOptions,
) -> Result<Qwen4Model, LlmError> {
    let store = std::sync::Arc::new(
        super::lazy::Qwen4LazyStore::open_with_host_expert_cache_bytes(
            path,
            options.host_expert_cache_bytes,
        )?,
    );
    let geometry = *store.geometry();
    let weights = std::sync::Arc::clone(&store).shared(options.mtp)?;
    Ok(Qwen4Model { geometry, weights })
}

#[cfg(test)]
#[path = "loader/tests.rs"]
mod tests;
