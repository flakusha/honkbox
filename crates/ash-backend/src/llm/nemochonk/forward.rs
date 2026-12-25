//! Deterministic `nemochonk` forward pass and request-local decode state.
//!
//! Ports the upstream `80ca635e` `models/nemochonk.cpp` trunk: 3-stream
//! hyper-connections, 32 GDP/Mamba2 recurrent blocks (4-tap depthwise conv,
//! gated delta rule with r=3 Householder steps), 8 MQA blocks with a dense
//! causal mask, 28 latent-768 sigmoid-routed MoE blocks with ReLU² experts,
//! 4 dense ReLU² FFN blocks and an RMSNorm output head.
//!
//! ponytail: the lightning indexer is intentionally not evaluated because the
//! session caps KV at `MAX_KV_TOKENS == indexer_top_k == 2048`, where upstream
//! `build_indexer_mask` returns a null (dense causal) mask. MTP requires a
//! separate `--mtp` draft GGUF and is not admitted.

// Math notation d/v/r/k/h/q mirrors upstream nemochonk.cpp; dims fit f32.
#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
use super::admit::Geometry;
use super::loader::{
    AttnWeights, DenseWeight, FfnWeights, GdpWeights, MoeWeights, MqaWeights, NemochonkModel,
};
use crate::matmul::MatMul;
use honkbox_llm_worker::LlmError;
use std::sync::Arc;

fn decode_error(detail: impl std::fmt::Display) -> LlmError {
    LlmError::Decode(format!("ash-llm nemochonk: {detail}"))
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn silu(value: f32) -> f32 {
    value * sigmoid(value)
}

fn softplus(value: f32) -> f32 {
    if value > 20.0 {
        value
    } else {
        value.exp().ln_1p()
    }
}

fn softmax(values: &[f32]) -> Vec<f32> {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = values.iter().map(|&value| (value - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|&value| value / sum).collect()
}

#[allow(clippy::cast_precision_loss)] // model dimensions are exact in f32
fn rmsnorm(values: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let sum: f32 = values.iter().map(|&value| value * value).sum();
    let scale = 1.0 / (sum / values.len() as f32 + eps).sqrt();
    values
        .iter()
        .zip(weight)
        .map(|(&value, &gain)| value * scale * gain)
        .collect()
}

fn plain_rmsnorm(values: &[f32], eps: f32) -> Vec<f32> {
    let sum: f32 = values.iter().map(|&value| value * value).sum();
    let scale = 1.0 / (sum / values.len() as f32 + eps).sqrt();
    values.iter().map(|&value| value * scale).collect()
}

/// `build_gdn_l2_norm`: `x / sqrt(sum(x^2) + eps)`.
pub(crate) fn l2_norm(values: &[f32], eps: f32) -> Vec<f32> {
    let sum: f32 = values.iter().map(|&value| value * value).sum();
    let scale = 1.0 / (sum + eps).sqrt();
    values.iter().map(|&value| value * scale).collect()
}

#[must_use]
pub(crate) fn relu_sqr_value(value: f32, clamp: f32) -> f32 {
    value.clamp(0.0, clamp).powi(2)
}

fn matvec(matmul: &MatMul, weight: &DenseWeight, lhs: &[f32]) -> Result<Vec<f32>, LlmError> {
    weight.run(matmul, lhs, 1)
}

fn push_kv(
    slot: &mut (Vec<f32>, Vec<f32>),
    key: &[f32],
    value: &[f32],
    dim: usize,
    capacity: usize,
) {
    if slot.0.len() == capacity * dim {
        slot.0.copy_within(dim.., 0);
        slot.1.copy_within(dim.., 0);
        slot.0[(capacity - 1) * dim..capacity * dim].copy_from_slice(key);
        slot.1[(capacity - 1) * dim..capacity * dim].copy_from_slice(value);
    } else {
        slot.0.extend_from_slice(key);
        slot.1.extend_from_slice(value);
    }
}

/// One session's GDP recurrent states, conv histories and MQA KV ring buffers.
pub struct NemochonkSession {
    model: Arc<NemochonkModel>,
    /// Per GDP layer: `h` matrices `M[j*d + i] = S[i][j]`.
    gdp_state: Vec<Vec<f32>>,
    /// Per GDP layer: `(k-1) * channels` most recent qkv vectors, oldest first.
    conv_history: Vec<Vec<f32>>,
    /// Per MQA layer: `(K, V)` f32 ring buffers `[tokens, head_k]` (kv_heads=1).
    mqa_kv: Vec<(Vec<f32>, Vec<f32>)>,
    kv_len: usize,
    position: usize,
}

impl NemochonkSession {
    /// Allocate one request-local decode state for `model`.
    pub fn new(model: Arc<NemochonkModel>) -> Result<Self, LlmError> {
        let g = &model.geometry;
        let mut gdp_state = Vec::new();
        let mut conv_history = Vec::new();
        let mut mqa_kv = Vec::new();
        for layer in &model.layers {
            match &layer.attn {
                AttnWeights::Recurrent(_) => {
                    gdp_state.push(vec![
                        0.0;
                        g.ssm_group_count * g.ssm_state_size * g.ssm_state_size
                    ]);
                    conv_history.push(vec![0.0; (g.ssm_conv_kernel - 1) * g.gdp_channels()]);
                }
                AttnWeights::Mqa(_) => mqa_kv.push((
                    Vec::with_capacity(super::loader::MAX_KV_TOKENS * g.head_k),
                    Vec::with_capacity(super::loader::MAX_KV_TOKENS * g.head_v),
                )),
            }
        }
        Ok(Self {
            model,
            gdp_state,
            conv_history,
            mqa_kv,
            kv_len: 0,
            position: 0,
        })
    }

    /// Exact byte budget of the session and model.
    pub fn state_bytes(&self) -> Result<super::loader::NemochonkStateBytes, LlmError> {
        Ok(self.model.state_bytes)
    }

    /// Number of tokens advanced in this session.
    #[must_use]
    pub fn position(&self) -> usize {
        self.position
    }

    /// Underlying loaded model.
    #[must_use]
    pub fn model(&self) -> &Arc<NemochonkModel> {
        &self.model
    }

    /// Advance one token and return unpadded vocabulary logits.
    ///
    /// # Errors
    ///
    /// [`LlmError::Context`] past the capped context, or named
    /// [`LlmError::Decode`] on any weight/read/dispatch failure.
    pub fn advance(&mut self, token: u32) -> Result<Vec<f32>, LlmError> {
        let model = Arc::clone(&self.model);
        let g = model.geometry.clone();
        let cap = g.context.min(super::loader::MAX_KV_TOKENS);
        if self.position >= cap {
            return Err(LlmError::Context(format!(
                "ash-llm nemochonk: context {cap} tokens exhausted"
            )));
        }
        // Upstream `build_trunk` repeats the current token embedding into
        // `n_stream` streams; streams live within one token's layer stack.
        let mut streams = vec![model.embedding(token as usize)?; g.hc_count];
        let mut gdp = 0;
        let mut mqa = 0;
        for layer in &model.layers {
            let cur = hc_read(
                &streams,
                &layer.hc_attn_read,
                &layer.attn_norm,
                g.norm_rms_eps,
            );
            let shortcut = match &layer.ffn {
                Some(FfnWeights::Moe(m)) => Some(hc_read(
                    &streams,
                    &m.hc_moe_read,
                    &m.ffn_pre_exp_norm,
                    g.norm_rms_eps,
                )),
                _ => None,
            };
            let update = match &layer.attn {
                AttnWeights::Recurrent(w) => {
                    let out = self.gdp_forward(w, &cur, &g, gdp)?;
                    gdp += 1;
                    out
                }
                AttnWeights::Mqa(w) => {
                    let out = self.mqa_forward(w, &cur, &g, mqa)?;
                    mqa += 1;
                    out
                }
            };
            hc_write(
                &mut streams,
                &layer.hc_attn_mix,
                &layer.hc_attn_write,
                &update,
            );
            if let Some(ffn) = &layer.ffn {
                let (norm, hc_read_w, hc_write_w, hc_mix_w) = match ffn {
                    FfnWeights::Dense(d) => (&d.norm, &d.hc_read, &d.hc_write, &d.hc_mix),
                    FfnWeights::Moe(m) => (&m.norm, &m.hc_read, &m.hc_write, &m.hc_mix),
                };
                let ffn_in = hc_read(&streams, hc_read_w, norm, g.norm_rms_eps);
                let ffn_out = match ffn {
                    FfnWeights::Dense(d) => dense_ffn(d, &ffn_in, &g, &model.matmul)?,
                    FfnWeights::Moe(m) => {
                        moe_forward(m, &ffn_in, shortcut.as_deref(), &g, &model.matmul)?
                    }
                };
                hc_write(&mut streams, hc_mix_w, hc_write_w, &ffn_out);
            }
        }
        if mqa > 0 {
            self.kv_len = (self.kv_len + 1).min(super::loader::MAX_KV_TOKENS);
        }
        let out = hc_read(
            &streams,
            &model.hc_head_read,
            &model.output_norm,
            g.norm_rms_eps,
        );
        let logits = matvec(&model.matmul, &model.output, &out)?;
        self.position += 1;
        Ok(logits)
    }

    #[allow(clippy::too_many_lines)] // linear reading of the GDP kernel steps
    fn gdp_forward(
        &mut self,
        w: &GdpWeights,
        x: &[f32],
        g: &Geometry,
        index: usize,
    ) -> Result<Vec<f32>, LlmError> {
        let matmul = &self.model.matmul;
        let h = g.ssm_group_count;
        let dh = g.ssm_state_size;
        let d = g.gdp_d();
        let v = g.gdp_v();
        let dv = v / h;
        let r = g.ssm_householder_count;
        let k = g.ssm_conv_kernel;
        let channels = g.gdp_channels();
        let wq = matvec(matmul, &w.attn_q, x)?;
        let wk = matvec(matmul, &w.attn_k, x)?;
        let wv = matvec(matmul, &w.attn_v, x)?;
        let mut qkv = Vec::with_capacity(channels);
        qkv.extend_from_slice(&wq);
        qkv.extend_from_slice(&wk);
        qkv.extend_from_slice(&wv);

        let hist = &mut self.conv_history[index];
        let mut conv_in = Vec::with_capacity(k * channels);
        conv_in.extend_from_slice(&hist[..(k - 1) * channels]);
        conv_in.extend_from_slice(&qkv);
        let mut mixed = vec![0.0; channels];
        for c in 0..channels {
            let mut acc = 0.0;
            for t in 0..k {
                acc += conv_in[t * channels + c] * w.ssm_conv1d[t * channels + c];
            }
            mixed[c] = silu(acc);
        }
        hist.copy_within(channels.., 0);
        hist[(k - 2) * channels..(k - 1) * channels].copy_from_slice(&qkv);

        let q_l2 = l2_norm(&mixed[..d], g.norm_eps);
        let alpha = matvec(matmul, &w.ssm_alpha, x)?;
        let beta_raw = matvec(matmul, &w.ssm_beta, x)?;
        let mut out = gdp_delta_steps(
            &mut self.gdp_state[index],
            dh,
            dv,
            h,
            r,
            &q_l2,
            &mixed,
            &beta_raw,
            &alpha,
            &w.ssm_dt_b,
            &w.ssm_a,
        );
        let gate = matvec(matmul, &w.attn_gate, x)?;
        for (value, &gain) in out.iter_mut().zip(&gate) {
            *value *= silu(gain);
        }
        let mut out = plain_rmsnorm(&out, g.norm_rms_eps);
        for (value, &gain) in out.iter_mut().zip(&w.ssm_norm) {
            *value *= gain;
        }
        matvec(matmul, &w.attn_output, &out)
    }

    fn mqa_forward(
        &mut self,
        w: &MqaWeights,
        x: &[f32],
        g: &Geometry,
        index: usize,
    ) -> Result<Vec<f32>, LlmError> {
        let matmul = &self.model.matmul;
        let qh = g.q_heads;
        let kv = g.kv_heads;
        let head_k = g.head_k;
        let head_v = g.head_v;
        let q = matvec(matmul, &w.attn_q, x)?;
        let k = matvec(matmul, &w.attn_k, x)?;
        let v = matvec(matmul, &w.attn_v, x)?;
        let slot = &mut self.mqa_kv[index];
        push_kv(slot, &k, &v, head_k, super::loader::MAX_KV_TOKENS);
        let len = self.kv_len + 1;
        let attn_out = mqa_attend(&q, &slot.0, &slot.1, len, qh, kv, head_k, head_v);
        matvec(matmul, &w.attn_output, &attn_out)
    }
}

pub(crate) fn hc_read(streams: &[Vec<f32>], weights: &[f32], norm: &[f32], eps: f32) -> Vec<f32> {
    let hidden = norm.len();
    let mut sum = vec![0.0; hidden];
    for (stream, &gain) in streams.iter().zip(weights) {
        for (out, &value) in sum.iter_mut().zip(stream) {
            *out += gain * value;
        }
    }
    rmsnorm(&sum, norm, eps)
}

pub(crate) fn hc_write(streams: &mut [Vec<f32>], mix: &[f32], weights: &[f32], update: &[f32]) {
    let hc = streams.len();
    let old = streams.to_vec();
    for (s, stream) in streams.iter_mut().enumerate() {
        for (i, value) in stream.iter_mut().enumerate() {
            *value = weights[s] * update[i];
            for k in 0..hc {
                *value += mix[s * hc + k] * old[k][i];
            }
        }
    }
}

pub(crate) fn dense_ffn(
    d: &super::loader::DenseFfnWeights,
    x: &[f32],
    g: &Geometry,
    matmul: &MatMul,
) -> Result<Vec<f32>, LlmError> {
    let up = matvec(matmul, &d.up, x)?;
    let act: Vec<f32> = up
        .iter()
        .map(|&value| relu_sqr_value(value, g.relu_clamp))
        .collect();
    matvec(matmul, &d.down, &act)
}

// ponytail: experts are decoded to dense f32 per token, so uploading 560 rhs
// matrices (~7 GiB) to Vulkan per token costs more than the dot product itself.
// Same sequential inner accumulation as matmul.comp; revisit with resident
// quantized experts if this path becomes throughput-critical.
fn vec_mat(lhs: &[f32], rhs: &[f32], cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; cols];
    for (i, &a) in lhs.iter().enumerate() {
        let row = &rhs[i * cols..(i + 1) * cols];
        for (acc, &b) in out.iter_mut().zip(row) {
            *acc += a * b;
        }
    }
    out
}

fn moe_forward(
    m: &MoeWeights,
    x: &[f32],
    routed: Option<&[f32]>,
    g: &Geometry,
    matmul: &MatMul,
) -> Result<Vec<f32>, LlmError> {
    let routed = routed.ok_or_else(|| decode_error("MoE layer without hc_moe_read shortcut"))?;
    let logits = matvec(matmul, &m.ffn_gate_inp, routed)?;
    let selected = moe_route(
        &logits,
        &m.exp_probs_b,
        g.n_expert_used,
        g.expert_weights_norm,
        g.expert_weights_scale,
    );
    let latent = matvec(matmul, &m.ffn_latent_down, routed)?;
    let mut accum = vec![0.0; g.moe_latent];
    for &(expert, weight) in &selected {
        let (up_rhs, down_rhs) = m.experts.read(expert)?;
        let up = vec_mat(&latent, &up_rhs, g.expert_ffn);
        let act: Vec<f32> = up
            .iter()
            .map(|&value| relu_sqr_value(value, g.relu_clamp))
            .collect();
        let out = vec_mat(&act, &down_rhs, g.moe_latent);
        for (acc, &value) in accum.iter_mut().zip(&out) {
            *acc += weight * value;
        }
    }
    let routed_out = matvec(
        matmul,
        &m.ffn_latent_up,
        &rmsnorm(&accum, &m.ffn_routed_norm, g.norm_rms_eps),
    )?;
    let shared_up = matvec(matmul, &m.up_shexp, x)?;
    let shared_act: Vec<f32> = shared_up
        .iter()
        .map(|&value| relu_sqr_value(value, g.relu_clamp))
        .collect();
    let mut shared_out = matvec(matmul, &m.down_shexp, &shared_act)?;
    for (out, &value) in shared_out.iter_mut().zip(&routed_out) {
        *out += value;
    }
    Ok(shared_out)
}
/// One token's `r` Householder delta-rule steps, matching upstream
/// `nemochonk.cpp::build_gdp` + `ggml_gated_delta_net_ext` (`state` is
/// transposed `M[j*dh + i] = S[i][j]`; decay applies on the last update).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gdp_delta_steps(
    state: &mut [f32],
    dh: usize,
    dv: usize,
    h: usize,
    r: usize,
    q_l2: &[f32],
    mixed: &[f32],
    beta_raw: &[f32],
    alpha: &[f32],
    dt_b: &[f32],
    ssm_a: &[f32],
) -> Vec<f32> {
    let d = h * dh;
    let v = h * dv;
    let scale = 1.0 / (dh as f32).sqrt();
    let mut out = vec![0.0; v];
    for step in 0..r {
        for group in 0..h {
            let k_start = d + step * d + group * dh;
            let k_step = l2_norm(&mixed[k_start..k_start + dh], 1e-6);
            let v_start = d + r * d + step * v + group * dv;
            let v_step = &mixed[v_start..v_start + dv];
            let beta = sigmoid(beta_raw[step * h + group]);
            let g_step = if step == r - 1 {
                softplus(alpha[group] + dt_b[group]) * ssm_a[group]
            } else {
                0.0
            };
            let s = &mut state[group * dh * dh..(group + 1) * dh * dh];
            let decay = g_step.exp();
            for value in s.iter_mut() {
                *value *= decay;
            }
            for j in 0..dh {
                let row = &mut s[j * dh..(j + 1) * dh];
                let dot: f32 = row.iter().zip(&k_step).map(|(&a, &b)| a * b).sum();
                let target = if j < dv { v_step[j] } else { 0.0 };
                let delta = (target - dot) * beta;
                for (a, &b) in row.iter_mut().zip(&k_step) {
                    *a += delta * b;
                }
            }
            if step == r - 1 {
                let q_step = &q_l2[group * dh..(group + 1) * dh];
                let out_group = &mut out[group * dv..(group + 1) * dv];
                for (j, slot) in out_group.iter_mut().enumerate() {
                    let dot: f32 = s[j * dh..(j + 1) * dh]
                        .iter()
                        .zip(q_step)
                        .map(|(&a, &b)| a * b)
                        .sum();
                    *slot = dot * scale;
                }
            }
        }
    }
    out
}

/// Dense causal MQA over the KV ring (upstream `build_indexer_mask` returns a
/// null mask whenever `n_kv <= indexer_top_k`; Ash caps KV at 2048 == top_k).
#[allow(clippy::too_many_arguments)]
pub(crate) fn mqa_attend(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    len: usize,
    qh: usize,
    kv: usize,
    head_k: usize,
    head_v: usize,
) -> Vec<f32> {
    let scale = 1.0 / (head_k as f32).sqrt();
    let mut attn_out = vec![0.0; qh * head_v];
    for head in 0..qh {
        let kv_head = head % kv;
        let q_slice = &q[head * head_k..(head + 1) * head_k];
        let mut scores = Vec::with_capacity(len);
        for token in 0..len {
            let k_slice = &keys[token * (kv * head_k) + kv_head * head_k
                ..token * (kv * head_k) + (kv_head + 1) * head_k];
            let dot: f32 = q_slice.iter().zip(k_slice).map(|(&a, &b)| a * b).sum();
            scores.push(dot * scale);
        }
        let probs = softmax(&scores);
        for (token, &weight) in probs.iter().enumerate() {
            let v_start = token * (kv * head_v) + kv_head * head_v;
            let dst = &mut attn_out[head * head_v..(head + 1) * head_v];
            for (out, &value) in dst.iter_mut().zip(&values[v_start..v_start + head_v]) {
                *out += weight * value;
            }
        }
    }
    attn_out
}

/// Latent sigmoid MoE routing: `probs = sigmoid(logits)`, top-`n_used` by
/// `probs + bias`, renormalise raw `probs` (clamped sum), then `scale`.
pub(crate) fn moe_route(
    logits: &[f32],
    bias: &[f32],
    n_used: usize,
    norm: bool,
    scale: f32,
) -> Vec<(usize, f32)> {
    let probs: Vec<f32> = logits.iter().map(|&value| sigmoid(value)).collect();
    let mut scored: Vec<(usize, f32)> = probs
        .iter()
        .zip(bias)
        .enumerate()
        .map(|(expert, (&prob, &b))| (expert, prob + b))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    let selected = &scored[..n_used];
    let mut weights: Vec<f32> = selected.iter().map(|&(expert, _)| probs[expert]).collect();
    if norm {
        let sum = weights.iter().sum::<f32>().max(6.103_515_6e-5);
        for weight in &mut weights {
            *weight /= sum;
        }
    }
    for weight in &mut weights {
        *weight *= scale;
    }
    selected
        .iter()
        .map(|&(expert, _)| expert)
        .zip(weights)
        .collect()
}
