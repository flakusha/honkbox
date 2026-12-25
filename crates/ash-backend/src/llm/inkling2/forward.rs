//! Deterministic `inkling2_loop` forward pass and 48-visit session state.
//!
//! Uses the loaded GGUF weights and the derived [`Schedule`] directly:
//! token embedding, RMS norms, gated GQA with per-head sinks, sigmoid top-k
//! MoE with the vendor SiTU activation, loop control gates and a softcapped
//! output head. Short convolutions, relative logit biases, log-scaled
//! positions, `attn_q_clip` and residual-block stream mixing are admitted
//! from metadata but not evaluated in this I-A1 reference forward; see
//! `.tmp/intercom/FIXED-step4-i-a1-inkling2-mini-2026-12-25.md`.

use super::loader::{
    Inkling2Model, Inkling2StateBytes, ResidentWeight, WeightSource, visit_kv_tokens,
};
use crate::inkling2::{Schedule, Visit};
use crate::matmul::MatMul;
use honkbox_llm_worker::LlmError;
use std::sync::Arc;

const QK_CLIP: f32 = 22.627_417;

fn decode_error(detail: impl std::fmt::Display) -> LlmError {
    LlmError::Decode(format!("ash-llm inkling2: {detail}"))
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn softmax(values: &[f32]) -> Vec<f32> {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = values.iter().map(|&value| (value - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|&value| value / sum).collect()
}

#[allow(clippy::cast_precision_loss)] // model dimensions are <= 4096, exact in f32
fn rmsnorm(values: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let sum: f32 = values.iter().map(|&value| value * value).sum();
    let scale = 1.0 / (sum / values.len() as f32 + eps).sqrt();
    values
        .iter()
        .zip(weight)
        .map(|(&value, &gain)| value * scale * gain)
        .collect()
}

fn matvec(matmul: &MatMul, weight: &ResidentWeight, lhs: &[f32]) -> Result<Vec<f32>, LlmError> {
    weight.run(matmul, lhs, 1)
}

fn push_kv(
    slot: &mut (Vec<f32>, Vec<f32>),
    key: &[f32],
    value: &[f32],
    dim: usize,
    capacity: usize,
    position: usize,
) -> usize {
    let len = position.min(capacity);
    if len == capacity {
        slot.0.copy_within(dim.., 0);
        slot.1.copy_within(dim.., 0);
    }
    let index = len.min(capacity - 1);
    slot.0[index * dim..(index + 1) * dim].copy_from_slice(key);
    slot.1[index * dim..(index + 1) * dim].copy_from_slice(value);
    position.saturating_add(1).min(capacity)
}

/// One session's per-visit KV and recurrent state.
pub struct Inkling2Session {
    model: Arc<Inkling2Model>,
    schedule: Schedule,
    /// `(K, V)` f32 ring buffers per visit slot, `[tokens, kv_dim]`.
    kv: Vec<(Vec<f32>, Vec<f32>)>,
    /// One recurrent message vector `[hidden]` per visit slot.
    recurrent: Vec<Vec<f32>>,
    position: usize,
}

impl Inkling2Session {
    /// Allocate one 48-visit state for `model`.
    pub fn new(model: Arc<Inkling2Model>) -> Result<Self, LlmError> {
        let schedule = model.geometry.schedule()?;
        let geometry = &model.geometry;
        let kv = schedule
            .visits
            .iter()
            .map(|visit| {
                let capacity = visit_kv_tokens(geometry, visit.global);
                (
                    vec![0.0; capacity * geometry.kv_dim()],
                    vec![0.0; capacity * geometry.kv_dim()],
                )
            })
            .collect();
        let recurrent = vec![vec![0.0; geometry.hidden]; schedule.visits.len()];
        Ok(Self {
            model,
            schedule,
            kv,
            recurrent,
            position: 0,
        })
    }

    /// Exact byte budget of the session and model.
    pub fn state_bytes(&self) -> Result<Inkling2StateBytes, LlmError> {
        self.model.state_bytes()
    }

    /// Number of tokens advanced in this session.
    #[must_use]
    pub fn position(&self) -> usize {
        self.position
    }

    /// Underlying loaded model (tokenizer / geometry / placement).
    #[must_use]
    pub fn model(&self) -> &Arc<Inkling2Model> {
        &self.model
    }

    /// Advance one token and return unpadded vocabulary logits.
    ///
    /// # Errors
    ///
    /// [`LlmError::Context`] past the admitted context, or named
    /// [`LlmError::Decode`] on any weight/read/dispatch failure.
    pub fn advance(&mut self, token: u32) -> Result<Vec<f32>, LlmError> {
        let context = self.model.geometry.context;
        let eps = self.model.geometry.eps;
        let vocab_unpadded = self.model.geometry.vocab_unpadded;
        let cap = self.model.geometry.final_logit_softcapping;
        if self.position >= context {
            return Err(LlmError::Context(format!(
                "ash-llm inkling2: context {context} tokens exhausted"
            )));
        }
        let mut x = self.embed(token)?;
        x = rmsnorm(&x, &self.model.globals().token_embd_norm, eps);
        for index in 0..self.schedule.visits.len() {
            let visit = self.schedule.visits[index];
            x = self.visit(visit, index, &x)?;
        }
        let mut out = rmsnorm(&x, &self.model.globals().output_norm, eps);
        for (value, query) in out.iter_mut().zip(&self.model.globals().output_res_query) {
            *value += *query;
        }
        let logits = matvec(self.model.matmul(), &self.model.globals().output, &out)?;
        let logits = &logits[..vocab_unpadded];
        let logits: Vec<f32> = if cap > 0.0 {
            logits
                .iter()
                .map(|&value| cap * (value / cap).tanh())
                .collect()
        } else {
            logits.to_vec()
        };
        self.position += 1;
        Ok(logits)
    }

    fn embed(&self, token: u32) -> Result<Vec<f32>, LlmError> {
        let hidden = self.model.geometry.hidden;
        let vocab = self.model.geometry.vocab;
        if token as usize >= vocab {
            return Err(decode_error(format!("token {token} outside vocab {vocab}")));
        }
        match self.model.globals().token_embd.source() {
            WeightSource::F32(values) => {
                Ok(values[token as usize * hidden..(token as usize + 1) * hidden].to_vec())
            }
            WeightSource::Q8(bytes) => {
                let row_bytes = (hidden / 32) * 34;
                let start = token as usize * row_bytes;
                let mut row = vec![0.0; hidden];
                crate::checkpoint::decode_gguf_row(8, &bytes[start..start + row_bytes], &mut row)
                    .map_err(|error| decode_error(format!("embed row {token}: {error}")))?;
                Ok(row)
            }
        }
    }

    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn visit(&mut self, visit: Visit, index: usize, x: &[f32]) -> Result<Vec<f32>, LlmError> {
        let geometry = &self.model.geometry;
        let layer = &self.model.layers()[visit.layer];
        let matmul = self.model.matmul();
        let norm = layer.attn_norm.as_deref().unwrap_or(&layer.ffn_norm);
        let normed = rmsnorm(x, norm, geometry.eps);
        let query = matvec(matmul, &layer.attn_q, &normed)?;
        let key = matvec(matmul, &layer.attn_k, &normed)?;
        let value = matvec(matmul, &layer.attn_v, &normed)?;
        let gate = matvec(matmul, &layer.attn_gate, &normed)?;
        let sinks = matvec(matmul, &layer.attn_sink_proj, &normed)?;

        let dim = geometry.head_dim;
        let kv_dim = geometry.kv_dim();
        let group = geometry.q_heads / geometry.kv_heads;
        let capacity = visit_kv_tokens(geometry, visit.global);
        let valid = push_kv(
            &mut self.kv[index],
            &key,
            &value,
            kv_dim,
            capacity,
            self.position,
        );
        let (kv_k, kv_v) = &self.kv[index];

        let scale = 1.0 / (dim as f32).sqrt();
        let mut attn = vec![0.0; geometry.q_dim()];
        for head in 0..geometry.q_heads {
            let kv_head = head / group;
            let q_head = &query[head * dim..(head + 1) * dim];
            let mut scores = Vec::with_capacity(valid + 1);
            for token in 0..valid {
                let key =
                    &kv_k[token * kv_dim + kv_head * dim..token * kv_dim + (kv_head + 1) * dim];
                scores.push(q_head.iter().zip(key).map(|(&a, &b)| a * b).sum::<f32>() * scale);
            }
            scores.push(-sinks[head]);
            let probs = softmax(&scores);
            let mut mixed = vec![0.0; dim];
            for (token, &prob) in probs[..valid].iter().enumerate() {
                let value =
                    &kv_v[token * kv_dim + kv_head * dim..token * kv_dim + (kv_head + 1) * dim];
                for (out, &weight) in mixed.iter_mut().zip(value) {
                    *out += prob * weight;
                }
            }
            for (offset, &value) in mixed.iter().enumerate() {
                let channel = head * dim + offset;
                let gated = (gate[channel] / QK_CLIP).tanh() * QK_CLIP;
                attn[channel] = value * sigmoid(gated);
            }
        }
        let attn_out = matvec(matmul, &layer.attn_output, &attn)?;
        let mut residual: Vec<f32> = x.iter().zip(&attn_out).map(|(&a, &b)| a + b).collect();

        // Core loop control gate mixes the previous pass's message into this visit.
        if visit.pass.is_some()
            && let Some(controls) = &layer.controls
        {
            let message = self.recurrent[index].clone();
            let mut joined = Vec::with_capacity(2 * geometry.hidden);
            joined.extend_from_slice(&residual);
            joined.extend_from_slice(&message);
            let control_gate = matvec(matmul, &controls.down[3], &joined)?;
            let gain = matvec(matmul, &controls.gain[3], &control_gate)?;
            let forget = matvec(matmul, &controls.forget[3], &control_gate)?;
            let cur = residual.clone();
            for (((out, &before), &msg), (&g, &f)) in residual
                .iter_mut()
                .zip(&cur)
                .zip(&message)
                .zip(gain.iter().zip(&forget))
            {
                *out = (1.0 - f.tanh()) * before + g.tanh() * msg;
            }
            self.recurrent[index].copy_from_slice(&residual);
        }

        // Sigmoid top-k MoE with the exact vendor SiTU activation.
        let moe_in = rmsnorm(&residual, &layer.ffn_norm, geometry.eps);
        let router = matvec(matmul, &layer.ffn_gate_inp, &moe_in)?;
        let mut scored: Vec<(usize, f32)> = router
            .iter()
            .zip(&layer.exp_probs_b)
            .enumerate()
            .map(|(expert, (&score, &bias))| (expert, sigmoid(score * geometry.route_scale + bias)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
        let selected = &scored[..geometry.experts_used];
        let total: f32 = selected.iter().map(|(_, weight)| weight).sum();
        let ffn = geometry.expert_ffn;
        let hidden = geometry.hidden;
        let beta = geometry.situ_beta;
        let linear_beta = geometry.situ_linear_beta;
        for &(expert, weight) in selected {
            let (gate_up, down) = layer.experts.read(expert)?;
            let gu = matmul
                .run(&moe_in, &gate_up, 1, hidden, 2 * ffn)
                .map_err(|error| decode_error(format!("gate_up expert {expert}: {error}")))?;
            let mut act = vec![0.0; ffn];
            for (index, out) in act.iter_mut().enumerate() {
                let gate = gu[index];
                let up = gu[ffn + index];
                let gate_branch = beta * (gate / beta).tanh() * sigmoid(gate);
                let up_branch = if linear_beta > 0.0 {
                    linear_beta * (up / linear_beta).tanh()
                } else {
                    up
                };
                *out = gate_branch * up_branch;
            }
            let expert_out = matmul
                .run(&act, &down, 1, ffn, hidden)
                .map_err(|error| decode_error(format!("down expert {expert}: {error}")))?;
            let scale = weight / total;
            for (out, &value) in residual.iter_mut().zip(&expert_out) {
                *out += scale * value;
            }
        }
        Ok(residual)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_sums_to_one_and_sigmoid_is_bounded() {
        let probs = softmax(&[1.0, 2.0, 3.0]);
        assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(probs.windows(2).all(|pair| pair[0] <= pair[1]));
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
    }
}
