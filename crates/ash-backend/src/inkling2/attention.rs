//! Tiny Inkling-2 relative-bias GQA attention (host f32 CPU proof).
//!
//! Four query heads and two KV heads in the fixture, clipped-distance bias
//! table, per-query sink subtraction, Q/K/R L2 clipping, V RMS normalization
//! and causal/sliding masks. No `RoPE`, expert route or device dispatch.

use crate::VkError;

/// Visibility rule for one query row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionMask {
    /// All keys at or before the query position.
    Causal,
    /// At most `window` keys including the query itself.
    Sliding {
        /// Inclusive lookback count; must be non-zero.
        window: usize,
    },
}

/// Shape and clipping parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttentionGeometry {
    /// Number of query heads.
    pub q_heads: usize,
    /// Number of KV heads shared across query groups.
    pub kv_heads: usize,
    /// Width of one attention head.
    pub head_dim: usize,
    /// Number of clipped-distance bias slots.
    pub rel_slots: usize,
    /// Maximum L2 norm for queries and keys.
    pub qk_clip: f32,
    /// Maximum L2 norm for bias projections.
    pub rel_clip: f32,
    /// Epsilon added to RMS variance.
    pub eps: f32,
}

/// Caller-owned buffers for one attention call.
#[derive(Debug, Clone)]
pub struct AttentionInput<'a> {
    /// `[tokens, q_heads, head_dim]`.
    pub q: &'a [f32],
    /// `[keys, kv_heads, head_dim]`.
    pub k: &'a [f32],
    /// `[keys, kv_heads, head_dim]`.
    pub v: &'a [f32],
    /// `[tokens, q_heads, head_dim]`, projected onto the bias table.
    pub r: &'a [f32],
    /// `[q_heads, head_dim]`.
    pub q_scale: &'a [f32],
    /// `[q_heads, head_dim]`.
    pub r_scale: &'a [f32],
    /// `[kv_heads, head_dim]`.
    pub v_gain: &'a [f32],
    /// `[rel_slots, head_dim]`.
    pub rel_bias: &'a [f32],
    /// `[tokens, q_heads]` sink logit subtracted from every score.
    pub sink: &'a [f32],
    /// Number of query tokens.
    pub tokens: usize,
    /// Number of visible keys.
    pub keys: usize,
    /// Shape and clipping parameters.
    pub geometry: AttentionGeometry,
    /// Per-query visibility rule.
    pub mask: AttentionMask,
}

fn err(field: &str, detail: impl std::fmt::Display) -> VkError {
    VkError::Device(format!("inkling2 attention: {field} {detail}"))
}

fn require_len(actual: usize, expected: usize, field: &str) -> Result<(), VkError> {
    if actual == expected {
        Ok(())
    } else {
        Err(err(field, format!("length {actual} must be {expected}")))
    }
}

fn validate(input: &AttentionInput<'_>) -> Result<(), VkError> {
    let g = input.geometry;
    for (value, field) in [
        (input.tokens, "tokens"),
        (input.keys, "keys"),
        (g.q_heads, "q_heads"),
        (g.kv_heads, "kv_heads"),
        (g.head_dim, "head_dim"),
        (g.rel_slots, "rel_slots"),
    ] {
        if value == 0 {
            return Err(err(field, "must be non-zero"));
        }
    }
    if !g.q_heads.is_multiple_of(g.kv_heads) {
        return Err(err(
            "kv_heads",
            format!("{} cannot group {} query heads", g.kv_heads, g.q_heads),
        ));
    }
    if let AttentionMask::Sliding { window } = input.mask
        && window == 0
    {
        return Err(err("window", "must be non-zero"));
    }
    for (value, field) in [
        (g.qk_clip, "qk_clip"),
        (g.rel_clip, "rel_clip"),
        (g.eps, "eps"),
    ] {
        if !value.is_finite() || value <= 0.0 {
            return Err(err(field, "must be finite and positive"));
        }
    }
    let q_len = input.tokens * g.q_heads * g.head_dim;
    let kv_len = input.keys * g.kv_heads * g.head_dim;
    require_len(input.q.len(), q_len, "q")?;
    require_len(input.r.len(), q_len, "r")?;
    require_len(input.k.len(), kv_len, "k")?;
    require_len(input.v.len(), kv_len, "v")?;
    require_len(input.q_scale.len(), g.q_heads * g.head_dim, "q_scale")?;
    require_len(input.r_scale.len(), g.q_heads * g.head_dim, "r_scale")?;
    require_len(input.v_gain.len(), g.kv_heads * g.head_dim, "v_gain")?;
    require_len(input.rel_bias.len(), g.rel_slots * g.head_dim, "rel_bias")?;
    require_len(input.sink.len(), input.tokens * g.q_heads, "sink")?;
    for (slice, field) in [
        (input.q, "q"),
        (input.k, "k"),
        (input.v, "v"),
        (input.r, "r"),
        (input.q_scale, "q_scale"),
        (input.r_scale, "r_scale"),
        (input.v_gain, "v_gain"),
        (input.rel_bias, "rel_bias"),
        (input.sink, "sink"),
    ] {
        if !slice.iter().all(|value| value.is_finite()) {
            return Err(err(field, "must be finite"));
        }
    }
    Ok(())
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn clip_l2(row: &mut [f32], threshold: f32) {
    let norm = row.iter().map(|value| value * value).sum::<f32>().sqrt();
    let factor = (threshold / (norm + 1e-6)).min(1.0);
    if factor < 1.0 {
        for value in row.iter_mut() {
            *value *= factor;
        }
    }
}

fn rms(row: &[f32], gain: &[f32], eps: f32, out: &mut [f32]) {
    #[allow(
        clippy::cast_precision_loss,
        reason = "row length is a small exact count"
    )]
    let mean = row.iter().map(|value| value * value).sum::<f32>() / row.len() as f32;
    let inv = (mean + eps).sqrt().recip();
    for (target, (&value, &scale)) in out.iter_mut().zip(row.iter().zip(gain)) {
        *target = value * inv * scale;
    }
}

/// Compute `[tokens, q_heads, head_dim]` attention output.
pub fn attention(input: &AttentionInput<'_>) -> Result<Vec<f32>, VkError> {
    validate(input)?;
    let g = input.geometry;
    let group = g.q_heads / g.kv_heads;
    #[allow(
        clippy::cast_precision_loss,
        reason = "head dimension is a small exact count"
    )]
    let scale = (g.head_dim as f32).sqrt().recip();
    let mut out = vec![0.0_f32; input.tokens * g.q_heads * g.head_dim];
    let mut q_buf = vec![0.0_f32; g.head_dim];
    let mut k_buf = vec![0.0_f32; g.head_dim];
    let mut v_buf = vec![0.0_f32; g.head_dim];
    let mut r_buf = vec![0.0_f32; g.head_dim];
    let mut visible = Vec::with_capacity(input.keys);
    let mut scores = Vec::with_capacity(input.keys + 1);

    for token in 0..input.tokens {
        for head in 0..g.q_heads {
            let kv_head = head / group;
            let q_off = (token * g.q_heads + head) * g.head_dim;
            q_buf.copy_from_slice(&input.q[q_off..q_off + g.head_dim]);
            for (index, value) in q_buf.iter_mut().enumerate() {
                *value *= input.q_scale[head * g.head_dim + index];
            }
            clip_l2(&mut q_buf, g.qk_clip);
            r_buf.copy_from_slice(&input.r[q_off..q_off + g.head_dim]);
            for (index, value) in r_buf.iter_mut().enumerate() {
                *value *= input.r_scale[head * g.head_dim + index];
            }
            clip_l2(&mut r_buf, g.rel_clip);

            let sink = input.sink[token * g.q_heads + head];
            visible.clear();
            scores.clear();
            scores.push(0.0_f32); // sink logit after subtraction
            for key in 0..input.keys {
                let distance = token.abs_diff(key);
                let allowed = match input.mask {
                    AttentionMask::Causal => key <= token,
                    AttentionMask::Sliding { window } => key <= token && distance < window,
                };
                if !allowed {
                    continue;
                }
                let k_off = (key * g.kv_heads + kv_head) * g.head_dim;
                k_buf.copy_from_slice(&input.k[k_off..k_off + g.head_dim]);
                clip_l2(&mut k_buf, g.qk_clip);
                let bucket = distance.min(g.rel_slots - 1);
                let bias = dot(
                    &r_buf,
                    &input.rel_bias[bucket * g.head_dim..(bucket + 1) * g.head_dim],
                );
                scores.push(dot(&q_buf, &k_buf) * scale + bias - sink);
                visible.push(key);
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|score| (score - max).exp()).collect();
            let total: f32 = weights.iter().sum();
            for (key, &unnormalized) in visible.iter().zip(weights.iter().skip(1)) {
                let v_off = (key * g.kv_heads + kv_head) * g.head_dim;
                rms(
                    &input.v[v_off..v_off + g.head_dim],
                    &input.v_gain[kv_head * g.head_dim..(kv_head + 1) * g.head_dim],
                    g.eps,
                    &mut v_buf,
                );
                let probability = unnormalized / total;
                for (index, target) in out[q_off..q_off + g.head_dim].iter_mut().enumerate() {
                    *target += probability * v_buf[index];
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
#[path = "attention/tests.rs"]
mod tests;
