//! Single-layer MTP (multi-token prediction) draft for the Qwen4 skeleton.
//!
//! The draft block is one hybrid QSA block over the hyper-connection streams,
//! fed per stream by `eh_proj([enorm(embedding(t)); hnorm_s(stream_s)])`: the
//! embedded token and the current stream state are normed, fused, and written
//! back into the streams before the block runs through the shared
//! [`hyper_connection_pre`]/[`hyper_connection_post`] mixers. The draft head is
//! a final hyper-connection mixer plus the model's own output projection.
//!
//! Drafts are only proposals: [`draft_and_verify`] checks them against the
//! target decode and commits the accepted prefix, so the target state is always
//! exactly what plain greedy decoding would have produced. The draft block uses
//! its own rope base (`mtp.rope_theta`, [`DEFAULT_MTP_ROPE_THETA`] unless the
//! checkpoint overrides it) while sharing the trunk's mrope sections.
//!
//! The draft sidecar is optional in a checkpoint; a policy that asks for MTP
//! drafting without one is refused by name ([`MtpAdmission::Refused`]), never
//! silently downgraded to full-model decode.

use super::qsa::QsaState;
use super::{
    Qwen4DenseWeights, Qwen4Geometry, Qwen4HyperConnectionWeights, Qwen4LayerState,
    Qwen4LayerWeights, embed_rows, hyper_connection_post, hyper_connection_pre, invalid,
    project_logits, require_finite, require_len, validate_hc,
};
use crate::VkError;
use crate::matmul::MatMul;
use crate::model::decoder_ops::rms_norm;
use honkbox_llm_worker::RequestCancel;

/// `mtp.rope_theta` from the Qwen4 config when the GGUF does not override it.
pub const DEFAULT_MTP_ROPE_THETA: f32 = 10_000_000.0;

/// Draft depth used when MTP is enabled without an explicit policy.
pub const DEFAULT_MTP_DRAFT_MAX: usize = 3;

/// Draft-side knobs, mirroring the worker's spec-decode policy surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpPolicy {
    /// Upper bound on drafted tokens per step (`--spec-draft-n-max`).
    pub n_draft_max: usize,
}

/// Admission of one MTP draft request: accepted with a draft depth, or refused
/// with the reason. There is no third, silent-fallback state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MtpAdmission {
    /// The checkpoint carries the draft sidecar; draft up to `n_draft`.
    Accepted {
        /// Draft depth for this request.
        n_draft: usize,
    },
    /// The request cannot run; the reason names what is missing.
    Refused(String),
}

impl MtpPolicy {
    /// Admit this policy against `weights`: a request without a draft sidecar
    /// (or with a zero depth) is refused loudly.
    #[must_use]
    pub fn admit(&self, weights: &Qwen4DenseWeights) -> MtpAdmission {
        if weights.mtp.is_none() {
            return MtpAdmission::Refused(
                "qwen4 MTP draft sidecar missing: the checkpoint has no nextn draft block"
                    .to_owned(),
            );
        }
        if self.n_draft_max == 0 {
            return MtpAdmission::Refused("n_draft_max must be at least 1".to_owned());
        }
        MtpAdmission::Accepted {
            n_draft: self.n_draft_max,
        }
    }
}

/// Weights of the single MTP draft block plus its draft head.
#[derive(Debug, Clone)]
pub struct MtpWeights {
    /// `nextn.enorm` gain `[hidden]` over the embedded token.
    pub enorm: Vec<f32>,
    /// `nextn.hnorm` per-stream gain `[hc_count * hidden]`, stream-major.
    pub hnorm: Vec<f32>,
    /// `nextn.eh_proj` `[2 * hidden, hidden]` fusing both norms per stream.
    pub eh_proj: Vec<f32>,
    /// Draft head mixer (`nextn.hc_head_*`); no residual write-back.
    pub hc_head: Qwen4HyperConnectionWeights,
    /// The single hybrid (QSA) draft block.
    pub layer: Qwen4LayerWeights,
    /// Rope base of the draft block (`mtp.rope_theta`).
    pub theta: f32,
}

impl MtpWeights {
    /// Validate every length against `geometry`; the draft block is always QSA.
    pub fn validate(&self, geometry: &Qwen4Geometry) -> Result<(), VkError> {
        let hidden = geometry.hidden;
        let hc_dim = geometry.hc_dim();
        require_len(self.enorm.len(), hidden, "mtp.enorm")?;
        require_len(self.hnorm.len(), hc_dim, "mtp.hnorm")?;
        require_len(
            self.eh_proj.len(),
            (2 * hidden)
                .checked_mul(hidden)
                .ok_or_else(|| invalid("mtp.eh_proj", "element count overflow"))?,
            "mtp.eh_proj",
        )?;
        for (name, values) in [
            ("enorm", &self.enorm),
            ("hnorm", &self.hnorm),
            ("eh_proj", &self.eh_proj),
        ] {
            require_finite(values, &format!("mtp.{name}"))?;
        }
        if !self.theta.is_finite() || self.theta <= 0.0 {
            return Err(invalid("mtp.theta", "must be finite and positive"));
        }
        validate_hc(geometry, &self.hc_head, "mtp.hc_head")?;
        if !self.hc_head.inject.is_empty() {
            return Err(invalid("mtp.hc_head.inject", "must be empty"));
        }
        if self.layer.gdn.is_some()
            || self.layer.attention.is_none()
            || self.layer.indexer.is_none()
        {
            return Err(invalid("mtp.layer", "must be a QSA block"));
        }
        if self.layer.ple.is_some() {
            return Err(invalid("mtp.layer", "must not carry PLE"));
        }
        if let Some(indexer) = &self.layer.indexer {
            indexer.validate(geometry)?;
        }
        validate_hc(geometry, &self.layer.hc_attn, "mtp.layer.hc_attn")?;
        validate_hc(geometry, &self.layer.hc_ffn, "mtp.layer.hc_ffn")?;
        self.layer.ffn.validate(geometry)
    }
}

/// Best-scoring index; the first maximum wins so ties are deterministic.
fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for (index, &value) in values.iter().enumerate() {
        if value > values[best] {
            best = index;
        }
    }
    best
}

/// Outcome of one draft/verify step.
#[derive(Debug, Clone, PartialEq)]
pub struct DraftVerify {
    /// Tokens the draft layer proposed, in order.
    pub drafted: Vec<u32>,
    /// Leading drafts the target confirmed.
    pub accepted: Vec<u32>,
    /// Target hidden row after each accepted token, in order: the row
    /// `accepted[j]` produces is `accepted_hidden[j]`, so the last one equals
    /// `hidden` when anything was accepted.
    pub accepted_hidden: Vec<Vec<f32>>,
    /// Target hidden row after the accepted prefix.
    pub hidden: Vec<f32>,
}

impl DraftVerify {
    /// Accepted drafts over drafted ones (`0.0` when nothing was drafted).
    #[must_use]
    pub fn acceptance(&self) -> f32 {
        if self.drafted.is_empty() {
            return 0.0;
        }
        self.accepted.len() as f32 / self.drafted.len() as f32
    }
}

/// Request-local MTP draft state: the draft block's QSA cache and the
/// hyper-connection streams.
///
/// The state trails the target by one token: it holds every token before the
/// `last_token` passed to [`draft_and_verify`], so the draft block can consume
/// that token itself. After a call it holds every token before the last
/// accepted token.
#[derive(Debug, Clone)]
pub struct MtpState {
    layer: Qwen4LayerState,
    streams: Vec<f32>,
}

impl MtpState {
    /// Validate the draft sidecar and allocate an empty draft cache.
    ///
    /// # Errors
    ///
    /// [`VkError`] when `weights.mtp` is absent or invalid.
    pub fn new(geometry: &Qwen4Geometry, weights: &Qwen4DenseWeights) -> Result<Self, VkError> {
        let mtp = weights
            .mtp
            .as_ref()
            .ok_or_else(|| invalid("mtp", "draft sidecar missing"))?;
        mtp.validate(geometry)?;
        Ok(Self {
            layer: Qwen4LayerState::Qsa(QsaState::new(geometry)?),
            streams: vec![0.0; geometry.hc_dim()],
        })
    }

    /// Tokens consumed by the draft block.
    #[must_use]
    pub fn len(&self) -> usize {
        self.layer.len()
    }

    /// Whether the draft block has consumed nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Deep copy of the cache and streams.
    #[must_use]
    pub fn copy(&self) -> Self {
        self.clone()
    }

    /// One draft step: fuse the token embedding with the streams, run the
    /// QSA block, and project the draft head into vocabulary logits.
    fn step(
        &mut self,
        token: u32,
        geometry: &Qwen4Geometry,
        weights: &Qwen4DenseWeights,
        mtp: &MtpWeights,
        cancel: &RequestCancel,
        matmul: Option<&MatMul>,
    ) -> Result<Vec<f32>, VkError> {
        let hidden = geometry.hidden;
        let hc = geometry.hc_count;
        let vocab = weights.embedding.len() / hidden;
        if token as usize >= vocab {
            return Err(invalid("token", "out of embedding range"));
        }
        let embedded = embed_rows(&[token], geometry, weights)?;
        let mut enorm = vec![0.0; hidden];
        rms_norm(
            &embedded[..hidden],
            &mut enorm,
            1,
            hidden,
            &mtp.enorm,
            geometry.eps,
        )?;
        let mut fused = vec![0.0; 2 * hidden];
        fused[..hidden].copy_from_slice(&enorm);
        for stream in 0..hc {
            let source = &embedded[stream * hidden..(stream + 1) * hidden];
            for dim in 0..hidden {
                fused[hidden + dim] = source[dim] * mtp.hnorm[stream * hidden + dim];
            }
            let block_in =
                super::project(&fused, &mtp.eh_proj, 1, 2 * hidden, hidden, matmul, None)?;
            let target = &mut self.streams[stream * hidden..(stream + 1) * hidden];
            target.copy_from_slice(&block_in);
        }

        // The draft block runs under its own rope base.
        let mut draft_geometry = *geometry;
        draft_geometry.theta = mtp.theta;
        let pre = hyper_connection_pre(&self.streams, &draft_geometry, &mtp.layer.hc_attn)?;
        let indexer = mtp
            .layer
            .indexer
            .as_ref()
            .ok_or_else(|| invalid("mtp.layer", "missing indexer"))?;
        let attention = mtp
            .layer
            .attention
            .as_ref()
            .ok_or_else(|| invalid("mtp.layer", "missing attention"))?;
        let delta = match &mut self.layer {
            Qwen4LayerState::Qsa(state) => {
                state.attend(&pre.mixed, &draft_geometry, attention, indexer, cancel)?
            }
            Qwen4LayerState::Gdn(_) => return Err(invalid("mtp.layer", "must be a QSA block")),
        };
        hyper_connection_post(&mut self.streams, &delta, &pre.inject, &draft_geometry)?;
        let pre = hyper_connection_pre(&self.streams, &draft_geometry, &mtp.layer.hc_ffn)?;
        let mut ffn_out = vec![0.0; hidden];
        mtp.layer
            .ffn
            .apply(&draft_geometry, &pre.mixed, &mut ffn_out)?;
        hyper_connection_post(&mut self.streams, &ffn_out, &pre.inject, &draft_geometry)?;
        require_finite(&self.streams, "mtp.streams")?;
        let head = hyper_connection_pre(&self.streams, &draft_geometry, &mtp.hc_head)?;
        head_logits(&head.mixed, &draft_geometry, weights, matmul)
    }

    /// Consume one token into the draft block, discarding its logits.
    fn advance(
        &mut self,
        token: u32,
        geometry: &Qwen4Geometry,
        weights: &Qwen4DenseWeights,
        mtp: &MtpWeights,
        cancel: &RequestCancel,
        matmul: Option<&MatMul>,
    ) -> Result<(), VkError> {
        self.step(token, geometry, weights, mtp, cancel, matmul)?;
        Ok(())
    }

    /// Consume `tokens` into the draft block, discarding their logits.
    ///
    /// # Errors
    ///
    /// [`VkError`] when `weights.mtp` is absent or any draft step fails.
    pub fn advance_tokens(
        &mut self,
        tokens: &[u32],
        geometry: &Qwen4Geometry,
        weights: &Qwen4DenseWeights,
        cancel: &RequestCancel,
        matmul: Option<&MatMul>,
    ) -> Result<(), VkError> {
        let mtp = weights
            .mtp
            .as_ref()
            .ok_or_else(|| invalid("mtp", "draft sidecar missing"))?;
        for &token in tokens {
            self.advance(token, geometry, weights, mtp, cancel, matmul)?;
        }
        Ok(())
    }

    /// Draft up to `n_draft` tokens greedily from `token`.
    fn draft(
        &mut self,
        token: u32,
        n_draft: usize,
        geometry: &Qwen4Geometry,
        weights: &Qwen4DenseWeights,
        mtp: &MtpWeights,
        cancel: &RequestCancel,
        matmul: Option<&MatMul>,
    ) -> Result<Vec<u32>, VkError> {
        let mut next = token;
        let mut drafted = Vec::with_capacity(n_draft);
        for _ in 0..n_draft {
            let logits = self.step(next, geometry, weights, mtp, cancel, matmul)?;
            let best = argmax(&logits);
            next = u32::try_from(best).map_err(|_| invalid("token", "exceeds u32"))?;
            drafted.push(next);
        }
        Ok(drafted)
    }
}

/// Draft from the MTP block and verify against the target, committing only the
/// accepted prefix.
///
/// `last_hidden` is the target hidden row of `last_token` (as returned by
/// [`super::Qwen4State::decode_token`]); the target state must already hold
/// `last_token`. Verification runs on a copy of the target state, so a rejected
/// draft never corrupts it, and the committed prefix is exactly the target's
/// greedy continuation.
///
/// # Errors
///
/// [`VkError`] naming the missing draft sidecar when the checkpoint has none,
/// or any decode failure; the target state is left unchanged on error.
pub fn draft_and_verify(
    target: &mut super::Qwen4State,
    mtp_state: &mut MtpState,
    policy: MtpPolicy,
    last_hidden: &[f32],
    last_token: u32,
    geometry: &Qwen4Geometry,
    weights: &Qwen4DenseWeights,
    cancel: &RequestCancel,
) -> Result<DraftVerify, VkError> {
    draft_and_verify_on(
        target,
        mtp_state,
        policy,
        last_hidden,
        last_token,
        geometry,
        weights,
        cancel,
        None,
    )
}

/// GPU twin of [`draft_and_verify`]: the MTP `eh_proj` fusion and every draft
/// head projection dispatch on the caller's device-bound [`MatMul`]; the draft
/// block, sampling and verification stay on the host. GPU errors propagate —
/// no CPU fallback.
///
/// # Errors
///
/// The same [`VkError`]s as [`draft_and_verify`], plus any dispatch or
/// device-admission failure from [`MatMul::run`].
#[allow(clippy::too_many_arguments)]
pub fn draft_and_verify_gpu(
    target: &mut super::Qwen4State,
    mtp_state: &mut MtpState,
    policy: MtpPolicy,
    last_hidden: &[f32],
    last_token: u32,
    geometry: &Qwen4Geometry,
    weights: &Qwen4DenseWeights,
    cancel: &RequestCancel,
    matmul: &MatMul,
) -> Result<DraftVerify, VkError> {
    draft_and_verify_on(
        target,
        mtp_state,
        policy,
        last_hidden,
        last_token,
        geometry,
        weights,
        cancel,
        Some(matmul),
    )
}

#[allow(clippy::too_many_arguments)]
fn draft_and_verify_on(
    target: &mut super::Qwen4State,
    mtp_state: &mut MtpState,
    policy: MtpPolicy,
    last_hidden: &[f32],
    last_token: u32,
    geometry: &Qwen4Geometry,
    weights: &Qwen4DenseWeights,
    cancel: &RequestCancel,
    matmul: Option<&MatMul>,
) -> Result<DraftVerify, VkError> {
    let n_draft = match policy.admit(weights) {
        MtpAdmission::Accepted { n_draft } => n_draft,
        MtpAdmission::Refused(reason) => return Err(invalid("mtp", &reason)),
    };
    let mtp = weights
        .mtp
        .as_ref()
        .ok_or_else(|| invalid("mtp", "draft sidecar missing"))?;
    require_len(last_hidden.len(), geometry.hidden, "last_hidden")?;

    let checkpoint = mtp_state.copy();
    let drafted = mtp_state.draft(last_token, n_draft, geometry, weights, mtp, cancel, matmul)?;

    // Verify on a copy: the target's next-token prediction must equal each
    // draft in turn. The first mismatch ends the accepted prefix.
    let mut probe = target.copy();
    let mut prediction = argmax(&head_logits(last_hidden, geometry, weights, matmul)?);
    let mut accepted = Vec::new();
    for &draft in &drafted {
        if usize::try_from(draft).ok() != Some(prediction) {
            break;
        }
        accepted.push(draft);
        let hidden = match matmul {
            Some(matmul) => probe.decode_token_gpu(draft, geometry, weights, matmul, cancel)?,
            None => probe.decode_token(draft, geometry, weights, cancel)?,
        };
        prediction = argmax(&head_logits(&hidden, geometry, weights, matmul)?);
    }

    // Commit the accepted prefix; the target is deterministic, so it lands on
    // exactly the probe's state. The queued hidden rows come from the committed
    // state, not the probe.
    let rows = if accepted.is_empty() {
        Vec::new()
    } else {
        match matmul {
            Some(matmul) => {
                target.decode_chunk_gpu(&accepted, geometry, weights, matmul, cancel)?
            }
            None => target.decode_chunk(&accepted, geometry, weights, cancel)?,
        }
    };
    let hidden = if rows.is_empty() {
        last_hidden.to_vec()
    } else {
        rows[rows.len() - geometry.hidden..].to_vec()
    };
    let accepted_hidden: Vec<Vec<f32>> =
        rows.chunks(geometry.hidden).map(<[f32]>::to_vec).collect();

    // Resync the draft state: replay the anchor and every accepted draft but
    // the last, keeping the one-token trail so the next call can consume the
    // last accepted token itself.
    *mtp_state = checkpoint;
    if !accepted.is_empty() {
        mtp_state.advance(last_token, geometry, weights, mtp, cancel, matmul)?;
        for &token in &accepted[..accepted.len() - 1] {
            mtp_state.advance(token, geometry, weights, mtp, cancel, matmul)?;
        }
    }
    Ok(DraftVerify {
        drafted,
        accepted,
        accepted_hidden,
        hidden,
    })
}

/// Project draft rows through the output head on the CPU oracle or the
/// caller's device-bound [`MatMul`].
fn head_logits(
    hidden_rows: &[f32],
    geometry: &Qwen4Geometry,
    weights: &Qwen4DenseWeights,
    matmul: Option<&MatMul>,
) -> Result<Vec<f32>, VkError> {
    match matmul {
        Some(matmul) => super::project_logits_gpu(hidden_rows, geometry, weights, matmul),
        None => project_logits(hidden_rows, geometry, weights),
    }
}

#[cfg(test)]
#[path = "mtp/tests.rs"]
pub(crate) mod tests;
