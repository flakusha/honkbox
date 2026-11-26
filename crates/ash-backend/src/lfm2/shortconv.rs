//! Reduced causal short-convolution block proof.
//!
//! Pinned equation: `in_proj -> (B, C, X)`, `u = B . X` (the reference's
//! transpose is implicit in our `[token, channel]` layout), a two-token causal
//! state, depth-3 depthwise convolution, `C . conv(u)` and `out_proj`. The
//! convolution itself calls the landed `decoder_ops::short_conv`.

use super::{
    math::matmul,
    spec::{CONV_KERNEL, CONV_STATE_TOKENS},
};
use crate::{VkError, model::decoder_ops};

fn named(field: &str) -> VkError {
    VkError::Device(format!("lfm2 shortconv: {field}"))
}

/// Row-major `[out, in]` projections and `[channel, tap]` convolution kernel.
#[derive(Debug, Clone)]
pub struct ConvWeights {
    pub width: usize,
    pub in_proj: Vec<f32>,
    pub conv: Vec<f32>,
    pub out_proj: Vec<f32>,
}

impl ConvWeights {
    /// Deterministic synthetic fixture weights; no checkpoint is read.
    pub fn synthetic(width: usize, seed: u64) -> Self {
        let mut seed = seed;
        let mut next = |len: usize| -> Vec<f32> {
            (0..len).map(|_| super::math::next_f32(&mut seed)).collect()
        };
        Self {
            width,
            in_proj: next(3 * width * width),
            conv: next(width * CONV_KERNEL),
            out_proj: next(width * width),
        }
    }
}

/// Caller-owned two-token causal state; L2 replaces it with shared hybrid state.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvScratch {
    pub width: usize,
    state: Vec<f32>,
}

impl ConvScratch {
    pub fn new(width: usize) -> Self {
        Self {
            width,
            state: vec![0.0; CONV_STATE_TOKENS * width],
        }
    }

    pub fn state(&self) -> &[f32] {
        &self.state
    }

    pub fn reset(&mut self) {
        self.state.fill(0.0);
    }

    #[must_use]
    pub fn snapshot(&self) -> Self {
        self.clone()
    }

    pub fn restore(&mut self, snapshot: &Self) -> Result<(), VkError> {
        if snapshot.width != self.width || snapshot.state.len() != self.state.len() {
            return Err(named("snapshot geometry"));
        }
        self.state.copy_from_slice(&snapshot.state);
        Ok(())
    }

    /// Append one or more tokens; validation completes before state is changed.
    pub fn forward(
        &mut self,
        x: &[f32],
        weights: &ConvWeights,
        out: &mut [f32],
    ) -> Result<(), VkError> {
        let width = self.width;
        if width == 0 || weights.width != width {
            return Err(named("width"));
        }
        if x.is_empty() || !x.len().is_multiple_of(width) {
            return Err(named("token shape"));
        }
        let tokens = x.len() / width;
        if out.len() != x.len() {
            return Err(named("output length"));
        }
        if weights.in_proj.len() != 3 * width * width
            || weights.conv.len() != width * CONV_KERNEL
            || weights.out_proj.len() != width * width
        {
            return Err(named("weight shape"));
        }

        // Each in_proj row is B | C | X, each part holding `width` channels.
        let bcx = matmul(x, &weights.in_proj, tokens, width, 3 * width)?;
        let mut u = vec![0.0_f32; tokens * width];
        let mut gate = vec![0.0_f32; tokens * width];
        for token in 0..tokens {
            for channel in 0..width {
                let base = token * 3 * width + channel;
                u[token * width + channel] = bcx[base] * bcx[base + 2 * width];
                gate[token * width + channel] = bcx[base + width];
            }
        }

        // `[1, width, 2 + tokens]` channel-major sequence: state then new u.
        let time = CONV_STATE_TOKENS + tokens;
        let mut sequence = vec![0.0_f32; width * time];
        for channel in 0..width {
            let base = channel * time;
            sequence[base] = self.state[channel];
            sequence[base + 1] = self.state[width + channel];
            for token in 0..tokens {
                sequence[base + CONV_STATE_TOKENS + token] = u[token * width + channel];
            }
        }
        let mut convolved = vec![0.0_f32; sequence.len()];
        decoder_ops::short_conv(
            &sequence,
            &mut convolved,
            &weights.conv,
            1,
            width,
            time,
            CONV_KERNEL,
        )?;

        let mut gated = vec![0.0_f32; tokens * width];
        for token in 0..tokens {
            for channel in 0..width {
                gated[token * width + channel] = gate[token * width + channel]
                    * convolved[channel * time + CONV_STATE_TOKENS + token];
            }
        }
        let projected = matmul(&gated, &weights.out_proj, tokens, width, width)?;
        out.copy_from_slice(&projected);

        if tokens >= CONV_STATE_TOKENS {
            let from = (tokens - CONV_STATE_TOKENS) * width;
            self.state
                .copy_from_slice(&u[from..from + CONV_STATE_TOKENS * width]);
        } else {
            self.state.copy_within(width..2 * width, 0);
            self.state[width..2 * width].copy_from_slice(&u[..width]);
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "shortconv/tests.rs"]
mod tests;
