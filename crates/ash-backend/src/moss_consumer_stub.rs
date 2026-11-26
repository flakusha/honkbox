//! Disconnected MOSS conditioning consumer with an explicit flow-width binding.
//!
//! The consumer binds an existing [`MossConditioningSpec`] to a positive flow
//! width, then accepts only conditioning rows bound to that same text width.
//! Projection arithmetic and finite checks stay in
//! [`MossConditioning::project_hidden`]; this module is not wired into a route,
//! pipeline, or crate module tree yet.

use crate::VkError;
use crate::moss_conditioning::{MossConditioning, MossConditioningSpec};

fn invalid(message: impl std::fmt::Display) -> VkError {
    VkError::Device(format!("moss consumer: {message}"))
}

/// MOSS text conditioning bound to one flow-model width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MossConditioningConsumer {
    spec: MossConditioningSpec,
    flow_width: usize,
}

impl MossConditioningConsumer {
    /// Bind a conditioning geometry and a non-zero flow width.
    pub fn bind(spec: MossConditioningSpec, flow_width: usize) -> Result<Self, VkError> {
        if spec.text_width == 0 {
            return Err(invalid("text_width must be nonzero"));
        }
        if spec.max_tokens == 0 {
            return Err(invalid("max_tokens must be nonzero"));
        }
        if flow_width == 0 {
            return Err(invalid("flow width must be nonzero"));
        }
        spec.text_width
            .checked_mul(flow_width)
            .ok_or_else(|| invalid("projection shape overflow"))?;
        Ok(Self { spec, flow_width })
    }

    /// Project bound rows as `[rows, spec.text_width] * [spec.text_width, flow_width]`.
    ///
    /// Padding rows are retained. Token, hidden-row, mask, and source-width
    /// mismatches fail before projection; non-finite values are refused by the
    /// shared projection contract.
    pub fn project(
        &self,
        conditioning: &MossConditioning<'_>,
        projection: &[f32],
    ) -> Result<Vec<f32>, VkError> {
        if conditioning.width != self.spec.text_width {
            return Err(invalid(format!(
                "conditioning width {} does not match bound text width {}",
                conditioning.width, self.spec.text_width
            )));
        }
        if conditioning.rows == 0 {
            return Err(invalid("conditioning has no rows"));
        }
        if conditioning.rows > self.spec.max_tokens {
            return Err(invalid(format!(
                "conditioning rows {} exceed bound limit {}",
                conditioning.rows, self.spec.max_tokens
            )));
        }
        let tokens = conditioning.valid_tokens();
        if tokens == 0 || tokens > conditioning.rows {
            return Err(invalid(format!(
                "conditioning has {tokens} tokens for {} rows",
                conditioning.rows
            )));
        }
        let hidden_len = conditioning
            .rows
            .checked_mul(self.spec.text_width)
            .ok_or_else(|| invalid("hidden shape overflow"))?;
        if conditioning.hidden.len() != hidden_len {
            return Err(invalid(format!(
                "conditioning has {} hidden values, expected {hidden_len}",
                conditioning.hidden.len()
            )));
        }
        let mask_len = conditioning
            .rows
            .checked_mul(conditioning.rows)
            .ok_or_else(|| invalid("mask shape overflow"))?;
        if conditioning.mask.len() != mask_len {
            return Err(invalid(format!(
                "conditioning has {} mask values, expected {mask_len}",
                conditioning.mask.len()
            )));
        }
        conditioning.project_hidden(self.flow_width, projection)
    }
}

#[cfg(test)]
#[path = "moss_consumer_stub/tests.rs"]
mod tests;
