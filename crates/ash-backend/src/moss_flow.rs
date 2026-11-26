//! MOSS flow loop — synthetic CPU proof of branch policy, CFG and cancellation.
//!
//! This is arithmetic plumbing over the proven single block: the shared
//! schedule/Euler math and the shared CPU CFG blend are reused. A caller may
//! supply a full block stack for a real depth trace; no Qwen, VAE, checkpoint
//! payload or device selection is loaded here.

// size-allow: 700
// Flow loop, full-depth stack execution and synthetic branch-policy fixtures.

#![allow(clippy::cast_precision_loss)]

use crate::{
    VkError,
    conditioning::blend_cpu,
    dit::{block::matmul_rows, euler_step, shifted_schedule},
    moss_conditioning::MossConditioning,
    moss_image::{
        MossStackWeights, MossTinyConfig, MossTinyWeights, single_block, stacked_block_with_count,
    },
};

fn invalid(field: &str, message: &str) -> VkError {
    VkError::Device(format!("moss flow: {field}: {message}"))
}

/// Recorded defaults from the pinned MOSS reference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MossFlowConfig {
    /// Number of sigma samples (`50` in the reference).
    pub steps: usize,
    /// Flow shift (`5` in the reference).
    pub shift: f32,
    /// Classifier-free guidance scale (`3` in the reference).
    pub cfg: f32,
}

impl Default for MossFlowConfig {
    fn default() -> Self {
        Self {
            steps: 50,
            shift: 5.0,
            cfg: 3.0,
        }
    }
}

impl MossFlowConfig {
    /// Reject unusable schedules and guidance before any prediction.
    pub fn validate(&self) -> Result<(), VkError> {
        if self.steps < 2 {
            return Err(invalid("steps", "must be at least 2"));
        }
        if !self.shift.is_finite() || self.shift <= 0.0 {
            return Err(invalid("shift", "must be finite and positive"));
        }
        if !self.cfg.is_finite() || self.cfg <= 0.0 {
            return Err(invalid("cfg", "must be finite and positive"));
        }
        Ok(())
    }
}

/// Prediction counters returned by the synthetic loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlowTrace {
    /// Number of Euler intervals.
    pub steps: usize,
    /// Conditional branch predictions.
    pub positive_calls: usize,
    /// Unconditional branch predictions; zero when `cfg == 1`.
    pub negative_calls: usize,
    /// `DiT` layers actually executed on the conditional branch.
    pub layers_positive: usize,
    /// `DiT` layers actually executed on the unconditional branch.
    pub layers_negative: usize,
}

struct Prediction {
    conditional: Vec<f32>,
    unconditional: Option<Vec<f32>>,
    positive_layers: usize,
    negative_layers: usize,
}

fn validate_flow_inputs(
    latent: &[f32],
    text_positive: &[f32],
    _text_negative: &[f32],
    spec: &MossTinyConfig,
    config: &MossFlowConfig,
) -> Result<(), VkError> {
    spec.validate()?;
    config.validate()?;
    let sites = spec.image_sites()?;
    let expected = sites
        .checked_mul(spec.latent_channels)
        .ok_or_else(|| invalid("geometry", "latent length overflow"))?;
    if latent.len() != expected {
        return Err(invalid(
            "latent",
            "must have sites * latent_channels elements",
        ));
    }
    if text_positive.is_empty() || !text_positive.len().is_multiple_of(spec.width) {
        return Err(invalid("text", "non-empty width multiples required"));
    }
    Ok(())
}

fn flow_loop(
    latent: &[f32],
    config: &MossFlowConfig,
    cancel: impl Fn(usize) -> bool,
    mut predict: impl FnMut(&[f32], f32, bool) -> Result<Prediction, VkError>,
) -> Result<(Vec<f32>, FlowTrace), VkError> {
    let sigmas = shifted_schedule(config.steps, config.shift)?;
    let need_negative = (config.cfg - 1.0).abs() > f32::EPSILON;
    let mut current = latent.to_vec();
    let mut trace = FlowTrace {
        steps: sigmas.len() - 1,
        positive_calls: 0,
        negative_calls: 0,
        layers_positive: 0,
        layers_negative: 0,
    };
    for (step, pair) in sigmas.windows(2).enumerate() {
        if cancel(step) {
            return Err(VkError::Timeout { op: "moss_flow" });
        }
        let prediction = predict(&current, pair[0], need_negative)?;
        let velocity = if need_negative {
            let unconditional = prediction
                .unconditional
                .ok_or_else(|| invalid("prediction", "missing negative branch"))?;
            blend_cpu(&prediction.conditional, &unconditional, config.cfg)?
        } else {
            prediction.conditional
        };
        current = euler_step(&current, &velocity, pair[0], pair[1])?;
        trace.positive_calls += 1;
        trace.layers_positive += prediction.positive_layers;
        if need_negative {
            trace.negative_calls += 1;
            trace.layers_negative += prediction.negative_layers;
        }
    }
    Ok((current, trace))
}

/// Layers visited by one branch. Skip indices are zero-based.
pub fn layer_plan(depth: usize, skip: &[usize]) -> Result<Vec<usize>, VkError> {
    if depth == 0 {
        return Err(invalid("depth", "must be positive"));
    }
    for index in skip {
        if *index >= depth {
            return Err(invalid(
                "skip",
                &format!("index {index} exceeds depth {depth}"),
            ));
        }
    }
    Ok((0..depth).filter(|index| !skip.contains(index)).collect())
}

/// Positive and negative traversal plans; `cfg == 1` omits the negative branch.
pub fn branch_plan(
    cfg: f32,
    depth: usize,
    skip: &[usize],
) -> Result<(Vec<usize>, Vec<usize>), VkError> {
    if !cfg.is_finite() || cfg <= 0.0 {
        return Err(invalid("cfg", "must be finite and positive"));
    }
    let positive = layer_plan(depth, &[])?;
    let negative = if (cfg - 1.0).abs() <= f32::EPSILON {
        Vec::new()
    } else {
        layer_plan(depth, skip)?
    };
    Ok((positive, negative))
}

fn as_u64(value: usize, field: &'static str) -> Result<u64, VkError> {
    u64::try_from(value).map_err(|_| VkError::InsufficientCapacity {
        capability: field,
        required: 1,
        available: 0,
    })
}

/// One-device byte plan; over-budget admission fails before any load.
pub fn byte_plan(
    width: usize,
    depth: usize,
    latent_channels: usize,
    available: u64,
) -> Result<u64, VkError> {
    if width == 0 || depth == 0 || latent_channels == 0 {
        return Err(invalid(
            "geometry",
            "width, depth and channels must be positive",
        ));
    }
    let width = as_u64(width, "moss_width")?;
    let depth = as_u64(depth, "moss_depth")?;
    let channels = as_u64(latent_channels, "moss_channels")?;
    let per_block = width
        .checked_mul(width)
        .and_then(|value| value.checked_mul(14))
        .ok_or_else(|| invalid("geometry", "byte plan overflow"))?;
    let required = per_block
        .checked_mul(depth)
        .and_then(|value| value.checked_add(width.saturating_mul(channels)))
        .and_then(|value| value.checked_mul(size_of::<f32>() as u64))
        .ok_or_else(|| invalid("geometry", "byte plan overflow"))?;
    if required > available {
        return Err(VkError::InsufficientCapacity {
            capability: "moss_component_bytes",
            required,
            available,
        });
    }
    Ok(required)
}

/// Run the shifted-flow loop over the tiny block with optional cancellation.
///
/// The flow state is in latent channels; each prediction projects into model
/// width for the `DiT` stack and back for the Euler update. `skip` is the
/// synthetic block-level skip set: only index `0` is meaningful here.
#[allow(clippy::too_many_arguments)]
pub fn run_flow(
    latent: &[f32],
    text_positive: &[f32],
    text_negative: &[f32],
    spec: &MossTinyConfig,
    weights: &MossTinyWeights,
    config: &MossFlowConfig,
    skip: &[usize],
    cancel: impl Fn(usize) -> bool,
) -> Result<(Vec<f32>, FlowTrace), VkError> {
    validate_flow_inputs(latent, text_positive, text_negative, spec, config)?;
    if skip.iter().any(|index| *index != 0) {
        return Err(invalid("skip", "tiny fixture only supports index 0"));
    }
    flow_loop(latent, config, cancel, |current, sigma, need_negative| {
        let conditional = single_block(current, text_positive, sigma, &[], spec, weights)?;
        let (unconditional, negative_layers) = if need_negative {
            let velocity = single_block(current, text_negative, sigma, skip, spec, weights)?;
            (Some(velocity), usize::from(!skip.contains(&0)))
        } else {
            (None, 0)
        };
        Ok(Prediction {
            conditional,
            unconditional,
            positive_layers: 1,
            negative_layers,
        })
    })
}

/// Run the shifted-flow loop over a caller-supplied MOSS block stack.
///
/// Depth comes from `weights.blocks`; every skip index must be in range. The
/// positive branch visits every layer, the negative branch only declared skips,
/// and both predictions are blended before the Euler update.
#[allow(clippy::too_many_arguments)]
pub fn run_stacked_flow(
    latent: &[f32],
    text_positive: &[f32],
    text_negative: &[f32],
    spec: &MossTinyConfig,
    weights: &MossStackWeights,
    config: &MossFlowConfig,
    skip: &[usize],
    cancel: impl Fn(usize) -> bool,
) -> Result<(Vec<f32>, FlowTrace), VkError> {
    validate_flow_inputs(latent, text_positive, text_negative, spec, config)?;
    if weights.blocks.is_empty() {
        return Err(invalid("blocks", "stack must not be empty"));
    }
    let sites = spec.image_sites()?;
    if weights.latent_in.len() != spec.latent_channels * spec.width {
        return Err(invalid(
            "latent projection",
            "weights do not match geometry",
        ));
    }
    for index in skip {
        if *index >= weights.blocks.len() {
            return Err(invalid(
                "skip",
                &format!("index {index} exceeds stack depth {}", weights.blocks.len()),
            ));
        }
    }
    flow_loop(latent, config, cancel, |current, sigma, need_negative| {
        let mut image = vec![0.0; sites * spec.width];
        matmul_rows(
            current,
            &weights.latent_in,
            &mut image,
            sites,
            spec.latent_channels,
            spec.width,
        )?;
        let (conditional, positive_layers) =
            stacked_block_with_count(&image, text_positive, sigma, &[], spec, weights)?;
        let (unconditional, negative_layers) = if need_negative {
            let (velocity, layers) =
                stacked_block_with_count(&image, text_negative, sigma, skip, spec, weights)?;
            (Some(velocity), layers)
        } else {
            (None, 0)
        };
        Ok(Prediction {
            conditional,
            unconditional,
            positive_layers,
            negative_layers,
        })
    })
}

/// Run the stacked flow with a bound MOSS prompt on the positive branch.
///
/// The caller supplies unconditional hidden rows of the same geometry. Widths
/// must already match the synthetic block; no hidden-state generation,
/// projection, padding synthesis or second Qwen runtime happens here.
#[allow(clippy::too_many_arguments)]
pub fn run_conditioned_stacked_flow(
    latent: &[f32],
    conditioning: &MossConditioning<'_>,
    negative_hidden: &[f32],
    spec: &MossTinyConfig,
    weights: &MossStackWeights,
    config: &MossFlowConfig,
    skip: &[usize],
    cancel: impl Fn(usize) -> bool,
) -> Result<(Vec<f32>, FlowTrace), VkError> {
    spec.validate()?;
    if conditioning.width != spec.width {
        return Err(invalid(
            "conditioning",
            "hidden width must match block width",
        ));
    }
    if conditioning.valid_tokens() == 0 {
        return Err(invalid("conditioning", "prompt produced no tokens"));
    }
    run_projected_stacked_flow(
        latent,
        conditioning.hidden.as_ref(),
        negative_hidden,
        spec,
        weights,
        config,
        skip,
        cancel,
    )
}

/// Run the stacked flow on caller-projected hidden rows.
///
/// Both branches must already be width-wide rows matching `spec`. No
/// tokenizer, Qwen prefill, projection or hidden-state synthesis happens here.
#[allow(clippy::too_many_arguments)]
pub fn run_projected_stacked_flow(
    latent: &[f32],
    positive_hidden: &[f32],
    negative_hidden: &[f32],
    spec: &MossTinyConfig,
    weights: &MossStackWeights,
    config: &MossFlowConfig,
    skip: &[usize],
    cancel: impl Fn(usize) -> bool,
) -> Result<(Vec<f32>, FlowTrace), VkError> {
    spec.validate()?;
    if positive_hidden.is_empty() {
        return Err(invalid("conditioning", "prompt produced no hidden rows"));
    }
    run_stacked_flow(
        latent,
        positive_hidden,
        negative_hidden,
        spec,
        weights,
        config,
        skip,
        cancel,
    )
}

#[cfg(test)]
#[path = "moss_flow/tests.rs"]
mod tests;
