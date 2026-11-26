//! Infer traversal stage shapes from checkpoint tensor metadata.
//!
//! ponytail: only channels/kernel/linear widths come from metadata, following
//! the reduced topology in [`crate::model_spec`]. Spatial sizes still come from
//! the caller's sampler; no full-fidelity loader is attempted here.

use crate::{checkpoint::CheckpointMap, model_spec::UnetModelSpec};
use std::error::Error;
use std::fmt;

/// Channels and square kernel side from one `[out_c, in_c, k, k]` weight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvInfo {
    /// Input channels.
    pub in_c: usize,
    /// Output channels.
    pub out_c: usize,
    /// Square kernel side.
    pub kernel: usize,
}

/// Shapes needed to configure one `UNet` traversal.
#[derive(Debug, Clone, Copy)]
pub struct UnetShapes {
    /// Latent channels consumed by `conv_in`.
    pub latent_channels: usize,
    /// Entry convolution kernel side.
    pub entry_kernel: usize,
    /// Three stride-2 downsample convolutions, in execution order.
    pub downsamples: [ConvInfo; 3],
    /// Mid-level channel width.
    pub mid_channels: usize,
    /// Two 1×1 projections after the host nearest upsample.
    pub projections: [ConvInfo; 2],
    /// Output channel width.
    pub output_channels: usize,
    /// Timestep embedding width.
    pub timestep_dim: usize,
    /// Timestep MLP hidden width.
    pub timestep_hidden: usize,
    /// Timestep output width.
    pub timestep_channels: usize,
    /// VAE decoder entry convolution.
    pub vae_entry: ConvInfo,
    /// VAE decoder exit convolution.
    pub vae_exit: ConvInfo,
}

/// Bad or inconsistent tensor metadata.
#[derive(Debug)]
pub enum ShapeError {
    /// Tensor shape has an unexpected rank.
    Rank {
        /// Checkpoint key.
        key: String,
        /// Declared shape.
        actual: Vec<usize>,
        /// Expected rank.
        expected: usize,
    },
    /// Two related tensors disagree on channel width.
    Mismatch {
        /// Checkpoint key that disagrees.
        key: String,
        /// Inferred value.
        actual: usize,
        /// Required value.
        expected: usize,
    },
}

impl fmt::Display for ShapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rank {
                key,
                actual,
                expected,
            } => {
                write!(f, "{key}: shape {actual:?} needs rank {expected}")
            }
            Self::Mismatch {
                key,
                actual,
                expected,
            } => {
                write!(f, "{key}: got {actual} channels, expected {expected}")
            }
        }
    }
}

impl Error for ShapeError {}

fn shape<'a>(map: &'a CheckpointMap, key: &str) -> Result<&'a [usize], ShapeError> {
    map.get_aliased(key)
        .map(|meta| meta.shape.as_slice())
        .ok_or_else(|| ShapeError::Rank {
            key: key.to_owned(),
            actual: Vec::new(),
            expected: 4,
        })
}

fn conv(map: &CheckpointMap, key: &str) -> Result<ConvInfo, ShapeError> {
    let dims = shape(map, key)?;
    if dims.len() != 4 || dims[2] != dims[3] {
        return Err(ShapeError::Rank {
            key: key.to_owned(),
            actual: dims.to_vec(),
            expected: 4,
        });
    }
    Ok(ConvInfo {
        out_c: dims[0],
        in_c: dims[1],
        kernel: dims[2],
    })
}

fn linear(map: &CheckpointMap, key: &str) -> Result<(usize, usize), ShapeError> {
    let dims = shape(map, key)?;
    if dims.len() != 2 {
        return Err(ShapeError::Rank {
            key: key.to_owned(),
            actual: dims.to_vec(),
            expected: 2,
        });
    }
    Ok((dims[0], dims[1]))
}

/// Derive channel and linear widths from a spec's tensor shapes.
pub fn infer(spec: &UnetModelSpec<'_>, map: &CheckpointMap) -> Result<UnetShapes, ShapeError> {
    let entry = conv(map, spec.conv_in.weight)?;
    let downsamples = spec
        .down_levels
        .iter()
        .map(|level| {
            let keys = level.downsample.ok_or_else(|| ShapeError::Rank {
                key: level.name.to_owned(),
                actual: Vec::new(),
                expected: 4,
            })?;
            conv(map, keys.weight)
        })
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| ShapeError::Mismatch {
            key: "down levels".to_owned(),
            actual: spec.down_levels.len(),
            expected: 3,
        })?;
    let mid = conv(map, spec.mid_level.resnets[0].conv1.weight)?;
    let projections = spec
        .projections
        .iter()
        .map(|keys| conv(map, keys.weight))
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| ShapeError::Mismatch {
            key: "projections".to_owned(),
            actual: spec.projections.len(),
            expected: 2,
        })?;
    let output = conv(map, spec.conv_out.weight)?;
    let (hidden, dim) = linear(map, spec.timestep.linear1.weight)?;
    let (channels, hidden_out) = linear(map, spec.timestep.linear2.weight)?;
    if hidden_out != hidden {
        return Err(ShapeError::Mismatch {
            key: spec.timestep.linear2.weight.to_owned(),
            actual: hidden_out,
            expected: hidden,
        });
    }
    if channels != hidden {
        return Err(ShapeError::Mismatch {
            key: spec.timestep.linear2.weight.to_owned(),
            actual: channels,
            expected: hidden,
        });
    }
    Ok(UnetShapes {
        latent_channels: entry.in_c,
        entry_kernel: entry.kernel,
        downsamples,
        mid_channels: mid.out_c,
        projections,
        output_channels: output.out_c,
        timestep_dim: dim,
        timestep_hidden: hidden,
        timestep_channels: channels,
        vae_entry: conv(map, spec.vae.conv_in.weight)?,
        vae_exit: conv(map, spec.vae.conv_out.weight)?,
    })
}

#[cfg(test)]
#[path = "shape_infer/tests.rs"]
mod tests;
