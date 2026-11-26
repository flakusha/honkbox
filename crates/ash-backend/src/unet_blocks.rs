//! Block plan and growth ladder of the reduced SD 1.5 `UNet`.
//!
//! [`crate::unet_real::UnetReal::predict_tapped`] reports every block output through a
//! [`BlockCursor`], so the plan is the single source of block names and output
//! shapes: a call site cannot name a block. The block-golden harness
//! (`tests/block_goldens.rs`) keys on the plan. A growth level lands only when
//! its golden lists every planned block, and levels land one at a time in
//! [`GrowthLevel::LADDER`] order.
//!
//! White-room: honkbox-original harness naming and gating; no upstream code.

use super::{LATENT_CHANNELS, TIME_CHANNELS, TIME_DIM};
use crate::VkError;

/// Output size of one planned block for a square latent side divisible by 8.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockShape {
    /// The same element count whatever the latent size.
    Fixed(usize),
    /// `channels * (side / down)^2` elements.
    Spatial {
        /// Output channels of the block.
        channels: usize,
        /// Latent-side divisor of the block's resolution (1, 2, 4 or 8).
        down: usize,
    },
}

impl BlockShape {
    /// Element count of this block's output at latent side `side`.
    pub fn elements(self, side: usize) -> usize {
        match self {
            Self::Fixed(count) => count,
            Self::Spatial { channels, down } => channels * (side / down).pow(2),
        }
    }
}

/// One block of a plan: its name and the shape of its output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanBlock {
    /// Checkpoint key under `model.diffusion_model.`, or the step's own name
    /// when it carries no weights.
    pub name: &'static str,
    /// Shape of the block's output.
    pub shape: BlockShape,
}

/// Blocks of the landed reduced topology, in execution order.
pub const REDUCED_BLOCKS: &[PlanBlock] = &[
    PlanBlock {
        name: "time_embed",
        shape: BlockShape::Fixed(TIME_CHANNELS),
    },
    PlanBlock {
        name: "input_blocks.0.0",
        shape: BlockShape::Spatial {
            channels: TIME_DIM,
            down: 1,
        },
    },
    PlanBlock {
        name: "input_blocks.1.0",
        shape: BlockShape::Spatial {
            channels: TIME_DIM,
            down: 1,
        },
    },
    PlanBlock {
        name: "input_blocks.3.0.op",
        shape: BlockShape::Spatial {
            channels: TIME_DIM,
            down: 2,
        },
    },
    PlanBlock {
        name: "input_blocks.4.0",
        shape: BlockShape::Spatial {
            channels: 640,
            down: 2,
        },
    },
    PlanBlock {
        name: "input_blocks.6.0.op",
        shape: BlockShape::Spatial {
            channels: 640,
            down: 4,
        },
    },
    PlanBlock {
        name: "input_blocks.7.0",
        shape: BlockShape::Spatial {
            channels: TIME_CHANNELS,
            down: 4,
        },
    },
    PlanBlock {
        name: "input_blocks.9.0.op",
        shape: BlockShape::Spatial {
            channels: TIME_CHANNELS,
            down: 8,
        },
    },
    PlanBlock {
        name: "middle_block.0",
        shape: BlockShape::Spatial {
            channels: TIME_CHANNELS,
            down: 8,
        },
    },
    PlanBlock {
        name: "middle_block.1.transformer_blocks.0.attn2",
        shape: BlockShape::Spatial {
            channels: TIME_CHANNELS,
            down: 8,
        },
    },
    PlanBlock {
        name: "middle_block.2",
        shape: BlockShape::Spatial {
            channels: TIME_CHANNELS,
            down: 8,
        },
    },
    PlanBlock {
        name: "upsample.nearest",
        shape: BlockShape::Spatial {
            channels: TIME_CHANNELS,
            down: 1,
        },
    },
    PlanBlock {
        name: "output_blocks.7.0.skip_connection",
        shape: BlockShape::Spatial {
            channels: 640,
            down: 1,
        },
    },
    PlanBlock {
        name: "output_blocks.10.0.skip_connection",
        shape: BlockShape::Spatial {
            channels: TIME_DIM,
            down: 1,
        },
    },
    PlanBlock {
        name: "out.0",
        shape: BlockShape::Spatial {
            channels: TIME_DIM,
            down: 1,
        },
    },
    PlanBlock {
        name: "out.2",
        shape: BlockShape::Spatial {
            channels: LATENT_CHANNELS,
            down: 1,
        },
    },
];

/// One growth step of the `UNet` topology, in landing order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrowthLevel {
    /// Landed: three down levels, mid block, one cross-attention layer, host
    /// upsample and two 1×1 projections.
    Reduced,
    /// Not landed: a second cross-attention layer and its mirror up-projection.
    SecondCrossAttention,
    /// Not landed: full down/up depth with skip concatenation.
    FullDepth,
}

impl GrowthLevel {
    /// Every level in landing order. A level lands only after the previous
    /// level's block golden passes.
    pub const LADDER: &'static [Self] =
        &[Self::Reduced, Self::SecondCrossAttention, Self::FullDepth];

    /// Levels with a landed executor: always a prefix of [`Self::LADDER`].
    pub const LANDED: &'static [Self] = &[Self::Reduced];

    /// Stable key of this level in the block goldens.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Reduced => "reduced",
            Self::SecondCrossAttention => "second-cross-attn",
            Self::FullDepth => "full-depth",
        }
    }

    /// Block plan of a landed level in execution order; empty for a level
    /// that has not landed.
    pub const fn blocks(self) -> &'static [PlanBlock] {
        match self {
            Self::Reduced => REDUCED_BLOCKS,
            Self::SecondCrossAttention | Self::FullDepth => &[],
        }
    }
}

/// Per-block observer: `(block name, block output)`, called once per planned block.
pub type BlockTap<'a> = &'a mut dyn FnMut(&str, &[f32]);

/// Reports block outputs in plan order; names come from the plan, never from
/// the call site.
pub struct BlockCursor<'a> {
    plan: &'static [PlanBlock],
    tap: BlockTap<'a>,
    reported: usize,
}

fn plan_error(message: &str) -> VkError {
    VkError::Device(format!("unet_real: {message}"))
}

impl<'a> BlockCursor<'a> {
    /// Start reporting the blocks of `plan` to `tap`.
    pub fn new(plan: &'static [PlanBlock], tap: BlockTap<'a>) -> Self {
        Self {
            plan,
            tap,
            reported: 0,
        }
    }

    /// Report the output of the next planned block.
    pub fn record(&mut self, output: &[f32]) -> Result<(), VkError> {
        let reported = self.reported;
        let block = self.plan.get(reported).ok_or_else(|| {
            plan_error(&format!(
                "block {reported} reported past the end of the plan"
            ))
        })?;
        (self.tap)(block.name, output);
        self.reported += 1;
        Ok(())
    }

    /// Fail unless every planned block was reported exactly once.
    pub fn finish(&self) -> Result<(), VkError> {
        if self.reported == self.plan.len() {
            Ok(())
        } else {
            Err(plan_error(&format!(
                "block plan has {} blocks but {} were reported",
                self.plan.len(),
                self.reported
            )))
        }
    }
}

#[cfg(test)]
#[path = "unet_blocks/tests.rs"]
mod tests;
