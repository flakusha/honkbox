//! Request-local autoregressive state: validated plans, masks and sequences.

mod kv;
mod mask;
mod plan;
mod sequence;

pub use mask::{AdditiveMask, MaskMode, TokenPosition, build_mask};
pub use plan::{ConvolutionPlan, KvPlan, LayerPlan, MatrixPlan, RecurrentPlan, StatePlan};
pub(crate) use sequence::check_cancel;
pub use sequence::{
    KvAttentionViews, KvHalfAttentionViews, KvQ8AttentionViews, LayerUpdate, RecurrentViews,
    SequenceState, StateBytes, TokenUpdate,
};
