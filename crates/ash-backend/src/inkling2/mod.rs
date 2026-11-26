//! Disconnected Inkling-2-Mini synthetic loop core.
//!
//! Host-only f32 contracts for schedule derivation, shared-weight loop parity
//! and tiny relative-bias GQA. There is deliberately no `mod` declaration in
//! `lib.rs`, no new dependency, no checkpoint, tokenizer, sampler, route, DTO
//! or availability claim. Nothing here is wired to an LLM pipeline.

mod attention;
mod loop_core;
mod spec;

pub use attention::{AttentionGeometry, AttentionInput, AttentionMask, attention};
pub use loop_core::{
    CONTROLS, ControlWeights, Execution, LayerWeights, VisitState, WIDTH, execute_looped,
    execute_looped_with, execute_unrolled,
};
pub use spec::{
    CODA_START, CORE_END, CORE_PASSES, CORE_START, GLOBAL_LAYERS, HEAD_DIM, KV_HEADS, LAYER_COUNT,
    LOCAL_WINDOW, PRELUDE_END, Phase, Q_HEADS, Schedule, Visit, admit, schedule,
};
