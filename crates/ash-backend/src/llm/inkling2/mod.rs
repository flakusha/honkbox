//! Ash Vulkan/CPU/Hybrid loader and dispatch for real `Inkling-2-Mini`
//! (`inkling2_loop`) checkpoints.
//!
//! Wired into `llm.rs` by the Director weave; no changes to `llm.rs` in this
//! worktree to avoid concurrent-sibling conflicts.

pub mod admit;
pub mod forward;
#[cfg(test)]
mod tests;
pub mod loader;

pub use admit::{ARCHITECTURE, Geometry};
pub use forward::Inkling2Session;
pub use loader::{Inkling2Model, Inkling2StateBytes, Inkling2Tokenizer, Placement};
