//! Ash Vulkan/CPU/Hybrid loader and dispatch for `nemochonk`
//! (Mistral NemoChonk Nano 95B A7B) GGUF text checkpoints.
//!
//! Admission, geometry and tensor shapes come from [`admit`]; dense weights use
//! [`MatMul`] / [`PreparedMatMul`] and expert weights stay sparse on the host
//! via [`SparseRows`] + [`decode_gguf_row`]. No llama-cpp dependency and no
//! vendor pin bump: every GGUF dtype admitted here decodes in
//! [`crate::checkpoint::decode_gguf_tensor`].

pub mod admit;
pub mod forward;
pub mod loader;
#[cfg(test)]
mod tests;

pub use admit::{ARCHITECTURE, Geometry};
pub use forward::NemochonkSession;
pub use loader::{NemochonkModel, NemochonkStateBytes, NemochonkTokenizer, Placement};
