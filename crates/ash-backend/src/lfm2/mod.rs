//! Synthetic LFM2.5 dense text decoder proof.
//!
//! Synthetic f32 host code: no GGUF, tokenizer, sampler, device or pipeline.
//! The module is wired in `lib.rs` behind `ash-compute`. The block proofs
//! (`shortconv`, `gqa`) and the composed 16-layer stack (`stack`) run as normal
//! tests; the shared hybrid state runtime and real GGUF path remain follow-up
//! work.

pub mod gqa;
pub mod math;
pub mod shortconv;
pub mod spec;
pub mod stack;

pub use gqa::{GqaWeights, KvScratch, gqa_attention, gqa_block};
pub use shortconv::{ConvScratch, ConvWeights};
pub use spec::{LayerKind, Lfm2Metadata, Schedule, admit_tensors};
pub use stack::{LayerWeights, StackGeometry, StackState, StackTrace, StackWeights};

#[cfg(test)]
pub(crate) mod test_support {
    use super::math::next_f32;

    /// Absolute tolerance between the f32 proof and its f64 hand reference.
    pub const TOL: f32 = 1e-3;

    pub fn assert_close(name: &str, actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len(), "{name}: length mismatch");
        for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (got - want).abs() <= TOL,
                "{name}[{index}]: got {got}, want {want}"
            );
        }
    }

    /// Deterministic signed fixture values in `[-1, 1)`.
    pub fn values(len: usize, seed: u64) -> Vec<f32> {
        let mut seed = seed;
        (0..len).map(|_| next_f32(&mut seed)).collect()
    }
}
