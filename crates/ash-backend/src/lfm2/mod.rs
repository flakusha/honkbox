//! Disconnected LFM2.5 dense text decoder proof — L1 only.
//!
//! Synthetic f32 host code: no GGUF, tokenizer, sampler, device, pipeline or
//! state-runtime work. The module is intentionally unwired from `lib.rs`; it is
//! compiled by an isolated `rustc --test` harness until the shared foundation
//! tickets land. L2 replaces the caller-owned scratch buffers here with the
//! shared hybrid state runtime.

pub mod gqa;
pub mod math;
pub mod shortconv;
pub mod spec;

pub use gqa::{GqaWeights, KvScratch, gqa_block};
pub use shortconv::{ConvScratch, ConvWeights};
pub use spec::{LayerKind, Lfm2Metadata, Schedule, admit_tensors};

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
