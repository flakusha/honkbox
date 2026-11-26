//! MOSS VAE contract — reuse the pinned `FLUX.2-small` family adapter.
//!
//! No SD1.5 scale, alias or `VaeRealWeights` topology is inherited. Component
//! terms stay separate from MOSS: the pinned upstream expression is MIT, while
//! any user-supplied VAE artifact keeps its own recorded license. This module
//! is a contract/binding seam; it loads no weights and claims no availability.

// size-allow: 220
// MOSS binding plus synthetic contract fixtures.

use crate::{
    vae_family::{FLUX2_SMALL, VaeFamilySpec},
    vae_family_adapters::{AdapterError, DecodeShapes, decode_cpu},
};

/// The pinned family spec consumed by MOSS.
pub fn flux2_spec() -> &'static VaeFamilySpec {
    &FLUX2_SMALL
}

/// Derive the shared reduced-decode geometry for one MOSS diffusion plane.
pub fn geometry(
    batch: usize,
    packed_height: usize,
    packed_width: usize,
) -> Result<DecodeShapes, AdapterError> {
    DecodeShapes::new(flux2_spec(), batch, packed_height, packed_width)
}

/// Decode a caller-supplied diffusion latent through the shared adapter.
pub fn decode_synthetic(
    diffusion_latent: &[f32],
    shapes: &DecodeShapes,
    weights: &crate::vae_family_adapters::AdapterWeights<'_>,
) -> Result<Vec<f32>, AdapterError> {
    decode_cpu(flux2_spec(), diffusion_latent, shapes, weights)
}

#[cfg(test)]
#[path = "moss_vae/tests.rs"]
mod tests;
