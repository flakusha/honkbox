use super::*;
use crate::vae_family::{diffusion_to_vae, pack_latents, unpack_latents, vae_to_diffusion};
use crate::vae_family_adapters::{OwnedAdapterWeights, encode_latent};

#[test]
fn moss_vae_contract_uses_flux2_channels_and_16px_geometry() {
    let spec = flux2_spec();
    assert_eq!(spec.latent_channels, 32);
    assert_eq!(spec.diffusion_channels, 128);
    assert_eq!(spec.pack_factor, 2);
    assert_eq!(spec.image_scale, 16);
    assert_eq!(spec.image_channels, 3);
    let shapes = geometry(1, 2, 3).expect("geometry");
    assert_eq!(
        (shapes.latent_c, shapes.latent_h, shapes.latent_w),
        (32, 4, 6)
    );
    assert_eq!(shapes.image_h % spec.image_scale, 0);
    assert_eq!(shapes.image_w % spec.image_scale, 0);
}

#[test]
fn moss_vae_contract_pack_unpack_and_normalize_round_trip() {
    let spec = flux2_spec();
    let values: Vec<f32> = (0..spec.latent_channels * 4 * 6)
        .map(|index| f32::from(u16::try_from(index % 11).unwrap_or(0)) * 0.01 - 0.05)
        .collect();
    let encoded = encode_latent(spec, &values, spec.latent_channels, 4, 6).expect("encode");
    let unpacked = unpack_latents(
        spec,
        &diffusion_to_vae(spec, &encoded.data).expect("denormalize"),
        spec.diffusion_channels,
        encoded.height,
        encoded.width,
    )
    .expect("unpack");
    assert_eq!(unpacked.len(), values.len());
    for (got, want) in unpacked.iter().zip(&values) {
        assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
    }

    let packed = vec![0.125_f32; spec.diffusion_channels * 2 * 3];
    let normalized = diffusion_to_vae(spec, &packed).expect("normalize");
    let restored = vae_to_diffusion(spec, &normalized).expect("denormalize");
    for (got, want) in restored.iter().zip(&packed) {
        assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
    }
}

#[test]
fn moss_vae_contract_refuses_rectangular_geometry() {
    let spec = flux2_spec();
    let odd_height = vec![0.0_f32; spec.latent_channels * 3 * 2];
    assert!(encode_latent(spec, &odd_height, spec.latent_channels, 3, 2).is_err());
    let odd_width = vec![0.0_f32; spec.latent_channels * 2 * 3];
    assert!(encode_latent(spec, &odd_width, spec.latent_channels, 2, 3).is_err());
    assert!(pack_latents(spec, &odd_width, spec.latent_channels, 2, 3).is_err());
}

#[test]
fn moss_vae_contract_synthetic_full_decode_is_finite() {
    let spec = flux2_spec();
    let shapes = geometry(1, 2, 3).expect("geometry");
    let diffusion = vec![0.05_f32; shapes.packed_h * shapes.packed_w * spec.diffusion_channels];
    let weights = OwnedAdapterWeights::synthetic(spec, &shapes);
    let image = decode_synthetic(&diffusion, &shapes, &weights.borrowed()).expect("decode");
    assert_eq!(
        image.len(),
        shapes.image_c * shapes.image_h * shapes.image_w
    );
    assert!(image.iter().all(|value| value.is_finite()));
}
