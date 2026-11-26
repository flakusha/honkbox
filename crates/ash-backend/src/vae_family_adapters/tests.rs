use super::*;
use crate::vae_family::{FLUX2_SMALL, QWEN_IMAGE21};

fn latent(spec: &VaeFamilySpec, shapes: &DecodeShapes) -> Vec<f32> {
    let len = shapes.packed_h * shapes.packed_w * spec.diffusion_channels;
    (0..len)
        .map(|i| f32::from(u16::try_from(i % 13).unwrap_or(0)) * 0.01 - 0.06)
        .collect()
}

#[test]
fn adapter_shapes_are_family_specific() {
    let flux = DecodeShapes::new(&FLUX2_SMALL, 1, 2, 3).expect("flux shapes");
    assert_eq!((flux.latent_c, flux.latent_h, flux.latent_w), (32, 4, 6));
    assert_eq!((flux.packed_h, flux.packed_w), (2, 3));
    assert_eq!((flux.image_c, flux.image_h, flux.image_w), (3, 64, 96));
    let qwen = DecodeShapes::new(&QWEN_IMAGE21, 1, 2, 3).expect("qwen shapes");
    assert_eq!((qwen.latent_c, qwen.latent_h, qwen.latent_w), (64, 2, 3));
    assert_eq!((qwen.image_c, qwen.image_h, qwen.image_w), (4, 32, 48));
}

#[test]
fn encode_then_decode_plane_returns_family_latents() {
    for spec in [&FLUX2_SMALL, &QWEN_IMAGE21] {
        let shapes = DecodeShapes::new(spec, 1, 2, 3).expect("shapes");
        let values: Vec<f32> = (0..shapes.latent_c * shapes.latent_h * shapes.latent_w)
            .map(|i| f32::from(u16::try_from(i % 11).unwrap_or(0)) * 0.02 - 0.1)
            .collect();
        let encoded = encode_latent(
            spec,
            &values,
            shapes.latent_c,
            shapes.latent_h,
            shapes.latent_w,
        )
        .expect("encode");
        let unpacked = unpack_latents(
            spec,
            &diffusion_to_vae(spec, &encoded.data).expect("denormalize"),
            spec.diffusion_channels,
            encoded.height,
            encoded.width,
        )
        .expect("decode plane");
        assert_eq!(unpacked.len(), values.len());
        for (got, want) in unpacked.iter().zip(&values) {
            assert!((got - want).abs() < 1e-4, "{}: {got} != {want}", spec.name);
        }
    }
}

#[test]
fn missing_synthetic_block_is_named() {
    let spec = &FLUX2_SMALL;
    let shapes = DecodeShapes::new(spec, 1, 2, 2).expect("shapes");
    let mut owned = OwnedAdapterWeights::synthetic(spec, &shapes);
    owned.second_up_bias.clear();
    let error = decode_cpu(spec, &latent(spec, &shapes), &shapes, &owned.borrowed())
        .expect_err("missing block must fail");
    assert!(
        error.to_string().contains("synthetic.second.up_bias"),
        "{error}"
    );
}

#[test]
fn wrong_latent_volume_is_named() {
    let spec = &QWEN_IMAGE21;
    let shapes = DecodeShapes::new(spec, 1, 2, 3).expect("shapes");
    let owned = OwnedAdapterWeights::synthetic(spec, &shapes);
    let error =
        decode_cpu(spec, &[0.0], &shapes, &owned.borrowed()).expect_err("short latent must fail");
    assert!(error.to_string().contains("diffusion latent"), "{error}");
}
