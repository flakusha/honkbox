use super::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

const RANK1: &[usize] = &[1];
const RANK3: &[usize] = &[1, 1, 1];
const RANK4: &[usize] = &[1, 1, 1, 1];

struct TempFile(std::path::PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Sparse safetensors fixture; each entry uses one f32 payload slot.
fn checkpoint(entries: &[(&str, &[usize])]) -> (TempFile, CheckpointMap) {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, shape) in entries {
        let start = payload.len();
        let elements: usize = shape.iter().product();
        payload.resize(start + elements * 4, 0u8);
        let end = payload.len();
        header.insert(
            (*name).to_owned(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&header).expect("header");
    let mut bytes = u64::try_from(header_bytes.len())
        .expect("header length")
        .to_le_bytes()
        .to_vec();
    bytes.extend_from_slice(&header_bytes);
    bytes.extend_from_slice(&payload);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let path = honkbox_residency::bucket_dir("ash-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-ash-vae-family-{}-{}-{stamp}.safetensors",
            std::process::id(),
            TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
    std::fs::write(&path, bytes).expect("write checkpoint");
    (
        TempFile(path.clone()),
        CheckpointMap::read(&path).expect("map"),
    )
}

fn keys_of(spec: &VaeFamilySpec) -> Vec<(&'static str, Vec<usize>)> {
    spec.keys
        .iter()
        .map(|rule| {
            let rank = if rule.rank == 0 { 4 } else { rule.rank };
            (rule.original, vec![1; rank])
        })
        .collect()
}

#[test]
fn vae_family_specs_use_complete_pinned_constants() {
    assert_eq!(FLUX2_MEAN.len(), 128);
    assert_eq!(FLUX2_STD.len(), 128);
    assert_eq!(QWEN21_MEAN.len(), 64);
    assert_eq!(QWEN21_STD.len(), 64);
    assert_eq!(FLUX2_SMALL.mean[0], -0.0676);
    assert_eq!(FLUX2_SMALL.mean[127], 0.0104);
    assert_eq!(FLUX2_SMALL.std[0], 1.8029);
    assert_eq!(FLUX2_SMALL.std[127], 1.7530);
    assert_eq!(QWEN_IMAGE21.mean[0], 0.5126);
    assert_eq!(QWEN_IMAGE21.mean[63], 0.0304);
    assert_eq!(QWEN_IMAGE21.std[0], 3.2001);
    assert_eq!(QWEN_IMAGE21.std[63], 3.8161);
    assert_eq!(FLUX2_SMALL.latent_channels, 32);
    assert_eq!(FLUX2_SMALL.diffusion_channels, 128);
    assert_eq!(FLUX2_SMALL.pack_factor, 2);
    assert_eq!(FLUX2_SMALL.image_scale, 16);
    assert_eq!(FLUX2_SMALL.output_order, "RGB");
    assert_eq!(QWEN_IMAGE21.latent_channels, 64);
    assert_eq!(QWEN_IMAGE21.diffusion_channels, 64);
    assert_eq!(QWEN_IMAGE21.pack_factor, 1);
    assert_eq!(QWEN_IMAGE21.image_scale, 16);
    assert_eq!(QWEN_IMAGE21.image_channels, 4);
    assert_eq!(QWEN_IMAGE21.output_order, "RGBA");
    for spec in [&FLUX2_SMALL, &QWEN_IMAGE21] {
        assert_eq!(spec.scale_factor, 1.0);
        assert_eq!(spec.shift_factor, 0.0);
        assert!(!spec.mean.contains(&(1.0 / 0.18215)));
    }
}

#[test]
fn vae_family_normalization_is_inverse_within_1e_4() {
    for spec in [&FLUX2_SMALL, &QWEN_IMAGE21] {
        let n = spec.diffusion_channels;
        let values: Vec<f32> = (0..n * 2)
            .map(|i| ((i as f32) / 17.0 - 3.0) * spec.std[i % n])
            .collect();
        let vae = diffusion_to_vae(spec, &values).expect("encode");
        let back = vae_to_diffusion(spec, &vae).expect("decode");
        assert_eq!(back.len(), values.len());
        for (a, b) in values.iter().zip(&back) {
            assert!((a - b).abs() < 1e-4, "{}: {a} vs {b}", spec.name);
        }
        assert!((vae[0] - (values[0] * spec.std[0] + spec.mean[0])).abs() < 1e-4);
    }
}

#[test]
fn vae_family_sd15_scale_and_cross_family_constants_fail() {
    let sd15 = VaeFamilySpec {
        scale_factor: 1.0 / 0.18215,
        ..FLUX2_SMALL
    };
    let values = vec![0.5f32; 128];
    assert_ne!(
        diffusion_to_vae(&sd15, &values).expect("sd15")[0],
        diffusion_to_vae(&FLUX2_SMALL, &values).expect("flux")[0]
    );
    let wrong = VaeFamilySpec {
        mean: &QWEN21_MEAN,
        std: &QWEN21_STD,
        ..FLUX2_SMALL
    };
    assert!(matches!(
        diffusion_to_vae(&wrong, &values),
        Err(VaeFamilyError::InvalidShape { .. })
    ));
    assert!(matches!(
        diffusion_to_vae(&QWEN_IMAGE21, &values[..65]),
        Err(VaeFamilyError::InvalidShape { .. })
    ));
    assert!(matches!(
        spec_by_name("sd15"),
        Err(VaeFamilyError::RefusedFamily { .. })
    ));
    assert!(matches!(
        spec_by_name("qwen-image"),
        Err(VaeFamilyError::RefusedFamily { .. })
    ));
}

#[test]
fn vae_family_flux2_pack_unpack_golden_order() {
    let latents = [
        10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0,
        27.0,
    ];
    assert!(matches!(
        pack_latents(&FLUX2_SMALL, &latents, 128, 2, 2),
        Err(VaeFamilyError::ChannelMismatch { .. })
    ));
    let two = VaeFamilySpec {
        latent_channels: 2,
        diffusion_channels: 8,
        ..FLUX2_SMALL
    };
    let packed = pack_latents(&two, &latents, 2, 2, 4).expect("pack");
    assert_eq!((packed.channels, packed.height, packed.width), (8, 1, 2));
    assert_eq!(
        packed.data,
        [
            10.0, 12.0, 11.0, 13.0, 14.0, 16.0, 15.0, 17.0, 20.0, 22.0, 21.0, 23.0, 24.0, 26.0,
            25.0, 27.0
        ]
    );
    let back = unpack_latents(&two, &packed.data, 8, 1, 2).expect("unpack");
    assert_eq!(back, latents);
    assert!(matches!(
        pack_latents(&two, &latents[..12], 2, 3, 2),
        Err(VaeFamilyError::InvalidShape { .. })
    ));
    assert!(matches!(
        pack_latents(&two, &latents, 2, 1, 5),
        Err(VaeFamilyError::InvalidShape { .. })
    ));
    assert!(matches!(
        unpack_latents(&FLUX2_SMALL, &[0.0; 8], 128, 1, 2),
        Err(VaeFamilyError::InvalidShape { .. })
    ));
}

#[test]
fn vae_family_qwen_passes_64_channels_and_refuses_128() {
    let values: Vec<f32> = (0..64 * 15).map(|i| i as f32 * 0.25).collect();
    let packed = pack_latents(&QWEN_IMAGE21, &values, 64, 3, 5).expect("pass-through");
    assert_eq!((packed.channels, packed.height, packed.width), (64, 3, 5));
    assert_eq!(packed.data, values);
    let back = unpack_latents(&QWEN_IMAGE21, &packed.data, 64, 3, 5).expect("unpack");
    assert_eq!(back, values);
    assert!(matches!(
        pack_latents(&QWEN_IMAGE21, &values, 128, 3, 5),
        Err(VaeFamilyError::ChannelMismatch { .. })
    ));
    assert!(matches!(
        unpack_latents(&QWEN_IMAGE21, &[0.0; 128], 128, 1, 1),
        Err(VaeFamilyError::ChannelMismatch { .. })
    ));
}

#[test]
fn vae_family_channel_guards_reject_all_foreign_counts() {
    for spec in [&FLUX2_SMALL, &QWEN_IMAGE21] {
        for count in [4, 16, 32, 64, 128] {
            assert_eq!(
                check_latent_channels(spec, count).is_ok(),
                count == spec.latent_channels
            );
            assert_eq!(
                check_diffusion_channels(spec, count).is_ok(),
                count == spec.diffusion_channels
            );
        }
    }
}

#[test]
fn vae_family_key_validation_names_errors_and_refuses_aliases() {
    let entries = keys_of(&FLUX2_SMALL);
    let refs: Vec<(&str, &[usize])> = entries
        .iter()
        .map(|(name, shape)| (*name, shape.as_slice()))
        .collect();
    let (_temp, map) = checkpoint(&refs);
    validate_required_keys(&FLUX2_SMALL, &map).expect("complete keys");

    let mut missing = refs.clone();
    missing.retain(|(name, _)| *name != "decoder.conv_out.weight");
    let (_temp, map) = checkpoint(&missing);
    assert_eq!(
        validate_required_keys(&FLUX2_SMALL, &map),
        Err(VaeFamilyError::MissingKey {
            family: "flux2-small",
            key: "decoder.conv_out.weight".to_owned(),
        })
    );

    let mut duplicate = refs.clone();
    duplicate.push(("encoder.quant_conv.weight", RANK4));
    let (_temp, map) = checkpoint(&duplicate);
    assert_eq!(
        validate_required_keys(&FLUX2_SMALL, &map),
        Err(VaeFamilyError::DuplicateKey {
            family: "flux2-small",
            key: "quant_conv.weight".to_owned(),
            alias: "encoder.quant_conv.weight".to_owned(),
        })
    );

    let mut alias = refs.clone();
    alias.push(("first_stage_model.decoder.norm_out.weight", RANK1));
    let (_temp, map) = checkpoint(&alias);
    assert_eq!(
        validate_required_keys(&FLUX2_SMALL, &map),
        Err(VaeFamilyError::UnexpectedKey {
            family: "flux2-small",
            key: "first_stage_model.decoder.norm_out.weight".to_owned(),
        })
    );

    let mut wrong_shape: Vec<(&str, &[usize])> = entries
        .iter()
        .map(|(name, shape)| (*name, shape.as_slice()))
        .collect();
    for (name, shape) in &mut wrong_shape {
        if *name == "encoder.conv_in.weight" {
            *shape = RANK3;
        }
    }
    let (_temp, map) = checkpoint(&wrong_shape);
    assert_eq!(
        validate_required_keys(&FLUX2_SMALL, &map),
        Err(VaeFamilyError::ShapeMismatch {
            family: "flux2-small",
            key: "encoder.conv_in.weight".to_owned(),
            expected: 4,
            actual: 3,
        })
    );
}

#[test]
fn vae_family_qwen_key_map_accepts_exact_and_refuses_unresolved() {
    let entries = keys_of(&QWEN_IMAGE21);
    let refs: Vec<(&str, &[usize])> = entries
        .iter()
        .map(|(name, shape)| (*name, shape.as_slice()))
        .collect();
    let (_temp, map) = checkpoint(&refs);
    validate_required_keys(&QWEN_IMAGE21, &map).expect("exact qwen keys");

    let mut unresolved = refs.clone();
    unresolved.push((
        "encoder.downsamples.0.downsamples.0.residual.0.weight",
        RANK1,
    ));
    let (_temp, map) = checkpoint(&unresolved);
    assert_eq!(
        validate_required_keys(&QWEN_IMAGE21, &map),
        Err(VaeFamilyError::RefusedKeyFamily {
            family: "qwen-image21",
            keys: "qwen21.down/resnet",
            reason: "pinned conversion does not resolve to the Wan residual block path",
        })
    );

    let mut alias_only: Vec<(&str, &[usize])> = refs
        .iter()
        .copied()
        .filter(|(name, _)| *name != "conv2.weight")
        .collect();
    alias_only.push(("first_stage_model.conv2.weight", RANK1));
    let (_temp, map) = checkpoint(&alias_only);
    assert!(matches!(
        validate_required_keys(&QWEN_IMAGE21, &map),
        Err(VaeFamilyError::MissingKey { .. } | VaeFamilyError::UnexpectedKey { .. })
    ));
}
