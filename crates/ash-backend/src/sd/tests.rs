use super::*;
use crate::VkError;
use crate::model_spec::tensor_keys;
use honkbox_sd_core::{Sampler, Scheduler};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Owns one unique temp file; removal happens on every exit path.
struct TempFile(std::path::PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

impl std::ops::Deref for TempFile {
    type Target = std::path::PathBuf;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

fn temp_checkpoint(ext: &str, bytes: &[u8]) -> TempFile {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let path = honkbox_residency::bucket_dir("ash-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-ash-{}-{}-{stamp}.{ext}",
            std::process::id(),
            TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
    std::fs::write(&path, bytes).expect("write temp checkpoint");
    TempFile(path)
}

fn spec_checkpoint(omit: Option<&str>, prefixed: bool) -> TempFile {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (_, key) in tensor_keys(&SD15_REDUCED) {
        if omit == Some(key.as_str()) {
            continue;
        }
        let dims = if key == "time_embedding.linear_1.weight" {
            vec![8, 4]
        } else if key == "time_embedding.linear_2.weight" {
            vec![8, 8]
        } else if key.ends_with(".weight") {
            vec![4, 4, 3, 3]
        } else {
            vec![4]
        };
        let count: usize = dims.iter().product();
        let start = payload.len();
        payload.resize(start + count * 4, 0);
        let end = payload.len();
        let prefix = if key.starts_with("decoder.") {
            "first_stage_model."
        } else {
            "model.diffusion_model."
        };
        let header_key = if prefixed {
            format!("{prefix}{key}")
        } else {
            key
        };
        header.insert(
            header_key,
            serde_json::json!({
                "dtype": "F32",
                "shape": dims,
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
    temp_checkpoint("safetensors", &bytes)
}

#[test]
fn inspect_checkpoint_validates_then_infers() {
    let valid = spec_checkpoint(None, false);
    let shapes = inspect_checkpoint(&valid).expect("inspect");
    assert_eq!(shapes.latent_channels, 4);
    assert_eq!(shapes.timestep_hidden, 8);

    let missing = spec_checkpoint(Some("time_embedding.linear_2.bias"), false);
    assert!(
        matches!(inspect_checkpoint(&missing), Err(SdError::Backend(msg)) if msg.contains("timestep linear 2")),
        "missing declared tensor must be named"
    );
}

#[test]
fn inspect_accepts_single_file_prefixed_keys() {
    let path = spec_checkpoint(None, true);
    let shapes = inspect_checkpoint(&path).expect("prefixed inspect");
    assert_eq!(shapes.latent_channels, 4);
    assert_eq!(shapes.timestep_hidden, 8);
}

fn safetensors_bytes() -> Vec<u8> {
    safetensors_with_tensor("[8,4,3,3]", "F32", 1152)
}

fn safetensors_with_tensor(shape: &str, dtype: &str, byte_len: usize) -> Vec<u8> {
    let header = format!(
        "{{\"{UNET_INPUT_TENSOR}\":{{\"dtype\":\"{dtype}\",\"shape\":{shape},\"data_offsets\":[0,{byte_len}]}}}}"
    );
    let mut bytes = u64::try_from(header.len())
        .expect("header length")
        .to_le_bytes()
        .to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.resize(bytes.len() + byte_len, 0);
    bytes
}

fn request(width: u32, height: u32) -> Txt2ImgRequest {
    Txt2ImgRequest {
        prompt: "test".to_owned(),
        seed: 42,
        steps: 4,
        width,
        height,
        model_slug: "comfy:checkpoints/sdxl.safetensors".to_owned(),
        clip: None,
        vae: None,
        sampler: None,
        scheduler: None,
        cfg_scale: None,
        negative_prompt: None,
        loras: None,
        init_image: None,
        mask_image: None,
        strength: None,
        hires: None,
        control_net: None,
        control_image: None,
        controlnet_strength: None,
        control_type: None,
    }
}

#[test]
fn epsilon_guidance_matches_cpu_reference() {
    let Some(device) = device() else { return };
    let guidance = Cfg::new(device).expect("cfg pipeline");
    let cond = [0.5_f32, -1.0, 0.25, 0.75, -0.5, 0.125, 1.5, -0.25];
    let uncond = [-0.2_f32, 0.3, 0.9, -0.4, 0.1, -0.75, 0.35, 0.6];
    let scale = 7.5_f32;
    let expected: Vec<f32> = cond
        .iter()
        .zip(&uncond)
        .map(|(c, u)| u + scale * (c - u))
        .collect();
    let actual = guided_epsilon(&guidance, &cond, &uncond, scale).expect("guided eps");
    assert_eq!(actual.len(), cond.len());
    for (got, want) in actual.iter().zip(&expected) {
        assert!((got - want).abs() < 1e-4, "got {got}, want {want}");
    }
}

#[test]
fn sampling_request_dispatches_landed_names_and_refuses_rest() {
    let mut req = request(64, 64);
    assert!(plan_sampling_request(&req).is_ok());
    req.scheduler = Some(Scheduler::Discrete);
    assert!(plan_sampling_request(&req).is_ok());

    req.sampler = Some(Sampler::Euler);
    assert_eq!(
        plan_sampling_request(&req)
            .expect("euler is the canonical SD1.5 row")
            .executed_kernel(),
        "ash-sd:ddim-discrete"
    );
    req.sampler = Some(Sampler::EulerA);
    assert_eq!(
        plan_sampling_request(&req)
            .expect("euler-a landed")
            .executed_kernel(),
        "ash-sd:euler-a-discrete"
    );
    req.sampler = Some(Sampler::Dpmpp2m);
    req.scheduler = Some(Scheduler::Karras);
    assert_eq!(
        plan_sampling_request(&req)
            .expect("dpm++2m/karras landed")
            .executed_kernel(),
        "ash-sd:dpmpp-2m-karras"
    );

    req.sampler = Some(Sampler::Lcm);
    assert!(
        matches!(plan_sampling_request(&req), Err(SdError::Backend(msg)) if msg.contains("lcm")),
        "unsupported sampler must be named"
    );
    req.sampler = None;
    req.scheduler = Some(Scheduler::Ays);
    assert!(
        matches!(plan_sampling_request(&req), Err(SdError::Backend(msg)) if msg.contains("ays")),
        "unsupported scheduler must be named"
    );
    assert_eq!(req.steps, 4);
}

#[test]
fn invalid_sampler_request_does_not_report_ddim_kernel() {
    let valid = request(64, 64);
    assert_eq!(planned_kernel_name(&valid), Some("ash-sd:ddim-discrete"));

    let mut euler_a = request(64, 64);
    euler_a.sampler = Some(Sampler::EulerA);
    assert_eq!(
        planned_kernel_name(&euler_a),
        Some("ash-sd:euler-a-discrete")
    );

    let mut invalid_sampler = request(64, 64);
    invalid_sampler.sampler = Some(Sampler::Lcm);
    assert_eq!(planned_kernel_name(&invalid_sampler), None);

    let mut invalid_scheduler = request(64, 64);
    invalid_scheduler.scheduler = Some(Scheduler::Ays);
    assert_eq!(planned_kernel_name(&invalid_scheduler), None);
}

#[test]
fn conditioning_guard_names_every_unsupported_field() {
    let mut lora = request(64, 64);
    lora.loras = Some(vec![honkbox_sd_core::LoraRef {
        path: PathBuf::from("adapter.safetensors"),
        strength: 0.5,
    }]);
    let mut hires = request(64, 64);
    hires.hires = Some(honkbox_sd_core::HiresFix {
        scale: 1.5,
        target: None,
        denoising_strength: 0.5,
        upscaler_model: None,
    });
    let mut init = request(64, 64);
    init.init_image = Some(PathBuf::from("init.png"));
    let mut mask = request(64, 64);
    mask.mask_image = Some(PathBuf::from("mask.png"));
    let mut denoise = request(64, 64);
    denoise.strength = Some(0.5);
    let mut control_net = request(64, 64);
    control_net.control_net = Some(PathBuf::from("control.safetensors"));
    let mut control_image = request(64, 64);
    control_image.control_image = Some(vec![0]);
    let mut control_strength = request(64, 64);
    control_strength.controlnet_strength = Some(0.5);
    let mut control_type = request(64, 64);
    control_type.control_type = Some(honkbox_sd_core::sd_control_type_t::SD_CONTROL_TYPE_NONE);

    let cases = [
        (&lora, "loras"),
        (&hires, "hires_fix"),
        (&init, "init_image"),
        (&mask, "mask_image"),
        (&denoise, "strength"),
        (&control_net, "control_net"),
        (&control_image, "control_image"),
        (&control_strength, "controlnet_strength"),
        (&control_type, "control_type"),
    ];
    for (req, field) in cases {
        let err = reject_unsupported_conditioning(req)
            .expect_err("unsupported conditioning must be refused");
        assert_eq!(
            err,
            SdError::UnsupportedConditioning {
                field: field.to_owned()
            },
            "{field} must be named"
        );
        assert!(err.to_string().contains(field), "{field}: {err}");
    }
    assert_eq!(reject_unsupported_conditioning(&request(64, 64)), Ok(()));
    let mut empty_loras = request(64, 64);
    empty_loras.loras = Some(Vec::new());
    assert_eq!(reject_unsupported_conditioning(&empty_loras), Ok(()));

    // Two ignored fields name the first one in fixed precedence.
    let mut both = hires;
    both.loras = lora.loras.clone();
    assert_eq!(
        reject_unsupported_conditioning(&both),
        Err(SdError::UnsupportedConditioning {
            field: "hires_fix".to_owned()
        })
    );
}

fn device() -> Option<Arc<VulkanDevice>> {
    match VulkanDevice::headless() {
        Ok(device) => Some(Arc::new(device)),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            None
        }
        Err(e) => panic!("vulkan api failed: {e:?}"),
    }
}

#[test]
fn admit_gates_on_the_selected_device() {
    let Some(device) = device() else { return };
    let pipeline = AshSdPipeline::new(device, PathBuf::from("unused"));
    assert_eq!(pipeline.admit(&CapacityRequirements::default()), Ok(()));
    let impossible = CapacityRequirements {
        subgroup_size: u32::MAX,
        ..CapacityRequirements::default()
    };
    assert!(matches!(
        pipeline.admit(&impossible),
        Err(VkError::InsufficientCapacity {
            capability: "subgroupSize",
            ..
        })
    ));
}

#[test]
fn checkpoint_admission_accepts_sd_safetensors() {
    let safetensors = temp_checkpoint("safetensors", &safetensors_bytes());
    assert_eq!(admit_checkpoint(&safetensors), Ok(()));
    let gguf = temp_checkpoint("gguf", b"GGUF\x03\0\0\0rest");
    assert!(
        matches!(admit_checkpoint(&gguf), Err(SdError::Backend(msg)) if msg.contains("tensor map")),
        "GGUF must be refused by name"
    );
}

#[test]
fn checkpoint_admission_checks_unet_tensor() {
    let empty_header = br#"{"__metadata__":{}}"#;
    let mut empty_bytes = u64::try_from(empty_header.len())
        .expect("header length")
        .to_le_bytes()
        .to_vec();
    empty_bytes.extend_from_slice(empty_header);
    let missing = temp_checkpoint("safetensors", &empty_bytes);
    assert!(
        matches!(admit_checkpoint(&missing), Err(SdError::Backend(msg)) if msg.contains("missing UNet")),
        "empty tensor map must be refused"
    );
    let wrong = temp_checkpoint(
        "safetensors",
        &safetensors_with_tensor("[8,3,3,3]", "F32", 864),
    );
    assert!(
        matches!(admit_checkpoint(&wrong), Err(SdError::Backend(msg)) if msg.contains("shape")),
        "wrong latent channels must be refused"
    );
}

#[test]
fn checkpoint_admission_rejects_bad_inputs() {
    let missing = honkbox_residency::bucket_dir("ash-tests")
        .expect("tmp bucket")
        .join("honkbox-ash-no-such-checkpoint.safetensors");
    let empty = temp_checkpoint("safetensors", b"");
    let wrong_ext = temp_checkpoint("bin", b"data");
    let bad_magic = temp_checkpoint("gguf", b"NOTGGUF!");
    let truncated = temp_checkpoint("safetensors", b"\x02\0");
    let mut bad_len = 1000u64.to_le_bytes().to_vec();
    bad_len.extend_from_slice(b"{}");
    let huge_header = temp_checkpoint("safetensors", &bad_len);
    for path in [
        missing.as_path(),
        empty.as_path(),
        wrong_ext.as_path(),
        bad_magic.as_path(),
        truncated.as_path(),
        huge_header.as_path(),
    ] {
        assert!(
            matches!(admit_checkpoint(path), Err(SdError::Backend(_))),
            "expected rejection for {}",
            path.display()
        );
    }
}

#[test]
fn generate_rejects_checkpoint_without_unet_tensor() {
    let Some(device) = device() else { return };
    let empty_header = br#"{"__metadata__":{}}"#;
    let mut empty_bytes = u64::try_from(empty_header.len())
        .expect("header length")
        .to_le_bytes()
        .to_vec();
    empty_bytes.extend_from_slice(empty_header);
    let path = temp_checkpoint("safetensors", &empty_bytes);
    let pipeline = AshSdPipeline::new(device, path.clone());
    assert!(matches!(
        pipeline.generate(&request(512, 512), &AtomicBool::new(false)),
        Err(SdError::Backend(msg)) if msg.contains("UNet")
    ));
}

#[test]
fn generate_checks_request_then_checkpoint_then_sampling() {
    let Some(device) = device() else { return };
    let missing = PathBuf::from("honkbox-ash-no-such-checkpoint.safetensors");
    let pipeline = AshSdPipeline::new(device.clone(), missing.clone());

    let cancelled = AtomicBool::new(true);
    assert!(matches!(
        pipeline.generate(&request(512, 512), &cancelled),
        Err(SdError::Cancelled)
    ));

    assert!(matches!(
        pipeline.generate(&request(3000, 512), &AtomicBool::new(false)),
        Err(SdError::TooLarge { edge: 3000 })
    ));
    assert!(matches!(
        pipeline.generate(&request(0, 512), &AtomicBool::new(false)),
        Err(SdError::Backend(msg)) if msg.contains("dimensions")
    ));
    assert!(matches!(
        pipeline.generate(&request(512, 512), &AtomicBool::new(false)),
        Err(SdError::Backend(msg)) if msg.contains("checkpoint")
    ));

    let valid = temp_checkpoint("safetensors", &safetensors_bytes());
    let ready = AshSdPipeline::new(device, valid.clone());
    assert!(matches!(
        ready.generate(&request(512, 512), &AtomicBool::new(false)),
        Err(SdError::Backend(msg)) if msg.contains("CLIP_VOCAB_DIR")
    ));
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::float_cmp)] // synthetic index <= 999; endpoint is exactly 1.0
fn fallback_alphas_and_schedule_are_denoising_ordered() {
    let alphas: Vec<f32> = (0..DIFFUSION_STEPS)
        .map(|i| 0.999 - i as f32 * 0.0009)
        .collect();
    assert!(alphas.windows(2).all(|w| w[0] > w[1]));
    let (timesteps, cumprod) = schedule(4, &alphas).expect("schedule");
    assert_eq!(timesteps, vec![999, 666, 333, 0]);
    assert!(cumprod.windows(2).all(|w| w[0] < w[1]));
    assert_eq!(cumprod.len(), 5);
    assert_eq!(cumprod[4], 1.0);
}

#[test]
fn latent_shape_and_rgba_validate_geometry() {
    assert_eq!(latent_shape(64, 128).expect("shape"), (16, 8));
    assert!(latent_shape(63, 128).is_err());
    let pixels = vec![1.0_f32; 3 * 64];
    let image = rgba(&pixels, 8, 8).expect("rgba");
    assert_eq!(image.len(), 8 * 8 * 4);
    assert!(
        image
            .as_chunks::<4>()
            .0
            .iter()
            .all(|px| px == &[255, 255, 255, 255])
    );
    assert!(rgba(&pixels, 4, 4).is_err());
}
