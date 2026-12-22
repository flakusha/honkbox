use super::*;

#[test]
fn engine_version_maps_by_backend_id() {
    assert_eq!(
        engine_version_for(SD_CPP_BACKEND_ID),
        Some(SD_CPP_ENGINE_VERSION)
    );
    assert_eq!(
        engine_version_for("stub"),
        None,
        "stub has no separate engine"
    );
    assert_eq!(engine_version_for(""), None);
}

fn req(seed: u64, width: u32, height: u32) -> Txt2ImgRequest {
    Txt2ImgRequest {
        prompt: "a red fox, portrait".to_string(),
        seed,
        steps: 20,
        width,
        height,
        model_slug: "comfy:checkpoints/x.safetensors".to_string(),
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
fn control_pair_accepts_only_complete_pairs() {
    // Plain generation: no control fields at all.
    let plain = req(1, 64, 64);
    assert!(control_pair(&plain).unwrap().is_none());

    // Both halves: the weights path and the raw PNG bytes come through.
    let png = b"\x89PNG\r\n\x1a\nfake";
    let mut both = req(1, 64, 64);
    both.control_net = Some(PathBuf::from("/models/controlnet/c.safetensors"));
    both.control_image = Some(png.to_vec());
    let (weights, image) = control_pair(&both).unwrap().expect("complete pair");
    assert_eq!(
        weights,
        std::path::Path::new("/models/controlnet/c.safetensors")
    );
    assert_eq!(image, png);

    // A lone half would render without its conditioning (the engine
    // drops an unpaired control image): both mismatches are errors.
    let mut lone_weights = req(1, 64, 64);
    lone_weights.control_net = Some(PathBuf::from("/models/controlnet/c.safetensors"));
    assert_eq!(
        control_pair(&lone_weights),
        Err(SdError::Backend(
            "control_net weights without control_image: nothing to condition on".to_owned(),
        )),
    );

    let mut lone_image = req(1, 64, 64);
    lone_image.control_image = Some(png.to_vec());
    assert_eq!(
        control_pair(&lone_image),
        Err(SdError::Backend(
            "control_image without control_net weights: the engine ignores a control image when no ControlNet is loaded".to_owned(),
        )),
    );
}

#[test]
fn control_type_from_name_uses_the_engine_name_table() {
    let canny = control_type_from_name("canny").expect("canny is a vendor name");
    assert_ne!(canny, sd_control_type_t::SD_CONTROL_TYPE_NONE);
    assert_eq!(
        control_type_from_name("none"),
        Some(sd_control_type_t::SD_CONTROL_TYPE_NONE)
    );
    // Engine aliases resolve onto the same conditioning type.
    assert_eq!(control_type_from_name("lineart"), Some(canny));
    assert_eq!(
        control_type_from_name("hed"),
        control_type_from_name("scribble")
    );
    // Anything else is rejected — empty, unknown, and wrong-case alike
    // (the engine's name match is case-sensitive).
    assert_eq!(control_type_from_name("bogus"), None);
    assert_eq!(control_type_from_name(""), None);
    assert_eq!(control_type_from_name("CANNY"), None);
}

#[test]
fn stage_control_threads_type_and_weights_and_refuses_missing_weights() {
    let weights = honkbox_residency::bucket_dir("sd-core-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-test-cnet-{}-{}.safetensors",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos()),
        ));
    std::fs::write(&weights, b"cn").expect("write weights");
    let png: &[u8] = b"\x89PNG\r\n\x1a\nfake";

    // A named type + real weights file ride onto the vendor configs.
    let mut both = req(7, 64, 64);
    both.control_net = Some(weights.clone());
    both.control_image = Some(png.to_vec());
    both.control_type = control_type_from_name("canny");
    let mut config = ConfigBuilder::default();
    config.prompt("a honk".to_owned());
    let mut model = ModelConfigBuilder::default();
    let staged = stage_control(&both, &mut config, &mut model).expect("a complete pair stages");
    let staged = staged.expect("pair present");
    // The builder validates that a checkpoint slot is set (the engine
    // path always has one); a stand-in path never reaches the engine.
    model.model(PathBuf::from("comfy:checkpoints/x.safetensors"));
    let built = config.build().expect("config builds");
    let model_built = model.build().expect("model builds");
    assert_eq!(
        built.control_type(),
        sd_control_type_t::SD_CONTROL_TYPE_CANNY
    );
    assert_eq!(built.control_image_path(), staged);
    assert_eq!(model_built.control_net_path(), weights);
    let _ = std::fs::remove_file(&staged);

    // No named type: the vendor default NONE (preprocessed map).
    let mut plain = req(7, 64, 64);
    plain.control_net = Some(weights.clone());
    plain.control_image = Some(png.to_vec());
    let mut config = ConfigBuilder::default();
    config.prompt("a honk".to_owned());
    let mut model = ModelConfigBuilder::default();
    let staged = stage_control(&plain, &mut config, &mut model)
        .expect("a complete pair stages")
        .expect("pair present");
    let _ = std::fs::remove_file(&staged);
    model.model(PathBuf::from("comfy:checkpoints/x.safetensors"));
    assert_eq!(
        config.build().expect("config builds").control_type(),
        sd_control_type_t::SD_CONTROL_TYPE_NONE
    );

    // A weights path that does not resolve is refused before any engine
    // work, naming the file.
    let mut missing = req(7, 64, 64);
    missing.control_net = Some(PathBuf::from("/nonexistent/cn.safetensors"));
    missing.control_image = Some(png.to_vec());
    let mut config = ConfigBuilder::default();
    config.prompt("a honk".to_owned());
    let mut model = ModelConfigBuilder::default();
    let err = stage_control(&missing, &mut config, &mut model).expect_err("missing weights");
    let SdError::Backend(msg) = err else {
        panic!("expected Backend variant, got {err:?}")
    };
    assert!(msg.contains("/nonexistent/cn.safetensors"), "{msg}");

    let _ = std::fs::remove_file(&weights);
}

#[test]
fn sampler_names_roundtrip_and_reject_unknown() {
    for (i, name) in SAMPLER_NAMES.iter().enumerate() {
        let parsed = Sampler::parse(name).expect("parse");
        assert_eq!(parsed.name(), *name);
        assert_eq!(parsed as usize, i);
    }
    assert!(Sampler::parse("eulers").is_none());
    assert!(Sampler::parse("EULER").is_none());
    assert!(Sampler::parse("").is_none());
}

#[test]
fn scheduler_names_roundtrip_and_reject_unknown() {
    for (i, name) in SCHEDULER_NAMES.iter().enumerate() {
        let parsed = Scheduler::parse(name).expect("parse");
        assert_eq!(parsed.name(), *name);
        assert_eq!(parsed as usize, i);
    }
    assert!(Scheduler::parse("normal").is_none());
    assert!(Scheduler::parse("Karras").is_none());
}

#[test]
fn defaults_are_the_fixed_recipe() {
    // `None` overrides mean today's recipe: euler + `normal` (discrete)
    // + CFG 7.0, no negative prompt — recorded names stay stable.
    assert_eq!(SAMPLER, "euler");
    assert_eq!(SCHEDULER, "normal");
    assert_eq!(Sampler::parse(SAMPLER), Some(Sampler::Euler));
    assert_eq!(Scheduler::parse("discrete"), Some(Scheduler::Discrete));
    let r = req(1, 8, 8);
    assert!(r.sampler.is_none() && r.scheduler.is_none());
    assert!(r.cfg_scale.is_none() && r.negative_prompt.is_none());
}

#[test]
fn stub_is_byte_deterministic() {
    let a = StubPipeline
        .generate(&req(42, 32, 32), &AtomicBool::new(false))
        .expect("gen");
    let b = StubPipeline
        .generate(&req(42, 32, 32), &AtomicBool::new(false))
        .expect("gen");
    assert_eq!(a.rgba, b.rgba);
    let pa = encode_image(a, OutputFormat::Png).expect("png");
    let pb = encode_image(b, OutputFormat::Png).expect("png");
    assert_eq!(pa, pb);
    assert_ne!(pa, [] as [u8; 0]);
}

#[test]
fn stub_honors_size() {
    let img = StubPipeline
        .generate(&req(7, 8, 6), &AtomicBool::new(false))
        .expect("gen");
    assert_eq!((img.width, img.height), (8, 6));
    assert_eq!(img.rgba.len(), 8 * 6 * 4);
}

#[test]
fn stub_rejects_zero_dimensions() {
    for (w, h) in [(0, 16), (16, 0), (0, 0)] {
        let err = StubPipeline
            .generate(&req(1, w, h), &AtomicBool::new(false))
            .expect_err("zero dimension must be rejected");
        assert!(matches!(err, SdError::Backend(_)), "{err:?}");
    }
}

#[test]
fn temp_outputs_removed_even_when_generation_failed() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = honkbox_residency::bucket_dir("sd-core-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-cleanup-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("test dir");
    let out = dir.join("out.png");
    let control = dir.join("control.png");
    std::fs::write(&out, b"png").expect("out");
    std::fs::write(&control, b"ctl").expect("control");
    assert_eq!(
        read_and_remove_outputs(&out, Some(&control)),
        Some(b"png".to_vec())
    );
    assert!(
        !out.exists() && !control.exists(),
        "temp files must be gone"
    );
    std::fs::remove_dir_all(&dir).expect("remove test dir");
}

/// Cancel contract at the seam: a set flag answers the NAMED
/// [`SdError::Cancelled`] — never a partial or normal-looking image —
/// and a fresh flag behaves exactly like the uncancellable past. The
/// stub checks the flag before any work and again between pixel rows,
/// so a cancel that lands mid-render interrupts the same way; the
/// deterministic mid-flight interruption (parked inside `generate`,
/// cancel from the job endpoint, 409 `job_cancelled`) lives at the
/// HTTP layer in `crates/server/tests/jobs.rs`, where timing is
/// gate-controlled.
#[test]
fn stub_cancelled_flag_returns_named_error() {
    let cancelled = AtomicBool::new(false);
    cancelled.store(true, Ordering::Relaxed);
    let err = StubPipeline
        .generate(&req(42, 32, 32), &cancelled)
        .expect_err("cancelled");
    assert_eq!(err, SdError::Cancelled);
    assert_eq!(err.to_string(), "generation cancelled before completion");

    // Largest canvas the seam accepts: the between-rows check runs
    // 2047 times, so a flag flipped while the render is underway still
    // resolves to the same named error (observed on any but the
    // fastest possible completion; the entry check above is the
    // always-deterministic half).
    let flag = Arc::new(AtomicBool::new(false));
    let worker_flag = Arc::clone(&flag);
    let worker = std::thread::spawn(move || {
        let img_req = req(7, 2048, 2048);
        StubPipeline.generate(&img_req, &worker_flag)
    });
    flag.store(true, Ordering::Relaxed);
    if let Err(err) = worker.join().expect("worker") {
        assert_eq!(err, SdError::Cancelled);
    }
}

#[test]
fn stub_caps_longest_edge() {
    assert!(
        StubPipeline
            .generate(&req(1, 2049, 16), &AtomicBool::new(false))
            .is_err()
    );
    assert!(
        StubPipeline
            .generate(&req(1, 16, 2049), &AtomicBool::new(false))
            .is_err()
    );
    assert!(
        StubPipeline
            .generate(&req(1, 2048, 2048), &AtomicBool::new(false))
            .is_ok()
    );
}

#[test]
fn different_seeds_differ() {
    let a = StubPipeline
        .generate(&req(1, 16, 16), &AtomicBool::new(false))
        .expect("gen");
    let b = StubPipeline
        .generate(&req(2, 16, 16), &AtomicBool::new(false))
        .expect("gen");
    assert_ne!(a.rgba, b.rgba);
}

/// The stub cannot apply img2img/mask/`LoRA`/hires/`ControlNet` conditioning,
/// so it refuses instead of silently rendering a plain txt2img image.
#[test]
fn stub_refuses_unhonored_conditioning() {
    let cases = [
        (
            Txt2ImgRequest {
                loras: Some(vec![LoraRef {
                    path: PathBuf::from("/models/loras/x.safetensors"),
                    strength: 0.8,
                }]),
                ..req(9, 16, 16)
            },
            "loras",
        ),
        (
            Txt2ImgRequest {
                init_image: Some(PathBuf::from("/tmp/in.png")),
                strength: Some(0.5),
                ..req(9, 16, 16)
            },
            "init_image",
        ),
        (
            Txt2ImgRequest {
                mask_image: Some(PathBuf::from("/tmp/mask.png")),
                ..req(9, 16, 16)
            },
            "mask_image",
        ),
        (
            Txt2ImgRequest {
                hires: Some(HiresFix {
                    scale: 2.0,
                    target: None,
                    denoising_strength: 0.7,
                    upscaler_model: None,
                }),
                ..req(9, 16, 16)
            },
            "hires_fix",
        ),
        (
            Txt2ImgRequest {
                control_net: Some(PathBuf::from("/models/controlnet/c.safetensors")),
                control_image: Some(vec![0x89, b'P', b'N', b'G']),
                controlnet_strength: Some(0.5),
                ..req(9, 16, 16)
            },
            "control_net",
        ),
    ];
    for (request, field) in cases {
        match StubPipeline.generate(&request, &AtomicBool::new(false)) {
            Err(SdError::UnsupportedConditioning { field: got }) => assert_eq!(got, field),
            other => panic!("{field}: expected UnsupportedConditioning, got {other:?}"),
        }
    }
}

/// Hires-fix target resolution: explicit target wins; scaling rounds to
/// nearest and never collapses to zero.
#[test]
fn hires_target_resolution() {
    let scaled = HiresFix {
        scale: 2.0,
        target: None,
        denoising_strength: 0.7,
        upscaler_model: None,
    };
    assert_eq!(hires_target((1024, 512), &scaled), (2048, 1024));
    let frac = HiresFix {
        scale: 1.25,
        target: None,
        denoising_strength: 0.7,
        upscaler_model: None,
    };
    assert_eq!(hires_target((1024, 640), &frac), (1280, 800));
    let explicit = HiresFix {
        scale: 2.0,
        target: Some((640, 1536)),
        denoising_strength: 0.7,
        upscaler_model: None,
    };
    assert_eq!(hires_target((1024, 1024), &explicit), (640, 1536));
    let tiny = HiresFix {
        scale: 0.001,
        target: None,
        denoising_strength: 0.7,
        upscaler_model: None,
    };
    assert_eq!(hires_target((16, 16), &tiny), (1, 1));
}

/// Vendor hires bundle: modeled upscaler carries its path, latent carries
/// none, and a missing modeled file is a loud refusal (never the vendor
/// panic on MODEL-without-path).
#[test]
fn hires_vendor_params_modeled_latent_and_missing() {
    let latent = hires_vendor_params(&Txt2ImgRequest {
        hires: Some(HiresFix {
            scale: 2.0,
            target: None,
            denoising_strength: 0.7,
            upscaler_model: None,
        }),
        ..req(9, 16, 16)
    })
    .expect("latent params")
    .expect("hires present");
    assert_eq!(
        latent.0,
        diffusion_rs::api::Upscaler::SD_HIRES_UPSCALER_LATENT
    );
    assert_eq!(latent.2, None);
    let weights = honkbox_residency::bucket_dir("sd-core-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-hires-test-{}.pth", std::process::id()));
    std::fs::write(&weights, b"fake").expect("temp weights");
    let modeled = hires_vendor_params(&Txt2ImgRequest {
        hires: Some(HiresFix {
            scale: 2.0,
            target: None,
            denoising_strength: 0.7,
            upscaler_model: Some(weights.clone()),
        }),
        ..req(9, 16, 16)
    })
    .expect("modeled params")
    .expect("hires present");
    assert_eq!(
        modeled.0,
        diffusion_rs::api::Upscaler::SD_HIRES_UPSCALER_MODEL
    );
    assert_eq!(modeled.2.as_deref(), Some(weights.as_path()));
    std::fs::remove_file(&weights).ok();
    let missing = PathBuf::from("/nonexistent/honkbox-hires-missing.pth");
    let refused = hires_vendor_params(&Txt2ImgRequest {
        hires: Some(HiresFix {
            scale: 2.0,
            target: None,
            denoising_strength: 0.7,
            upscaler_model: Some(missing),
        }),
        ..req(9, 16, 16)
    });
    assert!(matches!(refused, Err(SdError::Backend(_))), "{refused:?}");
}

/// Minimal safetensors prelude: 8 B LE header len plus a JSON header.
fn header_bytes(keys: &[&str]) -> Vec<u8> {
    let tensors: serde_json::Map<String, serde_json::Value> = keys
        .iter()
        .map(|k| ((*k).to_string(), serde_json::json!({"dtype": "F32"})))
        .collect();
    let body = serde_json::to_vec(&tensors).expect("json");
    let mut out = (body.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&body);
    out
}

#[test]
fn prefixed_header_stays_on_model_slot() {
    let header = header_bytes(&["model.diffusion_model.txt_in.weight"]);
    assert!(!safetensors_header_is_prefixless(&header));
}

#[test]
fn prefixless_header_routes_to_diffusion_slot() {
    let header = header_bytes(&["txt_in.text_norm.weight", "decoder.conv.weight"]);
    assert!(safetensors_header_is_prefixless(&header));
}

#[test]
fn garbage_header_falls_back_to_model_slot() {
    // GGUF magic decodes as a giant len: no header can match.
    assert!(!safetensors_header_is_prefixless(b"GGUF\x03\0\0\0rest"));
    assert!(!safetensors_header_is_prefixless(&[]));
    assert!(!safetensors_header_is_prefixless(&[1, 2, 3]));
    // Declared len longer than the body (truncated file).
    let mut truncated = 999u64.to_le_bytes().to_vec();
    truncated.extend_from_slice(b"{}");
    assert!(!safetensors_header_is_prefixless(&truncated));
    // Valid JSON but not a tensor map.
    let mut arr = 2u64.to_le_bytes().to_vec();
    arr.extend_from_slice(b"[]");
    assert!(!safetensors_header_is_prefixless(&arr));
}

#[test]
fn formats_roundtrip_dims_and_pixels() {
    for format in [OutputFormat::Png, OutputFormat::Jpeg, OutputFormat::Webp] {
        let img = StubPipeline
            .generate(&req(42, 16, 16), &AtomicBool::new(false))
            .expect("gen");
        let bytes = encode_image(img, format).expect("encode");
        assert!(!bytes.is_empty(), "{format:?}");
        let decoded = image::load_from_memory(&bytes).expect("decode").to_rgba8();
        assert_eq!((decoded.width(), decoded.height()), (16, 16), "{format:?}");
    }
    // Lossless containers preserve every pixel.
    for format in [OutputFormat::Png, OutputFormat::Webp] {
        let img = StubPipeline
            .generate(&req(42, 16, 16), &AtomicBool::new(false))
            .expect("gen");
        let want = img.rgba.clone();
        let bytes = encode_image(img, format).expect("encode");
        let decoded = image::load_from_memory(&bytes).expect("decode").to_rgba8();
        assert_eq!(decoded.as_raw(), &want, "{format:?}");
    }
    // JPEG quality 90 on noise: small mean error, not garbage.
    let img = StubPipeline
        .generate(&req(42, 16, 16), &AtomicBool::new(false))
        .expect("gen");
    let want = img.rgba.clone();
    let bytes = encode_image(img, OutputFormat::Jpeg).expect("encode");
    let decoded = image::load_from_memory(&bytes).expect("decode").to_rgba8();
    let err: u64 = decoded
        .as_raw()
        .iter()
        .zip(want.iter())
        .map(|(a, b)| u64::from(a.abs_diff(*b)))
        .sum();
    assert!(
        err < 40 * want.len() as u64,
        "jpeg mean abs error {}",
        err / want.len() as u64
    );
}

#[test]
fn output_format_naming_and_mime_agree() {
    for (format, name, extension, mime) in [
        (OutputFormat::Png, "png", "png", "image/png"),
        (OutputFormat::Jpeg, "jpeg", "jpg", "image/jpeg"),
        (OutputFormat::Webp, "webp", "webp", "image/webp"),
    ] {
        assert_eq!(format.name(), name, "{format:?}");
        assert_eq!(format.extension(), extension, "{format:?}");
        assert_eq!(format.mime(), mime, "{format:?}");
        assert_eq!(OutputFormat::from_name(name), Some(format), "{name}");
    }
    assert_eq!(OutputFormat::from_name("jpg"), None);
    assert_eq!(OutputFormat::from_name("gif"), None);
}

#[test]
fn jpeg_quality_knob_changes_bytes_and_default_matches_90() {
    let img = StubPipeline
        .generate(&req(42, 16, 16), &AtomicBool::new(false))
        .expect("gen");
    let default_bytes = encode_image(img.clone(), OutputFormat::Jpeg).expect("encode");
    let q90 = encode_image_with_quality(&img, OutputFormat::Jpeg, 90).expect("encode");
    assert_eq!(default_bytes, q90, "default = quality 90");
    let q10 = encode_image_with_quality(&img, OutputFormat::Jpeg, 10).expect("encode");
    assert_ne!(default_bytes, q10, "quality changes JPEG bytes");
    // The knob is a JPEG-only control: PNG/WebP bytes are unaffected.
    let png_a = encode_image_with_quality(&img, OutputFormat::Png, 10).expect("encode");
    let png_b = encode_image_with_quality(&img, OutputFormat::Png, 90).expect("encode");
    assert_eq!(png_a, png_b);
}

#[test]
fn encode_image_with_master_borrows_rgba_and_only_splits_lossy_jpeg() {
    let img = StubPipeline
        .generate(&req(99, 16, 16), &AtomicBool::new(false))
        .expect("gen");
    let rgba_ptr = img.rgba.as_ptr();
    let png_pair = encode_image_with_master(&img, OutputFormat::Png, 90).expect("png pair");
    assert!(png_pair.master_png.is_none());
    assert_eq!(img.rgba.as_ptr(), rgba_ptr);
    assert_eq!(
        png_pair.final_bytes,
        encode_image_ref(&img, OutputFormat::Png, 90).expect("png ref")
    );

    let webp_pair = encode_image_with_master(&img, OutputFormat::Webp, 90).expect("webp pair");
    assert!(webp_pair.master_png.is_none());
    assert_eq!(
        webp_pair.final_bytes,
        encode_image_ref(&img, OutputFormat::Webp, 90).expect("webp ref")
    );

    let jpeg_pair = encode_image_with_master(&img, OutputFormat::Jpeg, 82).expect("jpeg pair");
    let master = jpeg_pair
        .master_png
        .expect("jpeg final must emit a lossless PNG master");
    assert_eq!(
        jpeg_pair.final_bytes,
        encode_image_ref(&img, OutputFormat::Jpeg, 82).expect("jpeg ref")
    );
    let decoded = image::load_from_memory(&master)
        .expect("decode png master")
        .to_rgba8();
    assert_eq!(decoded.width(), img.width);
    assert_eq!(decoded.height(), img.height);
    assert_eq!(decoded.into_raw(), img.rgba);
}

#[test]
fn vae_tiling_default_is_the_implicit_policy_and_validates() {
    let default = VaeTiling::vendor_default();
    assert!(default.enabled);
    assert_eq!(default.tile, (32, 32));
    default.validate().expect("vendor default must validate");
}

#[test]
fn vae_tiling_rejects_out_of_range_policies() {
    let cases = [
        VaeTiling {
            tile: (16, 32),
            ..VaeTiling::vendor_default()
        },
        VaeTiling {
            tile: (32, MAX_EDGE + 8),
            ..VaeTiling::vendor_default()
        },
        VaeTiling {
            tile: (36, 32),
            ..VaeTiling::vendor_default()
        },
        VaeTiling {
            overlap: -0.1,
            ..VaeTiling::vendor_default()
        },
        VaeTiling {
            overlap: 0.6,
            ..VaeTiling::vendor_default()
        },
        VaeTiling {
            overlap: f32::NAN,
            ..VaeTiling::vendor_default()
        },
    ];
    for policy in cases {
        let err = policy
            .validate()
            .expect_err("out of range must be rejected");
        assert!(matches!(err, SdError::InvalidTiling(_)), "{policy:?}");
    }
    // Boundary values stay accepted: the engine honors all of these.
    for policy in [
        VaeTiling {
            tile: (32, MAX_EDGE),
            overlap: 0.0,
            ..VaeTiling::vendor_default()
        },
        VaeTiling {
            tile: (MAX_EDGE, 64),
            overlap: VaeTiling::MAX_OVERLAP,
            enabled: false,
        },
    ] {
        policy.validate().expect("in range");
    }
}

#[test]
fn stub_refuses_a_non_default_tiling_policy() {
    let err = StubPipeline
        .generate_with_tiling(
            &req(1, 16, 16),
            VaeTiling {
                tile: (64, 64),
                ..VaeTiling::vendor_default()
            },
            &AtomicBool::new(false),
            None,
        )
        .expect_err("the stub cannot tile");
    assert!(
        matches!(&err, SdError::UnsupportedConditioning { field } if field == "vae_tiling"),
        "{err:?}"
    );
}

#[test]
fn stub_default_tiling_is_byte_identical_to_plain_generate() {
    let plain = StubPipeline
        .generate(&req(42, 16, 16), &AtomicBool::new(false))
        .expect("plain");
    let tiled = StubPipeline
        .generate_with_tiling(
            &req(42, 16, 16),
            VaeTiling::vendor_default(),
            &AtomicBool::new(false),
            None,
        )
        .expect("default tiling delegates");
    assert_eq!(plain.rgba, tiled.rgba);
}

#[test]
fn stub_progress_default_forwards_without_inventing_ticks() {
    // The stub has no steps: the trait default must forward to `generate`
    // and never emit a tick (a receiver treats `total == 0` as no pct).
    let ticks = std::sync::atomic::AtomicU32::new(0);
    let img = StubPipeline
        .generate_with_progress(&req(5, 8, 8), &AtomicBool::new(false), &|_, _| {
            ticks.fetch_add(1, Ordering::Relaxed);
        })
        .expect("progress default");
    assert_eq!(img.rgba.len(), 8 * 8 * 4);
    assert_eq!(ticks.load(Ordering::Relaxed), 0);
}
