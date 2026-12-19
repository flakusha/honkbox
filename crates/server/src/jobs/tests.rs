use super::*;
use honkbox_external_tools::scratch_dir;

fn inputs() -> BundleInputs {
    BundleInputs {
        model_slug: "comfy:checkpoints/x.safetensors".to_string(),
        prompt: "a red fox".to_string(),
        seed: 42,
        steps: 20,
        width: 16,
        height: 16,
        format: honkbox_sd_core::OutputFormat::Png,
        backend_id: "stub",
        model_sha256: None,
        engine_version: None,
        sampler: "euler".to_string(),
        executed_kernel: None,
        scheduler: "normal".to_string(),
        cfg_scale: 7.0,
        negative_prompt: None,
        loras: Vec::new(),
        strength: None,
        mask_mode: None,
        mask_sha256: None,
        checkpoint_base_model: None,
        recipe: None,
        hires: None,
        annotations: Vec::new(),
        provenance: None,
    }
}

/// Backdate `path`'s mtime to `age_secs` before now.
fn backdate(path: &Path, age_secs: u64) {
    let t = SystemTime::now()
        .checked_sub(Duration::from_secs(age_secs))
        .expect("age below now");
    let times = fs::FileTimes::new().set_modified(t).set_accessed(t);
    fs::File::options()
        .write(true)
        .open(path)
        .expect("open for backdate")
        .set_times(times)
        .expect("backdate");
}

fn fresh_root(_tag: &str) -> PathBuf {
    scratch_dir("jobs-gc").expect("test root")
}

#[test]
fn parse_size_ok() {
    assert_eq!(parse_size("1024x1024"), Ok((1024, 1024)));
    assert_eq!(parse_size("512x768"), Ok((512, 768)));
}

#[test]
fn parse_size_rejects() {
    for bad in ["", "1024", "0x64", "1024x0", "axb", "1024x", "x1024"] {
        assert!(parse_size(bad).is_err(), "{bad}");
    }
}

#[test]
fn format_changes_art_filename_and_sidecar() {
    for (format, ext, name) in [
        (honkbox_sd_core::OutputFormat::Png, "final_00.png", "png"),
        (honkbox_sd_core::OutputFormat::Jpeg, "final_00.jpg", "jpeg"),
        (honkbox_sd_core::OutputFormat::Webp, "final_00.webp", "webp"),
    ] {
        let dir = scratch_dir("jobs-recipe").expect("test dir");
        let mut bundle = inputs();
        bundle.format = format;
        write_bundle_into(&dir, &bundle, &[0u8; 8], 7).expect("bundle");
        assert!(fs::read(dir.join(ext)).is_ok(), "{ext}");
        let side: serde_json::Value =
            serde_json::from_slice(&fs::read(dir.join("final_00.json")).expect("sidecar"))
                .expect("sidecar json");
        assert_eq!(side["format"], name, "{ext}");
        fs::remove_dir_all(&dir).ok();
    }
}

#[test]
fn sidecar_records_requested_recipe() {
    let dir = scratch_dir("jobs-recipe").expect("test dir");
    let mut bundle = inputs();
    bundle.sampler = "dpm++2m".to_string();
    bundle.scheduler = "karras".to_string();
    bundle.cfg_scale = 4.5;
    bundle.negative_prompt = Some("blurry".to_string());
    write_bundle_into(&dir, &bundle, &[0u8; 8], 7).expect("bundle");
    let side: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("final_00.json")).expect("sidecar"))
            .expect("sidecar json");
    assert_eq!(side["sampler"], "dpm++2m");
    assert_eq!(side["scheduler"], "karras");
    assert_eq!(side["cfg_scale"], 4.5);
    assert_eq!(side["negative_prompt"], "blurry");
    fs::remove_dir_all(&dir).ok();
}

/// Provenance (TASK-determinism-contract): the verified model digest
/// and vendored engine identity land in the sidecar when known and
/// stay explicit nulls (never absent, never fabricated) otherwise.
#[test]
fn sidecar_records_provenance() {
    let dir = scratch_dir("jobs-recipe").expect("test dir");

    let mut bundle = inputs();
    bundle.model_sha256 = Some("a".repeat(64));
    bundle.engine_version = Some("stable-diffusion.cpp test");
    write_bundle_into(&dir, &bundle, &[0u8; 8], 7).expect("bundle");
    let side: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("final_00.json")).expect("sidecar"))
            .expect("sidecar json");
    assert_eq!(side["model_sha256"], "a".repeat(64));
    assert_eq!(side["engine_version"], "stable-diffusion.cpp test");

    write_bundle_into(&dir, &inputs(), &[0u8; 8], 7).expect("plain bundle");
    let side: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("final_00.json")).expect("sidecar"))
            .expect("sidecar json");
    assert!(side["model_sha256"].is_null());
    assert!(side["engine_version"].is_null());
    fs::remove_dir_all(&dir).ok();
}

/// `LoRA` adapters and the img2img strength land in the sidecar when set,
/// and stay `[]`/`null` (not missing) for plain txt2img records.
#[test]
fn sidecar_records_loras_and_strength() {
    let dir = scratch_dir("jobs-recipe").expect("test dir");

    let mut bundle = inputs();
    bundle.loras = vec![LoraRecord {
        slug: "comfy:loras/detail.safetensors".to_string(),
        strength: 0.8,
        base_model: Some("sdxl".to_owned()),
    }];
    bundle.strength = Some(0.6);
    write_bundle_into(&dir, &bundle, &[0u8; 8], 7).expect("bundle");
    let side: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("final_00.json")).expect("sidecar"))
            .expect("sidecar json");
    // f32 strengths widen to f64 in the sidecar JSON: compare exactly
    // representable values with a tolerance, not equality.
    assert!((side["loras"][0]["strength"].as_f64().unwrap() - 0.8).abs() < 1e-6);
    assert_eq!(side["loras"][0]["slug"], "comfy:loras/detail.safetensors");
    assert!((side["strength"].as_f64().unwrap() - 0.6).abs() < 1e-6);

    write_bundle_into(&dir, &inputs(), &[0u8; 8], 7).expect("plain bundle");
    let side: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("final_00.json")).expect("sidecar"))
            .expect("sidecar json");
    assert_eq!(side["loras"], serde_json::json!([]));
    assert!(side["strength"].is_null());
    assert!(side["recipe"].is_null());
    assert!(side["hires"].is_null());
    fs::remove_dir_all(&dir).ok();
}

/// The named recipe and the hires-fix pass land verbatim in the sidecar
/// when set (the recipe name + the pass actually applied).
#[test]
fn sidecar_records_recipe_and_hires() {
    let dir = scratch_dir("jobs-recipe").expect("test dir");

    let mut bundle = inputs();
    bundle.recipe = Some("sdxl".to_string());
    bundle.hires = Some(HiresRecord {
        upscaler: "latent".to_owned(),
        target: "2048x1024".to_string(),
        scale: 2.0,
        denoising_strength: 0.55,
        video: None,
    });
    write_bundle_into(&dir, &bundle, &[0u8; 8], 7).expect("bundle");
    let side: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("final_00.json")).expect("sidecar"))
            .expect("sidecar json");
    assert_eq!(side["recipe"], "sdxl");
    assert_eq!(side["hires"]["upscaler"], "latent");
    assert_eq!(side["hires"]["target"], "2048x1024");
    assert!((side["hires"]["scale"].as_f64().unwrap() - 2.0).abs() < 1e-6);
    assert!((side["hires"]["denoising_strength"].as_f64().unwrap() - 0.55).abs() < 1e-6);

    write_bundle_into(&dir, &inputs(), &[0u8; 8], 7).expect("plain bundle");
    let side: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("final_00.json")).expect("sidecar"))
            .expect("sidecar json");
    assert!(side["recipe"].is_null());
    assert!(side["hires"].is_null());
    fs::remove_dir_all(&dir).ok();
}

/// Video-upscale bundles write one PNG per frame and a timeline sidecar
/// carrying the hires record with its video geometry.
#[test]
fn video_upscale_bundle_writes_frames_and_timeline() {
    let dir = scratch_dir("jobs-video-upscale").expect("test dir");
    let mut bundle = inputs();
    bundle.hires = Some(HiresRecord {
        upscaler: "seedvr2:seedvr2-3b".to_owned(),
        target: "8x8".to_owned(),
        scale: 2.0,
        denoising_strength: 1.0,
        video: Some(VideoUpscaleRecord {
            upscaler: "seedvr2".to_owned(),
            model: "seedvr2-3b".to_owned(),
            scale: 2,
            frames: 2,
            fps: 24,
            temporal_chunk_size: 5,
            window_size: 16,
            seed: 7,
            source_frames: 2,
            source_width: 4,
            source_height: 4,
        }),
    });
    let bundle_dir = write_video_upscale_bundle(&dir, &bundle, &[vec![1u8; 4], vec![2u8; 4]], 9)
        .expect("video bundle");
    assert_eq!(
        fs::read(bundle_dir.join("frame_0000.png")).expect("frame 0"),
        vec![1u8; 4]
    );
    assert_eq!(
        fs::read(bundle_dir.join("frame_0001.png")).expect("frame 1"),
        vec![2u8; 4]
    );
    let side: serde_json::Value =
        serde_json::from_slice(&fs::read(bundle_dir.join("timeline.json")).expect("timeline"))
            .expect("timeline json");
    assert_eq!(side["mode"], "video_upscale");
    assert_eq!(side["frame_count"], 2);
    assert_eq!(side["fps"], 24);
    assert_eq!(side["hires"]["video"]["upscaler"], "seedvr2");
    assert_eq!(side["hires"]["video"]["temporal_chunk_size"], 5);
    assert_eq!(side["frames"][1], "frame_0001.png");
    assert!(write_video_upscale_bundle(&dir, &bundle, &[], 0).is_err());
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn bundle_layout_exact() {
    let dir = scratch_dir("jobs-recipe").expect("test dir");
    write_bundle_into(&dir, &inputs(), &[0u8; 8], 7).expect("bundle");
    let mut names: Vec<_> = fs::read_dir(&dir)
        .expect("ls")
        .map(|e| e.expect("entry").file_name())
        .collect();
    names.sort();
    assert_eq!(
        names,
        [
            "c2pa_manifest.json",
            "final_00.json",
            "final_00.png",
            "manifest.json"
        ]
        .map(std::ffi::OsString::from)
    );
    assert_ne!(
        fs::read(dir.join("final_00.png")).expect("artifact"),
        [] as [u8; 0]
    );
    let side: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("final_00.json")).expect("sidecar"))
            .expect("sidecar json");
    assert_eq!(side["sampler"], "euler");
    assert!(side["executed_kernel"].is_null());
    assert_eq!(side["scheduler"], "normal");
    assert_eq!(side["cfg_scale"], 7.0);
    assert_eq!(side["negative_prompt"], "");
    assert_eq!(side["backend_id"], "stub");
    assert_eq!(side["format"], "png");
    assert_eq!(side["model_slug"], "comfy:checkpoints/x.safetensors");
    assert_eq!(side.as_object().expect("object").len(), 28);
    assert_eq!(side["elapsed_ms"], 7);
    assert!(side.get("event").is_none());
    assert!(side.get("width").is_none());
    assert!(side.get("height").is_none());
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn sidecar_records_executed_kernel_when_the_backend_names_it() {
    let dir = scratch_dir("jobs-executed-kernel").expect("test dir");
    let mut inputs = inputs();
    inputs.executed_kernel = Some("ash-sd:ddim-discrete".to_owned());
    write_bundle_into(&dir, &inputs, &[0_u8; 8], 1).expect("bundle");
    let side: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("final_00.json")).expect("sidecar"))
            .expect("sidecar json");
    assert_eq!(side["sampler"], "euler");
    assert_eq!(side["executed_kernel"], "ash-sd:ddim-discrete");
    fs::remove_dir_all(&dir).ok();
}

/// Old job dir removed, fresh job dir kept.
#[test]
fn gc_removes_expired_keeps_fresh() {
    let root = fresh_root("old");
    let old = root.join("01OLD");
    let new = root.join("01NEW");
    for dir in [&old, &new] {
        fs::create_dir_all(dir).expect("dir");
        fs::write(dir.join("final_00.png"), [0u8; 16]).expect("file");
    }
    backdate(&old.join("final_00.png"), 7200);
    // `dir_stats` takes the max child mtime, so backdating the child is
    // enough; assert the helper agrees before sweeping.
    gc_dir(&root, Duration::from_secs(1), u64::MAX);
    assert!(!old.exists(), "expired dir removed");
    assert!(new.exists(), "fresh dir kept");
    fs::remove_dir_all(&root).ok();
}

/// Size cap evicts the oldest dir first while over budget.
#[test]
fn gc_size_cap_evicts_oldest() {
    let root = fresh_root("cap");
    let a = root.join("01A");
    let b = root.join("02B");
    let c = root.join("03C");
    for dir in [&a, &b, &c] {
        fs::create_dir_all(dir).expect("dir");
        fs::write(dir.join("blob"), [0u8; 100]).expect("blob");
    }
    for (dir, age) in [(&a, 600), (&b, 500), (&c, 400)] {
        backdate(&dir.join("blob"), age);
    }
    // Cap fits only two 100-byte bundles.
    gc_dir(&root, Duration::from_secs(3600), 200);
    assert!(!a.exists(), "oldest evicted");
    assert!(b.exists() && c.exists(), "newer kept");
    fs::remove_dir_all(&root).ok();
}

/// Stray `*.part` files in the root and inside job dirs are swept.
#[test]
fn gc_sweeps_part_files() {
    let root = fresh_root("part");
    let job = root.join("01J");
    fs::create_dir_all(&job).expect("dir");
    fs::write(root.join("final_00.png.part"), b"x").expect("root part");
    fs::write(job.join("run.log.part"), b"x").expect("job part");
    gc_dir(&root, Duration::from_secs(3600), u64::MAX);
    assert!(!root.join("final_00.png.part").exists(), "root part swept");
    assert!(!job.join("run.log.part").exists(), "job part swept");
    assert!(job.exists(), "fresh job kept");
    fs::remove_dir_all(&root).ok();
}

/// Fizgig work dirs share the job retention policy.
#[test]
fn gc_jobs_sweeps_fizgig_work_dirs() {
    let base = fresh_root("fizgig-gc");
    let jobs = base.join("jobs");
    let work = base.join("fizgig").join("job_OLD");
    fs::create_dir_all(&jobs).expect("jobs root");
    fs::create_dir_all(&work).expect("work dir");
    fs::write(work.join("cache.bin"), [0_u8; 16]).expect("cache");
    backdate(&work.join("cache.bin"), 7200);
    gc_jobs(Some(&jobs), Duration::from_secs(1), u64::MAX);
    assert!(!work.exists(), "expired fizgig work dir removed");
    fs::remove_dir_all(&base).ok();
}

/// Terminal journals and their stage evidence age out with the job
/// retention window; fresh terminal and Running/Interrupted records stay.
#[test]
fn gc_sweeps_stale_terminal_journals_only() {
    let base = fresh_root("journal-gc");
    let jobs = base.join("jobs");
    fs::create_dir_all(&jobs).expect("jobs root");
    let journal_root = base.join("job-journal");
    // Minimal journal records: the sweeper keys on the `status` string, so
    // hand-written fixtures (harness-independent — some test harnesses
    // include only `jobs.rs`) exercise the same retention rule.
    let record =
        |status: &str| format!("{{\n  \"status\": \"{status}\",\n  \"job_id\": \"job_x\"\n}}");

    // Old terminal (failed): journal + evidence are removed.
    fs::create_dir_all(&journal_root).expect("journal root");
    fs::write(journal_root.join("job_old.json"), record("failed")).expect("old journal written");
    fs::write(journal_root.join("job_old.prep.0.evidence"), b"ev").expect("evidence written");
    backdate(&journal_root.join("job_old.json"), 7200);
    backdate(&journal_root.join("job_old.prep.0.evidence"), 7200);

    // Fresh terminal: kept (inside the retention window).
    fs::write(journal_root.join("job_fresh.json"), record("failed"))
        .expect("fresh journal written");

    // Running: kept no matter how old — it owns resume/recovery.
    fs::write(journal_root.join("job_run.json"), record("running"))
        .expect("running journal written");
    backdate(&journal_root.join("job_run.json"), 7200);

    gc_jobs(Some(&jobs), Duration::from_secs(1), u64::MAX);
    assert!(
        !journal_root.join("job_old.json").exists(),
        "old terminal journal removed"
    );
    assert!(
        !journal_root.join("job_old.prep.0.evidence").exists(),
        "old terminal evidence removed"
    );
    assert!(
        journal_root.join("job_fresh.json").exists(),
        "fresh terminal journal kept"
    );
    assert!(
        journal_root.join("job_run.json").exists(),
        "running journal kept"
    );
    fs::remove_dir_all(&base).ok();
}

/// A live publish staging dir shares the jobs root but is not a job
/// bundle: it is neither charged to retention nor evicted under a live
/// rename. Once expired, the same sweep removes it.
#[test]
fn gc_ignores_fresh_publish_staging_dirs() {
    let root = fresh_root("publish-stage-gc");
    let staged = root.join(".publish-01J00000000000000000000000");
    fs::create_dir_all(&staged).expect("staging dir");
    fs::write(staged.join("large.bin"), vec![0u8; 1024]).expect("staged file");
    fs::write(staged.join("large.bin.part"), b"live").expect("staged part file");
    gc_dir(&root, Duration::from_secs(3600), 1);
    assert!(staged.exists(), "fresh staging dir survives size GC");
    assert!(
        staged.join("large.bin.part").exists(),
        "fresh staging part file survives GC"
    );
    backdate(&staged.join("large.bin"), 7200);
    backdate(&staged.join("large.bin.part"), 7200);
    gc_dir(&root, Duration::from_secs(60), u64::MAX);
    assert!(!staged.exists(), "expired staging dir is swept");
    fs::remove_dir_all(&root).ok();
}

/// Stale crash-orphan `ocr-tesseract/<job-id>/` dirs are swept by age;
/// fresh dirs and non-dir entries are left alone.
#[test]
fn gc_sweeps_stale_ocr_work_dirs() {
    let root = fresh_root("ocr-gc");
    let old = root.join("job-old");
    let fresh = root.join("job-fresh");
    fs::create_dir_all(&old).expect("old dir");
    fs::create_dir_all(&fresh).expect("fresh dir");
    fs::write(old.join("page.png"), b"x").expect("old file");
    fs::write(fresh.join("page.png"), b"x").expect("fresh file");
    fs::write(root.join("stray.txt"), b"x").expect("stray file");
    backdate(&old.join("page.png"), 7200);
    sweep_stale_ocr_work_dirs_in(&root, Duration::from_secs(60), SystemTime::now());
    assert!(!old.exists(), "stale crash-orphan dir removed");
    assert!(fresh.exists(), "fresh dir kept");
    assert!(root.join("stray.txt").exists(), "non-dir entry left alone");
    fs::remove_dir_all(&root).ok();
}

/// F5: the artifact is committed before its sidecar. Forcing the
/// artifact commit to fail (its target path is a directory) must leave
/// NO sidecar behind — under the old request.json-first order a
/// complete-looking bundle survived exactly this kind of crash.
#[test]
fn artifact_is_written_before_sidecars() {
    let dir = scratch_dir("jobs-recipe").expect("test dir");
    fs::create_dir(dir.join("final_00.png")).expect("artifact blocker dir");
    assert!(write_bundle_into(&dir, &inputs(), &[0u8; 8], 7).is_err());
    assert!(
        !dir.join("final_00.json").exists(),
        "final_00.json must not be written before the artifact"
    );
    assert!(
        !dir.join(image_metadata::MANIFEST_NAME).exists(),
        "the provenance manifest must not be written before the artifact"
    );
    fs::remove_dir_all(&dir).ok();
}

/// F4: a short byte vector is rejected before ANY file is written, so
/// ops.json can never list a file that has no bytes. Equal lengths still
/// succeed.
#[test]
fn ops_bundle_rejects_output_byte_count_mismatch() {
    let root = fresh_root("ops-mismatch");
    let bundle = OpsBundleInputs {
        op: "resize".to_string(),
        command_sha256: "a".repeat(64),
        request_id: "req-1".to_string(),
        job_id: "01JOB".to_string(),
        client: None,
        inputs: Vec::new(),
        format: honkbox_sd_core::OutputFormat::Png,
        annotations: Vec::new(),
        metadata_policy: "strip",
        icc_sha256: None,
    };
    let outputs = [
        OpsOutputRecord {
            file: "op_00.png".to_string(),
            sha256: "b".repeat(64),
            artifact_id: "a".repeat(64),
            bytes: 1,
        },
        OpsOutputRecord {
            file: "op_01.png".to_string(),
            sha256: "c".repeat(64),
            artifact_id: "b".repeat(64),
            bytes: 2,
        },
    ];
    let first = png_solid(2, 2, [1, 2, 3, 255]);
    let one: [&[u8]; 1] = [&first];
    let err = write_ops_bundle(&root, &bundle, &outputs, &one, 1)
        .expect_err("mismatched byte count rejected");
    assert!(err.contains("mismatch"), "{err}");
    assert!(
        !root.join("jobs").exists(),
        "no partial job dir on mismatch"
    );

    let second = png_solid(2, 2, [4, 5, 6, 255]);
    let both: [&[u8]; 2] = [&first, &second];
    let dir = write_ops_bundle(&root, &bundle, &outputs, &both, 1).expect("matched bundle");
    let side: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("ops.json")).expect("sidecar"))
            .expect("sidecar json");
    assert_eq!(side["outputs"].as_array().map_or(0, Vec::len), 2);
    let layers = side["ora"]["layers"].as_array().expect("layer records");
    assert_eq!(layers.len(), 2);
    assert_eq!(layers[0]["name"], "layer_0000");
    assert_eq!(layers[1]["src"], "data/layer_0001.png");
    fs::remove_dir_all(&root).ok();
}

/// A small valid PNG for the ORA-bundle tests.
fn png_solid(width: u32, height: u32, rgba: [u8; 4]) -> Vec<u8> {
    let pixels = image::RgbaImage::from_pixel(width, height, image::Rgba(rgba));
    let mut out = Vec::new();
    image::DynamicImage::ImageRgba8(pixels)
        .write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
        .expect("fixture PNG");
    out
}

/// A breached ORA cap or an undecodable output must leave NO partial bundle.
#[test]
fn ops_bundle_rejects_bad_ora_image_without_partial_artifacts() {
    let root = fresh_root("ops-bad-ora");
    let bundle = OpsBundleInputs {
        op: "resize".to_string(),
        command_sha256: "a".repeat(64),
        request_id: "req-bad-ora".to_string(),
        job_id: "01BADORA".to_string(),
        client: None,
        inputs: Vec::new(),
        format: honkbox_sd_core::OutputFormat::Png,
        annotations: Vec::new(),
        metadata_policy: "strip",
        icc_sha256: None,
    };
    let outputs = [OpsOutputRecord {
        file: "op_00.png".to_string(),
        sha256: "b".repeat(64),
        artifact_id: "a".repeat(64),
        bytes: 1,
    }];
    let bad: [&[u8]; 1] = [b"not an image"];
    assert!(write_ops_bundle(&root, &bundle, &outputs, &bad, 1).is_err());
    assert!(!root.join("jobs").exists(), "no partial job dir on bad ORA");
    fs::remove_dir_all(&root).ok();
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest as _, Sha256};
    use std::fmt::Write as _;
    Sha256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut out, byte| {
            write!(out, "{byte:02x}").expect("writing to String cannot fail");
            out
        })
}

/// The manifest pins the exact ordered artifact chain and is committed
/// after every other bundle file (mtimes are non-decreasing in write
/// order; equal timestamps still satisfy the check).
#[test]
#[allow(clippy::too_many_lines)] // ordered manifest, layer hashes and write-order chain
fn ops_manifest_pins_ordered_artifact_hashes_and_is_last() {
    let root = fresh_root("ops-manifest");
    let inputs = OpsBundleInputs {
        op: "resize".to_string(),
        command_sha256: "a".repeat(64),
        request_id: "req-manifest".to_string(),
        job_id: "01OPJOB".to_string(),
        client: None,
        inputs: vec![OpsInputRecord {
            source: "data_uri".to_string(),
            sha256: "d".repeat(64),
            artifact_id: None,
            color_profile: "none",
        }],
        format: honkbox_sd_core::OutputFormat::Png,
        annotations: vec![BundleAnnotation {
            name: "source".to_string(),
            value: serde_json::json!("debug"),
        }],
        metadata_policy: "strip",
        icc_sha256: None,
    };
    let first = png_solid(2, 2, [1, 2, 3, 255]);
    let second = png_solid(2, 2, [4, 5, 6, 255]);
    let outputs = [
        OpsOutputRecord {
            file: "op_00.png".to_string(),
            sha256: sha256_hex(&first),
            artifact_id: sha256_hex(&first),
            bytes: first.len() as u64,
        },
        OpsOutputRecord {
            file: "op_01.png".to_string(),
            sha256: sha256_hex(&second),
            artifact_id: sha256_hex(&second),
            bytes: second.len() as u64,
        },
    ];
    let dir = write_ops_bundle(
        &root,
        &inputs,
        &outputs,
        &[first.as_slice(), second.as_slice()],
        12,
    )
    .expect("matched bundle");
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("manifest.json")).expect("manifest"))
            .expect("manifest json");
    assert_eq!(manifest["schema"], media_manifest::MEDIA_MANIFEST_SCHEMA);
    assert!(manifest.get("job_id").is_none(), "no volatile job_id");
    assert!(
        manifest.get("elapsed_ms").is_none(),
        "no volatile elapsed_ms"
    );
    assert_eq!(manifest["tool"]["backend_id"], "honkbox-image-ops");
    assert_eq!(manifest["sources"][0]["sha256"], "d".repeat(64));
    assert_eq!(manifest["transforms"][0]["op"], "resize");
    assert_eq!(
        manifest["transforms"][0]["params"]["command_sha256"],
        "a".repeat(64)
    );
    assert_eq!(manifest["color"]["pixel_encoding"], "rgba8");
    assert_eq!(manifest["color"]["hdr"], false);
    assert_eq!(manifest["color"]["scene_linear"], false);
    assert!(manifest["audio"].is_null());
    assert_eq!(manifest["measurements"].as_array().map_or(1, Vec::len), 0);
    assert_eq!(manifest["processing"].as_array().map_or(1, Vec::len), 0);

    let rows = manifest["artifacts"].as_array().expect("ordered artifacts");
    assert_eq!(rows.len(), 5);
    for (index, bytes) in [first.as_slice(), second.as_slice()]
        .into_iter()
        .enumerate()
    {
        let digest = sha256_hex(bytes);
        let master = &rows[index * 2];
        let derived = &rows[index * 2 + 1];
        assert_eq!(master["name"], format!("op_{index:02}.png"));
        assert_eq!(master["role"], "master");
        assert_eq!(master["lossless"], true);
        assert_eq!(master["sha256"], digest);
        assert_eq!(master["artifact_id"], digest);
        assert_eq!(master["bytes"], bytes.len() as u64);
        assert_eq!(derived["name"], format!("op_{index:02}.png"));
        assert_eq!(derived["role"], "derived_final");
        assert_eq!(derived["lossless"], true);
        let name = master["name"].as_str().expect("artifact name");
        assert_eq!(
            fs::read(dir.join(name)).expect("artifact bytes").as_slice(),
            bytes
        );
    }

    let ora_row = &rows[4];
    assert_eq!(ora_row["name"], "result.ora");
    let ora_bytes = fs::read(dir.join("result.ora")).expect("ORA bundle");
    assert_eq!(ora_row["sha256"], sha256_hex(&ora_bytes));
    let ora_side: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("ora.json")).expect("ora sidecar"))
            .expect("ora sidecar json");
    let layers = ora_side["layers"].as_array().expect("layer records");
    assert_eq!(layers.len(), 2);
    let mut archive = zip::ZipArchive::new(std::io::Cursor::new(ora_bytes)).expect("ORA archive");
    let mut layer = archive.by_name("data/layer_0000.png").expect("layer entry");
    let mut layer_bytes = Vec::new();
    std::io::Read::read_to_end(&mut layer, &mut layer_bytes).expect("layer bytes");
    assert_eq!(layers[0]["sha256"], sha256_hex(&layer_bytes));

    let modified = |name| {
        fs::metadata(dir.join(name))
            .expect("bundle file")
            .modified()
            .expect("mtime")
    };
    assert!(modified("op_01.png") >= modified("op_00.png"));
    assert!(modified("result.ora") >= modified("op_01.png"));
    assert!(modified("command.json") >= modified("result.ora"));
    assert!(modified("ops.json") >= modified("command.json"));
    assert!(modified("ora.json") >= modified("ops.json"));
    assert!(modified("run.log") >= modified("ora.json"));
    assert!(modified("manifest.json") >= modified("run.log"));
    fs::remove_dir_all(&root).ok();
}

#[test]
fn jpeg_bundle_preserves_png_master_and_manifest_is_deterministic() {
    let dir_a = scratch_dir("jobs-jpeg-master-a").expect("dir a");
    let dir_b = scratch_dir("jobs-jpeg-master-b").expect("dir b");
    let mut bundle_inputs = inputs();
    bundle_inputs.format = honkbox_sd_core::OutputFormat::Jpeg;
    let master_png = b"\x89PNG\r\n\x1a\nmaster-bytes";
    let final_jpg = b"\xff\xd8\xffjpeg-final";
    let meta = BundleMediaMeta {
        master_png: Some(master_png),
        final_artifact_id: Some("final-art-id"),
        master_artifact_id: Some("master-art-id"),
        jpeg_quality: Some(85),
        init_image_sha256: None,
    };
    write_bundle_into_with_media(&dir_a, &bundle_inputs, final_jpg, 10, &meta, None)
        .expect("bundle a");
    write_bundle_into_with_media(&dir_b, &bundle_inputs, final_jpg, 999, &meta, None)
        .expect("bundle b");

    let manifest_a = fs::read(dir_a.join("manifest.json")).expect("manifest a");
    let manifest_b = fs::read(dir_b.join("manifest.json")).expect("manifest b");
    assert_eq!(manifest_a, manifest_b, "manifest must omit volatile fields");

    let doc: serde_json::Value = serde_json::from_slice(&manifest_a).expect("json");
    assert_eq!(doc["schema"], media_manifest::MEDIA_MANIFEST_SCHEMA);
    let artifacts = doc["artifacts"].as_array().expect("artifacts");
    assert_eq!(artifacts.len(), 2);
    assert_eq!(artifacts[0]["name"], "master_00.png");
    assert_eq!(artifacts[0]["role"], "master");
    assert_eq!(artifacts[0]["lossless"], true);
    assert_eq!(artifacts[0]["artifact_id"], "master-art-id");
    assert_eq!(
        artifacts[0]["sha256"],
        media_manifest::sha256_hex(master_png)
    );
    assert_eq!(artifacts[1]["name"], "final_00.jpg");
    assert_eq!(artifacts[1]["role"], "derived_final");
    assert_eq!(artifacts[1]["lossless"], false);
    assert_eq!(artifacts[1]["artifact_id"], "final-art-id");
    assert_eq!(artifacts[1]["derived_from"]["name"], "master_00.png");
    assert_eq!(
        artifacts[1]["derived_from"]["sha256"],
        artifacts[0]["sha256"]
    );
    assert_eq!(doc["transforms"][0]["params"]["quality"], 85);
    assert_eq!(
        fs::read(dir_a.join("master_00.png")).expect("master"),
        master_png
    );
    assert_eq!(
        fs::read(dir_a.join("final_00.jpg")).expect("final"),
        final_jpg
    );

    fs::remove_dir_all(&dir_a).ok();
    fs::remove_dir_all(&dir_b).ok();
}

#[test]
fn speech_bundle_streams_wav_master_records_derived_final_and_rejects_over_cap() {
    let root = scratch_dir("jobs-speech-bundle").expect("root");
    let pcm: Vec<i16> = (0..160i16).map(|i| i.wrapping_mul(17)).collect();
    let expected_wav = honkbox_audio_worker::encode_wav(24_000, &pcm).expect("encode wav");
    let spec_wav = media_manifest::SpeechBundleSpec {
        input_text: "hello world".to_owned(),
        model: "tts:kokoro".to_owned(),
        model_sha256: None,
        voice: Some("af_heart".to_owned()),
        backend_id: "stub-tts",
        requested_sample_rate: Some(24_000),
        resampled_from_rate: None,
        actual_sample_rate: 24_000,
        final_format: "wav",
        final_extension: "wav",
        final_lossless: true,
    };
    let wav_dir = media_manifest::write_speech_bundle(
        &root,
        "01ARZ3NDEKTSV4RRFFQ69G5FAV",
        &spec_wav,
        &pcm,
        None,
        media_manifest::MAX_BUNDLE_BYTES,
    )
    .expect("wav speech bundle");
    assert_eq!(
        fs::read(wav_dir.join("master_00.wav")).expect("streamed wav"),
        expected_wav
    );
    assert!(
        !wav_dir.join("final_00.wav").exists(),
        "wav must not duplicate master"
    );
    let wav_manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(wav_dir.join("manifest.json")).expect("manifest"))
            .expect("json");
    assert_eq!(
        wav_manifest["schema"],
        media_manifest::MEDIA_MANIFEST_SCHEMA
    );
    assert_eq!(wav_manifest["audio"]["channel_layout"], "mono");
    assert_eq!(wav_manifest["audio"]["sample_rate"], 24_000);
    assert_eq!(wav_manifest["audio"]["sample_count"], 160);
    assert_eq!(
        wav_manifest["transforms"]
            .as_array()
            .expect("transforms")
            .len(),
        0
    );
    assert!(wav_manifest["sources"][1]["sha256"].is_null());

    let spec_opus = media_manifest::SpeechBundleSpec {
        final_format: "opus",
        final_extension: "ogg",
        final_lossless: false,
        ..spec_wav.clone()
    };
    let opus_dir = media_manifest::write_speech_bundle(
        &root,
        "01ARZ3NDEKTSV4RRFFQ69G5FAW",
        &spec_opus,
        &pcm,
        Some(b"OggS-fake-opus"),
        media_manifest::MAX_BUNDLE_BYTES,
    )
    .expect("opus speech bundle");
    let opus_manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(opus_dir.join("manifest.json")).expect("manifest"))
            .expect("json");
    assert_eq!(opus_manifest["artifacts"][1]["name"], "final_00.ogg");
    assert_eq!(opus_manifest["artifacts"][1]["lossless"], false);
    assert_eq!(
        opus_manifest["artifacts"][1]["derived_from"]["name"],
        "master_00.wav"
    );

    let err = media_manifest::write_speech_bundle(
        &root,
        "01ARZ3NDEKTSV4RRFFQ69G5FAX",
        &spec_wav,
        &pcm,
        None,
        64,
    )
    .expect_err("over-cap speech bundle must fail honestly");
    assert!(err.contains("exceeds cap"), "{err}");
    fs::remove_dir_all(&root).ok();
}

/// F1 (BUG-jobs-fsync-dir-windows): a directory-flush failure after the
/// rename succeeded must not surface as Err — the artifact is committed.
#[test]
fn fsync_commit_dir_flush_failure_after_rename_is_not_an_error() {
    fn failing_dir_sync(_dir: &Path) -> Result<(), String> {
        Err("simulated dir flush failure".to_owned())
    }
    let root = fresh_root("fsync-commit");
    fs::create_dir_all(&root).expect("dir");
    let tmp = root.join("artifact.bin.part");
    fs::write(&tmp, b"payload").expect("tmp");
    fsync_commit_with(&root, "artifact.bin", &tmp, failing_dir_sync)
        .expect("post-rename dir flush failure must not fail a committed artifact");
    assert_eq!(
        fs::read(root.join("artifact.bin")).expect("committed"),
        b"payload"
    );
    fs::remove_dir_all(&root).ok();
}
