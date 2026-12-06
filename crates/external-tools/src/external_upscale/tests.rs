use super::*;

const PNG_1X1: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
    0xde, 0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0xcf, 0xc0, 0x00,
    0x00, 0x03, 0x01, 0x01, 0x00, 0xc9, 0xfe, 0x92, 0xef, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e,
    0x44, 0xae, 0x42, 0x60, 0x82,
];
const PNG_2X2_HEX: &str = "89504e470d0a1a0a0000000d4948445200000002000000020802000000fd d49a730000001049444154789c63f8cfc000440c100a001fee03fd8b5f14d40000000049454e44ae426082";

fn dir(tag: &str) -> PathBuf {
    let path = crate::scratch_dir(&format!("external-upscale-{tag}")).expect("scratch");
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).expect("create");
    path
}

#[cfg(unix)]
fn fake(tag: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let root = dir(tag);
    let bin = root.join("realesrgan-ncnn-vulkan");
    let script = format!(
        "#!/usr/bin/env python3\nimport sys\nfrom pathlib import Path\na=sys.argv[1:]\nif '--version' in a:\n  print('RealESRGAN 0.5.0')\nelse:\n  out=Path(a[a.index('-o')+1]); out.write_bytes(bytes.fromhex('{}'.replace(' ', '')))\n",
        PNG_2X2_HEX.replace('\n', "")
    );
    std::fs::write(&bin, script).expect("fake binary");
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    bin
}

#[cfg(unix)]
fn job(tag: &str, binary: PathBuf, scale: u32) -> UpscaleJob {
    let root = dir(tag);
    let input = root.join("input.png");
    std::fs::write(&input, PNG_1X1).expect("input");
    let model = root.join("RealESRGAN_x2plus.bin");
    std::fs::write(&model, b"model bytes").expect("model");
    UpscaleJob {
        kind: UpscalerKind::RealEsrgan,
        binary,
        input,
        output: root.join("out").join("upscaled.png"),
        model,
        scale,
        edge: 64,
        batch: 1,
    }
}

#[test]
fn bounds_and_staged_inputs_are_checked() {
    let root = dir("bounds");
    let input = root.join("input.png");
    std::fs::write(&input, PNG_1X1).expect("input");
    let model = root.join("model.bin");
    std::fs::write(&model, b"model").expect("model");
    let mut job = UpscaleJob {
        kind: UpscalerKind::RealEsrgan,
        binary: PathBuf::from("realesrgan-ncnn-vulkan"),
        input,
        output: root.join("out.png"),
        model,
        scale: 5,
        edge: 64,
        batch: 1,
    };
    assert!(matches!(check_job(&job), Err(UpscaleError::Job(_))));
    job.scale = 2;
    job.edge = 1;
    assert!(matches!(check_job(&job), Err(UpscaleError::Job(_))));
    job.edge = 64;
    assert_eq!(check_job(&job).expect("bounds"), (2, 2));
}

#[cfg(unix)]
#[test]
fn a_probed_binary_upscales_and_records_license_and_argv() {
    let binary = fake("ok");
    let job = job("ok", binary, 2);
    let status = probe(job.kind, &job.binary).expect("probe");
    assert!(status.version.contains("RealESRGAN"), "{}", status.version);
    let manifest = run(&job, &AtomicBool::new(false)).expect("upscale");
    assert_eq!(manifest["schema"], UPSCALE_SCHEMA);
    assert_eq!(manifest["output"]["width"], 2);
    assert_eq!(manifest["output"]["height"], 2);
    assert!(manifest["tool"]["license"].to_string().contains("BSD"));
    assert!(manifest["tool"]["argv"].to_string().contains("-s"));
    assert_eq!(manifest["byte_equality_claim"], false);
}

#[test]
fn an_absent_binary_is_named() {
    let root = dir("absent");
    let error = probe(
        UpscalerKind::RealEsrgan,
        &root.join("realesrgan-ncnn-vulkan"),
    )
    .expect_err("missing binary");
    assert!(matches!(error, UpscaleError::Unavailable(_)), "{error}");
    assert!(
        error.to_string().contains("realesrgan-ncnn-vulkan"),
        "{error}"
    );
}

#[test]
#[ignore = "opt-in local upscaler and weights; no model download"]
fn live_upscale() {
    let binary = PathBuf::from(std::env::var("HONKBOX_UPSCALER_BINARY").expect("binary"));
    let input = PathBuf::from(std::env::var("HONKBOX_UPSCALER_INPUT").expect("input"));
    let model = PathBuf::from(std::env::var("HONKBOX_UPSCALER_MODEL").expect("model"));
    let root = dir("live");
    let job = UpscaleJob {
        kind: UpscalerKind::RealEsrgan,
        binary,
        input,
        output: root.join("upscaled.png"),
        model,
        scale: 2,
        edge: 4096,
        batch: 1,
    };
    let manifest = run(&job, &AtomicBool::new(false)).expect("live upscale");
    assert!(manifest["output"]["width"].as_u64().is_some_and(|w| w > 0));
}
