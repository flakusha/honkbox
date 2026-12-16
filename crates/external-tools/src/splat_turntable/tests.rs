use super::*;
use std::sync::atomic::AtomicBool;

fn dir(tag: &str) -> PathBuf {
    let path = crate::scratch_dir(&format!("splat-turntable-{tag}")).expect("scratch dir");
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).expect("create");
    path
}

#[cfg(unix)]
fn fake(tag: &str, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let root = dir(tag);
    let bin = root.join("tool");
    std::fs::write(&bin, body).expect("write fake tool");
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    bin
}

#[cfg(unix)]
const FAKE_VKGS: &str = r#"#!/usr/bin/env python3
import json, struct, sys, zlib
from pathlib import Path
args = sys.argv[1:]
width = int(args[args.index("--size") + 1]); height = int(args[args.index("--size") + 2])
cfg = Path(args[args.index("--sequencefile") + 1]).read_text()
def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
print("vk_gaussian_splatting fake 1.4.0")
for line in cfg.splitlines():
    line = line.strip()
    if not line.startswith("--screenshot"):
        continue
    target = Path(line.split(" ", 1)[1])
    raw = b"".join(b"\x00" + bytes([x % 256, y % 256, 128]) * width for y in range(height) for x in [0])
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    target.write_bytes(png)
"#;

#[cfg(unix)]
const FAKE_FFMPEG: &str = r#"#!/usr/bin/env python3
import sys
from pathlib import Path
a = sys.argv[1:]
# A `--version` probe has no output path: never write a file named after a flag.
if a and a[-1].startswith("-"):
    raise SystemExit(0)
Path(a[-1]).write_bytes(b"RIFF\x24\x00\x00\x00WEBPVP8 fake")
"#;

#[cfg(unix)]
fn job(tag: &str, binary: PathBuf, ffmpeg: PathBuf) -> SplatJob {
    let root = dir(tag);
    let ply = root.join("scene.ply");
    std::fs::write(&ply, b"ply\nformat binary_little_endian 1.0\n").expect("ply");
    SplatJob {
        ply,
        camera_seed: None,
        output_dir: root.join("out"),
        views: 3,
        width: 1,
        height: 1,
        binary,
        ffmpeg,
    }
}

#[cfg(unix)]
fn seeded_camera(tag: &str) -> PathBuf {
    let root = dir(tag);
    let path = root.join("_camera.json");
    std::fs::write(
        &path,
        r#"{"id":"input","position":[0,0,3],"target":[0,0,0],"up":[0,1,0],"field_of_view":50}"#,
    )
    .expect("camera seed");
    path
}

#[test]
fn bounds_reject_bad_view_counts_and_edges() {
    let root = dir("bounds");
    let mut job = SplatJob {
        ply: root.join("scene.ply"),
        camera_seed: None,
        output_dir: root.join("out"),
        views: 1,
        width: 16,
        height: 16,
        binary: PathBuf::from("vk_gaussian_splatting"),
        ffmpeg: PathBuf::from("ffmpeg"),
    };
    std::fs::write(&job.ply, b"ply\n").expect("ply");
    assert!(matches!(presets(&job), Err(SplatError::Job(_))));
    job.views = 3;
    job.width = 2048;
    assert!(matches!(presets(&job), Err(SplatError::Job(_))));
}

#[cfg(unix)]
#[test]
fn a_seeded_ring_renders_frames_and_packs_a_webp() {
    let vkgs = fake("ok-vkgs", FAKE_VKGS);
    let ffmpeg = fake("ok-ffmpeg", FAKE_FFMPEG);
    let mut job = job("ok", vkgs, ffmpeg);
    job.camera_seed = Some(seeded_camera("seed"));
    let manifest = run(&job, &AtomicBool::new(false)).expect("turntable");
    assert_eq!(manifest["schema"], MANIFEST_SCHEMA);
    assert_eq!(manifest["frames"].as_array().map(Vec::len), Some(3));
    assert_eq!(manifest["progress"]["frames"], 3);
    assert_eq!(manifest["tool"]["license"], VKGS_LICENSE);
    assert!(
        manifest["tool"]["argv"]
            .to_string()
            .contains("--loadCameraPresets")
    );
    assert!(job.output_dir.join("manifest.json").is_file());
    assert!(job.output_dir.join("output_turntable.webp").is_file());
    for index in 0..3 {
        let frame = job.output_dir.join(format!("frame_{index:03}.png"));
        let bytes = std::fs::read(&frame).expect("frame");
        assert_eq!(crate::recipe::png_dimensions(&bytes), Some((1, 1)));
    }
    let presets: Vec<CameraPreset> = serde_json::from_slice(
        &std::fs::read(job.output_dir.join("presets.json")).expect("presets"),
    )
    .expect("preset shape");
    assert_eq!(presets.len(), 3);
    assert_eq!(presets[0].id, "view_000");
    assert!((presets[0].position[0] - presets[1].position[0]).abs() > 1e-6);
}

#[cfg(unix)]
#[test]
fn an_absent_renderer_names_the_missing_tool() {
    let ffmpeg = fake("absent-ffmpeg", FAKE_FFMPEG);
    let root = dir("absent-vkgs");
    let job = job("absent-vkgs", root.join("vk_gaussian_splatting"), ffmpeg);
    let error = run(&job, &AtomicBool::new(false)).expect_err("no renderer");
    assert!(matches!(error, SplatError::Unavailable(_)), "{error}");
    assert!(
        error.to_string().contains("vk_gaussian_splatting"),
        "{error}"
    );
}

#[test]
fn a_malformed_camera_seed_is_named_before_any_process() {
    let root = dir("bad-seed");
    let seed = root.join("bad.json");
    std::fs::write(&seed, b"{\"position\":[0,0,3]}").expect("seed");
    let job = SplatJob {
        ply: root.join("scene.ply"),
        camera_seed: Some(seed),
        output_dir: root.join("out"),
        views: 3,
        width: 16,
        height: 16,
        binary: PathBuf::from("vk_gaussian_splatting"),
        ffmpeg: PathBuf::from("ffmpeg"),
    };
    assert!(matches!(presets(&job), Err(SplatError::Job(_))));
}

#[test]
#[ignore = "opt-in local vkgs + .ply fixture; preset schema round-trip unverified"]
fn live_vkgs_ring() {
    let binary = PathBuf::from(
        std::env::var(VKGS_ENV).unwrap_or_else(|_| "vk_gaussian_splatting".to_owned()),
    );
    let ply = PathBuf::from(
        std::env::var("HONKBOX_SPLAT_PLY")
            .unwrap_or_else(|_| panic!("live test needs HONKBOX_SPLAT_PLY")),
    );
    let root = dir("live");
    let job = SplatJob {
        ply,
        camera_seed: None,
        output_dir: root.join("out"),
        views: 3,
        width: 256,
        height: 256,
        binary,
        ffmpeg: PathBuf::from("ffmpeg"),
    };
    let manifest = run(&job, &AtomicBool::new(false)).expect("live turntable");
    assert_eq!(manifest["frames"].as_array().map(Vec::len), Some(3));
}
