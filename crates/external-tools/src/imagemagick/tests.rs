use super::*;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

/// A 1x1 PNG frame.
const PNG_1X1: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
    0xde, 0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0xcf, 0xc0, 0x00,
    0x00, 0x03, 0x01, 0x01, 0x00, 0xc9, 0xfe, 0x92, 0xef, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e,
    0x44, 0xae, 0x42, 0x60, 0x82,
];

/// Fake `ImageMagick`: answers `-version`, otherwise writes a PNG whose
/// dimensions are the tile grid the request asked for.
#[cfg(unix)]
const FAKE_MAGICK: &str = r"#!/usr/bin/env python3
import struct, sys, zlib
a = sys.argv[1:]
if '-version' in a:
    print('Version: ImageMagick 7.1.1-0')
    sys.exit(0)
cols, rows = a[a.index('-tile') + 1].split('x')
tw, th = a[a.index('-geometry') + 1].rstrip('!').split('x')
w, h = int(cols) * int(tw), int(rows) * int(th)
out = a[-1][4:] if a[-1].startswith('png:') else a[-1]
def chunk(tag, data):
    body = tag + data
    return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body) & 0xffffffff)
raw = b''.join(b'\x00' + b'\x00\x00\x00' * w for _ in range(h))
png = (b'\x89PNG\r\n\x1a\n'
       + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
       + chunk(b'IDAT', zlib.compress(raw))
       + chunk(b'IEND', b''))
open(out, 'wb').write(png)
";

/// Fake `ImageMagick` that exits successfully without writing an output.
#[cfg(unix)]
const FAKE_MAGICK_NO_OUTPUT: &str = "#!/usr/bin/env python3\nimport sys\nif '-version' in sys.argv:\n    print('Version: ImageMagick 7.1.1-0')\n";

/// Fake `ImageMagick` that never returns.
#[cfg(unix)]
const FAKE_MAGICK_HANGING: &str = "#!/usr/bin/env python3\nimport sys, time\nif '-version' in sys.argv:\n    print('Version: ImageMagick 7.1.1-0')\nelse:\n    time.sleep(60)\n";

fn dir(tag: &str) -> PathBuf {
    let path = honkbox_residency::bucket_dir("external-tools-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-imagemagick-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&path).expect("scratch");
    path
}

#[cfg(unix)]
fn fake(tag: &str, script: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let root = dir(tag);
    let bin = root.join("magick");
    std::fs::write(&bin, script).expect("fake binary");
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    bin
}

#[cfg(unix)]
fn job(tag: &str, frames: usize) -> ContactSheetJob {
    let root = dir(tag);
    let job_dir = root.join("job");
    std::fs::create_dir_all(&job_dir).expect("job dir");
    let mut staged = Vec::with_capacity(frames);
    for index in 0..frames {
        let frame = job_dir.join(format!("frame{index}.png"));
        std::fs::write(&frame, PNG_1X1).expect("frame");
        staged.push(frame);
    }
    ContactSheetJob {
        job_dir,
        frames: staged,
        columns: 2,
        tile_width: 2,
        tile_height: 2,
        deadline: Duration::from_secs(30),
    }
}

#[test]
fn bounds_and_png_only_inputs_are_checked() {
    let root = dir("bounds");
    let job_dir = root.join("job");
    std::fs::create_dir_all(&job_dir).expect("job dir");
    let frame = job_dir.join("frame.png");
    std::fs::write(&frame, PNG_1X1).expect("frame");
    let mut job = ContactSheetJob {
        job_dir: job_dir.clone(),
        frames: vec![frame.clone()],
        columns: 2,
        tile_width: 2,
        tile_height: 2,
        deadline: Duration::from_secs(30),
    };
    assert_eq!(check_job(&job).expect("bounds"), (4, 2));
    job.columns = 0;
    assert!(matches!(check_job(&job), Err(ImagemagickError::Job(_))));
    job.columns = MAX_COLUMNS + 1;
    assert!(matches!(check_job(&job), Err(ImagemagickError::Job(_))));
    job.columns = 2;
    job.tile_width = MAX_TILE_EDGE + 1;
    assert!(matches!(check_job(&job), Err(ImagemagickError::Job(_))));
    job.tile_width = 2;
    job.frames = Vec::new();
    assert!(matches!(check_job(&job), Err(ImagemagickError::Job(_))));
    job.frames = vec![frame];
    let not_png = job_dir.join("frame.jpg");
    std::fs::write(&not_png, PNG_1X1).expect("frame");
    job.frames = vec![not_png];
    assert!(matches!(check_job(&job), Err(ImagemagickError::Job(_))));
    job.frames = vec![root.join("outside.png")];
    assert!(matches!(check_job(&job), Err(ImagemagickError::Job(_))));
}

#[test]
fn traversal_frame_path_is_rejected() {
    let root = dir("traversal");
    let job_dir = root.join("job");
    std::fs::create_dir_all(&job_dir).expect("job dir");
    let frame = job_dir.join("../outside.png");
    assert!(frame.starts_with(&job_dir));
    let job = ContactSheetJob {
        job_dir: job_dir.clone(),
        frames: vec![frame],
        columns: 1,
        tile_width: 1,
        tile_height: 1,
        deadline: Duration::from_secs(30),
    };
    let err = check_job(&job).expect_err("traversal must be rejected");
    assert!(matches!(err, ImagemagickError::Job(msg) if msg == "frame outside job dir"));
}

#[cfg(unix)]
#[test]
fn a_probed_binary_tiles_png_frames_and_records_argv_and_digests() {
    let binary = fake("ok", FAKE_MAGICK);
    let job = job("ok", 3);
    let status = probe(&binary).expect("probe");
    assert!(status.version.contains("ImageMagick"), "{}", status.version);
    let manifest = run(&binary, &job, &AtomicBool::new(false)).expect("contact sheet");
    assert_eq!(manifest["schema"], CONTACT_SHEET_SCHEMA);
    assert_eq!(manifest["output"]["width"], 4);
    assert_eq!(manifest["output"]["height"], 4);
    assert_eq!(manifest["tool"]["determinism_class"], "contract");
    assert_eq!(
        manifest["tool"]["binary_sha256"],
        crate::sidecar_pin::hash_binary_streaming(&binary).expect("hash")
    );
    assert!(
        manifest["tool"]["license"]
            .to_string()
            .contains("ImageMagick")
    );
    let argv = manifest["tool"]["argv"].to_string();
    assert!(argv.contains("montage"), "{argv}");
    assert!(argv.contains("-tile"), "{argv}");
    assert!(argv.contains("2x2"), "{argv}");
    assert!(argv.contains("png:"), "{argv}");
    assert_eq!(manifest["frames"].as_array().map(Vec::len), Some(3));
    assert_eq!(manifest["byte_equality_claim"], false);
    assert!(
        job.output().with_extension("sidecar.json").is_file(),
        "sidecar written"
    );
}

#[cfg(unix)]
#[test]
fn the_manifest_frame_order_is_deterministic() {
    let binary = fake("order", FAKE_MAGICK);
    let job = job("order", 3);
    let first = run(&binary, &job, &AtomicBool::new(false)).expect("contact sheet");
    let second = run(&binary, &job, &AtomicBool::new(false)).expect("contact sheet");
    let order = |manifest: &serde_json::Value| -> Vec<String> {
        manifest["frames"]
            .as_array()
            .expect("frames")
            .iter()
            .map(|frame| frame["path"].as_str().unwrap_or_default().to_owned())
            .collect()
    };
    assert_eq!(order(&first), order(&second));
    assert_eq!(order(&first)[0], job.frames[0].display().to_string());
}

#[cfg(unix)]
#[test]
fn a_missing_output_is_reported() {
    let binary = fake("nooutput", FAKE_MAGICK_NO_OUTPUT);
    let job = job("nooutput", 2);
    let error = run(&binary, &job, &AtomicBool::new(false)).expect_err("no output");
    assert!(matches!(error, ImagemagickError::Output(_)), "{error}");
}

#[cfg(unix)]
#[test]
fn the_deadline_kills_a_hanging_binary() {
    let binary = fake("hang", FAKE_MAGICK_HANGING);
    let mut job = job("hang", 1);
    job.deadline = Duration::from_millis(300);
    let error = run(&binary, &job, &AtomicBool::new(false)).expect_err("timeout");
    assert!(matches!(error, ImagemagickError::Process(_)), "{error}");
}

#[test]
fn a_bare_binary_name_probes_from_the_current_directory() {
    // A bare name (the operator default) has an empty parent; an empty
    // working directory would fail the spawn, so the probe must fall back
    // to the current one.
    assert_eq!(
        super::probe_cwd(std::path::Path::new("magick")),
        PathBuf::from(".")
    );
    assert_eq!(
        super::probe_cwd(std::path::Path::new("/usr/bin/magick")),
        PathBuf::from("/usr/bin")
    );
}

/// `PATH` cannot be changed in-process (edition 2024 makes `set_var` unsafe
/// and the workspace forbids `unsafe`), so the bare-name probe runs in a
/// child test binary whose `PATH` carries the fake binary.
#[cfg(unix)]
#[test]
fn a_bare_binary_name_is_probed() {
    const MARKER: &str = "HONKBOX_MAGICK_BARE_PROBE";
    if std::env::var_os(MARKER).is_some() {
        let status = probe(std::path::Path::new("magick")).expect("bare name probe");
        assert!(status.version.contains("ImageMagick"), "{}", status.version);
        return;
    }
    let binary = fake("bare", FAKE_MAGICK);
    let bin_dir = binary.parent().expect("fake dir").to_owned();
    let path = format!(
        "{}:{}",
        bin_dir.display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .arg("a_bare_binary_name_is_probed")
        .env("PATH", path)
        .env(MARKER, "1")
        .output()
        .expect("child test");
    assert!(
        output.status.success(),
        "child failed: {}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn an_absent_binary_is_named() {
    let root = dir("absent");
    let error = probe(&root.join("magick")).expect_err("missing binary");
    assert!(matches!(error, ImagemagickError::Unavailable(_)), "{error}");
    assert!(error.to_string().contains("magick"), "{error}");
}

#[test]
#[ignore = "opt-in local ImageMagick CLI; no network and no model"]
fn live_contact_sheet() {
    let binary = PathBuf::from(std::env::var("HONKBOX_MAGICK_BINARY").expect("binary"));
    let root = dir("live");
    let job_dir = root.join("job");
    std::fs::create_dir_all(&job_dir).expect("job dir");
    let mut staged = Vec::new();
    for index in 0..2 {
        let frame = job_dir.join(format!("frame{index}.png"));
        std::fs::write(&frame, PNG_1X1).expect("frame");
        staged.push(frame);
    }
    let job = ContactSheetJob {
        job_dir,
        frames: staged,
        columns: 2,
        tile_width: 2,
        tile_height: 2,
        deadline: Duration::from_secs(60),
    };
    let manifest = run(&binary, &job, &AtomicBool::new(false)).expect("live contact sheet");
    assert_eq!(manifest["output"]["width"], 4);
    assert_eq!(manifest["output"]["height"], 2);
}

#[test]
fn streamed_sha256_matches_whole_buffer_digest() {
    let dir = dir("sha256-streamed");
    std::fs::create_dir_all(&dir).expect("dir creates");
    // Non-aligned multi-chunk length: 3.5 chunks of 64 KiB.
    let payload: Vec<u8> = (0..(64 * 1024 * 3 + 32 * 1024))
        .map(|i| u8::try_from(i % 251).expect("i % 251 fits u8"))
        .collect();
    let path = dir.join("payload.bin");
    std::fs::write(&path, &payload).expect("payload writes");
    assert_eq!(
        sha256_hex_streamed(&path).expect("streamed digest"),
        sha256_hex(&payload)
    );

    let empty = dir.join("empty.bin");
    std::fs::write(&empty, b"").expect("empty writes");
    assert_eq!(
        sha256_hex_streamed(&empty).expect("empty digest"),
        sha256_hex(b"")
    );
}

/// Fake `ImageMagick` that waits for the cancel marker and then fails.
#[cfg(unix)]
const FAKE_MAGICK_CANCELLED: &str = "#!/usr/bin/env python3\nimport os, sys, time\nif '-version' in sys.argv:\n    print('Version: ImageMagick 7.1.1-0')\nelse:\n    for _ in range(200):\n        if os.path.exists('contact_sheet.cancel'):\n            print('cancelled', file=sys.stderr)\n            sys.exit(3)\n        time.sleep(0.05)\n    sys.exit(4)\n";

#[cfg(unix)]
#[test]
fn a_cancel_marker_stops_the_binary() {
    let binary = fake("cancel", FAKE_MAGICK_CANCELLED);
    let job = job("cancel", 1);
    let cancel = AtomicBool::new(true);
    let error = run(&binary, &job, &cancel).expect_err("cancelled");
    assert!(matches!(error, ImagemagickError::Process(_)), "{error}");
}
