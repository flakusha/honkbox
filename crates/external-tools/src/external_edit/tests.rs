use super::*;

fn dir(tag: &str) -> PathBuf {
    let path = crate::scratch_dir(&format!("external-edit-{tag}")).expect("scratch");
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).expect("create");
    path
}

#[cfg(unix)]
fn fake(tag: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let root = dir(tag);
    let bin = root.join("ffmpeg");
    std::fs::write(
        &bin,
        "#!/usr/bin/env python3\nimport sys\nfrom pathlib import Path\na=sys.argv[1:]\nif '-version' in a:\n  print('ffmpeg version 7.0-test')\nelse:\n  Path(a[-1]).write_bytes(b'\\x00\\x00\\x00\\x18ftypmp42isom')\n",
    )
    .expect("fake ffmpeg");
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    bin
}

#[cfg(unix)]
fn job(tag: &str, binary: PathBuf, count: usize) -> ConcatJob {
    let root = dir(tag);
    let inputs = (0..count)
        .map(|index| {
            let path = root.join(format!("clip_{index}.mp4"));
            std::fs::write(&path, format!("clip {index}").as_bytes()).expect("staged clip");
            path
        })
        .collect();
    ConcatJob {
        inputs,
        output: root.join("out").join("render.mp4"),
        binary,
        fps: 24,
    }
}

#[test]
fn bounds_and_output_shape_are_checked_before_a_process() {
    let one = job("bounds", PathBuf::from("ffmpeg"), 1);
    assert!(matches!(check_job(&one), Err(EditError::Job(_))));
    let mut two = job("bounds2", PathBuf::from("ffmpeg"), 2);
    two.output = two.output.with_extension("avi");
    assert!(matches!(check_job(&two), Err(EditError::Job(_))));
}

#[cfg(unix)]
#[test]
fn a_concat_render_records_binary_version_license_and_argv() {
    let binary = fake("ok");
    let job = job("ok", binary, 3);
    let sidecar = run(&job, &AtomicBool::new(false)).expect("concat render");
    assert_eq!(sidecar["schema"], EDIT_SCHEMA);
    assert_eq!(sidecar["tool"]["version"], "ffmpeg version 7.0-test");
    assert_eq!(sidecar["tool"]["determinism_class"], "contract");
    assert_eq!(
        sidecar["tool"]["binary_sha256"],
        crate::sidecar_pin::hash_binary_streaming(&job.binary).expect("hash")
    );
    assert!(sidecar["tool"]["license"].to_string().contains("LGPL"));
    assert!(sidecar["tool"]["argv"].to_string().contains("-f"));
    assert_eq!(
        sidecar["request"]["inputs"].as_array().map(Vec::len),
        Some(3)
    );
    assert_eq!(sidecar["no_new_route"], true);
    let list = std::fs::read_to_string(job.output.parent().expect("dir").join("concat.txt"))
        .expect("concat list");
    assert_eq!(
        list.lines()
            .filter(|line| line.starts_with("file "))
            .count(),
        3
    );
    assert!(
        job.output
            .parent()
            .expect("dir")
            .join("edit-sidecar.json")
            .is_file()
    );
}

#[test]
fn an_absent_ffmpeg_is_named() {
    let root = dir("absent");
    let error = version(&root.join("ffmpeg-does-not-exist")).expect_err("missing binary");
    assert!(matches!(error, EditError::Unavailable(_)), "{error}");
    assert!(
        error.to_string().contains("ffmpeg-does-not-exist"),
        "{error}"
    );
}

#[test]
#[ignore = "opt-in local FFmpeg and staged clips; no CI install"]
fn live_ffmpeg_concat() {
    let binary = PathBuf::from("ffmpeg");
    let inputs = std::env::var("HONKBOX_FFMPEG_INPUTS")
        .expect("comma-separated local clips")
        .split(',')
        .map(PathBuf::from)
        .collect();
    let root = dir("live");
    let job = ConcatJob {
        inputs,
        output: root.join("render.mp4"),
        binary,
        fps: 24,
    };
    let sidecar = run(&job, &AtomicBool::new(false)).expect("live concat");
    assert!(sidecar["output"]["bytes"].as_u64().is_some_and(|n| n > 8));
}
