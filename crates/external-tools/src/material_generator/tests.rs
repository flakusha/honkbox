use super::*;

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::time::Duration;

/// Fake Material Maker: answers `--version`, otherwise writes a 1x1 PNG per
/// role into the `--output` directory for every `ROLES` entry.
#[cfg(unix)]
const FAKE_MAKER: &str = r"#!/usr/bin/env python3
import os, struct, sys, zlib
a = sys.argv[1:]
if '--version' in a:
    print('Material Maker 0.4.3')
    sys.exit(0)
out = a[a.index('--output') + 1]
def chunk(tag, data):
    body = tag + data
    return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body) & 0xffffffff)
raw = b'\x00\x00\x00\x00'
png = (b'\x89PNG\r\n\x1a\n'
       + chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0))
       + chunk(b'IDAT', zlib.compress(raw))
       + chunk(b'IEND', b''))
for role in os.environ.get('ROLES', 'albedo,normal,rough,metal,ao').split(','):
    with open(os.path.join(out, role + '.png'), 'wb') as f:
        f.write(png)
";

/// Fake Material Maker whose export never returns.
#[cfg(unix)]
const FAKE_MAKER_HANGING: &str = "#!/usr/bin/env python3\nimport sys, time\nif '--version' in sys.argv:\n    print('Material Maker 0.4.3')\nelse:\n    time.sleep(60)\n";

fn dir(tag: &str) -> PathBuf {
    let path = honkbox_residency::bucket_dir("external-tools-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-materialmaker-{}-{tag}",
            std::process::id()
        ));
    std::fs::create_dir_all(&path).expect("scratch");
    path
}

#[cfg(unix)]
fn fake(tag: &str, script: &str) -> PathBuf {
    let bin = dir(tag).join("materialmaker");
    std::fs::write(&bin, script).expect("fake binary");
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    bin
}

/// A job with a staged graph file and an empty output directory.
fn job(tag: &str, seed: u64) -> MaterialJob {
    let output_dir = dir(tag).join("job");
    std::fs::create_dir_all(&output_dir).expect("output dir");
    let graph = output_dir.join("fixture.ptex");
    std::fs::write(&graph, b"fake material maker graph").expect("graph");
    MaterialJob {
        graph,
        output_dir,
        seed,
        deadline: Duration::from_secs(30),
    }
}

#[test]
fn job_bounds_are_checked_before_any_process_starts() {
    let job = job("bounds", 7);
    assert!(check_job(&job).is_ok());
    let mut missing = job.clone();
    missing.graph = job.output_dir.join("absent.ptex");
    assert!(matches!(
        check_job(&missing),
        Err(MaterialGeneratorError::Job(_))
    ));
    let mut empty = job;
    empty.graph = empty.output_dir.join("empty.ptex");
    std::fs::write(&empty.graph, b"").expect("empty graph");
    assert!(matches!(
        check_job(&empty),
        Err(MaterialGeneratorError::Job(_))
    ));
}

#[test]
fn the_argv_is_an_explicit_array_with_no_shell_string() {
    let job = job("argv", 7);
    let args = argv(&job);
    let joined = args.join("\u{1}");
    for shell_marker in [";", "|", "&", "`", "$", "\n", "sh -c", "bash -c"] {
        assert!(
            !joined.contains(shell_marker),
            "argv carries {shell_marker}: {joined}"
        );
    }
    assert_eq!(args[0], "--export-material");
    assert!(args.contains(&"7".to_owned()), "{args:?}");
    assert!(
        args.iter()
            .any(|arg| arg.ends_with(&job.staging().display().to_string())),
        "{args:?}"
    );
    assert!(args.iter().any(|arg| arg.ends_with("fixture.ptex")));
}

#[test]
fn an_absent_binary_is_named() {
    let root = dir("absent");
    let error = probe(&root.join("materialmaker")).expect_err("missing binary");
    assert!(
        matches!(error, MaterialGeneratorError::Unavailable(_)),
        "{error}"
    );
    assert!(error.to_string().contains("materialmaker"), "{error}");
}

#[cfg(unix)]
#[test]
fn a_probed_binary_publishes_a_complete_set_with_sidecar_hashes() {
    let binary = fake("ok", FAKE_MAKER);
    let job = job("ok", 8);
    let probed = probe(&binary).expect("probe");
    assert!(
        probed.version.contains("Material Maker"),
        "{}",
        probed.version
    );
    let manifest = run(&binary, &job, &AtomicBool::new(false)).expect("complete set");
    assert_eq!(manifest["schema"], MATERIAL_GENERATOR_SCHEMA);
    assert_eq!(manifest["verdict"], "complete");
    assert_eq!(manifest["request"]["seed"], 8);
    assert_eq!(manifest["maps"].as_array().map(Vec::len), Some(5));
    for map in manifest["maps"].as_array().expect("maps") {
        assert_eq!(map["width"], 1);
        assert_eq!(map["height"], 1);
        assert_eq!(map["sha256"].as_str().map(str::len), Some(64));
    }
    assert_eq!(manifest["input"]["sha256"].as_str().map(str::len), Some(64));
    let argv_json = manifest["tool"]["argv"].to_string();
    assert!(argv_json.contains("--export-material"), "{argv_json}");
    assert!(argv_json.contains("--seed"), "{argv_json}");
    assert!(
        manifest["tool"]["version"]
            .to_string()
            .contains("Material Maker")
    );
    assert_eq!(manifest["byte_equality_claim"], false);
    assert!(job.sidecar().is_file(), "sidecar written");
    assert!(!job.staging().exists(), "staging removed after publish");
    assert!(job.output_dir.join("albedo.png").is_file());
}

/// Fake Material Maker that exports only a partial role set.
#[cfg(unix)]
const FAKE_MAKER_PARTIAL: &str = r"#!/usr/bin/env python3
import os, struct, sys, zlib
a = sys.argv[1:]
if '--version' in a:
    print('Material Maker 0.4.3')
    sys.exit(0)
out = a[a.index('--output') + 1]
def chunk(tag, data):
    body = tag + data
    return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body) & 0xffffffff)
raw = b'\x00\x00\x00\x00'
png = (b'\x89PNG\r\n\x1a\n'
       + chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0))
       + chunk(b'IDAT', zlib.compress(raw))
       + chunk(b'IEND', b''))
for role in ['normal', 'rough']:
    with open(os.path.join(out, role + '.png'), 'wb') as f:
        f.write(png)
";

#[cfg(unix)]
#[test]
fn a_partial_set_is_never_advertised_complete_and_staging_is_cleaned() {
    let binary = fake("partial", FAKE_MAKER_PARTIAL);
    let job = job("partial", 7);
    let error = run(&binary, &job, &AtomicBool::new(false)).expect_err("partial set");
    assert!(
        matches!(error, MaterialGeneratorError::Output(_)),
        "{error}"
    );
    assert!(error.to_string().contains("incomplete"), "{error}");
    assert!(!job.staging().exists(), "staging removed");
    assert!(!job.sidecar().exists(), "no sidecar");
    assert!(
        !job.output_dir.join("albedo.png").exists(),
        "nothing published"
    );
}

/// Fake Material Maker whose albedo map is not a decodable PNG.
#[cfg(unix)]
const FAKE_MAKER_CORRUPT: &str = r"#!/usr/bin/env python3
import os, struct, sys, zlib
a = sys.argv[1:]
if '--version' in a:
    print('Material Maker 0.4.3')
    sys.exit(0)
out = a[a.index('--output') + 1]
def chunk(tag, data):
    body = tag + data
    return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body) & 0xffffffff)
raw = b'\x00\x00\x00\x00'
png = (b'\x89PNG\r\n\x1a\n'
       + chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0))
       + chunk(b'IDAT', zlib.compress(raw))
       + chunk(b'IEND', b''))
for role in ['normal', 'rough', 'metal', 'ao']:
    with open(os.path.join(out, role + '.png'), 'wb') as f:
        f.write(png)
with open(os.path.join(out, 'albedo.png'), 'wb') as f:
    f.write(b'not a png')
";

#[cfg(unix)]
#[test]
fn a_corrupt_map_is_rejected_and_staging_is_cleaned() {
    let binary = fake("corrupt", FAKE_MAKER_CORRUPT);
    let job = job("corrupt", 7);
    let error = run(&binary, &job, &AtomicBool::new(false)).expect_err("corrupt map");
    assert!(
        matches!(error, MaterialGeneratorError::Output(_)),
        "{error}"
    );
    assert!(!job.staging().exists(), "staging removed");
    assert!(!job.sidecar().exists(), "no sidecar");
}

#[cfg(unix)]
#[test]
fn the_deadline_kills_a_hanging_binary_and_cleans_staging() {
    let binary = fake("hang", FAKE_MAKER_HANGING);
    let mut job = job("hang", 7);
    job.deadline = Duration::from_millis(300);
    let error = run(&binary, &job, &AtomicBool::new(false)).expect_err("timeout");
    assert!(
        matches!(error, MaterialGeneratorError::Process(_)),
        "{error}"
    );
    assert!(!job.staging().exists(), "staging removed");
    assert!(!job.sidecar().exists(), "no sidecar");
}

#[cfg(unix)]
#[test]
fn a_cancelled_run_is_killed_long_before_the_deadline() {
    let binary = fake("cancel", FAKE_MAKER_HANGING);
    let mut job = job("cancel", 7);
    job.deadline = Duration::from_millis(800);
    let started = std::time::Instant::now();
    let error = run(&binary, &job, &AtomicBool::new(true)).expect_err("cancelled");
    let elapsed = started.elapsed();
    assert!(
        matches!(error, MaterialGeneratorError::Process(_)),
        "{error}"
    );
    // Kill-on-cancel: a pre-set cancel terminates the group at the first
    // poll, far before the 800 ms deadline (the old marker-only semantics
    // ran to >= 700 ms here). Distinguishing bound: elapsed < deadline.
    assert!(
        elapsed < Duration::from_millis(700),
        "cancel must kill long before the deadline: {elapsed:?}"
    );
    assert!(!job.staging().exists(), "staging removed");
    assert!(!job.sidecar().exists(), "no sidecar");
}

#[cfg(unix)]
#[test]
fn a_late_publish_failure_rolls_back_earlier_maps() {
    let binary = fake("rollback", FAKE_MAKER);
    let job = job("rollback", 7);
    std::fs::create_dir(job.output_dir.join("rough.png")).expect("blocking dir");
    let error = run(&binary, &job, &AtomicBool::new(false)).expect_err("rename fails");
    assert!(matches!(error, MaterialGeneratorError::Io(_)), "{error}");
    assert!(
        !job.output_dir.join("albedo.png").exists(),
        "albedo rolled back"
    );
    assert!(
        !job.output_dir.join("normal.png").exists(),
        "normal rolled back"
    );
    assert!(
        job.output_dir.join("rough.png").is_dir(),
        "pre-existing dir kept"
    );
    assert!(!job.staging().exists(), "staging removed");
    assert!(!job.sidecar().exists(), "no sidecar");
}

#[cfg(unix)]
const FAKE_MAKER_OVERSIZE: &str = r"#!/usr/bin/env python3
import os, struct, sys, zlib
a = sys.argv[1:]
if '--version' in a:
    print('Material Maker 0.4.3')
    sys.exit(0)
out = a[a.index('--output') + 1]
def chunk(tag, data):
    body = tag + data
    return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body) & 0xffffffff)
png = (b'\x89PNG\r\n\x1a\n'
       + chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0))
       + chunk(b'IDAT', zlib.compress(b'\x00\x00\x00\x00'))
       + chunk(b'IEND', b''))
for role in ['albedo','normal','rough','metal','ao']:
    with open(os.path.join(out, role + '.png'), 'wb') as f:
        f.write(png)
with open(os.path.join(out, 'albedo.png'), 'r+b') as f:
    f.truncate(67108865)
";

#[cfg(unix)]
#[test]
fn an_oversize_map_is_rejected_over_the_byte_cap() {
    let binary = fake("oversize", FAKE_MAKER_OVERSIZE);
    let job = job("oversize", 7);
    let error = run(&binary, &job, &AtomicBool::new(false)).expect_err("oversize");
    assert!(
        matches!(error, MaterialGeneratorError::Output(_)),
        "{error}"
    );
    assert!(error.to_string().contains("over the byte cap"), "{error}");
    assert!(!job.staging().exists(), "staging removed");
    assert!(!job.sidecar().exists(), "no sidecar");
}

#[test]
#[ignore = "opt-in local Material Maker CLI; no network and no fixture graph"]
fn live_export() {
    let binary = PathBuf::from(std::env::var("HONKBOX_MATERIALMAKER_BINARY").expect("binary"));
    let mut job = job("live", 7);
    job.graph = PathBuf::from(std::env::var("HONKBOX_MATERIALMAKER_GRAPH").expect("graph"));
    job.deadline = Duration::from_secs(120);
    let manifest = run(&binary, &job, &AtomicBool::new(false)).expect("live export");
    assert_eq!(manifest["verdict"], "complete");
}
