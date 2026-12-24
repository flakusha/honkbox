//! Fake-binary tests for the IDOL sidecar job (pattern: the imagemagick
//! fake interpreter tests). Every test is deterministic and offline: a fake
//! `uv`, a fake sidecar interpreter and fake vkgs/ffmpeg binaries pin the
//! argv, the bundle layout, the sha chain and the named refusals.

use super::*;

// The 3d slot is process-global: share the gate with the openscad job tests.
use crate::routes::LEDGER_TEST_GATE as LEASE_GATE;

/// A full 40-hex pin.
const PIN: &str = "0123456789abcdef0123456789abcdef01234567";
const LICENSE_OK: &str = "approved: spike-only, non-commercial (product-licenses s1)";

fn dir(tag: &str) -> PathBuf {
    honkbox_residency::scratch_dir(&format!("idol-{tag}")).expect("create dir")
}

fn make_exe(path: &Path, body: &str) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::write(path, body).expect("write fake binary");
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).expect("chmod");
}

/// The fake `uv`: accepts only `sync --frozen`, demands the lock file and
/// materializes the interpreter from the staged `sidecar.py`.
const FAKE_UV: &str = r#"#!/usr/bin/env python3
import os, shutil, sys
from pathlib import Path
assert sys.argv[1:3] == ["sync", "--frozen"], sys.argv
assert Path("uv.lock").is_file(), "uv.lock missing"
dst = Path.cwd() / ".venv" / "bin" / "python"
dst.parent.mkdir(parents=True, exist_ok=True)
shutil.copy(Path.cwd() / "sidecar.py", dst)
os.chmod(dst, 0o755)
"#;

/// The fake sidecar: only `-m idol.sample` with the closed argv shape,
/// then the three bundle files (the camera seed in the turntable's
/// closed `CameraPreset` shape).
const FAKE_SIDECAR: &str = r#"#!/usr/bin/env python3
import json, shutil, sys
from pathlib import Path
a = sys.argv[1:]
assert a[0:2] == ["-m", "idol.sample"], a
args = a[2:]
def val(flag):
    return args[args.index(flag) + 1]
out = Path(val("--output_dir"))
out.mkdir(parents=True, exist_ok=True)
shutil.copy(val("--image"), out / "object_input.png")
(out / "object.ply").write_bytes(b"ply\nformat binary_little_endian 1.0\n")
(out / "object_camera.json").write_text(json.dumps({
    "id": "seed", "position": [0.0, 0.0, 3.0], "target": [0.0, 0.0, 0.0],
    "up": [0.0, 1.0, 0.0], "field_of_view": 50.0}))
Path(out / "seen_argv.json").write_text(json.dumps(a))
"#;

const FAKE_SIDECAR_HANGING: &str = "#!/usr/bin/env python3\nimport time\ntime.sleep(60)\n";

/// The fake renderer and packer (same PNG/WEBP shapes the splat turntable
/// tests pin, at this module's 512x512 edge).
const FAKE_VKGS: &str = r#"#!/usr/bin/env python3
import struct, sys, zlib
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

const FAKE_FFMPEG: &str = r#"#!/usr/bin/env python3
import sys
from pathlib import Path
a = sys.argv[1:]
# A `--version` probe has no output path: never write a file named after a flag.
if a and a[-1].startswith("-"):
    raise SystemExit(0)
Path(a[-1]).write_bytes(b"RIFF\x24\x00\x00\x00WEBPVP8 fake")
"#;

struct Fixture {
    env_dir: PathBuf,
    registry: Registry,
    job: IdolJob,
    settings: IdolSettings,
}

fn fixture(tag: &str, sync: bool) -> Fixture {
    let root = dir(tag);
    let env_root = root.join("sidecar");
    let env_dir = env_root.join(PIN);
    std::fs::create_dir_all(&env_dir).expect("env dir");
    std::fs::write(env_dir.join("uv.lock"), "{}\n").expect("lock");
    std::fs::write(env_dir.join("sidecar.py"), FAKE_SIDECAR).expect("sidecar");
    make_exe(&root.join("uv"), FAKE_UV);
    make_exe(&root.join("vkgs"), FAKE_VKGS);
    make_exe(&root.join("ffmpeg"), FAKE_FFMPEG);
    if !sync {
        let interpreter = env_dir.join(".venv/bin/python");
        std::fs::create_dir_all(interpreter.parent().expect("parent")).expect("venv dir");
        std::fs::write(&interpreter, FAKE_SIDECAR).expect("interpreter");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&interpreter, std::fs::Permissions::from_mode(0o755))
                .expect("chmod interpreter");
        }
    }
    let registry = Registry::new(Some(root.join("data")), 1 << 20);
    let info = registry
        .put_bytes(b"prepared-png-bytes", "image/png")
        .expect("store artifact");
    let job = IdolJob {
        input_id: info.id.clone(),
        pinned_rev: PIN.to_owned(),
        seed: 7,
        mode: IdolMode::Synthetic,
        max_gaussians: 262_144,
        device: IdolDevice::Cpu,
        bundle_dir: root.join("bundle"),
        license_decision: Some(LICENSE_OK.to_owned()),
    };
    let settings = IdolSettings {
        python_enabled: true,
        env_root: Some(env_root),
        uv_bin: root.join("uv"),
        hf_token: Some("token".to_owned()),
        sync_enabled: sync,
        timeout: Duration::from_secs(30),
        vkgs: root.join("vkgs"),
        ffmpeg: root.join("ffmpeg"),
    };
    Fixture {
        env_dir,
        registry,
        job,
        settings,
    }
}

/// True when no live process carries `marker` in its command line (the
/// orphan check; hosts without procfs trivially pass).
fn no_orphan(marker: &str) -> bool {
    let entries = std::fs::read_dir("/proc").unwrap_or_else(|_| std::fs::read_dir(".").unwrap());
    for entry in entries.flatten() {
        let Ok(cmdline) = std::fs::read(entry.path().join("cmdline")) else {
            continue;
        };
        if cmdline
            .split(|b| *b == 0)
            .any(|arg| arg == marker.as_bytes())
        {
            return false;
        }
    }
    true
}

/// Holds the shared test-ledger lock (see `crate::admission::
/// TEST_LEDGER_LOCK`) for the whole test and restores the default ledger
/// configuration on drop, including panic unwind.
struct SlotsGuard(std::sync::MutexGuard<'static, ()>);
impl Drop for SlotsGuard {
    fn drop(&mut self) {
        honkbox_residency::global().configure(honkbox_residency::LedgerConfig::new());
    }
}

/// Widen the global ledger's GPU slots for the lease-bearing tests (the
/// default single slot is contended by sibling suites in one binary). The
/// returned guard keeps the shared test-ledger lock until the test ends
/// (no sibling suite may configure the process-wide ledger in between)
/// and restores the default on drop, including panic unwind.
///
/// `Ledger::configure` only rebuilds the device inventory while NO lease is
/// live, so widening while a sibling suite (e.g. the `ComfyUI` app test) holds
/// one silently keeps the single default slot and the next admission is
/// refused busy. Wait for live leases to drain first, WITHOUT holding the
/// lock, then configure. Lock order stays the documented one: no lease
/// holder waits on `TEST_LEDGER_LOCK`, so waiting here cannot deadlock.
fn widen_slots() -> SlotsGuard {
    // ponytail: 10 ms poll instead of a cross-suite gate; a single shared gate
    // in every leasing suite would remove the wait entirely.
    let ledger = honkbox_residency::global();
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    loop {
        let lock = crate::admission::TEST_LEDGER_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if ledger.resource_snapshot().committed.gpu_slots == 0 {
            let mut config = honkbox_residency::LedgerConfig::new();
            config.capacities.gpu_slots = 8;
            ledger.configure(config);
            // A lease granted between the snapshot and `configure` would
            // have skipped the rebuild; the re-check catches it and retries.
            if ledger.resource_snapshot().committed.gpu_slots == 0 {
                return SlotsGuard(lock);
            }
        }
        drop(lock);
        assert!(
            std::time::Instant::now() < deadline,
            "widen_slots: a sibling suite's lease never drained"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Zero GPU slots: admission refuses oversized immediately instead of queueing.
fn zero_slots() -> SlotsGuard {
    let lock = crate::admission::TEST_LEDGER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut config = honkbox_residency::LedgerConfig::new();
    config.capacities.gpu_slots = 0;
    honkbox_residency::global().configure(config);
    SlotsGuard(lock)
}

#[test]
fn refusals_carry_their_names_before_any_process() {
    let f = fixture("refusals", false);
    let interpreter = f.env_dir.join(".venv/bin/python");

    let mut job = f.job.clone();
    job.license_decision = None;
    assert!(matches!(
        check(&job, &f.settings),
        Err(IdolError::LicenseDecisionMissing)
    ));
    job.license_decision = Some("   ".to_owned());
    assert!(matches!(
        check(&job, &f.settings),
        Err(IdolError::LicenseDecisionMissing)
    ));

    job = f.job.clone();
    job.pinned_rev = "main".to_owned();
    assert!(matches!(
        check(&job, &f.settings),
        Err(IdolError::EnvironmentUnpinned)
    ));

    let mut settings = f.settings.clone();
    settings.python_enabled = false;
    assert!(matches!(
        check(&f.job, &settings),
        Err(IdolError::SidecarDisabled)
    ));
    let mut settings = f.settings.clone();
    settings.env_root = None;
    assert!(matches!(
        check(&f.job, &settings),
        Err(IdolError::SidecarDisabled)
    ));

    std::fs::remove_file(&interpreter).expect("remove interpreter");
    let mut settings = f.settings.clone();
    settings.sync_enabled = false;
    assert!(matches!(
        check(&f.job, &settings),
        Err(IdolError::InterpreterMissing { .. })
    ));

    let f2 = fixture("refusals-lock", true);
    std::fs::remove_file(f2.env_dir.join("uv.lock")).expect("remove lock");
    assert!(matches!(
        check(&f2.job, &f2.settings),
        Err(IdolError::EnvLockMissing { .. })
    ));

    let mut settings = f.settings.clone();
    settings.sync_enabled = true; // the interpreter was removed above
    settings.hf_token = None;
    assert!(matches!(
        check(&f.job, &settings),
        Err(IdolError::MissingHfToken)
    ));

    let mut job = f.job.clone();
    job.max_gaussians = 0;
    assert!(matches!(
        check(&job, &f.settings),
        Err(IdolError::Bounds(_))
    ));
    job.max_gaussians = MAX_GAUSSIANS + 1;
    assert!(matches!(
        check(&job, &f.settings),
        Err(IdolError::Bounds(_))
    ));
}

#[cfg(unix)]
#[tokio::test]
async fn missing_artifact_is_named_and_leaves_no_bundle() {
    let f = fixture("refusals-artifact", true);
    let job = IdolJob {
        input_id: "0".repeat(64),
        ..f.job.clone()
    };
    let error = run(&job, &f.registry, &f.settings, CancellationToken::new())
        .await
        .expect_err("missing artifact");
    assert!(matches!(error, IdolError::InputArtifactMissing { .. }));
    assert!(!f.job.bundle_dir.exists(), "no bundle for a missing input");
}

#[cfg(unix)]
#[tokio::test]
async fn a_pinned_run_syncs_the_env_renders_and_packs_the_sha_chain() {
    let _gate = LEASE_GATE.lock().await;
    let _slots = widen_slots();
    let f = fixture("happy", true);
    let manifest = run(&f.job, &f.registry, &f.settings, CancellationToken::new())
        .await
        .expect("happy run");

    // The fake uv materialized the interpreter through `sync --frozen`.
    assert!(f.env_dir.join(".venv/bin/python").is_file(), "synced env");

    // Manifest: rev, seed, mode, gaussian bound, device, recorded decision.
    assert_eq!(manifest["schema"], MANIFEST_SCHEMA);
    assert_eq!(manifest["model"]["repository"], DEFAULT_REPOSITORY);
    assert_eq!(manifest["model"]["rev"], PIN);
    assert_eq!(manifest["seed"], 7);
    assert_eq!(manifest["mode"], "synthetic");
    assert_eq!(manifest["gaussians_max"], 262_144);
    assert_eq!(manifest["device"], "cpu");
    assert_eq!(manifest["license"]["decision"], LICENSE_OK);

    // The sha chain: every recorded digest matches the bytes on disk, and
    // the staged input digest is the artifact-store id.
    let bundle = &f.job.bundle_dir;
    for (name, recorded) in [
        ("object.ply", &manifest["outputs"]["object.ply"]),
        ("object_input.png", &manifest["outputs"]["object_input.png"]),
        (
            "object_camera.json",
            &manifest["outputs"]["object_camera.json"],
        ),
    ] {
        let bytes = std::fs::read(bundle.join(name)).expect("bundle file");
        assert_eq!(recorded["sha256"], sha256_hex(&bytes), "{name}");
        assert_eq!(recorded["bytes"], bytes.len());
    }
    assert_eq!(
        manifest["input"]["staged"]["sha256"], f.job.input_id,
        "staged input is the stored artifact"
    );

    // The turntable ring: 8 verified frames packed into a WEBP plus the
    // neighbor job's own manifest, both recorded in the sha chain.
    let webp = std::fs::read(bundle.join("turntable/output_turntable.webp")).expect("webp");
    assert_eq!(webp.len(), manifest["turntable"]["webp"]["bytes"]);
    assert_eq!(manifest["turntable"]["webp"]["sha256"], sha256_hex(&webp));
    assert!(bundle.join("turntable/manifest.json").is_file());

    // The sidecar saw the explicit argv, never a shell string.
    let argv: Vec<String> = serde_json::from_str(
        &std::fs::read_to_string(bundle.join("seen_argv.json")).expect("argv"),
    )
    .expect("argv json");
    assert!(argv.starts_with(&["-m".to_owned(), "idol.sample".to_owned()]));
    for flag in [
        "--mode",
        "--seed",
        "--num_gaussians",
        "--device",
        "--output_dir",
    ] {
        assert!(argv.iter().any(|arg| arg == flag), "argv lacks {flag}");
    }

    // The bundle is advertised complete only via the manifest written last.
    assert!(bundle.join(MANIFEST_NAME).is_file());
}

#[cfg(unix)]
#[tokio::test]
async fn a_deadline_kills_the_group_and_never_advertises_the_bundle() {
    let _gate = LEASE_GATE.lock().await;
    let _slots = widen_slots();
    let f = fixture("deadline", false);
    let mut settings = f.settings.clone();
    settings.timeout = Duration::from_secs(1);
    let interpreter = f.env_dir.join(".venv/bin/python");
    make_exe(&interpreter, FAKE_SIDECAR_HANGING);

    let error = run(&f.job, &f.registry, &settings, CancellationToken::new())
        .await
        .expect_err("deadline");
    assert!(matches!(
        error,
        IdolError::Deadline {
            stage: "idol.sample"
        }
    ));
    assert!(
        no_orphan(interpreter.to_str().expect("utf8 interpreter")),
        "no orphan"
    );
    assert!(
        !f.job.bundle_dir.join(MANIFEST_NAME).exists(),
        "no complete bundle after a deadline kill"
    );
    assert!(!f.job.bundle_dir.join(OUTPUT_PLY).exists());
}

#[cfg(unix)]
#[tokio::test]
async fn a_cancelled_run_kills_the_group_and_never_advertises_the_bundle() {
    let _gate = LEASE_GATE.lock().await;
    let _slots = widen_slots();
    let f = fixture("cancel", false);
    let interpreter = f.env_dir.join(".venv/bin/python");
    make_exe(&interpreter, FAKE_SIDECAR_HANGING);
    let token = CancellationToken::new();
    token.cancel();

    let error = run(&f.job, &f.registry, &f.settings, token)
        .await
        .expect_err("cancelled");
    assert!(matches!(
        error,
        IdolError::Cancelled {
            stage: "idol.sample"
        }
    ));
    assert!(
        no_orphan(interpreter.to_str().expect("utf8 interpreter")),
        "no orphan"
    );
    assert!(!f.job.bundle_dir.join(MANIFEST_NAME).exists());
}

const FAKE_VKGS_SLOW_MARKER: &str = "#!/usr/bin/env python3\nimport sys, time\nfrom pathlib import Path\nprint('vk_gaussian_splatting fake 1.4.0')\nfor _ in range(600):\n    if Path('cancel').exists():\n        sys.exit(3)\n    time.sleep(0.05)\n";

#[cfg(unix)]
#[tokio::test]
async fn cancelling_during_the_turntable_stops_the_pack_and_names_it() {
    let _gate = LEASE_GATE.lock().await;
    let _slots = widen_slots();
    let f = fixture("turntable-cancel", false);
    make_exe(&f.settings.vkgs, FAKE_VKGS_SLOW_MARKER);
    let token = CancellationToken::new();
    let canceller = {
        let token = token.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(500)).await;
            token.cancel();
        })
    };
    let started = std::time::Instant::now();
    let error = run(&f.job, &f.registry, &f.settings, token)
        .await
        .expect_err("cancel during turntable");
    canceller.await.expect("canceller");
    assert!(
        matches!(error, IdolError::Turntable(_)),
        "turntable error named: {error}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "watcher stopped the pack: {:?}",
        started.elapsed()
    );
    assert!(!f.job.bundle_dir.join(MANIFEST_NAME).exists());
}

#[cfg(unix)]
#[tokio::test]
async fn admission_refusal_is_named_and_leaves_no_manifest() {
    let _gate = LEASE_GATE.lock().await;
    let _slots = zero_slots();
    let f = fixture("admission-refusal", false);
    let error = run(&f.job, &f.registry, &f.settings, CancellationToken::new())
        .await
        .expect_err("admission refusal");
    assert!(matches!(error, IdolError::Admission(_)), "{error}");
    assert!(!f.job.bundle_dir.join(MANIFEST_NAME).exists());
}

#[cfg(unix)]
#[tokio::test]
async fn sidecar_exiting_zero_without_outputs_is_missing_output() {
    let _gate = LEASE_GATE.lock().await;
    let _slots = widen_slots();
    let f = fixture("missing-output", false);
    make_exe(
        &f.env_dir.join(".venv/bin/python"),
        "#!/usr/bin/env python3\nimport sys; sys.exit(0)\n",
    );
    let error = run(&f.job, &f.registry, &f.settings, CancellationToken::new())
        .await
        .expect_err("missing output");
    assert!(
        matches!(error, IdolError::MissingOutput(ref name) if name == OUTPUT_PLY),
        "{error}"
    );
    assert!(!f.job.bundle_dir.join(MANIFEST_NAME).exists());
}

#[cfg(unix)]
#[tokio::test]
async fn sidecar_nonzero_exit_is_sidecar_failed_with_tail() {
    let _gate = LEASE_GATE.lock().await;
    let _slots = widen_slots();
    let f = fixture("sidecar-failed", false);
    make_exe(
        &f.env_dir.join(".venv/bin/python"),
        "#!/usr/bin/env python3\nimport sys; print('boom-marker', file=sys.stderr); sys.exit(3)\n",
    );
    let error = run(&f.job, &f.registry, &f.settings, CancellationToken::new())
        .await
        .expect_err("sidecar failed");
    match error {
        IdolError::SidecarFailed {
            stage: "idol.sample",
            code: 3,
            detail,
        } => assert!(detail.contains("boom-marker"), "{detail}"),
        other => panic!("expected SidecarFailed idol.sample/3, got {other}"),
    }
    assert!(!f.job.bundle_dir.join(MANIFEST_NAME).exists());
}

#[cfg(unix)]
#[tokio::test]
async fn turntable_failure_is_named_and_leaves_no_manifest() {
    let _gate = LEASE_GATE.lock().await;
    let _slots = widen_slots();
    let f = fixture("turntable-failure", false);
    make_exe(
        &f.settings.vkgs,
        "#!/usr/bin/env python3\nimport sys; sys.exit(1)\n",
    );
    let error = run(&f.job, &f.registry, &f.settings, CancellationToken::new())
        .await
        .expect_err("turntable failure");
    assert!(matches!(error, IdolError::Turntable(_)), "{error}");
    assert!(!f.job.bundle_dir.join(MANIFEST_NAME).exists());
}

#[test]
fn the_vram_estimate_is_the_declared_seven_point_two_gib() {
    assert_eq!(VRAM_ESTIMATE_BYTES, 7_730_941_132);
}
