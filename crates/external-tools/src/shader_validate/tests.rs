use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

fn scratch(tag: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("external-tools-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-shader-validate-{}-{}-{tag}",
            std::process::id(),
            NEXT_DIR.fetch_add(1, Ordering::Relaxed)
        ));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

#[cfg(unix)]
fn fake_binary(tag: &str, script: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = scratch(tag);
    let path = dir.join("validator");
    let staged = dir.join("validator.staged");
    std::fs::write(&staged, script).expect("fake validator");
    let mut perms = std::fs::metadata(&staged).expect("stat").permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&staged, perms).expect("chmod");
    std::fs::rename(staged, &path).expect("rename");
    path
}

#[test]
fn a_missing_validator_is_a_named_not_installed_status() {
    let bin = scratch("missing").join("no-such-validator");
    let status = status(&bin, Duration::from_secs(2));
    assert_eq!(status.id, ToolId::ShaderValidator);
    assert_eq!(status.unavailable, Some(Unavailable::NotInstalled));
    assert_eq!(status.capabilities, Vec::new());
}

#[cfg(unix)]
#[test]
fn a_versioned_validator_is_available() {
    let bin = fake_binary(
        "versioned",
        "#!/bin/sh\necho 'Godot Engine v4.2.1.stable.official'\n",
    );
    let status = status(&bin, Duration::from_secs(2));
    assert!(status.is_available(), "{status:?}");
    assert_eq!(status.version.as_deref(), Some("v4.2.1.stable.official"));
    assert_eq!(status.capabilities, vec![Capability::ShaderValidate]);
}

#[cfg(unix)]
#[test]
fn a_broken_validator_is_a_probe_failed_status() {
    let bin = fake_binary("broken", "#!/bin/sh\necho 'bad validator' >&2\nexit 4\n");
    let status = status(&bin, Duration::from_secs(2));
    assert!(
        matches!(status.unavailable, Some(Unavailable::ProbeFailed(_))),
        "{status:?}"
    );
}

#[cfg(unix)]
#[test]
fn validation_names_the_shader_and_line() {
    let bin = fake_binary(
        "diagnostics",
        "#!/bin/sh\nprintf '%s\\n' 'hero.gdshader:3: unexpected token' 'other.gdshader:17: bad uniform'\n",
    );
    let shader = scratch("diagnostics").join("hero.gdshader");
    std::fs::write(&shader, "shader_type spatial;\n").expect("staged shader");
    let report = validate(&bin, &shader, Duration::from_secs(2)).expect("validate");
    assert!(!report.is_valid());
    assert_eq!(report.issues.len(), 2);
    assert_eq!(report.issues[0].file, "hero.gdshader");
    assert_eq!(report.issues[0].line, Some(3));
    assert_eq!(report.issues[0].message, "unexpected token");
    assert_eq!(report.issues[1].line, Some(17));
}

#[cfg(unix)]
#[test]
fn a_compiler_style_nonzero_exit_with_diagnostics_is_a_verdict() {
    let bin = fake_binary(
        "nonzero",
        "#!/bin/sh\nprintf '%s\\n' 'hero.gdshader:9: bad type' >&2\nexit 1\n",
    );
    let shader = scratch("nonzero").join("hero.gdshader");
    std::fs::write(&shader, "shader_type spatial;\n").expect("staged shader");
    let report = validate(&bin, &shader, Duration::from_secs(2)).expect("validate");
    assert!(!report.is_valid());
    assert_eq!(report.issues[0].line, Some(9));
}

#[cfg(unix)]
#[test]
fn a_clean_validation_has_no_issues() {
    let bin = fake_binary("clean", "#!/bin/sh\necho OK\n");
    let shader = scratch("clean").join("hero.gdshader");
    std::fs::write(&shader, "shader_type spatial;\n").expect("staged shader");
    let report = validate(&bin, &shader, Duration::from_secs(2)).expect("validate");
    assert!(report.is_valid());
    assert_eq!(report.issues, Vec::new());
}

#[cfg(unix)]
#[test]
fn godot_validation_is_headless() {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = scratch("headless");
    let args_log = dir.join("args");
    let bin = dir.join("godot");
    let script = format!(
        "#!/bin/sh\nprintf '%s\\n' \"$@\" > {}\ntest -f \"$3/project.godot\" || exit 9\ntest -f \"$3/shader.gdshader\" || exit 8\ntest -f \"$5\" || exit 7\necho OK\n",
        args_log.display()
    );
    std::fs::write(&bin, script).expect("fake godot");
    let mut perms = std::fs::metadata(&bin).expect("stat").permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&bin, perms).expect("chmod");
    let shader = dir.join("hero.gdshader");
    std::fs::write(&shader, "shader_type spatial;\n").expect("staged shader");

    let report = validate(&bin, &shader, Duration::from_secs(2)).expect("validate");
    assert!(report.is_valid());
    let args = std::fs::read_to_string(&args_log).expect("args log");
    let lines: Vec<_> = args.lines().collect();
    assert_eq!(lines.first(), Some(&"--headless"));
    assert_eq!(lines.get(1), Some(&"--path"));
    assert!(
        lines
            .get(2)
            .is_some_and(|path| path.contains("godot-shader")),
        "{lines:?}"
    );
    assert_eq!(lines.get(3), Some(&"--script"));
}

#[test]
fn godot_diagnostics_name_the_shader_and_line() {
    let diagnostics = "--Main Shader--\nE   5-> }\nSHADER ERROR: Expected a ';'.\n";
    let issues = godot_issues(diagnostics, "hero.gdshader");
    assert_eq!(
        issues,
        vec![ShaderIssue {
            file: "hero.gdshader".to_owned(),
            line: Some(5),
            message: "Expected a ';'.".to_owned(),
        }]
    );
}
