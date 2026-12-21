use super::*;

const PBM: &[u8] = b"P1\n4 4\n0 0 0 0\n0 1 1 0\n0 1 1 0\n0 0 0 0\n";
const SAFE_SVG: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 4 4\" width=\"4\" height=\"4\">\n<path d=\"M1 1h2v2h-2z\"/>\n</svg>\n";

fn dir(tag: &str) -> PathBuf {
    let path = crate::scratch_dir(&format!("external-svg-generator-{tag}")).expect("scratch");
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).expect("create");
    path
}

#[cfg(unix)]
fn fake(tag: &str, payload: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let root = dir(tag);
    let bin = root.join("potrace");
    let script = format!(
        "#!/usr/bin/env python3\nimport sys\nfrom pathlib import Path\na=sys.argv[1:]\nif '--version' in a:\n  print('potrace 1.16. Written by Peter Selinger 2001-2019')\nelse:\n  out=Path(a[a.index('-o')+1]); out.write_text({payload:?})\n",
    );
    std::fs::write(&bin, script).expect("fake binary");
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    bin
}

#[cfg(unix)]
fn job(tag: &str, binary: PathBuf) -> SvgJob {
    let root = dir(tag);
    let input = root.join("input.pbm");
    std::fs::write(&input, PBM).expect("input");
    SvgJob {
        kind: GeneratorKind::Potrace,
        binary,
        input,
        output: root.join("out").join("traced.svg"),
        turdsize: 2,
    }
}

#[test]
fn parses_potrace_versions_only() {
    assert_eq!(
        parse_version("potrace 1.16. Written by Peter Selinger 2001-2019\n"),
        Some("1.16".to_owned())
    );
    assert_eq!(parse_version("POTRACE 1.15\n"), Some("1.15".to_owned()));
    assert_eq!(parse_version("inkspan 2.0\n"), None);
    assert_eq!(parse_version("potrace notanumber\n"), None);
    assert_eq!(parse_version(""), None);
}

#[test]
fn bitmap_magic_and_job_bounds_are_checked() {
    assert!(is_bitmap(PBM));
    assert!(is_bitmap(b"BMxx"));
    assert!(!is_bitmap(b"P7\n"));
    assert!(!is_bitmap(b"<svg/>"));
    assert!(!is_bitmap(b"P1"));

    let root = dir("bounds");
    let input = root.join("input.pbm");
    std::fs::write(&input, PBM).expect("input");
    let base = SvgJob {
        kind: GeneratorKind::Potrace,
        binary: PathBuf::from("potrace"),
        input: input.clone(),
        output: root.join("traced.svg"),
        turdsize: 2,
    };
    assert!(check_job(&base).is_ok());
    let missing = SvgJob {
        input: root.join("absent.pbm"),
        ..base.clone()
    };
    assert!(matches!(
        check_job(&missing),
        Err(SvgGeneratorError::Job(_))
    ));
    let wrong_format = SvgJob {
        input: {
            let path = root.join("input.svg");
            std::fs::write(&path, b"<svg/>").expect("input");
            path
        },
        ..base
    };
    assert!(matches!(
        check_job(&wrong_format),
        Err(SvgGeneratorError::Job(_))
    ));
}

#[test]
fn screen_rejects_danger_classes_and_accepts_a_trace() {
    assert!(validate_svg(SAFE_SVG.as_bytes()).is_ok());
    let poisoned = [
        ("script", "<svg><script>alert(1)</script></svg>"),
        ("doctype", "<!DOCTYPE svg PUBLIC \"-//W3C//DTD\">\n<svg/>"),
        ("entity", "<!ENTITY x \"y\">\n<svg/>"),
        (
            "https-ref",
            "<svg><image href=\"https://exa.mp/i.png\"/></svg>",
        ),
        (
            "file-ref",
            "<svg><image href=\"file:///etc/passwd\"/></svg>",
        ),
        (
            "js-scheme",
            "<svg><a xlink:href=\"javascript:alert(1)\">x</a></svg>",
        ),
        ("no-root", "<g/>"),
        ("unclosed", "<svg><g/>"),
        ("empty", ""),
    ];
    for (why, bytes) in poisoned {
        assert!(
            matches!(
                validate_svg(bytes.as_bytes()),
                Err(SvgGeneratorError::Output(_))
            ),
            "must reject {why}"
        );
    }
    // The W3C namespace identifier is a name, not a fetch, and is allowed.
    let screen = validate_svg(SAFE_SVG.as_bytes()).expect("safe trace");
    assert_eq!(screen.elements, 2); // <svg> and <path>; the XML decl is not an element
    assert!(screen.has_view_box);
    // A later plain `http://` reference is rejected even when the first one
    // is the allowed W3C namespace.
    let trailing_ref =
        "<svg xmlns=\"http://www.w3.org/2000/svg\"><image href=\"http://evil.example/x\"/></svg>";
    assert!(matches!(
        validate_svg(trailing_ref.as_bytes()),
        Err(SvgGeneratorError::Output(_))
    ));
}

#[cfg(unix)]
#[test]
fn a_probed_binary_traces_and_records_license_and_argv() {
    let binary = fake("ok", SAFE_SVG);
    let job = job("ok", binary);
    assert_eq!(argv(&job).first(), Some(&"-s".to_owned()));
    let status = probe(job.kind, &job.binary).expect("probe");
    assert_eq!(status.version, "potrace 1.16");
    assert_eq!(status.license, GeneratorKind::Potrace.license());
    let manifest = run(&job, &AtomicBool::new(false)).expect("run");
    assert_eq!(manifest["schema"], SVG_GENERATOR_SCHEMA);
    assert_eq!(manifest["engine"], "potrace");
    assert_eq!(manifest["tool"]["license"], status.license);
    assert_eq!(manifest["tool"]["version"], "potrace 1.16");
    assert_eq!(manifest["request"]["turdsize"], 2);
    assert_eq!(manifest["byte_equality_claim"], false);
    assert!(
        manifest["tool"]["argv"]
            .as_array()
            .expect("argv list")
            .contains(&serde_json::json!(job.input.display().to_string()))
    );
    let screen = &manifest["output"]["screen"];
    assert_eq!(screen["elements"], 2);
    assert!(screen["has_view_box"].as_bool().expect("viewbox flag"));
    let sidecar = std::fs::read(job.output.with_extension("sidecar.json")).expect("sidecar");
    assert!(serde_json::from_slice::<serde_json::Value>(&sidecar).is_ok());
}

const POTRACE_STYLE_SVG: &str = "<?xml version=\"1.0\" standalone=\"no\"?>\n<!DOCTYPE svg PUBLIC \"-//W3C//DTD SVG 20010904//EN\"\n \"http://www.w3.org/TR/2001/REC-SVG-20010904/DTD/svg10.dtd\">\n<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 8 8\"><g><path d=\"M1 1z\"/></g></svg>\n";

#[test]
fn a_doctype_only_trace_is_recoverable() {
    // The strict screen rejects the declaration (read-path semantics).
    assert!(matches!(
        validate_svg(POTRACE_STYLE_SVG.as_bytes()),
        Err(SvgGeneratorError::Output(_))
    ));
    // Stripping it recovers a document that passes every remaining check.
    let stripped = strip_doctype(POTRACE_STYLE_SVG.as_bytes());
    assert!(!contains(&stripped, b"<!DOCTYPE"));
    let screen = validate_svg(&stripped).expect("stripped trace");
    assert_eq!(screen.elements, 3); // <svg>, <g>, <path>
    // A declaration that never closes is left alone (verbatim passthrough).
    assert_eq!(strip_doctype(b"<!DOCTYPE svg"), b"<!DOCTYPE svg".to_vec());
    assert_eq!(strip_doctype(b"<svg/>"), b"<svg/>".to_vec());
}

const DTD_SUBSET_SVG: &str = "<!DOCTYPE svg [ <!ENTITY x \"y\"> ]><svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 4 4\"><path d=\"M1 1z\"/></svg>\n";

#[test]
fn a_dtd_internal_subset_is_not_stripped_and_never_recovers() {
    assert_eq!(
        strip_doctype(DTD_SUBSET_SVG.as_bytes()),
        DTD_SUBSET_SVG.as_bytes().to_vec()
    );
    assert!(matches!(
        validate_svg(&strip_doctype(DTD_SUBSET_SVG.as_bytes())),
        Err(SvgGeneratorError::Output(_))
    ));
}

#[cfg(unix)]
#[test]
fn a_dtd_internal_subset_fails_without_a_sidecar() {
    let binary = fake("dtd-subset", DTD_SUBSET_SVG);
    let job = job("dtd-subset", binary);
    assert!(matches!(
        run(&job, &AtomicBool::new(false)),
        Err(SvgGeneratorError::Output(_))
    ));
    assert!(!job.output.with_extension("sidecar.json").exists());
}

#[cfg(unix)]
#[test]
fn the_default_potrace_shape_is_recorded_with_both_verdicts() {
    let binary = fake("potrace-shape", POTRACE_STYLE_SVG);
    let job = job("potrace-shape", binary);
    let manifest = run(&job, &AtomicBool::new(false)).expect("run");
    assert_eq!(manifest["output"]["doctype_stripped"], true);
    assert_eq!(manifest["output"]["screen"]["elements"], 3);
}

#[cfg(unix)]
#[test]
fn a_scripted_output_fails_the_screen_without_a_sidecar() {
    let binary = fake("scripted", "<svg><script>alert(1)</script></svg>");
    let job = job("scripted", binary);
    assert!(matches!(
        run(&job, &AtomicBool::new(false)),
        Err(SvgGeneratorError::Output(_))
    ));
    assert!(!job.output.with_extension("sidecar.json").exists());
}

#[cfg(unix)]
#[test]
fn a_versionless_binary_is_reported_unavailable() {
    use std::os::unix::fs::PermissionsExt;
    let root = dir("badprobe");
    let bin = root.join("potrace");
    std::fs::write(&bin, "#!/usr/bin/env python3\nprint('hello world')\n").expect("fake binary");
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    assert!(matches!(
        probe(GeneratorKind::Potrace, &bin),
        Err(SvgGeneratorError::Unavailable(_))
    ));
    assert!(matches!(
        probe(GeneratorKind::Potrace, &root.join("absent")),
        Err(SvgGeneratorError::Unavailable(_))
    ));
}
