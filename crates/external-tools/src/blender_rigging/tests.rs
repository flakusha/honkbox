use super::*;

fn dir(tag: &str) -> PathBuf {
    let path = crate::scratch_dir(&format!("blender-rigging-{tag}")).expect("scratch");
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).expect("create");
    path
}

#[cfg(unix)]
fn fake(tag: &str, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let root = dir(tag);
    let bin = root.join("blender");
    std::fs::write(&bin, body).expect("fake blender");
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    bin
}

const FAKE_REPORT: &str = r#"{"schema":"blender-rigging/v1","recipe_version":"1","tool_version":"blender 4.5.0","bones":["spine","arm.L"],"weight_groups":["spine","arm.L"],"unweighted_vertices":0,"warnings":["base mesh rig only: hand-tweaking required"],"output_rig":"output_rig.glb"}"#;

#[cfg(unix)]
fn job(tag: &str, binary: PathBuf) -> RigJob {
    let root = dir(tag);
    let mesh = root.join("mesh.glb");
    std::fs::write(&mesh, b"glTF fixture").expect("mesh");
    RigJob {
        mesh,
        output_dir: root.join("out"),
        stages: vec![RigStage::AutoWeights],
        rigify: false,
        binary,
        seed: 7,
    }
}

#[cfg(unix)]
fn fake_blender(tag: &str, report: &str) -> PathBuf {
    // The result path is the last argument after `--`; the fake writes it
    // with a tiny Python one-liner so the real recipe protocol is matched.
    fake(
        tag,
        &format!(
            "#!/bin/sh\nexec python3 -c 'import sys; from pathlib import Path; a=sys.argv[1:]; p=Path(a[-1]); p.write_text({report:?}); p.parent.joinpath(\"output_rig.glb\").write_bytes(b\"glTF rig\")' \"$@\"\n",
        ),
    )
}

#[cfg(unix)]
#[test]
fn auto_weights_publish_a_structural_report() {
    let binary = fake_blender("ok", FAKE_REPORT);
    let job = job("ok", binary);
    let manifest = run(&job, &AtomicBool::new(false)).expect("rig job");
    assert_eq!(manifest["schema"], REPORT_SCHEMA);
    assert_eq!(manifest["base_rig_only"], true);
    assert_eq!(
        manifest["report"]["bones"].as_array().map(Vec::len),
        Some(2)
    );
    assert!(job.output_dir.join("manifest.json").is_file());
    assert!(job.output_dir.join("output_rig.glb").is_file());
    assert!(manifest["tool"]["license"].to_string().contains("GPL"));
}

#[cfg(unix)]
#[test]
fn a_report_with_unweighted_vertices_never_becomes_ready() {
    let bad = FAKE_REPORT.replace("\"unweighted_vertices\":0", "\"unweighted_vertices\":3");
    let binary = fake_blender("bad-report", &bad);
    let job = job("bad-report", binary);
    assert!(matches!(
        run(&job, &AtomicBool::new(false)),
        Err(RigError::Report(_))
    ));
    assert!(!job.output_dir.join("manifest.json").exists());
}

#[test]
fn rigify_requires_a_probe_and_stages_are_bounded() {
    let root = dir("bounds");
    let mesh = root.join("mesh.glb");
    std::fs::write(&mesh, b"glTF").expect("mesh");
    let mut job = RigJob {
        mesh,
        output_dir: root.join("out"),
        stages: vec![RigStage::Metarig],
        rigify: false,
        binary: PathBuf::from("blender"),
        seed: 1,
    };
    assert!(matches!(check_job(&job), Err(RigError::Job(_))));
    job.rigify = true;
    assert!(check_job(&job).is_ok());
    job.stages.clear();
    assert!(matches!(check_job(&job), Err(RigError::Job(_))));
}

#[test]
fn an_absent_blender_is_named() {
    let root = dir("absent");
    let mesh = root.join("mesh.glb");
    std::fs::write(&mesh, b"glTF").expect("mesh");
    let job = RigJob {
        mesh,
        output_dir: root.join("out"),
        stages: vec![RigStage::AutoWeights],
        rigify: false,
        binary: PathBuf::from("blender-does-not-exist"),
        seed: 1,
    };
    let error = run(&job, &AtomicBool::new(false)).expect_err("missing binary");
    assert!(matches!(error, RigError::Unavailable(_)), "{error}");
    assert!(
        error.to_string().contains("blender-does-not-exist"),
        "{error}"
    );
}

#[test]
#[ignore = "opt-in local Blender fixture; no download"]
fn live_blender_auto_weights() {
    let root = dir("live");
    let mesh = PathBuf::from(
        std::env::var("HONKBOX_RIG_MESH")
            .unwrap_or_else(|_| panic!("live test needs HONKBOX_RIG_MESH")),
    );
    let job = RigJob {
        mesh,
        output_dir: root.join("out"),
        stages: vec![RigStage::AutoWeights],
        rigify: false,
        binary: PathBuf::from("blender"),
        seed: 1,
    };
    let manifest = run(&job, &AtomicBool::new(false)).expect("live rig");
    assert_eq!(manifest["report"]["unweighted_vertices"], 0);
}

#[test]
fn check_report_rejects_unsafe_output_rig() {
    let base = RigReport {
        schema: REPORT_SCHEMA.to_owned(),
        recipe_version: RECIPE_VERSION.to_owned(),
        tool_version: "blender 4.5.0".to_owned(),
        bones: vec!["spine".to_owned()],
        weight_groups: vec!["spine".to_owned()],
        unweighted_vertices: 0,
        warnings: vec!["base mesh rig only: hand-tweaking required".to_owned()],
        output_rig: "output_rig.glb".to_owned(),
    };
    assert!(check_report(&base).is_ok());

    for name in ["/tmp/pwn.glb", "sub/evil.glb", "../evil.glb", "", ".", ".."] {
        let mut bad = base.clone();
        bad.output_rig = name.to_owned();
        assert!(
            matches!(check_report(&bad), Err(RigError::Report(field)) if field == "output_rig"),
            "expected output_rig rejection for {name:?}"
        );
    }
}
