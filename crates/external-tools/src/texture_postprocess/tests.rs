use super::*;

/// One test's private directory: unique per process and tag, wiped on
/// creation so a prior run cannot leak state, removed on drop even when
/// the test panics. Each test owns exactly one tag.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let dir = honkbox_residency::bucket_dir("external-tools-tests")
            .expect("tmp bucket")
            .join(format!("honkbox-tex-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn input(role: MapRole, dir: &Path) -> InputMap {
    InputMap {
        role,
        path: dir.join(format!("{role}.png")),
        colorspace: None,
    }
}

fn job(dir: &Path, maps: Vec<InputMap>) -> PostprocessJob {
    PostprocessJob {
        name: "fixture".to_string(),
        maps,
        output_dir: dir.join("out"),
        tile_size: 16,
    }
}

#[test]
fn mip_levels_reach_one_pixel_for_any_aspect() {
    assert_eq!(mip_levels(1, 1), 1);
    assert_eq!(mip_levels(2, 2), 2);
    assert_eq!(mip_levels(1024, 1024), 11);
    assert_eq!(mip_levels(1024, 512), 11);
    assert_eq!(mip_levels(512, 1024), 11);
    assert_eq!(mip_levels(3, 2), 2);
}

#[test]
fn dimensions_parse_non_square_info_lines() {
    assert_eq!(
        parse_dimensions("map.png : 1024 x 512, 3 channel, uint8 png"),
        Some((1024, 512))
    );
    assert_eq!(parse_dimensions("no resolution here"), None);
}

#[test]
fn a_normal_map_tagged_srgb_is_a_hard_error() {
    let scratch = Scratch::new("bad-normal");
    let dir = scratch.path();
    let path = dir.join("normal.png");
    std::fs::write(&path, b"not a real image").expect("fixture");
    let mut normal = input(MapRole::Normal, dir);
    normal.path = path.clone();
    normal.colorspace = Some(ColorSpace::Srgb);
    let task = job(dir, vec![normal]);

    let err = run(
        &task,
        Path::new("oiiotool"),
        Path::new("maketx"),
        Duration::from_secs(1),
    )
    .expect_err("must fail before any probe");
    assert!(matches!(err, PostprocessError::InvalidJob(_)), "{err:?}");
    assert!(err.to_string().contains("must be linear"), "{err}");
    assert!(
        !err.to_string().contains(path.to_string_lossy().as_ref()),
        "host path leaked into the error: {err}"
    );
    assert!(err.tool_status().is_none());
}

#[test]
fn a_wrong_albedo_claim_is_rejected() {
    let scratch = Scratch::new("bad-albedo");
    let dir = scratch.path();
    let path = dir.join("albedo.png");
    std::fs::write(&path, b"x").expect("fixture");
    let mut albedo = input(MapRole::Albedo, dir);
    albedo.path = path;
    albedo.colorspace = Some(ColorSpace::Linear);
    let task = job(dir, vec![albedo]);

    let err = run(
        &task,
        Path::new("oiiotool"),
        Path::new("maketx"),
        Duration::from_secs(1),
    )
    .expect_err("must fail");
    assert!(matches!(err, PostprocessError::InvalidJob(_)), "{err:?}");
}

#[test]
fn empty_jobs_zero_tiles_and_missing_files_are_rejected() {
    let scratch = Scratch::new("invalid");
    let dir = scratch.path();
    let mut task = job(dir, vec![]);
    assert!(matches!(
        run(
            &task,
            Path::new("oiiotool"),
            Path::new("maketx"),
            Duration::from_secs(1)
        ),
        Err(PostprocessError::InvalidJob(_))
    ));

    task = job(dir, vec![input(MapRole::Albedo, dir)]);
    assert!(matches!(
        run(
            &task,
            Path::new("oiiotool"),
            Path::new("maketx"),
            Duration::from_secs(1)
        ),
        Err(PostprocessError::InvalidJob(_))
    ));

    let path = dir.join("albedo.png");
    std::fs::write(&path, b"x").expect("fixture");
    let mut one = input(MapRole::Albedo, dir);
    one.path = path;
    task = job(dir, vec![one]);
    for invalid_tile in [0, 17] {
        task.tile_size = invalid_tile;
        assert!(matches!(
            run(
                &task,
                Path::new("oiiotool"),
                Path::new("maketx"),
                Duration::from_secs(1)
            ),
            Err(PostprocessError::InvalidJob(_))
        ));
    }
}

#[test]
fn unsafe_job_name_is_rejected_before_probe() {
    let scratch = Scratch::new("bad-name");
    let dir = scratch.path();
    let path = dir.join("albedo.png");
    std::fs::write(&path, b"x").expect("fixture");
    for name in ["../evil", "foo/bar", "foo\\bar", "", ".", ".."] {
        let mut task = job(dir, vec![input(MapRole::Albedo, dir)]);
        task.maps[0].path = path.clone();
        task.name = name.to_string();
        let err = run(
            &task,
            Path::new("oiiotool"),
            Path::new("maketx"),
            Duration::from_secs(1),
        )
        .expect_err("unsafe name must fail before probe");
        assert!(
            matches!(err, PostprocessError::InvalidJob(_)),
            "{name:?}: {err:?}"
        );
        assert!(
            err.to_string().contains("not a safe filename component"),
            "{name:?}: {err}"
        );
        assert!(
            err.tool_status().is_none(),
            "{name:?}: unexpected tool probe"
        );
    }
}

#[test]
fn argv_tags_colorspace_tiles_and_packs_orm_order() {
    let args = maketx_args(
        Path::new("albedo.png"),
        Path::new("albedo.tx"),
        ColorSpace::Srgb,
        64,
    );
    assert!(
        args.windows(2)
            .any(|w| w[0] == "--sattrib" && w[1] == "oiio:ColorSpace")
    );
    assert!(args.iter().any(|a| a.as_str() == "srgb"));
    assert!(
        args.windows(3)
            .any(|w| w[0] == "--tile" && w[1] == "64" && w[2] == "64")
    );
    assert!(!args.iter().any(|a| a.as_str() == "--nomipmap"));

    let args = orm_args(
        Path::new("ao.png"),
        Path::new("rough.png"),
        Path::new("metal.png"),
        Path::new("orm.png"),
    );
    assert_eq!(
        args.iter().filter(|a| a.as_str() == "--chappend").count(),
        2
    );
    for name in ["R", "G", "B"] {
        assert!(args.windows(2).any(|w| w[0] == "--chnames" && w[1] == name));
    }
    assert!(
        args.iter().position(|a| a.as_str() == "ao.png").unwrap()
            < args.iter().position(|a| a.as_str() == "rough.png").unwrap()
    );
    assert!(
        args.iter().position(|a| a.as_str() == "rough.png").unwrap()
            < args.iter().position(|a| a.as_str() == "metal.png").unwrap()
    );
}

#[test]
fn an_absent_binary_is_a_named_not_installed_status() {
    let missing = Path::new("/nonexistent/honkbox-oiiotool");
    let err = probe(missing, missing, Duration::from_secs(1)).expect_err("must fail");
    assert_eq!(err, Unavailable::NotInstalled);

    let st = status(missing, missing, Duration::from_secs(1));
    assert!(!st.is_available());
    assert_eq!(st.id, ToolId::Oiio);
    assert_eq!(st.unavailable, Some(Unavailable::NotInstalled));
    assert_eq!(st.capabilities, Vec::new());

    let scratch = Scratch::new("absent");
    let dir = scratch.path();
    let path = dir.join("albedo.png");
    std::fs::write(&path, b"x").expect("fixture");
    let task = job(dir, vec![input(MapRole::Albedo, dir)]);
    let err = run(&task, missing, missing, Duration::from_secs(1))
        .expect_err("absent binary must not be a silent skip");
    assert!(matches!(err, PostprocessError::Unavailable(_)), "{err:?}");
    assert_eq!(
        err.tool_status().and_then(|st| st.unavailable.clone()),
        Some(Unavailable::NotInstalled)
    );
}

#[cfg(unix)]
fn fake_tool(tag: &str, script: &str) -> (Scratch, PathBuf) {
    use std::os::unix::fs::PermissionsExt;
    let scratch = Scratch::new(tag);
    let path = scratch.path().join("tool");
    let tmp = scratch
        .path()
        .join(format!("tool.tmp.{}", std::process::id()));
    std::fs::write(&tmp, script).expect("fake tool");
    let mut perms = std::fs::metadata(&tmp).expect("stat").permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&tmp, perms).expect("chmod");
    std::fs::rename(&tmp, &path).expect("rename");
    // The rename carries the mode across; no second chmod needed.
    (scratch, path)
}

#[cfg(unix)]
#[test]
fn a_versioned_binary_passes_the_probe() {
    let (_dir, bin) = fake_tool("probe-ok", "#!/bin/sh\necho '2.5.18'\n");
    let tool = probe(&bin, &bin, Duration::from_secs(2)).expect("probe");
    assert_eq!(tool.oiiotool_version, "2.5.18");
    assert_eq!(tool.maketx_version, "2.5.18");
    let st = status(&bin, &bin, Duration::from_secs(2));
    assert!(st.is_available());
    assert_eq!(st.capabilities, vec![Capability::TexturePostprocess]);
}

#[cfg(unix)]
#[test]
fn a_present_but_broken_binary_is_a_probe_failed_status() {
    let (_fail_dir, failing) = fake_tool("probe-fail", "#!/bin/sh\necho 'boom' >&2\nexit 3\n");
    let err = probe(&failing, &failing, Duration::from_secs(2)).expect_err("must fail");
    assert!(matches!(err, Unavailable::ProbeFailed(_)), "{err:?}");
    assert_eq!(
        status(&failing, &failing, Duration::from_secs(2)).unavailable,
        Some(err)
    );

    let (_garbage_dir, garbage) = fake_tool("probe-garbage", "#!/bin/sh\necho 'no version here'\n");
    assert!(matches!(
        probe(&garbage, &garbage, Duration::from_secs(2)),
        Err(Unavailable::ProbeFailed(_))
    ));
}

/// Locate a real toolchain, or `None` when it is not installed. Tests that
/// need real images return early on `None`: a missing binary is a skip,
/// never a failure.
fn real_toolchain() -> Option<(PathBuf, PathBuf)> {
    let oiiotool = std::env::var("HONKBOX_OIIOTOOL").unwrap_or_else(|_| "oiiotool".to_string());
    let maketx = std::env::var("HONKBOX_MAKETX").unwrap_or_else(|_| "maketx".to_string());
    let oiiotool = PathBuf::from(oiiotool);
    let maketx = PathBuf::from(maketx);
    probe(&oiiotool, &maketx, Duration::from_secs(5))
        .ok()
        .map(|_| (oiiotool, maketx))
}

/// Make a solid-colour map with `oiiotool` itself (no image crate needed).
fn solid(oiiotool: &Path, path: &Path, value: f64) {
    let fill = format!("--fill:color={value},{value},{value}");
    let size = "8x8".to_string();
    let out = path.to_string_lossy().into_owned();
    let args = vec![
        "--create".to_string(),
        size.clone(),
        "3".to_string(),
        fill,
        size,
        "-o".to_string(),
        out,
    ];
    let mut commands = Vec::new();
    invoke(oiiotool, &args, Duration::from_secs(30), &mut commands).expect("solid fixture");
}

#[test]
fn a_real_run_packs_orm_and_writes_a_honest_sidecar() {
    let Some((oiiotool, maketx)) = real_toolchain() else {
        return;
    };
    let scratch = Scratch::new("real");
    let dir = scratch.path();
    let sources = [
        (MapRole::Albedo, 0.9),
        (MapRole::Normal, 0.5),
        (MapRole::Rough, 0.5),
        (MapRole::Metal, 0.75),
        (MapRole::Ao, 0.25),
    ];
    let mut maps = Vec::new();
    for (role, value) in sources {
        let map = input(role, dir);
        solid(&oiiotool, &map.path, value);
        maps.push(map);
    }
    let task = job(dir, maps);

    let manifest = run(&task, &oiiotool, &maketx, Duration::from_secs(120)).expect("manifest");

    assert_eq!(manifest.maps.len(), 5);
    assert_eq!(manifest.missing_required_maps, [] as [MapRole; 0]);
    // 5 dims + 5 maketx + 1 ORM dims + 2 ORM invocations = 13.
    assert_eq!(manifest.commands.len(), 13);
    assert_eq!(manifest.maps[0].colorspace, ColorSpace::Srgb);
    assert!(
        manifest.maps[1..]
            .iter()
            .all(|m| m.colorspace == ColorSpace::Linear)
    );
    assert!(manifest.maps.iter().all(|m| m.mip_levels == 4));
    assert!(manifest.maps.iter().all(|m| (m.width, m.height) == (8, 8)));
    assert!(manifest.maps.iter().all(|m| m.sha256.len() == 64));
    let orm = manifest.orm_pack.expect("ORM pack");
    assert_eq!(orm.sources, [MapRole::Ao, MapRole::Rough, MapRole::Metal]);
    assert_eq!(orm.mip_levels, 4);
    assert!(orm.packed_png.exists() && orm.path.exists());
    assert!(dir.join("out/manifest.json").exists());

    // Assert the channel order per pixel through `oiiotool`'s own stats.
    let mut commands = Vec::new();
    let output = invoke(
        &oiiotool,
        &[
            orm.packed_png.to_string_lossy().into_owned(),
            "--echo".to_string(),
            "{TOP.AVGCOLOR}".to_string(),
        ],
        Duration::from_secs(30),
        &mut commands,
    )
    .expect("stats");
    let avg: Vec<f64> = output
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter_map(|token| {
            token
                .trim_matches(|c: char| !c.is_ascii_digit() && c != '.')
                .parse()
                .ok()
        })
        .collect();
    assert_eq!(avg.len(), 3, "stats: {output}");
    assert!((avg[0] - 0.25).abs() < 0.03, "R must be AO: {output}");
    assert!((avg[1] - 0.50).abs() < 0.03, "G must be rough: {output}");
    assert!((avg[2] - 0.75).abs() < 0.03, "B must be metal: {output}");
}

#[test]
fn a_set_without_orm_sources_degrades_gracefully() {
    let Some((oiiotool, maketx)) = real_toolchain() else {
        return;
    };
    let scratch = Scratch::new("no-orm");
    let dir = scratch.path();
    let mut albedo = input(MapRole::Albedo, dir);
    solid(&oiiotool, &albedo.path, 0.9);
    albedo.colorspace = None;
    let task = job(dir, vec![albedo]);

    let manifest = run(&task, &oiiotool, &maketx, Duration::from_secs(120)).expect("manifest");
    assert!(manifest.orm_pack.is_none());
    assert_eq!(manifest.warnings.len(), 1);
    assert!(manifest.warnings[0].contains("ORM pack omitted"));
    assert_eq!(manifest.maps.len(), 1);
}

#[test]
fn bit_depth_is_only_claimed_when_the_probe_reports_it() {
    assert_eq!(
        parse_bit_depth("map.png : 1024 x 512, 3 channel, uint16 png"),
        Some("uint16")
    );
    assert_eq!(parse_bit_depth("map.png : 8 x 8, 3 channel, png"), None);
}

#[test]
fn unknown_first_depth_does_not_hide_a_later_mismatch() {
    let probed = [
        (MapRole::Albedo, 8, 8, None),
        (MapRole::Normal, 8, 8, Some("uint8".to_owned())),
        (MapRole::Rough, 8, 8, Some("uint16".to_owned())),
    ];
    let err = check_map_set(&probed).expect_err("two reported depths disagree");
    assert!(err.to_string().contains("uint16"), "{err}");
}

#[test]
fn dimensions_skip_a_stray_x_token() {
    assert_eq!(parse_dimensions("map.png : x 8 x 8 png"), Some((8, 8)));
}

#[test]
fn duplicate_roles_are_a_named_map_set_error() {
    let scratch = Scratch::new("dup-roles");
    let dir = scratch.path();
    let mut first = input(MapRole::Albedo, dir);
    std::fs::write(&first.path, b"x").expect("fixture");
    first.colorspace = Some(ColorSpace::Srgb);
    let task = job(dir, vec![first, input(MapRole::Albedo, dir)]);

    let err = run(
        &task,
        Path::new("oiiotool"),
        Path::new("maketx"),
        Duration::from_secs(1),
    )
    .expect_err("two maps with one role overwrite each other's output");
    assert!(matches!(err, PostprocessError::InvalidMapSet(_)), "{err:?}");
    assert!(err.to_string().contains("duplicate map role"), "{err}");
}

#[cfg(unix)]
#[test]
fn mismatched_dimensions_are_a_named_map_set_error() {
    let (_dir, oiiotool) = fake_tool(
        "dims-mismatch",
        "#!/bin/sh\ncase \"$1\" in --version) echo '2.5.18';; --info) case \"$2\" in *albedo*) echo 'a.png : 8 x 8, 3 channel, uint8 png';; *normal*) echo 'n.png : 16 x 16, 3 channel, uint8 png';; esac;; esac\n",
    );
    let scratch = Scratch::new("dims-job");
    let dir = scratch.path();
    let albedo = input(MapRole::Albedo, dir);
    let normal = input(MapRole::Normal, dir);
    std::fs::write(&albedo.path, b"x").expect("fixture");
    std::fs::write(&normal.path, b"x").expect("fixture");
    let task = job(dir, vec![albedo, normal]);

    let err = run(&task, &oiiotool, &oiiotool, Duration::from_secs(2))
        .expect_err("a mismatched set must not produce a bundle");
    assert!(matches!(err, PostprocessError::InvalidMapSet(_)), "{err:?}");
    assert!(err.to_string().contains("16x16"), "{err}");
}

#[cfg(unix)]
#[test]
fn an_unreported_bit_depth_is_recorded_as_unvalidated() {
    let (_dir, oiiotool) = fake_tool(
        "depth-unvalidated",
        "#!/bin/sh\ncase \"$1\" in --version) echo '2.5.18';; --info) echo 'map.png : 8 x 8, 3 channel, png';; esac\n",
    );
    let (_tool_dir, maketx) = fake_tool(
        "depth-maketx",
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo '7.1.0'; exit 0; fi\nwhile [ \"$#\" -gt 0 ]; do if [ \"$1\" = \"-o\" ]; then shift; printf 'fake-tx' > \"$1\"; exit 0; fi; shift; done\nexit 1\n",
    );
    let scratch = Scratch::new("depth-job");
    let dir = scratch.path();
    let albedo = input(MapRole::Albedo, dir);
    let normal = input(MapRole::Normal, dir);
    std::fs::write(&albedo.path, b"x").expect("fixture");
    std::fs::write(&normal.path, b"x").expect("fixture");
    let task = job(dir, vec![albedo, normal]);

    let manifest = run(&task, &oiiotool, &maketx, Duration::from_secs(2)).expect("manifest");
    assert_eq!(
        manifest.bit_depth_unvalidated,
        vec![MapRole::Albedo, MapRole::Normal]
    );
    assert_eq!(
        manifest.missing_required_maps,
        vec![MapRole::Rough, MapRole::Metal, MapRole::Ao]
    );
    assert_eq!(manifest.maps.len(), 2);
    assert!(
        manifest
            .maps
            .iter()
            .all(|m| m.sha256 == sha256_hex(b"fake-tx")),
        "per-map hash of the published output"
    );
    assert_eq!(manifest.oiiotool_version, "2.5.18");
    assert_eq!(manifest.maketx_version, "7.1.0");
}

/// The tool-free check keeps the landed rules for generated maps: dimensions
/// and reported depths must agree, duplicates and bad colorspace claims are
/// rejected, and the report names what was missing or never probed.
#[test]
fn generated_map_sets_follow_the_landed_rules() {
    let scratch = Scratch::new("generated");
    let dir = scratch.path();
    let maps = vec![
        input(MapRole::Albedo, dir),
        input(MapRole::Normal, dir),
        input(MapRole::Rough, dir),
        input(MapRole::Metal, dir),
    ];
    let probe = || (64, 64, Some("8".to_string()));

    let report = check_generated_map_set(&maps, &[probe(), probe(), probe(), probe()])
        .expect("agreeing series");
    assert_eq!(report.missing_required_maps, vec![MapRole::Ao]);
    assert_eq!(report.bit_depth_unvalidated.len(), 0);

    let report = check_generated_map_set(&maps, &[probe(), probe(), (64, 64, None), probe()])
        .expect("an unreported depth is reported, not invented");
    assert_eq!(report.bit_depth_unvalidated, vec![MapRole::Rough]);

    let err = check_generated_map_set(
        &maps,
        &[probe(), (65, 64, Some("8".to_string())), probe(), probe()],
    )
    .expect_err("dimensions must agree");
    assert!(matches!(err, PostprocessError::InvalidMapSet(_)), "{err:?}");
    assert!(
        err.to_string()
            .contains("normal map is 65x64 but albedo is 64x64"),
        "{err}"
    );

    let err = check_generated_map_set(
        &maps,
        &[probe(), probe(), (64, 64, Some("16".to_string())), probe()],
    )
    .expect_err("reported depths must agree");
    assert!(
        err.to_string()
            .contains("rough bit depth 16 differs from albedo (8)"),
        "{err}"
    );

    let err = check_generated_map_set(&maps, &[probe(), probe(), probe()])
        .expect_err("one probe per map");
    assert!(matches!(err, PostprocessError::InvalidJob(_)), "{err:?}");

    let err = validate_map_set(&[input(MapRole::Albedo, dir), input(MapRole::Albedo, dir)])
        .expect_err("a role cannot be listed twice");
    assert!(
        err.to_string().contains("duplicate map role: albedo"),
        "{err}"
    );

    let mut claimed = input(MapRole::Normal, dir);
    claimed.colorspace = Some(ColorSpace::Srgb);
    let err = validate_map_set(&[claimed]).expect_err("a normal map is never sRGB");
    assert!(
        err.to_string()
            .contains("normal map is tagged srgb but must be linear"),
        "{err}"
    );
}
