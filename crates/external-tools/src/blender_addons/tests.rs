use super::*;
use std::path::PathBuf;

/// One probe payload with a built-in, a free-OSS and a paid add-on.
const PAYLOAD: &str = concat!(
    r#"{"scripts":"/opt/blender/4.5/scripts","addons":["#,
    r#"{"id":"cycles","file":"/opt/blender/4.5/scripts/addons_core/cycles/__init__.py","version":"4.5.0","license":null,"enabled":true},"#,
    r#"{"id":"honkbox_fake","file":"/home/u/.config/blender/4.5/scripts/addons/honkbox_fake/__init__.py","version":"1.2.3","license":"GPL-3.0-or-later","enabled":false},"#,
    r#"{"id":"paid_tool","file":"/home/u/.config/blender/4.5/scripts/addons/paid_tool/__init__.py","version":"2.0","license":"Commercial","enabled":true}],"#,
    r#""operators":[{"id":"uv.smart_project","available":true,"object_poll":false,"edit_poll":true},"#,
    r#"{"id":"view3d.view_axis","available":true,"object_poll":false,"edit_poll":false},"#,
    r#"{"id":"object.quadriflow_remesh","available":false,"object_poll":false,"edit_poll":false}]}"#,
);

/// The probe output as Blender prints it.
fn output(payload: &str) -> String {
    format!("Blender 4.5.15 LTS\n{ADDON_MARKER}{payload}\nBlender quit\n")
}

#[test]
fn addons_are_classified_into_tiers() {
    let probe = parse(&output(PAYLOAD)).expect("probe payload");
    let tiers: Vec<(&str, AddonTier)> = probe
        .addons
        .iter()
        .map(|addon| (addon.id.as_str(), addon.tier))
        .collect();
    assert_eq!(
        tiers,
        vec![
            ("cycles", AddonTier::BuiltIn),
            ("honkbox_fake", AddonTier::FreeOss),
            ("paid_tool", AddonTier::PaidDetectOnly),
        ]
    );
}

#[test]
fn addon_versions_and_licenses_are_recorded() {
    let probe = parse(&output(PAYLOAD)).expect("probe payload");
    let fake = probe
        .addons
        .iter()
        .find(|addon| addon.id == "honkbox_fake")
        .expect("fake addon");
    assert_eq!(fake.version.as_deref(), Some("1.2.3"));
    assert_eq!(fake.license.as_deref(), Some("GPL-3.0-or-later"));
    assert!(!fake.enabled);
}

#[test]
fn operators_need_a_passing_poll() {
    let probe = parse(&output(PAYLOAD)).expect("probe payload");
    let headless: Vec<&str> = probe
        .operators
        .iter()
        .filter(|operator| operator.headless)
        .map(|operator| operator.id.as_str())
        .collect();
    assert_eq!(headless, vec!["uv.smart_project"]);
}

#[test]
fn an_unreadable_payload_is_not_a_probe_result() {
    assert!(parse("Blender 4.5.15 LTS\nno payload here\n").is_none());
}

#[test]
fn free_licenses_are_recognized_by_token() {
    assert!(is_free_license(Some("MIT")));
    assert!(is_free_license(Some("SPDX:GPL-3.0-or-later")));
    assert!(is_free_license(Some("CC0-1.0")));
    assert!(!is_free_license(Some("Commercial")));
    assert!(!is_free_license(None));
}

/// A fake Blender that answers the version probe and prints one add-on
/// payload: an enabled free-OSS add-on, a disabled paid one, a headless
/// operator and a UI-only one.
#[cfg(unix)]
const FAKE_BLENDER: &str = r#"#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "Blender 4.2.1 LTS"
  exit 0
fi
echo 'HONKBOX_ADDONS={"scripts":"/opt/blender/scripts","addons":[{"id":"honkbox_fake","file":"/home/u/blender/addons/honkbox_fake/__init__.py","version":"1.2.3","license":"GPL-3.0-or-later","enabled":true},{"id":"paid_tool","file":"/home/u/blender/addons/paid_tool/__init__.py","version":"2.0","license":"Commercial","enabled":false}],"operators":[{"id":"uv.smart_project","available":true,"object_poll":false,"edit_poll":true},{"id":"view3d.view_axis","available":true,"object_poll":false,"edit_poll":false}]}'
"#;

/// Write an executable fake Blender and return its path.
#[cfg(unix)]
fn write_fake_blender(_tag: &str, script: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let dir = crate::scratch_dir("ext-addons").expect("scratch dir");
    let path = dir.join("blender");
    std::fs::write(&path, script).expect("fake blender");
    let mut perms = std::fs::metadata(&path).expect("stat").permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&path, perms).expect("chmod");
    path
}

#[cfg(unix)]
#[test]
fn probed_addons_and_operators_become_capabilities() {
    let bin = write_fake_blender("blender-addons", FAKE_BLENDER);
    let config = crate::Config {
        blender_path: Some(bin),
        comfyui_url: Some("http://127.0.0.1:1".to_string()),
        openscad_path: None,
        materialmaker_path: None,
        sbsrender_path: None,
        llama_server_url: None,
        tesseract_path: None,
        imagemagick_path: None,
        tessdata_dir: None,
        timeout: Duration::from_secs(5),
    };
    let (status, addons) = crate::probe_blender(&config);
    let capabilities: Vec<&str> = status
        .capabilities
        .iter()
        .map(crate::Capability::as_str)
        .collect();
    assert!(capabilities.contains(&"addon:honkbox_fake"));
    assert!(!capabilities.contains(&"addon:paid_tool"));
    assert!(capabilities.contains(&"op:uv.smart_project"));
    assert!(!capabilities.contains(&"op:view3d.view_axis"));
    let tiers: Vec<AddonTier> = addons.addons.iter().map(|addon| addon.tier).collect();
    assert_eq!(tiers, vec![AddonTier::FreeOss, AddonTier::PaidDetectOnly]);
}

/// The real probe against the local Blender install.
#[test]
#[ignore = "needs a local Blender install"]
fn the_local_blender_reports_addons_and_operators() {
    let found = probe(Path::new("blender"), Duration::from_secs(120)).expect("blender probe");
    assert_ne!(found.addons.len(), 0);
    assert!(found.operators.iter().any(|operator| operator.headless));
    // Blender's own add-ons must classify as built-in: the capability
    // filter drops every add-on whose license honkbox cannot read.
    let cycles = found
        .addons
        .iter()
        .find(|addon| addon.id == "cycles")
        .expect("the cycles add-on");
    assert_eq!(cycles.tier, AddonTier::BuiltIn);
    // The whole advertisement path on the real install.
    let config = crate::Config {
        blender_path: Some(PathBuf::from("blender")),
        comfyui_url: Some("http://127.0.0.1:1".to_string()),
        openscad_path: None,
        materialmaker_path: None,
        sbsrender_path: None,
        llama_server_url: None,
        tesseract_path: None,
        imagemagick_path: None,
        tessdata_dir: None,
        timeout: Duration::from_secs(120),
    };
    let (status, _) = crate::probe_blender(&config);
    let advertised: Vec<&str> = status
        .capabilities
        .iter()
        .map(crate::Capability::as_str)
        .collect();
    assert!(advertised.contains(&"addon:cycles"), "{advertised:?}");
    assert!(
        advertised.contains(&"op:uv.smart_project"),
        "{advertised:?}"
    );
}
