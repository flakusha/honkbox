use super::*;

#[test]
fn manifest_names_are_plain_files_with_known_types() {
    let too_long = "x".repeat(129);
    for bad in [
        "../outside",
        "a/b",
        "a\\b",
        "/etc/passwd",
        "C:\\x",
        "a|b", // `|` is the HMAC field delimiter
        "",
        too_long.as_str(),
    ] {
        assert!(
            validate_content_name(bad).is_err(),
            "{bad:?} must be rejected"
        );
    }
    for good in ["manifest.json", "custom.glb", "bake_01.webp", "map.png"] {
        validate_content_name(good).expect("a plain name is admitted");
    }
    assert_eq!(content_type_for_name("custom.glb"), "model/gltf-binary");
    assert_eq!(content_type_for_name("prop.stl"), "model/stl");
    assert_eq!(content_type_for_name("bake.webp"), "image/webp");
    assert_eq!(content_type_for_name("map.png"), "image/png");
    assert_eq!(content_type_for_name("result.ora"), "image/openraster");
    assert_eq!(content_type_for_name("manifest.json"), "application/json");
    assert_eq!(content_type_for_name("clip.webm"), "video/webm");
    assert_eq!(content_type_for_name("clip.mp4"), "video/mp4");
    assert_eq!(
        content_type_for_name("unknown.bin"),
        "application/octet-stream"
    );
}

/// A terminal ops bundle without a readable manifest is never published:
/// artifacts and the ZIP get one named 409, while status.json and the
/// manifest request keep their historical responses. A present manifest
/// leaves the success path unchanged.
#[test]
fn publication_incomplete_without_manifest_but_success_with_it() {
    let dir = honkbox_external_tools::scratch_dir("job-content-publication").expect("test dir");
    std::fs::write(dir.join("ops.json"), r#"{"outcome":"done"}"#).expect("terminal ops record");
    assert!(matches!(
        check_publication(&dir, Some("op_00.png")),
        Err(JobContentError::PublicationIncomplete)
    ));
    assert!(matches!(
        check_publication(&dir, None),
        Err(JobContentError::PublicationIncomplete)
    ));
    assert!(check_publication(&dir, Some("status.json")).is_ok());
    assert!(check_publication(&dir, Some("manifest.json")).is_ok());

    std::fs::write(
        dir.join("manifest.json"),
        r#"{"manifest":1,"artifacts":[{"name":"op_00.png"}]}"#,
    )
    .expect("manifest");
    std::fs::write(dir.join("op_00.png"), [0_u8; 4]).expect("artifact");
    assert!(check_publication(&dir, Some("op_00.png")).is_ok());
    assert!(check_publication(&dir, None).is_ok());
    let (path, mime, len) = resolve_content(&dir, "op_00.png").expect("manifest-listed artifact");
    assert_eq!(path, dir.join("op_00.png"));
    assert_eq!(mime, "image/png");
    assert_eq!(len, 4);
    assert!(build_zip(&dir).is_ok());

    // A symlinked manifest is still refused as a link, never followed.
    #[cfg(unix)]
    {
        std::fs::remove_file(dir.join("manifest.json")).expect("unlink manifest");
        std::os::unix::fs::symlink("/etc/passwd", dir.join("manifest.json"))
            .expect("symlink manifest");
        assert!(matches!(
            check_publication(&dir, Some("op_00.png")),
            Err(JobContentError::PublicationIncomplete)
        ));
        assert!(matches!(
            resolve_content(&dir, "manifest.json"),
            Err(JobContentError::NotFound)
        ));
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn scope_only_query_keeps_bearer_path() {
    // `scope` alone is not a signature: a bearer client forwarding it must
    // not be rejected as an invalid signed URL.
    let query = crate::routes::signed_urls::SignedQuery {
        scope: Some("read".to_owned()),
        ..crate::routes::signed_urls::SignedQuery::default()
    };
    assert!(check_signed("01J00000000000000000000000", "out.png", &query).is_ok());
}

/// A valid bearer plus a stray `scope` query param must not be forced down
/// the signed-URL path (which would answer a named `invalid_signed_url`).
#[test]
fn stray_scope_param_leaves_the_bearer_path_in_charge() {
    let query = signed_urls::SignedQuery {
        scope: Some("read".to_owned()),
        ..Default::default()
    };
    assert!(check_signed("01J00000000000000000000000", "out.png", &query).is_ok());
}

/// Legacy audio bundles minted as `job_<ulid>` resolve by their bare ULID;
/// a bare dir wins when both exist; neither existing yields the bare path.
#[test]
fn resolve_job_dir_prefers_bare_then_legacy_audio_dir() {
    let root = honkbox_external_tools::scratch_dir("job-content-legacy-dir").expect("test dir");
    let id = "01ARZ3NDEKTSV4RRFFQ69G5FAZ";
    assert_eq!(resolve_job_dir(&root, id), root.join("jobs").join(id));

    let legacy = root.join("jobs").join(format!("job_{id}"));
    std::fs::create_dir_all(&legacy).expect("legacy dir");
    assert_eq!(resolve_job_dir(&root, id), legacy);

    let bare = root.join("jobs").join(id);
    std::fs::create_dir_all(&bare).expect("bare dir");
    assert_eq!(resolve_job_dir(&root, id), bare);

    std::fs::remove_dir_all(&root).ok();
}
