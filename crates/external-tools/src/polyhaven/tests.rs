use super::*;

fn dir(tag: &str) -> PathBuf {
    let path = crate::scratch_dir(&format!("polyhaven-{tag}")).expect("scratch");
    let _ = std::fs::remove_dir_all(&path);
    std::fs::create_dir_all(&path).expect("create");
    path
}

#[cfg(unix)]
fn fake_curl(tag: &str, body: &[u8]) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let root = dir(tag);
    let bin = root.join("curl");
    let numbers = body.iter().map(u8::to_string).collect::<Vec<_>>().join(",");
    std::fs::write(
        &bin,
        format!(
            "#!/usr/bin/env python3\nimport sys\nfrom pathlib import Path\na=sys.argv[1:]\nif '--version' in a:\n  print('curl 8.9.1')\nelse:\n  Path(a[a.index('--output')+1]).write_bytes(bytes([{numbers}]))\n"
        ),
    )
    .expect("fake curl");
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    bin
}

fn entry(sha: String) -> SeedEntry {
    SeedEntry {
        id: "brick_wall_01".to_owned(),
        kind: SeedKind::Texture,
        url: "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/brick_wall_01/brick_wall_01_diff_1k.jpg"
            .to_owned(),
        sha256: sha,
    }
}

fn fetch(tag: &str, curl: PathBuf, sha: String) -> SeedFetch {
    SeedFetch {
        entry: entry(sha),
        assets_dir: dir(tag),
        curl,
    }
}

#[test]
fn unsafe_or_malformed_entries_are_rejected_before_a_process() {
    let mut value = entry("0".repeat(64));
    value.url = "http://evil.example/payload.bin".to_owned();
    assert!(matches!(check_entry(&value), Err(SeedError::Seed(_))));
    value.url = "https://evil.example/payload.bin".to_owned();
    assert!(matches!(check_entry(&value), Err(SeedError::Seed(_))));
    value = entry("0".repeat(64));
    value.id = "../escape".to_owned();
    assert!(matches!(check_entry(&value), Err(SeedError::Seed(_))));
    value = entry("not-a-digest".to_owned());
    assert!(matches!(check_entry(&value), Err(SeedError::Seed(_))));
}
#[cfg(unix)]
#[test]
fn a_verified_seed_is_promoted_with_source_and_license() {
    let bytes = b"cc0 texture bytes";
    let curl = fake_curl("ok", bytes);
    let request = fetch("ok", curl, crate::recipe::sha256_hex(bytes));
    let manifest = fetch_request(&request).expect("verified seed");
    assert_eq!(manifest["schema"], SEED_SCHEMA);
    assert_eq!(manifest["source"]["license"], ASSET_LICENSE);
    assert_eq!(manifest["artifact"]["bytes"], bytes.len());
    let target = request.assets_dir.join("textures/brick_wall_01.jpg");
    assert!(target.is_file());
    assert!(
        request
            .assets_dir
            .join("textures/brick_wall_01.seed.json")
            .is_file()
    );
}

#[cfg(unix)]
#[test]
fn a_digest_mismatch_leaves_no_partial_artifact() {
    let curl = fake_curl("bad", b"wrong bytes");
    let request = fetch("bad", curl, "0".repeat(64));
    assert!(matches!(fetch_request(&request), Err(SeedError::Digest(_))));
    assert!(
        !request
            .assets_dir
            .join("textures/brick_wall_01.jpg")
            .exists()
    );
    assert!(
        !request
            .assets_dir
            .join("textures/brick_wall_01.jpg.part")
            .exists()
    );
}

#[test]
fn an_absent_curl_is_named() {
    let request = fetch(
        "absent",
        PathBuf::from("curl-does-not-exist"),
        "0".repeat(64),
    );
    let error = fetch_request(&request).expect_err("missing tool");
    assert!(matches!(error, SeedError::Unavailable(_)), "{error}");
    assert!(error.to_string().contains("curl-does-not-exist"), "{error}");
}

#[cfg(unix)]
#[test]
fn an_over_cap_seed_is_rejected_without_promotion_or_manifest() {
    let bytes = b"seventeen bytes!!";
    let curl = fake_curl("overcap", bytes);
    let request = fetch("overcap", curl, crate::recipe::sha256_hex(bytes));
    let result = super::fetch_with_cap(&request, &AtomicBool::new(false), 16);
    match &result {
        Err(SeedError::Digest(id)) => assert_eq!(id, &request.entry.id),
        other => panic!("expected digest rejection, got {other:?}"),
    }
    let dir = request.assets_dir.join("textures");
    assert!(!dir.join("brick_wall_01.jpg").exists());
    assert!(!dir.join("brick_wall_01.jpg.part").exists());
    assert!(!dir.join("brick_wall_01.seed.json").exists());
}

fn fetch_request(request: &SeedFetch) -> Result<serde_json::Value, SeedError> {
    super::fetch(request, &AtomicBool::new(false))
}

#[test]
#[ignore = "opt-in network fetch; requires HONKBOX_SEED_URL and HONKBOX_SEED_SHA256"]
fn live_polyhaven_seed() {
    let curl = PathBuf::from("curl");
    let mut request = fetch(
        "live",
        curl,
        std::env::var("HONKBOX_SEED_SHA256").expect("sha"),
    );
    request.entry.url = std::env::var("HONKBOX_SEED_URL").expect("url");
    let manifest = fetch_request(&request).expect("live seed");
    assert_eq!(manifest["source"]["license"], ASSET_LICENSE);
}
