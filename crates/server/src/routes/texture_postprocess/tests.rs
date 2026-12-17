use super::*;
use salvo::http::ResBody;

#[tokio::test]
async fn unavailable_toolchain_is_a_named_501() {
    // The probe is a frozen LazyLock and this host may have the real
    // binaries, so the unavailable state is injected at the gate — the
    // exact branch the handler takes when capability().available is
    // false — instead of racing a process-global env override.
    assert!(gate(true).is_none());
    let response = gate(false).expect("an unavailable toolchain must be gated");
    assert_eq!(response.status_code, Some(StatusCode::NOT_IMPLEMENTED));
    let bytes = match response.body {
        ResBody::Once(bytes) => bytes.to_vec(),
        _ => Vec::new(),
    };
    let body: serde_json::Value = serde_json::from_slice(&bytes).expect("JSON error body");
    assert_eq!(body["error"]["code"], "texture_postprocess_unavailable");
}

#[test]
fn published_manifest_never_carries_host_paths() {
    use honkbox_external_tools::{OrmPack, OutputMap};

    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-redact-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("bundle dir");
    let albedo = dir.join("albedo.tx");
    let manifest = PostprocessManifest {
        manifest: 1,
        oiiotool_version: "2.5".to_owned(),
        maketx_version: "7.1".to_owned(),
        job: PostprocessJob {
            name: "set".to_owned(),
            maps: Vec::new(),
            output_dir: dir.clone(),
            tile_size: 256,
        },
        commands: vec![vec![
            "/usr/bin/oiiotool".to_owned(),
            albedo.to_string_lossy().into_owned(),
        ]],
        maps: vec![OutputMap {
            role: MapRole::Albedo,
            path: albedo,
            sha256: "hash".to_owned(),
            width: 8,
            height: 8,
            colorspace: ColorSpace::Srgb,
            mip_levels: 4,
            bytes: 1,
        }],
        orm_pack: Some(OrmPack {
            path: dir.join("orm.tx"),
            packed_png: dir.join("orm.png"),
            sha256: "hash".to_owned(),
            width: 8,
            height: 8,
            mip_levels: 4,
            bytes: 1,
            sources: [MapRole::Ao, MapRole::Rough, MapRole::Metal],
        }),
        warnings: Vec::new(),
        missing_required_maps: Vec::new(),
        bit_depth_unvalidated: Vec::new(),
        sidecars: Vec::new(),
    };

    let (value, _) = publish_bundle(&dir, &manifest).expect("published manifest");
    let host = dir.to_string_lossy();
    assert!(!value.to_string().contains(host.as_ref()), "{value}");
    assert_eq!(value["maps"][0]["path"], "albedo.tx");
    assert_eq!(value["orm_pack"]["path"], "orm.tx");
    assert_eq!(value["orm_pack"]["packed_png"], "orm.png");
    std::fs::remove_dir_all(&dir).ok();
}
