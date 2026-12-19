//! Unit coverage for the provider adapters (pure parsing + tmpdir
//! manifest resolution; no network, no process execution).

use super::*;
use honkbox_api_types::DownloadKind;

fn llama_request(spec: &str) -> DownloadRequest {
    DownloadRequest {
        hf_kind: None,
        repo: None,
        file: None,
        url: Some(spec.to_owned()),
        kind: DownloadKind::Llm,
        provider: Some(DownloadProvider::LlamaServer),
        revision: None,
        path: None,
        allow_patterns: Vec::new(),
        ignore_patterns: Vec::new(),
        destination_root: None,
        token_env: None,
        token: None,
        expected_sha256: None,
        dry_run: None,
        resume: None,
        profile: None,
    }
}

#[test]
fn hf_quant_spec_maps_to_a_pattern_plan() {
    let source = parse_llama_source("-hf ggml-org/gemma-3:Q4_K_M").expect("parses");
    assert_eq!(
        source,
        LlamaSource::HfQuant {
            repo: "ggml-org/gemma-3".to_owned(),
            quant: "Q4_K_M".to_owned(),
        }
    );
    let norm =
        normalize_llama_request(llama_request("-hf ggml-org/gemma-3:Q4_K_M")).expect("normalizes");
    assert_eq!(norm.provider, Some(DownloadProvider::Hf));
    assert_eq!(norm.repo.as_deref(), Some("ggml-org/gemma-3"));
    assert_eq!(norm.url, None);
    assert_eq!(norm.allow_patterns, vec!["*Q4_K_M.gguf"]);
    // Caller options ride along; source fields are replaced.
    assert_eq!(norm.kind, DownloadKind::Llm);
}

#[test]
fn hf_repo_file_pair_maps_to_the_single_file_plan() {
    let norm = normalize_llama_request(llama_request(
        "--hf-repo owner/model --hf-file models/Q4/gemma.gguf",
    ))
    .expect("normalizes");
    assert_eq!(norm.provider, Some(DownloadProvider::Hf));
    assert_eq!(norm.repo.as_deref(), Some("owner/model"));
    assert_eq!(norm.file.as_deref(), Some("models/Q4/gemma.gguf"));
    assert_eq!(norm.allow_patterns, [] as [std::string::String; 0]);
}

#[test]
fn model_url_maps_to_direct() {
    let norm = normalize_llama_request(llama_request("--model-url https://example.com/m.gguf"))
        .expect("normalizes");
    assert_eq!(norm.provider, Some(DownloadProvider::Direct));
    assert_eq!(norm.url.as_deref(), Some("https://example.com/m.gguf"));
    let short = normalize_llama_request(llama_request("-mu http://example.com/m.gguf"))
        .expect("short flag works");
    assert_eq!(short.provider, Some(DownloadProvider::Direct));
}

#[test]
fn hf_repo_file_pairs_in_both_orders() {
    for spec in [
        "--hf-repo owner/model --hf-file models/Q4/gemma.gguf",
        "--hf-file models/Q4/gemma.gguf --hf-repo owner/model",
    ] {
        let norm = normalize_llama_request(llama_request(spec)).expect("pair parses");
        assert_eq!(norm.provider, Some(DownloadProvider::Hf));
        assert_eq!(norm.repo.as_deref(), Some("owner/model"));
        assert_eq!(norm.file.as_deref(), Some("models/Q4/gemma.gguf"));
    }
}

#[test]
fn unpaired_repo_or_file_is_a_named_rejection() {
    for spec in [
        "--hf-repo owner/model",
        "--hf-file m.gguf",
        "--hf-repo owner/model --hf-file m.gguf -mu https://x/m.gguf",
        "--hf-repo owner/model --hf-file m.gguf -hf o/r:Q8",
        "--hf-repo no-slash --hf-file m.gguf",
        "--hf-repo owner/model --hf-file m.gguf --hf-repo owner/model",
    ] {
        let err = parse_llama_source(spec).expect_err("rejected");
        assert!(
            err.to_string().contains("invalid provider source spec"),
            "{spec}"
        );
    }
}

#[test]
fn unknown_flags_and_docker_are_named_rejections() {
    for bad in [
        "--n-gpu-layers 99",
        "-fa on",
        "-dr docker.io/model:latest",
        "--docker-repo owner/model",
    ] {
        let err = parse_llama_source(bad).expect_err("rejected");
        assert!(
            err.to_string().contains("invalid provider source spec"),
            "{bad}"
        );
    }
    // Partial pairs are rejected, not silently half-mapped.
    assert!(parse_llama_source("--hf-repo owner/model").is_err());
    assert!(parse_llama_source("--hf-file m.gguf").is_err());
    assert!(parse_llama_source("-hf").is_err());
    assert!(parse_llama_source("").is_err());
    assert!(parse_llama_source("-mu ftp://x/y").is_err());
}

#[test]
fn no_client_string_survives_as_a_command() {
    // Whatever the spec contains, normalization can only ever produce
    // repo/file/url/pattern plan fields — there is no argv-shaped output.
    let norm = normalize_llama_request(llama_request("-hf o/r:Q8")).expect("ok");
    assert_eq!(
        norm.allow_patterns,
        vec!["*Q8.gguf".to_owned()],
        "quant becomes a plan pattern, not a flag"
    );
}

fn write_manifest(
    dir: &Path,
    weight_rel: &str,
    bytes: &[u8],
    sha: Option<&str>,
    source_root: &str,
    mirror_env: &[&str],
) -> PathBuf {
    let weights_dir = dir.join(source_root).join(weight_rel);
    let parent = weights_dir.parent().expect("parent").to_path_buf();
    std::fs::create_dir_all(parent).expect("weights dir");
    std::fs::write(&weights_dir, bytes).expect("weight bytes");
    let digest = sha.map_or_else(|| sha256_of(&weights_dir).expect("digest"), str::to_owned);
    let mirrors: Vec<String> = mirror_env.iter().map(|s| (*s).to_owned()).collect();
    let manifest = format!(
        "{{\"source_root\":{source_root:?},\"weights\":[{{\"path\":{weight_rel:?},\"sha256\":{digest:?}}}],\"mirror_env\":{mirrors:?}}}"
    );
    let path = dir.join("comfy/manifest.json");
    std::fs::create_dir_all(path.parent().expect("manifest dir")).expect("manifest parent");
    std::fs::write(&path, manifest).expect("manifest bytes");
    path
}

#[test]
fn prestaged_manifest_resolves_locally() {
    let root = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("hb-adapters-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    // The manifest and its declared source_root both resolve under the
    // managed kind dir.
    let kind_dir = root.join("models/sd");
    write_manifest(
        &kind_dir,
        "diffusion_models/flux.safetensors",
        b"prestaged-bytes",
        None,
        "comfy/models",
        &["COMFY_MIRROR"],
    );
    let plan = resolve_prestaged(&kind_dir, "comfy/manifest.json").expect("resolves");
    assert_eq!(plan.comps.len(), 1);
    assert_eq!(plan.comps[0].rel_path, "diffusion_models/flux.safetensors");
    assert!(
        plan.comps[0]
            .expected_sha256
            .as_deref()
            .is_some_and(|d| d.len() == 64)
    );
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn prestaged_missing_weight_is_a_refusal_not_a_fetch() {
    let root = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("hb-adapters-miss-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let kind_dir = root.join("models/sd");
    let manifest = kind_dir.join("comfy/manifest.json");
    std::fs::create_dir_all(manifest.parent().expect("dir")).expect("dir");
    std::fs::write(
        &manifest,
        "{\"source_root\":\"comfy/models\",\"weights\":[{\"path\":\"gone.safetensors\"}]}",
    )
    .expect("manifest");
    let err =
        resolve_prestaged(&kind_dir, "comfy/manifest.json").expect_err("missing weight refused");
    assert!(err.to_string().contains("pre-staged weight missing"));
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn prestaged_digest_mismatch_and_bad_mirror_are_refused() {
    let root = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("hb-adapters-sha-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let kind_dir = root.join("models/sd");
    write_manifest(
        &kind_dir,
        "clip/t5.safetensors",
        b"actual-bytes",
        Some(&"a".repeat(64)),
        "comfy/models",
        &["bad-mirror-name"],
    );
    // The mirror-env NAME check runs before the weight walk.
    let err = resolve_prestaged(&kind_dir, "comfy/manifest.json").expect_err("bad mirror refused");
    assert!(err.to_string().contains("is not an env var NAME"));
    // With a valid NAME-shaped mirror the manifest still fails on the
    // digest — proving both checks run independently.
    write_manifest(
        &kind_dir,
        "clip/t5.safetensors",
        b"actual-bytes",
        Some(&"a".repeat(64)),
        "comfy/models",
        &["COMFY_MIRROR"],
    );
    let err =
        resolve_prestaged(&kind_dir, "comfy/manifest.json").expect_err("digest mismatch refused");
    assert!(err.to_string().contains("digest mismatch"));
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn tree_filter_maps_confined_local_paths() {
    let siblings = vec![
        ("config.json".to_owned(), Some(8u64), Some("c".repeat(64))),
        (
            "weights/model.gguf".to_owned(),
            Some(9),
            Some("d".repeat(64)),
        ),
    ];
    let tree =
        filter_tree(siblings, &["*.json".to_owned(), "*.gguf".to_owned()], &[]).expect("filters");
    assert_eq!(tree.len(), 2);
    assert_eq!(tree[0].rel_path, "config.json");
    // An escaping repo path is a named refusal, never a mapped path.
    let escape = filter_tree(vec![("../escape.gguf".to_owned(), None, None)], &[], &[])
        .expect_err("escaping repo path refused");
    assert!(escape.to_string().contains("escapes"));
    let empty = filter_tree(
        vec![("readme.md".to_owned(), None, None)],
        &["*.gguf".to_owned()],
        &[],
    )
    .expect_err("nothing matches");
    assert!(empty.to_string().contains("no repo file matches"));
    // `?` matches exactly one char; `*` crosses separators.
    assert!(glob_match("*.gguf", "a/b/c.gguf"));
    assert!(glob_match("model-?.gguf", "model-A.gguf"));
    assert!(!glob_match("model-?.gguf", "model-AA.gguf"));
}

#[test]
fn polyhaven_leaf_picks_key_then_basename_including_bundles() {
    let files: serde_json::Value = serde_json::json!({
        "gltf": { "1k": {
            "chair.gltf": { "url": "https://cdn.example/chair.gltf", "size": 42, "md5": "deadbeef" },
            "chair.bin": { "url": "https://cdn.example/chair.bin", "size": 7 }
        }},
        "blend": { "chair.blend": {
            "url": "https://cdn.example/chair.blend", "size": 99,
            "include": { "textures": { "wood.jpg": { "url": "https://cdn.example/wood.jpg", "size": 3 } } }
        }}
    });
    assert_eq!(
        polyhaven_leaf(&files, "chair.gltf"),
        Some(("https://cdn.example/chair.gltf".to_owned(), Some(42)))
    );
    // Bundle `include` members are leaves too.
    assert_eq!(
        polyhaven_leaf(&files, "wood.jpg"),
        Some(("https://cdn.example/wood.jpg".to_owned(), Some(3)))
    );
    // Basename fallback when the leaf key differs from the file name.
    let renamed: serde_json::Value = serde_json::json!({
        "hdri": { "1k": { "sky": { "url": "https://cdn.example/sky.hdr", "size": 5 } } }
    });
    assert_eq!(
        polyhaven_leaf(&renamed, "sky.hdr"),
        Some(("https://cdn.example/sky.hdr".to_owned(), Some(5)))
    );
    assert_eq!(polyhaven_leaf(&files, "absent.png"), None);
    assert!(validate_polyhaven_asset("ArmChair_01").is_ok());
    assert!(validate_polyhaven_asset("has space").is_err());
    assert!(validate_polyhaven_asset("a/b").is_err());
    assert!(validate_polyhaven_asset("").is_err());
}
#[test]
fn lfs_digest_and_size_extract_from_siblings() {
    let sibling = serde_json::json!({
        "rfilename": "m.gguf",
        "size": 10,
        "lfs": {"sha256": "a".repeat(64), "size": 99}
    });
    let want_sha = "a".repeat(64);
    assert_eq!(hf_lfs_digest(&sibling).as_deref(), Some(want_sha.as_str()));
    assert_eq!(hf_sibling_size(&sibling), Some(10));
    // Some repos publish only the git-lfs object id (also a sha256).
    let oid_only = serde_json::json!({
        "rfilename": "o.gguf",
        "lfs": {"oid": "b".repeat(64), "size": 7}
    });
    let want_oid = "b".repeat(64);
    assert_eq!(hf_lfs_digest(&oid_only).as_deref(), Some(want_oid.as_str()));
    assert_eq!(hf_sibling_size(&oid_only), Some(7));
    // `sha256` wins when both spellings are present.
    let both = serde_json::json!({"lfs": {"sha256": "c".repeat(64), "oid": "d".repeat(64)}});
    let want_both = "c".repeat(64);
    assert_eq!(hf_lfs_digest(&both).as_deref(), Some(want_both.as_str()));
    let plain = serde_json::json!({"rfilename": "c.json"});
    assert_eq!(hf_lfs_digest(&plain), None);
    assert_eq!(hf_sibling_size(&plain), None);
}

#[test]
fn github_asset_digest_extracts_only_sha256_hex() {
    let hex = "a".repeat(64);
    let asset = serde_json::json!({"name": "m.gguf", "digest": format!("sha256:{hex}")});
    assert_eq!(github_asset_digest(&asset).as_deref(), Some(hex.as_str()));
    // Older assets publish no digest; other algorithms / malformed hex
    // never pass as sha256.
    let absent = serde_json::json!({"name": "m.gguf"});
    assert_eq!(github_asset_digest(&absent), None);
    let md5 = serde_json::json!({"digest": "md5:5d41402abc4b2a76b9719d911017c592"});
    assert_eq!(github_asset_digest(&md5), None);
    let short = serde_json::json!({"digest": "sha256:abc"});
    assert_eq!(github_asset_digest(&short), None);
    let upper = serde_json::json!({"digest": format!("sha256:{}", "A".repeat(64))});
    assert_eq!(github_asset_digest(&upper), None);
}

#[test]
fn modelscope_digest_and_size_extract_from_listing_entry() {
    let hex = "b".repeat(64);
    let entry =
        serde_json::json!({"Path": "model.gguf", "Sha256": hex, "Size": 4096, "IsLFS": true});
    assert_eq!(
        modelscope_file_digest(&entry).as_deref(),
        Some(hex.as_str())
    );
    assert_eq!(modelscope_file_size(&entry), Some(4096));
    // Uppercase hex is normalized (listing casing is not contractual).
    let upper = serde_json::json!({"Sha256": "B".repeat(64)});
    assert_eq!(
        modelscope_file_digest(&upper).as_deref(),
        Some(hex.as_str())
    );
    // Absent / malformed never pass as sha256.
    assert_eq!(modelscope_file_digest(&serde_json::json!({})), None);
    assert_eq!(
        modelscope_file_digest(&serde_json::json!({"Sha256": "abc"})),
        None
    );
    assert_eq!(modelscope_file_size(&serde_json::json!({})), None);
}

#[test]
fn zenodo_file_entry_extracts_link_and_size_never_md5() {
    let record = serde_json::json!({
        "id": 1_234_567,
        "files": [
            {"key": "model.gguf", "size": 4096, "checksum": "md5:5d41402abc4b2a76b9719d911017c592", "links": {"self": "https://zenodo.org/api/records/1234567/files/model.gguf/content"}},
            {"key": "sizeless.bin", "checksum": "md5:5d41402abc4b2a76b9719d911017c592", "links": {"self": "https://zenodo.org/api/records/1234567/files/sizeless.bin/content"}}
        ]
    });
    assert_eq!(
        zenodo_file_entry(&record, "model.gguf"),
        Some((
            "https://zenodo.org/api/records/1234567/files/model.gguf/content".to_owned(),
            4096
        ))
    );
    // Unknown key and sizeless entries never yield a fetch plan: the
    // md5 checksum is deliberately not a digest this code enforces.
    assert_eq!(zenodo_file_entry(&record, "nope.gguf"), None);
    assert_eq!(zenodo_file_entry(&record, "sizeless.bin"), None);
    assert_eq!(
        zenodo_file_entry(&serde_json::json!({}), "model.gguf"),
        None
    );
}

#[test]
fn ambientcg_zip_download_extracts_url_and_size() {
    let listing = serde_json::json!({
        "foundAssets": [{
            "id": "Facade021A",
            "downloadFolders": {"default": {"downloadFiletypeCategories": {
                "zip": {"downloads": [
                    {"fileName": "Facade021A_4K.zip", "fullDownloadPath": "https://ambientcg.com/get?file=Facade021A_4K.zip", "size": 4096},
                    {"fileName": "Facade021A_2K.zip", "fullDownloadPath": "https://ambientcg.com/get?file=Facade021A_2K.zip", "size": "2048"}
                ]}
            }}}
        }]
    });
    assert_eq!(
        ambientcg_zip_download(&listing, "Facade021A", "Facade021A_4K.zip"),
        Some((
            "https://ambientcg.com/get?file=Facade021A_4K.zip".to_owned(),
            4096
        ))
    );
    // Numeric-string sizes parse; unknown files and a listing naming
    // a different asset never yield a fetch plan.
    assert_eq!(
        ambientcg_zip_download(&listing, "Facade021A", "Facade021A_2K.zip"),
        Some((
            "https://ambientcg.com/get?file=Facade021A_2K.zip".to_owned(),
            2048
        ))
    );
    assert_eq!(
        ambientcg_zip_download(&listing, "Facade021A", "nope.zip"),
        None
    );
    assert_eq!(
        ambientcg_zip_download(&listing, "Metal001", "Facade021A_4K.zip"),
        None
    );
    assert_eq!(
        ambientcg_zip_download(&serde_json::json!({}), "Facade021A", "Facade021A_4K.zip"),
        None
    );
}
