use super::*;

#[test]
fn comfy_ext_table() {
    assert!(comfy_allowed("checkpoints", "safetensors"));
    assert!(comfy_allowed("loras", "ckpt"));
    assert!(comfy_allowed("checkpoints", "gguf"));
    assert!(comfy_allowed("diffusion_models", "gguf"));
    assert!(!comfy_allowed("loras", "gguf"));
    assert!(comfy_allowed("embeddings", "bin"));
    assert!(!comfy_allowed("checkpoints", "bin"));
    assert!(!comfy_allowed("vae", "gguf"));
    assert!(!comfy_allowed("vae", "json"));
}

#[test]
fn rel_posix_uses_slashes() {
    let rel = rel_posix(Path::new("/r"), Path::new("/r/a/b.safetensors"));
    assert_eq!(rel.as_deref(), Some("a/b.safetensors"));
}

#[test]
fn scan_tmp_tree() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-scan-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let llm = base.join("llm");
    let comfy = base.join("comfy");
    std::fs::create_dir_all(llm.join("org/model")).unwrap();
    std::fs::create_dir_all(comfy.join("checkpoints")).unwrap();
    std::fs::create_dir_all(comfy.join("loras")).unwrap();
    std::fs::write(llm.join("org/model/q.gguf"), b"x").unwrap();
    std::fs::write(llm.join("top.safetensors"), b"yy").unwrap();
    std::fs::create_dir_all(llm.join("blobs")).unwrap();
    std::fs::write(llm.join("blobs/abc123"), b"content-addressed, no ext").unwrap();
    std::fs::write(llm.join("skip.json"), b"{}").unwrap();
    std::fs::write(comfy.join("checkpoints/sdxl.safetensors"), b"zzz").unwrap();
    std::fs::write(comfy.join("loras/a.gguf"), b"no").unwrap();
    std::fs::write(comfy.join(".hidden.safetensors"), b"no").unwrap();
    let roots = ModelRoots {
        llm_dirs: vec![llm.clone(), base.join("missing-root")],
        comfyui_dirs: vec![comfy.clone()],
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    };
    let found = scan_roots(&roots);
    // Cleanup before asserting: no debris even when an assert fails.
    std::fs::remove_dir_all(&base).unwrap();
    let slugs: Vec<&str> = found.iter().map(|m| m.slug.as_str()).collect();
    assert_eq!(
        slugs,
        [
            "comfy:checkpoints/sdxl.safetensors",
            "llm:org/model/q.gguf",
            "llm:top.safetensors",
        ]
    );
    assert_eq!(found[0].category, "checkpoints");
    assert_eq!(found[1].category, "model");
    assert_eq!(found[2].category, "root");
    assert_eq!(found[0].bytes, 3);
}

/// Complete split-GGUF sets under an LLM root probe as one catalog entry with
/// one component per part; removing a part reverts the remainder to ungrouped
/// per-file entries (`TASK-split-gguf-group-merge`).
#[test]
fn catalog_groups_complete_split_gguf_sets() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-split-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let llm = base.join("llm");
    std::fs::create_dir_all(&llm).unwrap();
    let mut header = b"GGUF".to_vec();
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&2u64.to_le_bytes());
    header.extend_from_slice(&0u64.to_le_bytes());
    let names = [
        "family-7b-q4-00001-of-00003.gguf",
        "family-7b-q4-00002-of-00003.gguf",
        "family-7b-q4-00003-of-00003.gguf",
    ];
    for (n, name) in names.iter().enumerate() {
        std::fs::write(llm.join(name), &header[..header.len() - n]).unwrap();
    }
    let roots = ModelRoots {
        llm_dirs: vec![llm.clone()],
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    };
    let grouped = catalog(&roots);
    std::fs::remove_file(llm.join(names[1])).unwrap();
    let ungrouped = catalog(&roots);
    // Cleanup before asserting: no debris even when an assert fails.
    std::fs::remove_dir_all(&base).unwrap();

    assert_eq!(grouped.len(), 1);
    let entry = &grouped[0];
    assert_eq!(entry.slug, "llm:family-7b-q4-00001-of-00003.gguf");
    assert_eq!(usize::try_from(entry.bytes).unwrap(), header.len() * 3 - 3);
    assert_eq!(entry.components.len(), 3);
    let ModelFileMetadata::Gguf(meta) = entry.metadata.as_ref().expect("header probed") else {
        panic!("grouped entry must probe as GGUF");
    };
    assert_eq!(meta.tensor_count, 2);
    for (pos, component) in entry.components.iter().enumerate() {
        assert_eq!(usize::try_from(component.part_index).unwrap(), pos + 1);
        assert_eq!(component.part_total, 3);
        assert_eq!(component.slug, format!("llm:{}", names[pos]));
        assert!(component.path.ends_with(names[pos]));
    }

    assert_eq!(ungrouped.len(), 2);
    for entry in &ungrouped {
        assert!(
            entry.components.is_empty(),
            "{} must be ungrouped",
            entry.slug
        );
    }
    assert_eq!(ungrouped[0].slug, "llm:family-7b-q4-00001-of-00003.gguf");
    assert_eq!(ungrouped[1].slug, "llm:family-7b-q4-00003-of-00003.gguf");
}

#[test]
fn catalog_maps_kinds() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-catalog-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let llm = base.join("llm");
    let comfy = base.join("comfy");
    std::fs::create_dir_all(llm.join("qwen")).unwrap();
    std::fs::create_dir_all(comfy.join("checkpoints")).unwrap();
    std::fs::create_dir_all(comfy.join("controlnet")).unwrap();
    std::fs::create_dir_all(comfy.join("loras")).unwrap();
    std::fs::create_dir_all(comfy.join("embeddings")).unwrap();
    std::fs::create_dir_all(comfy.join("vae")).unwrap();
    std::fs::write(llm.join("qwen/q.gguf"), b"x").unwrap();
    std::fs::write(comfy.join("checkpoints/sd.safetensors"), b"yy").unwrap();
    std::fs::write(comfy.join("controlnet/c.safetensors"), b"cn").unwrap();
    std::fs::write(comfy.join("loras/a.ckpt"), b"z").unwrap();
    std::fs::write(comfy.join("embeddings/e.bin"), b"w").unwrap();
    std::fs::write(comfy.join("vae/v.safetensors"), b"v").unwrap();
    let entries = catalog(&ModelRoots {
        llm_dirs: vec![llm],
        comfyui_dirs: vec![comfy],
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    });
    // Cleanup before asserting: no debris even when an assert fails.
    std::fs::remove_dir_all(&base).unwrap();
    let kinds: Vec<(String, ModelKind)> =
        entries.iter().map(|e| (e.slug.clone(), e.kind)).collect();
    assert_eq!(
        kinds,
        [
            ("comfy:checkpoints/sd.safetensors".to_owned(), ModelKind::Sd),
            (
                "comfy:controlnet/c.safetensors".to_owned(),
                ModelKind::ControlNet
            ),
            ("comfy:embeddings/e.bin".to_owned(), ModelKind::Embedding),
            ("comfy:loras/a.ckpt".to_owned(), ModelKind::Lora),
            ("comfy:vae/v.safetensors".to_owned(), ModelKind::Vae),
            ("llm:qwen/q.gguf".to_owned(), ModelKind::Llm),
        ]
    );
}

#[test]
fn audio_roots_scan_slugs_and_kinds() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-audio-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let stt = base.join("stt");
    let tts = base.join("tts");
    std::fs::create_dir_all(stt.join("whisper")).unwrap();
    std::fs::create_dir_all(&tts).unwrap();
    std::fs::write(stt.join("whisper/ggml-base.bin"), b"x").unwrap();
    std::fs::write(stt.join("whisper-q5.gguf"), b"yy").unwrap();
    std::fs::write(stt.join("skip.onnx"), b"no").unwrap();
    std::fs::write(tts.join("kokoro.safetensors"), b"zzz").unwrap();
    std::fs::write(tts.join("piper.onnx"), b"w").unwrap();
    std::fs::write(tts.join("skip.bin"), b"no").unwrap();
    let entries = catalog(&ModelRoots {
        llm_dirs: Vec::new(),
        comfyui_dirs: Vec::new(),
        stt_dirs: vec![stt],
        tts_dirs: vec![tts],
        ocr_dirs: Vec::new(),
    });
    // Cleanup before asserting: no debris even when an assert fails.
    std::fs::remove_dir_all(&base).unwrap();
    let kinds: Vec<(String, ModelKind)> =
        entries.iter().map(|e| (e.slug.clone(), e.kind)).collect();
    assert_eq!(
        kinds,
        [
            ("stt:whisper-q5.gguf".to_owned(), ModelKind::Stt),
            ("stt:whisper/ggml-base.bin".to_owned(), ModelKind::Stt),
            ("tts:kokoro.safetensors".to_owned(), ModelKind::Tts),
            ("tts:piper.onnx".to_owned(), ModelKind::Tts),
        ]
    );
}

#[test]
fn anytts_kokoro_layout_scans_as_tts() {
    // any-tts 0.2 Kokoro layout: config.json + kokoro-v1_0.pth + voices/*.pt.
    // Only weight/voice extensions become entries; config.json is not a model file.
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-kokoro-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let tts = base.join("tts");
    std::fs::create_dir_all(tts.join("voices")).unwrap();
    std::fs::write(tts.join("config.json"), b"{}").unwrap();
    std::fs::write(tts.join("kokoro-v1_0.pth"), b"w").unwrap();
    std::fs::write(tts.join("voices/af_heart.pt"), b"v").unwrap();
    let entries = catalog(&ModelRoots {
        llm_dirs: Vec::new(),
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: vec![tts],
        ocr_dirs: Vec::new(),
    });
    std::fs::remove_dir_all(&base).unwrap();
    let kinds: Vec<(String, ModelKind)> =
        entries.iter().map(|e| (e.slug.clone(), e.kind)).collect();
    assert_eq!(
        kinds,
        [
            ("tts:kokoro-v1_0.pth".to_owned(), ModelKind::Tts),
            ("tts:voices/af_heart.pt".to_owned(), ModelKind::Tts),
        ]
    );
}

#[test]
fn multiple_comfy_roots_scan() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-comfy2-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let a = base.join("a");
    let b = base.join("b");
    std::fs::create_dir_all(a.join("checkpoints")).unwrap();
    std::fs::create_dir_all(b.join("loras")).unwrap();
    std::fs::write(a.join("checkpoints/x.safetensors"), b"1").unwrap();
    std::fs::write(b.join("loras/y.safetensors"), b"22").unwrap();
    let entries = catalog(&ModelRoots {
        llm_dirs: Vec::new(),
        comfyui_dirs: vec![a, b],
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    });
    std::fs::remove_dir_all(&base).unwrap();
    let slugs: Vec<&str> = entries.iter().map(|e| e.slug.as_str()).collect();
    assert_eq!(
        slugs,
        [
            "comfy:checkpoints/x.safetensors",
            "comfy:loras/y.safetensors"
        ]
    );
}

#[test]
fn mmproj_detection_and_sibling_lookup() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-mmproj-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let dir = base.join("qwen-vl");
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("model.gguf");
    std::fs::write(&model, b"m").unwrap();
    // No sibling yet.
    assert_eq!(sibling_mmproj(&model), None);
    // Not an mmproj file: wrong extension, wrong name.
    std::fs::write(dir.join("notes.txt"), b"n").unwrap();
    std::fs::write(dir.join("vision.gguf"), b"v").unwrap();
    assert_eq!(sibling_mmproj(&model), None);
    assert!(!is_mmproj_file(&dir.join("vision.gguf")));
    // The convention match: `mmproj` in the file name, `.gguf` ext.
    std::fs::write(dir.join("mmproj-model-f16.gguf"), b"p").unwrap();
    assert_eq!(
        sibling_mmproj(&model),
        Some(dir.join("mmproj-model-f16.gguf"))
    );
    // Detection is case-insensitive on the name (and pure — no disk IO).
    assert!(is_mmproj_file(Path::new("/any/MMProj-F16.GGUF")));
    assert!(!is_mmproj_file(Path::new("/any/model.gguf")));
    assert!(!is_mmproj_file(Path::new("/any/mmproj.txt")));
    // Case-insensitive match also associates (deterministic: sorted).
    std::fs::write(dir.join("MMProj-small.gguf"), b"q").unwrap();
    // Lexicographic order is byte-order: "MMProj-small.gguf" < "mmproj-model-f16.gguf".
    assert_eq!(sibling_mmproj(&model), Some(dir.join("MMProj-small.gguf")));
    // The projector itself never gets a sibling (no nesting).
    assert_eq!(sibling_mmproj(&dir.join("mmproj-model-f16.gguf")), None);
    // Missing dir / bare file name: quiet None.
    assert_eq!(
        sibling_mmproj(Path::new("/nonexistent/dir/model.gguf")),
        None
    );
    assert_eq!(sibling_mmproj(Path::new("model.gguf")), None);
    std::fs::remove_dir_all(&base).unwrap();
}

#[test]
fn nested_roots_are_scanned_per_kind() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-nested-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let models = base.join("models");
    let comfy = models.join("comfy");
    std::fs::create_dir_all(comfy.join("checkpoints")).unwrap();
    std::fs::write(models.join("top.safetensors"), b"m").unwrap();
    std::fs::write(comfy.join("checkpoints/sdxl.safetensors"), b"s").unwrap();
    let entries = catalog(&ModelRoots {
        llm_dirs: vec![models],
        comfyui_dirs: vec![comfy],
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    });
    std::fs::remove_dir_all(&base).unwrap();
    let kinds: Vec<(String, ModelKind)> =
        entries.iter().map(|e| (e.slug.clone(), e.kind)).collect();
    // The nested comfy root is scanned even though it lives under the llm
    // root; the comfy slug carries the comfy modality.
    assert!(
        kinds.contains(&(
            "comfy:checkpoints/sdxl.safetensors".to_owned(),
            ModelKind::Sd
        )),
        "{kinds:?}"
    );
    assert!(
        kinds.contains(&("llm:top.safetensors".to_owned(), ModelKind::Llm)),
        "{kinds:?}"
    );
}

#[cfg(unix)]
#[test]
fn symlink_cycle_in_one_root_is_guarded() {
    use std::os::unix::fs::symlink;

    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-cycle-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let root = base.join("cyc");
    let dir = root.join("dir");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("m.gguf"), b"x").unwrap();
    // `dir/loop` points back at the root: a symlink cycle.
    symlink(&root, dir.join("loop")).unwrap();
    let entries = catalog(&ModelRoots {
        llm_dirs: vec![root],
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    });
    std::fs::remove_dir_all(&base).unwrap();
    let slugs: Vec<&str> = entries.iter().map(|e| e.slug.as_str()).collect();
    // The cycle is cut, the real file is found exactly once.
    assert_eq!(slugs, ["llm:dir/m.gguf"]);
}

/// HF cache layout under an LLM root: `hub/models--<owner>--<name>/
/// snapshots/<sha>/model.gguf` keeps its slug but takes the decoded repo
/// id (`<owner>/<name>`) as category; cache-internal `blobs`/`refs` dirs
/// are skipped, ordinary layouts keep the parent-dir category.
#[test]
fn unknown_extension_gguf_magic_discovered_as_unknown_kind() {
    let root = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-unknown-ext-{}", std::process::id()));
    std::fs::create_dir_all(&root).expect("create root");
    let weights = crate::fixtures::landscape("qwen35", 2, 4096, 15, "Test");
    std::fs::write(root.join("weights.gguf.bak"), weights.bytes()).expect("write weights");
    std::fs::write(root.join("notes.txt"), b"not a weight file").expect("write notes");
    let entries = catalog(&ModelRoots {
        llm_dirs: vec![root.clone()],
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    });
    let found = entries
        .iter()
        .find(|e| e.slug == "llm:weights.gguf.bak")
        .expect("magic-sniffed entry listed");
    // Header truth survives the unknown extension, but kind stays honest:
    // a folder guess must never promote content-sniffed leftovers.
    assert_eq!(found.kind, ModelKind::Unknown);
    let Some(ModelFileMetadata::Gguf(meta)) = &found.metadata else {
        panic!("expected gguf metadata, got {:?}", found.metadata);
    };
    assert_eq!(
        found.metadata.as_ref().expect("gguf metadata").family_id(),
        Some("qwen35")
    );
    assert_eq!(meta.quant_label(), Some("Q4_K_M"));
    assert!(!entries.iter().any(|e| e.slug == "llm:notes.txt"));
    std::fs::remove_dir_all(&root).ok();
}

#[cfg(unix)]
#[test]
fn dangling_symlink_listed_as_unknown() {
    let root = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-dangling-{}", std::process::id()));
    std::fs::create_dir_all(&root).expect("create root");
    std::os::unix::fs::symlink("weights.gguf.missing", root.join("weights.gguf")).expect("symlink");
    let entries = catalog(&ModelRoots {
        llm_dirs: vec![root.clone()],
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    });
    let found = entries
        .iter()
        .find(|e| e.slug == "llm:weights.gguf")
        .expect("dangling symlink listed");
    assert_eq!(found.kind, ModelKind::Unknown);
    assert_eq!(found.bytes, 0);
    assert!(found.metadata.is_none());
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn corrupt_gguf_still_listed_with_folder_kind() {
    let root = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-corrupt-{}", std::process::id()));
    std::fs::create_dir_all(&root).expect("create root");
    std::fs::write(root.join("bad.gguf"), b"not gguf at all - truncated header")
        .expect("write corrupt");
    let entries = catalog(&ModelRoots {
        llm_dirs: vec![root.clone()],
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    });
    let found = entries
        .iter()
        .find(|e| e.slug == "llm:bad.gguf")
        .expect("corrupt listed");
    // Readable-but-corrupt keeps the folder kind (the narrow unreadable
    // rule only demotes files that cannot be opened at all); no metadata
    // is fabricated from the bad header.
    assert_eq!(found.kind, ModelKind::Llm);
    assert!(found.metadata.is_none());
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn hf_cache_layout_sets_repo_category() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-hf-cache-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let llm = base.join("llm");
    let repo = llm.join("hub/models--acme--tiny");
    std::fs::create_dir_all(repo.join("snapshots/deadbeef")).unwrap();
    std::fs::create_dir_all(repo.join("blobs")).unwrap();
    std::fs::write(repo.join("snapshots/deadbeef/model.gguf"), b"m").unwrap();
    // Cache internals never yield entries.
    std::fs::write(repo.join("blobs/blob.gguf"), b"b").unwrap();
    let entries = catalog(&ModelRoots {
        llm_dirs: vec![llm],
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    });
    // Cleanup before asserting: no debris even when an assert fails.
    std::fs::remove_dir_all(&base).unwrap();
    assert_eq!(entries.len(), 1, "{entries:?}");
    assert_eq!(
        entries[0].slug,
        "llm:hub/models--acme--tiny/snapshots/deadbeef/model.gguf"
    );
    assert_eq!(entries[0].category, "acme/tiny");
    assert_eq!(entries[0].kind, ModelKind::Llm);
    // The absolute path is untouched by the category override.
    assert!(
        entries[0].path.ends_with("model.gguf"),
        "{:?}",
        entries[0].path
    );
}

/// Non-HF LLM layouts keep the parent-dir category.
#[test]
fn ordinary_llm_layout_keeps_parent_category() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-hf-plain-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let llm = base.join("llm");
    std::fs::create_dir_all(llm.join("org/model")).unwrap();
    // A user dir named `blobs` is not a cache internal: it is kept.
    std::fs::create_dir_all(llm.join("blobs")).unwrap();
    std::fs::write(llm.join("org/model/q.gguf"), b"q").unwrap();
    std::fs::write(llm.join("blobs/keep.gguf"), b"k").unwrap();
    let entries = catalog(&ModelRoots {
        llm_dirs: vec![llm],
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    });
    std::fs::remove_dir_all(&base).unwrap();
    assert_eq!(entries.len(), 2, "{entries:?}");
    assert_eq!(entries[0].slug, "llm:blobs/keep.gguf");
    assert_eq!(entries[0].category, "blobs");
    assert_eq!(entries[1].slug, "llm:org/model/q.gguf");
    assert_eq!(entries[1].category, "model");
    assert_eq!(entries[1].kind, ModelKind::Llm);
}

/// The repo id decodes the first `--` to `/` (`Qwen--Qwen2.5-7B-Instruct`);
/// a name that contains `--` keeps it.
#[test]
fn hf_repo_category_decodes_repo_id() {
    assert_eq!(
        hf_repo_category("hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/sha/m.gguf").as_deref(),
        Some("Qwen/Qwen2.5-7B-Instruct")
    );
    assert_eq!(
        hf_repo_category("hub/models--owner--my--model/snapshots/sha/m.gguf").as_deref(),
        Some("owner/my--model")
    );
    // A repo dir without the `--` separator has no decoded id.
    assert_eq!(
        hf_repo_category("hub/models--noseparator/snapshots/sha/m.gguf"),
        None
    );
    // Not the HF layout: no category override.
    assert_eq!(hf_repo_category("org/model/q.gguf"), None);
    assert_eq!(hf_repo_category("hub/models--acme--tiny/x.gguf"), None);
}

/// OCR roots yield `ocr:` slugs and `ModelKind::Ocr`, with the same
/// `.rten`/`.onnx` extension gate as the other model roots.
#[test]
fn ocr_roots_scan_slugs_and_kinds() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-ocr-scan-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let ocr = base.join("ocr");
    std::fs::create_dir_all(ocr.join("en")).unwrap();
    std::fs::write(ocr.join("text-detection.rten"), b"det").unwrap();
    std::fs::write(ocr.join("en/text-rec.onnx"), b"rec").unwrap();
    std::fs::write(ocr.join("skip.safetensors"), b"no").unwrap();
    let entries = catalog(&ModelRoots {
        llm_dirs: Vec::new(),
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: vec![ocr],
    });
    std::fs::remove_dir_all(&base).unwrap();
    let kinds: Vec<(String, ModelKind)> =
        entries.iter().map(|e| (e.slug.clone(), e.kind)).collect();
    assert_eq!(
        kinds,
        [
            ("ocr:en/text-rec.onnx".to_owned(), ModelKind::Ocr),
            ("ocr:text-detection.rten".to_owned(), ModelKind::Ocr),
        ]
    );
}

/// Minimal synthetic safetensors writer: 8-byte LE header length + JSON
/// header only (the probe never reads tensor data). Shape strings are
/// preformatted (`"320, 64`); names are synthetic arch signals, never
/// real checkpoint file names.
fn st_bytes(tensors: &[(&str, &str)]) -> Vec<u8> {
    let entries: Vec<String> = tensors
        .iter()
        .map(|(name, shape)| {
            format!(
                "{name:?}: {{\"dtype\": \"F32\", \"shape\": [{shape}], \"data_offsets\": [0, 4]}}"
            )
        })
        .collect();
    let header = format!("{{{}}}", entries.join(","));
    let mut out = u64::try_from(header.len()).unwrap().to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out
}

/// Minimal synthetic GGUF prologue with the given string KVs (covers
/// `general.architecture` / `general.type`).
fn gguf_bytes(kvs: &[(&str, &str)]) -> Vec<u8> {
    fn push_str(out: &mut Vec<u8>, value: &str) {
        out.extend_from_slice(&u64::try_from(value.len()).unwrap().to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes());
    out.extend_from_slice(&u64::try_from(kvs.len()).unwrap().to_le_bytes());
    for (key, value) in kvs {
        push_str(&mut out, key);
        out.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut out, value);
    }
    out
}

/// Content cascades beat the folder: synthetic headers classify by
/// tensor names even when the directory says otherwise.
#[allow(clippy::too_many_lines)] // one flat fixture table: one line per slot under test
#[test]
fn tensor_cascade_beats_folder() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-cascade-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let comfy = base.join("comfy");
    let sd = st_bytes(&[("model.diffusion_model.input_blocks.0.0.weight", "320, 320")]);
    let lora = st_bytes(&[(
        "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q.lora_down.weight",
        "320, 64",
    )]);
    let control = st_bytes(&[
        ("control_model.input_blocks.0.0.weight", "320, 320"),
        ("input_hint_block.0.weight", "16, 16"),
    ]);
    let control_lora = st_bytes(&[
        (
            "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q.lora_up.weight",
            "64, 320",
        ),
        ("control_model.input_blocks.1.0.weight", "320, 320"),
    ]);
    let vae = st_bytes(&[("decoder.conv_in.weight", "128, 128")]);
    let tae = st_bytes(&[("taesd_decoder.0.weight", "64, 3")]);
    let esr = st_bytes(&[
        ("conv_first.weight", "64, 3"),
        ("body.0.weight", "64, 64"),
        ("conv_last.weight", "3, 64"),
    ]);
    let clip = st_bytes(&[
        ("text_model.embeddings.token_embedding.weight", "49408, 768"),
        (
            "text_model.encoder.layers.0.self_attn.q_proj.weight",
            "768, 768",
        ),
    ]);
    let t5 = st_bytes(&[
        ("shared.weight", "32128, 555"),
        ("encoder.block.0.layer.0.SelfAttention.q.weight", "555, 555"),
    ]);
    let flux = st_bytes(&[("double_blocks.0.weight", "3072, 3072")]);
    let ip = st_bytes(&[
        ("ip_adapter.0.weight", "768, 768"),
        ("image_proj.0.weight", "768, 1280"),
    ]);
    let files: &[(&str, &[u8])] = &[
        ("checkpoints/sd.safetensors", &sd),
        ("checkpoints/eagle.safetensors", &sd),
        ("checkpoints/misplaced-lora.safetensors", &lora),
        ("loras/eagle.safetensors", &lora),
        ("loras/l.safetensors", &lora),
        ("controlnet/cn.safetensors", &control),
        ("controlnet/cl.safetensors", &control_lora),
        ("vae/v.safetensors", &vae),
        ("vae/t.safetensors", &tae),
        ("upscale_models/u.safetensors", &esr),
        ("text_encoders/clip.safetensors", &clip),
        ("text_encoders/t5.safetensors", &t5),
        ("diffusion_models/flux.safetensors", &flux),
        ("ipadapter/p.safetensors", &ip),
        ("root/r.safetensors", &sd),
    ];
    for (rel, bytes) in files {
        let path = comfy.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, bytes).unwrap();
    }
    let entries = catalog(&ModelRoots {
        llm_dirs: Vec::new(),
        comfyui_dirs: vec![comfy],
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    });
    // Cleanup before asserting: no debris even when an assert fails.
    std::fs::remove_dir_all(&base).unwrap();
    let kinds: std::collections::HashMap<&str, ModelKind> =
        entries.iter().map(|e| (e.slug.as_str(), e.kind)).collect();
    let expected: &[(&str, ModelKind)] = &[
        ("comfy:checkpoints/sd.safetensors", ModelKind::Sd),
        // Tensor evidence beats a draft-looking file name.
        ("comfy:checkpoints/eagle.safetensors", ModelKind::Sd),
        // Header beats folder: a LoRA in `checkpoints/` is still a LoRA.
        (
            "comfy:checkpoints/misplaced-lora.safetensors",
            ModelKind::Lora,
        ),
        ("comfy:loras/eagle.safetensors", ModelKind::Lora),
        ("comfy:loras/l.safetensors", ModelKind::Lora),
        ("comfy:controlnet/cn.safetensors", ModelKind::ControlNet),
        ("comfy:controlnet/cl.safetensors", ModelKind::ControlLora),
        ("comfy:vae/v.safetensors", ModelKind::Vae),
        ("comfy:vae/t.safetensors", ModelKind::Tae),
        ("comfy:upscale_models/u.safetensors", ModelKind::Upscaler),
        (
            "comfy:text_encoders/clip.safetensors",
            ModelKind::TextEncoder,
        ),
        ("comfy:text_encoders/t5.safetensors", ModelKind::TextEncoder),
        ("comfy:diffusion_models/flux.safetensors", ModelKind::Sd),
        ("comfy:ipadapter/p.safetensors", ModelKind::IpAdapter),
        // SD-positive in an unknown slot.
        ("comfy:root/r.safetensors", ModelKind::Sd),
    ];
    assert_eq!(kinds.len(), expected.len(), "{kinds:?}");
    for (slug, kind) in expected {
        assert_eq!(kinds[*slug], *kind, "{slug}");
    }
}

/// The folder fallback saves unprobed headers, and unrecognized slots
/// are `Unknown` instead of misfiled `Sd`. Every fixture is garbage
/// bytes: no header, no cascade.
#[test]
fn folder_fallback_and_unknown() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-fallback-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let comfy = base.join("comfy");
    let files: &[(&str, &[u8])] = &[
        ("checkpoints/garbage.safetensors", b"nope"),
        ("checkpoints/stray.ckpt", b"nope"),
        ("loras/g.safetensors", b"nope"),
        ("controlnet/g.safetensors", b"nope"),
        ("vae_approx/a.safetensors", b"nope"),
        ("upscale_models/g.safetensors", b"nope"),
        ("clip/c.ckpt", b"nope"),
        ("unet/x.safetensors", b"nope"),
        ("embeddings/e.bin", b"nope"),
        ("root/u.safetensors", b"nope"),
        // `attempt` merely contains the `mtp` letters: token match says
        // this is not a draft model.
        ("root/attempt.safetensors", b"nope"),
    ];
    for (rel, bytes) in files {
        let path = comfy.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, bytes).unwrap();
    }
    let entries = catalog(&ModelRoots {
        llm_dirs: Vec::new(),
        comfyui_dirs: vec![comfy],
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    });
    // Cleanup before asserting: no debris even when an assert fails.
    std::fs::remove_dir_all(&base).unwrap();
    let kinds: std::collections::HashMap<&str, ModelKind> =
        entries.iter().map(|e| (e.slug.as_str(), e.kind)).collect();
    assert_eq!(kinds.len(), 11, "{kinds:?}");
    assert_eq!(
        kinds["comfy:checkpoints/garbage.safetensors"],
        ModelKind::Sd
    );
    assert_eq!(kinds["comfy:checkpoints/stray.ckpt"], ModelKind::Sd);
    assert_eq!(kinds["comfy:loras/g.safetensors"], ModelKind::Lora);
    assert_eq!(
        kinds["comfy:controlnet/g.safetensors"],
        ModelKind::ControlNet
    );
    assert_eq!(kinds["comfy:vae_approx/a.safetensors"], ModelKind::Tae);
    assert_eq!(
        kinds["comfy:upscale_models/g.safetensors"],
        ModelKind::Upscaler
    );
    assert_eq!(kinds["comfy:clip/c.ckpt"], ModelKind::TextEncoder);
    assert_eq!(kinds["comfy:unet/x.safetensors"], ModelKind::Sd);
    assert_eq!(kinds["comfy:embeddings/e.bin"], ModelKind::Embedding);
    assert_eq!(kinds["comfy:root/u.safetensors"], ModelKind::Unknown);
    assert_eq!(kinds["comfy:root/attempt.safetensors"], ModelKind::Unknown);
}

/// A readable header without a recognized tensor signature is `Unknown`,
/// not proof of the folder's usual kind. Unreadable/non-safetensors files
/// still use the folder fallback tested above.
#[test]
fn probed_unknown_headers_do_not_inherit_folder_kind() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-unknown-header-test-{}",
            std::process::id()
        ));
    let _ = std::fs::remove_dir_all(&base);
    let comfy = base.join("comfy");
    let unknown = st_bytes(&[("mystery.weight", "1")]);
    for rel in [
        "checkpoints/mystery.safetensors",
        "upscale_models/mystery.safetensors",
    ] {
        let path = comfy.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, &unknown).unwrap();
    }
    let entries = catalog(&ModelRoots {
        llm_dirs: Vec::new(),
        comfyui_dirs: vec![comfy],
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    });
    let _ = std::fs::remove_dir_all(&base);
    assert_eq!(entries.len(), 2, "{entries:?}");
    assert!(
        entries.iter().all(|entry| entry.kind == ModelKind::Unknown),
        "{entries:?}"
    );
}

/// Draft heuristics are LLM-only; dedicated speech/OCR roots keep their
/// modality even when a file name happens to contain a draft token.
#[test]
fn draft_file_name_does_not_override_dedicated_roots() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-draft-roots-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let files = [
        ("stt", "eagle.gguf"),
        ("tts", "eagle.safetensors"),
        ("ocr", "eagle.onnx"),
    ];
    for (root, file) in files {
        let path = base.join(root).join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"fixture").unwrap();
    }
    let entries = catalog(&ModelRoots {
        llm_dirs: Vec::new(),
        comfyui_dirs: Vec::new(),
        stt_dirs: vec![base.join("stt")],
        tts_dirs: vec![base.join("tts")],
        ocr_dirs: vec![base.join("ocr")],
    });
    let _ = std::fs::remove_dir_all(&base);
    let kinds: std::collections::HashMap<&str, ModelKind> = entries
        .iter()
        .map(|entry| (entry.slug.as_str(), entry.kind))
        .collect();
    assert_eq!(kinds["stt:eagle.gguf"], ModelKind::Stt);
    assert_eq!(kinds["tts:eagle.safetensors"], ModelKind::Tts);
    assert_eq!(kinds["ocr:eagle.onnx"], ModelKind::Ocr);
}

/// GGUF KV rules and the projector pairing: `general.type`,
/// `general.architecture`, and `mmproj` file names classify across
/// roots; LLM-root safetensors stay chat weights even with TE-shaped
/// `model.layers.*` keys (the cascade is image-weights-only).
#[test]
fn header_ladder_groups_gguf_and_projectors() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-ladder-gguf-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let llm = base.join("llm");
    let chat = gguf_bytes(&[("general.architecture", "llama")]);
    let lora_adapt = gguf_bytes(&[
        ("general.architecture", "llama"),
        ("general.type", "lora-adapter"),
    ]);
    let draft = gguf_bytes(&[("general.architecture", "eagle3")]);
    let bert_te = st_bytes(&[("model.layers.0.self_attn.q_proj.weight", "768, 768")]);
    let files: &[(&str, &[u8])] = &[
        ("chat/model.gguf", &chat),
        ("chat/eagle.gguf", &chat),
        ("chat/mmproj-model-f16.gguf", b"nope"),
        ("lora/adapt.gguf", &lora_adapt),
        ("draft/eagle3.gguf", &draft),
        ("draftm/mtp-model.safetensors", b"nope"),
        ("te/bert.safetensors", &bert_te),
    ];
    for (rel, bytes) in files {
        let path = llm.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, bytes).unwrap();
    }
    let entries = catalog(&ModelRoots {
        llm_dirs: vec![llm],
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    });
    // Cleanup before asserting: no debris even when an assert fails.
    std::fs::remove_dir_all(&base).unwrap();
    let kinds: std::collections::HashMap<&str, ModelKind> =
        entries.iter().map(|e| (e.slug.as_str(), e.kind)).collect();
    assert_eq!(kinds.len(), 7, "{kinds:?}");
    // The projector is its own entry; the chat model it pairs with
    // keeps the chat kind (two entries, one sibling rule).
    assert_eq!(kinds["llm:chat/model.gguf"], ModelKind::Llm);
    // A declared non-draft architecture beats a draft-looking file name.
    assert_eq!(kinds["llm:chat/eagle.gguf"], ModelKind::Llm);
    assert_eq!(
        kinds["llm:chat/mmproj-model-f16.gguf"],
        ModelKind::VisionProjector
    );
    assert_eq!(kinds["llm:lora/adapt.gguf"], ModelKind::Lora);
    assert_eq!(
        kinds["llm:draft/eagle3.gguf"],
        ModelKind::SpeculativeDecoder
    );
    assert_eq!(
        kinds["llm:draftm/mtp-model.safetensors"],
        ModelKind::SpeculativeDecoder
    );
    assert_eq!(kinds["llm:te/bert.safetensors"], ModelKind::Llm);
    // The adapter KV is captured on the probe, not just the kind.
    let adapt = entries
        .iter()
        .find(|e| e.slug == "llm:lora/adapt.gguf")
        .unwrap();
    match adapt.metadata.as_ref() {
        Some(ModelFileMetadata::Gguf(meta)) => {
            assert_eq!(meta.general_type.as_deref(), Some("lora-adapter"));
            assert_eq!(meta.architecture.as_deref(), Some("llama"));
        }
        other => panic!("expected gguf metadata, got {other:?}"),
    }
}

/// Two same-kind roots holding the same relative path produce equal slugs
/// (`slug_category` is root-relative only). The scan keeps exactly one entry
/// — the first-configured root's file — deterministically across repeated
/// calls, instead of letting `db::upsert_entries` resolve the collision
/// last-write-wins (`TASK-registry-slug-collision-honesty`).
#[test]
fn scan_keeps_first_root_on_same_kind_slug_collision() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-slug-collision-test-{}",
            std::process::id()
        ));
    let _ = std::fs::remove_dir_all(&base);
    let first = base.join("llm-first");
    let second = base.join("llm-second");
    std::fs::create_dir_all(&first).unwrap();
    std::fs::create_dir_all(&second).unwrap();
    std::fs::write(first.join("m.gguf"), b"first").unwrap();
    std::fs::write(second.join("m.gguf"), b"second-with-more-bytes").unwrap();
    let roots = ModelRoots {
        llm_dirs: vec![first.clone(), second.clone()],
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    };
    let found = scan_roots(&roots);
    let found_again = scan_roots(&roots);
    std::fs::remove_dir_all(&base).unwrap();
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].slug, "llm:m.gguf");
    assert_eq!(found[0].path, first.join("m.gguf"));
    assert_eq!(found[0].bytes, 5);
    assert_eq!(found, found_again, "keep-first must be deterministic");
}

/// The slug is kind-prefixed, so the same relative file name under two
/// different kinds (stt vs tts) is not a collision and both entries survive.
#[test]
fn scan_same_rel_name_across_kinds_is_no_collision() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-slug-cross-kind-test-{}",
            std::process::id()
        ));
    let _ = std::fs::remove_dir_all(&base);
    let stt = base.join("stt");
    let tts = base.join("tts");
    std::fs::create_dir_all(&stt).unwrap();
    std::fs::create_dir_all(&tts).unwrap();
    std::fs::write(stt.join("m.safetensors"), b"stt").unwrap();
    std::fs::write(tts.join("m.safetensors"), b"tts").unwrap();
    let roots = ModelRoots {
        llm_dirs: Vec::new(),
        comfyui_dirs: Vec::new(),
        stt_dirs: vec![stt],
        tts_dirs: vec![tts],
        ocr_dirs: Vec::new(),
    };
    let found = scan_roots(&roots);
    std::fs::remove_dir_all(&base).unwrap();
    let mut slugs: Vec<&str> = found.iter().map(|m| m.slug.as_str()).collect();
    slugs.sort_unstable();
    assert_eq!(
        slugs,
        ["stt:m.safetensors", "tts:m.safetensors"],
        "{found:?}"
    );
}

/// Three same-kind roots with the same relative path still collapse to one
/// entry, and the first-configured root's file wins.
#[test]
fn scan_three_roots_same_slug_keep_first() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-slug-triple-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let dirs = [base.join("llm-a"), base.join("llm-b"), base.join("llm-c")];
    for (i, dir) in dirs.iter().enumerate() {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("m.gguf"), vec![b'x'; i + 1]).unwrap();
    }
    let roots = ModelRoots {
        llm_dirs: dirs.to_vec(),
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    };
    let found = scan_roots(&roots);
    std::fs::remove_dir_all(&base).unwrap();
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].slug, "llm:m.gguf");
    assert_eq!(found[0].path, dirs[0].join("m.gguf"));
    assert_eq!(found[0].bytes, 1);
}

/// LLM embedding-model detection (`is_llm_embedding_candidate`): header-first
/// via the GGUF architecture, conservative file-name token fallback only when
/// no declared arch exists, and a plain chat GGUF never matches.
#[test]
fn llm_embedding_candidate_detection() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-embed-detect-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let llm = base.join("llm");
    let bert = gguf_bytes(&[("general.architecture", "bert"), ("general.name", "bge-m3")]);
    let chat = gguf_bytes(&[("general.architecture", "llama")]);
    let files: &[(&str, &[u8])] = &[
        // Positive (header): a `bert`-family GGUF is an embedding model.
        ("embed/bge-m3.gguf", &bert),
        // Negative (header): a plain chat GGUF stays chat.
        ("chat/model.gguf", &chat),
        // Positive (fallback): garbage bytes (no header), family token.
        ("fallback/e5-base-v2.gguf", b"nope"),
        // Negative (fallback): garbage bytes, no family token.
        ("fallback/chat-model.gguf", b"nope"),
        // Negative (header beats name): declared chat arch + token name.
        ("named/e5-named-chat.gguf", &chat),
        // Negative (tokenization): `greatest` contains `gte` as a substring,
        // not as a token.
        ("tokens/greatest.gguf", b"nope"),
    ];
    for (rel, bytes) in files {
        let path = llm.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, bytes).unwrap();
    }
    let entries = catalog(&ModelRoots {
        llm_dirs: vec![llm],
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    });
    std::fs::remove_dir_all(&base).unwrap();
    let detected: std::collections::HashMap<&str, bool> = entries
        .iter()
        .map(|e| (e.slug.as_str(), e.is_llm_embedding_candidate()))
        .collect();
    assert_eq!(detected.len(), 6, "{detected:?}");
    // Header-first: arch decides, and the kind stays `Llm` — this is a
    // capability flag, not a reclassification.
    let bert_entry = entries
        .iter()
        .find(|e| e.slug == "llm:embed/bge-m3.gguf")
        .unwrap();
    assert_eq!(bert_entry.kind, ModelKind::Llm);
    assert!(bert_entry.is_llm_embedding_candidate());
    assert!(
        !detected["llm:chat/model.gguf"],
        "plain chat GGUF unchanged"
    );
    assert!(detected["llm:fallback/e5-base-v2.gguf"], "token fallback");
    assert!(!detected["llm:fallback/chat-model.gguf"]);
    // A declared chat architecture always beats a suggestive file name.
    assert!(!detected["llm:named/e5-named-chat.gguf"]);
    // Token, not substring: `greatest` is not `gte`.
    assert!(!detected["llm:tokens/greatest.gguf"]);
}

/// The file-name fallback is GGUF-only: an `Llm`-root `.safetensors`
/// encoder with an embedding token in its name and no probed metadata
/// never advertises embeddings (the embedding path cannot serve it).
#[test]
fn llm_embedding_candidate_ignores_non_gguf_files() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-embed-nongguf-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let llm = base.join("llm");
    std::fs::create_dir_all(&llm).unwrap();
    std::fs::write(llm.join("bge-x.safetensors"), b"nope").unwrap();
    let entries = catalog(&ModelRoots {
        llm_dirs: vec![llm],
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    });
    std::fs::remove_dir_all(&base).unwrap();
    let entry = entries
        .iter()
        .find(|e| e.slug == "llm:bge-x.safetensors")
        .unwrap();
    assert_eq!(entry.kind, ModelKind::Llm);
    assert!(!entry.is_llm_embedding_candidate());
}

/// `DSpark` draft detection (N2): the `dspark` arch id and the `dspark`
/// file-name token classify obvious `DSpark` drafts as
/// [`ModelKind::SpeculativeDecoder`]; a plain chat GGUF is unchanged, and the
/// token rule stays word-boundary exact. Detection only: no runtime claim.
#[test]
fn dspark_draft_detection() {
    let base = honkbox_residency::bucket_dir("registry-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-dspark-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let llm = base.join("llm");
    let chat = gguf_bytes(&[("general.architecture", "llama")]);
    let dspark = gguf_bytes(&[("general.architecture", "dspark")]);
    let files: &[(&str, &[u8])] = &[
        // Positive (arch): header says `dspark`.
        ("arch/dspark-draft.gguf", &dspark),
        // Positive (file name): garbage bytes (no header), token in name.
        ("name/model-dspark.gguf", b"nope"),
        // Negative: plain chat GGUF stays chat.
        ("chat/model.gguf", &chat),
        // Negative (tokenization): `spark` alone is not `dspark`.
        ("boundary/model-spark.gguf", &chat),
    ];
    for (rel, bytes) in files {
        let path = llm.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, bytes).unwrap();
    }
    let entries = catalog(&ModelRoots {
        llm_dirs: vec![llm],
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    });
    std::fs::remove_dir_all(&base).unwrap();
    let kinds: std::collections::HashMap<&str, ModelKind> =
        entries.iter().map(|e| (e.slug.as_str(), e.kind)).collect();
    assert_eq!(kinds.len(), 4, "{kinds:?}");
    assert_eq!(
        kinds["llm:arch/dspark-draft.gguf"],
        ModelKind::SpeculativeDecoder
    );
    assert_eq!(
        kinds["llm:name/model-dspark.gguf"],
        ModelKind::SpeculativeDecoder
    );
    assert_eq!(kinds["llm:chat/model.gguf"], ModelKind::Llm);
    assert_eq!(kinds["llm:boundary/model-spark.gguf"], ModelKind::Llm);
}
