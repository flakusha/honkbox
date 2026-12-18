use super::*;
use honkbox_api_types::{
    ModelCapabilities, ModelCatalog, ModelCatalogEntry, ModelKind, ModelModalities,
};
use honkbox_recognition_worker::{BARCODE_COMPILED, RecError, RecKind, RecognizeRequest};
use std::path::{Path, PathBuf};

fn empty_catalog() -> CatalogHandle {
    Arc::new(std::sync::RwLock::new(Arc::new(ModelCatalog {
        object: "list".to_string(),
        data: Vec::new(),
    })))
}

#[test]
fn absent_weights_are_unserved_and_name_the_engine() {
    let pipeline = make_recognition(&[], empty_catalog());
    assert_eq!(pipeline.backend_id(), "ocrs-rten");
    assert!(!pipeline.serves(RecKind::Ocr));
    // Feature-on keeps barcode when the barcode backend is compiled.
    assert_eq!(pipeline.serves(RecKind::Barcode), BARCODE_COMPILED);
    let req = RecognizeRequest {
        kind: RecKind::Ocr,
        image: vec![1, 2, 3],
        language: None,
        mode: None,
        engine: None,
    };
    match pipeline.recognize(&req).unwrap_err() {
        RecError::Unsupported { kind, backend } => {
            assert_eq!(kind, RecKind::Ocr);
            assert_eq!(backend, "ocrs-rten");
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn kind_specific_backend_ids_stay_distinct() {
    let pipeline = make_recognition(&[], empty_catalog());
    assert_eq!(pipeline.backend_id_for(RecKind::Ocr), "ocrs-rten");
    if BARCODE_COMPILED {
        assert_eq!(pipeline.backend_id_for(RecKind::Barcode), "rxing");
    }
}

/// One `ocr:` catalog entry for a fixture weights file (the shape the
/// post-download rescan would publish for it).
fn ocr_entry(path: &Path) -> ModelCatalogEntry {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    let slug = format!("ocr:{name}");
    ModelCatalogEntry {
        id: slug.clone(),
        slug,
        aliases: Vec::new(),
        kind: ModelKind::Ocr,
        owned_by: "local".to_string(),
        context_length: None,
        max_output: None,
        thinking: false,
        tool_calling: false,
        modalities: Vec::new(),
        modality: ModelModalities::empty(),
        capabilities: ModelCapabilities::for_kind(ModelKind::Ocr),
        category: "root".to_string(),
        path: path.to_string_lossy().into_owned(),
        bytes: 0,
        metadata: None,
        components: Vec::new(),
        provenance: None,
    }
}

/// The startup-built-engine bug: weights downloaded after startup must go
/// live on the next catalog refresh (the post-download rescan swaps the
/// shared snapshot) with NO recreation of the pipeline. Fixture weights
/// come from `HONKBOX_OCR_TEST_WEIGHTS` (a dir holding the `.rten` pair);
/// without it the live half skips loudly, mirroring the e2e harness.
#[test]
fn ocr_engine_goes_live_when_weights_land_in_catalog() {
    let Some(weights) = std::env::var_os("HONKBOX_OCR_TEST_WEIGHTS").map(PathBuf::from) else {
        eprintln!("honkbox-ocr-live: HONKBOX_OCR_TEST_WEIGHTS unset - skipping live-weights half");
        return;
    };
    let (mut detection, mut recognition) = (None::<PathBuf>, None::<PathBuf>);
    for entry in std::fs::read_dir(&weights).expect("weights dir readable") {
        let path = entry.expect("dir entry").path();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if name.starts_with("text-detection") && name.ends_with(".rten") {
            detection = Some(path);
        } else if name.starts_with("text-rec") && name.ends_with(".rten") {
            recognition = Some(path);
        }
    }
    let (Some(detection), Some(recognition)) = (detection, recognition) else {
        eprintln!("honkbox-ocr-live: no .rten pair under {weights:?} - skipping");
        return;
    };

    // Fixture root mimics models/ocr; the pair lands in it mid-test.
    let root = std::env::temp_dir().join(format!("honkbox-ocr-live-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("fixture root");

    let catalog = empty_catalog();
    let pipeline = make_recognition(&[], Arc::clone(&catalog));
    assert!(
        !pipeline.serves(RecKind::Ocr),
        "no weights yet: must stay unserved"
    );

    for src in [&detection, &recognition] {
        std::fs::copy(src, root.join(src.file_name().expect("weight file name")))
            .expect("copy fixture weight");
    }
    // The registry scan surfaces the landed pair (the rescan input)...
    let roots = honkbox_registry::ModelRoots {
        llm_dirs: Vec::new(),
        comfyui_dirs: Vec::new(),
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: vec![root.clone()],
    };
    let found = honkbox_registry::scan_roots(&roots);
    assert_eq!(
        found.len(),
        2,
        "scan must surface both landed weights: {found:?}"
    );
    // ...and the refresh swaps the shared snapshot (entries in scan order).
    let snapshot = ModelCatalog {
        object: "list".to_string(),
        data: found.iter().map(|f| ocr_entry(&f.path)).collect(),
    };
    *catalog.write().expect("catalog lock") = Arc::new(snapshot);

    assert!(
        pipeline.serves(RecKind::Ocr),
        "engine must go live on catalog swap without recreating the pipeline"
    );
    let mut png = Vec::new();
    image::DynamicImage::new_rgb8(64, 32)
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .expect("encode blank png");
    let out = pipeline
        .recognize(&RecognizeRequest {
            kind: RecKind::Ocr,
            image: png,
            language: None,
            mode: None,
            engine: None,
        })
        .expect("recognize blank png on the live engine");
    assert_eq!(out.engine.id, "ocrs-rten");

    let _ = std::fs::remove_dir_all(&root);
}
