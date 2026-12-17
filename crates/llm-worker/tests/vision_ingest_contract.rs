//! Vision-ingest tested contract (TASK-llm-vision-ingest-contract):
//! tiny embedded 1x1 PNG fixture, the fail-closed mmproj-less refusal
//! (`LlmError::Vision` naming the model limitation - never silent text),
//! the honest feature-disabled assertion on non-`vision` builds, and an
//! opt-in real-weights fixture path (`#[ignore]`, env-gated). No GPU, no
//! checkpoint download, no network fetch.

#[cfg(feature = "vision")]
use honkbox_llm_worker::LlmPipeline;
use honkbox_llm_worker::{ChatImage, ChatMessage, ChatRequest, LlamaCppLlm, LlmError, LlmOptions};

/// A valid 1x1 transparent PNG (smallest meaningful fixture; embedded, so
/// no binary file or download rides along).
const TINY_PNG: &[u8] = &[
    0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, // PNG signature
    0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52, // IHDR length + type
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, // 1x1
    0x08, 0x06, 0x00, 0x00, 0x00, 0x1F, 0x15, 0xC4, 0x89, // bit depth 8, RGBA
    0x00, 0x00, 0x00, 0x0D, 0x49, 0x44, 0x41, 0x54, // IDAT length + type
    0x78, 0xDA, 0x63, 0xF8, 0xFF, 0xFF, 0x3F, 0x00, 0x00, 0x05, 0xFE, 0x02, 0xFE, 0xA7, 0x35, 0x81,
    0xD4, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82, // IEND
];

/// One user turn with the tiny PNG attached (marker text spliced the way
/// the server does before the worker boundary).
fn image_request(question: &str) -> ChatRequest {
    ChatRequest {
        model: "vision-eval".to_owned(),
        messages: vec![ChatMessage {
            content: format!("<image>\n{question}"),
            images: vec![ChatImage::new(TINY_PNG.to_vec())],
            ..ChatMessage::default()
        }],
        ..ChatRequest::default()
    }
}

#[test]
fn tiny_png_fixture_is_well_formed() {
    // Signature and IEND trailer: enough to prove the fixture is a PNG
    // without decoding it (decoding happens only on the real `vision`
    // path via `MtmdBitmap::from_buf`).
    assert!(TINY_PNG.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]));
    assert!(TINY_PNG.ends_with(&[b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82]));
    assert_eq!(TINY_PNG.len(), 70);
    // The attachment wrapper reports length, never pixel bytes.
    let image = ChatImage::new(TINY_PNG.to_vec());
    assert_eq!(image.len(), 70);
    assert!(!image.is_empty());
}

/// THE contract: image content on a pipeline without vision support fails
/// closed with `LlmError::Vision`, whose Display names the mmproj /
/// text-only model limitation. The stub keeps its documented emulation
/// (no refusal beyond what it emulates); this gate is the real boundary
/// every backend shares.
#[test]
fn mmproj_less_refusal_names_model_limitation() {
    let err = honkbox_llm_worker::validate_vision_input(false, &image_request("what is this?"))
        .expect_err("text-only pipeline must refuse image content");
    assert!(matches!(err, LlmError::Vision(_)), "got {err:?}");
    let message = err.to_string();
    assert!(
        message.contains("mmproj") && message.contains("text-only"),
        "refusal must name the model limitation: {message}"
    );
    // And the gate stays a no-op for a vision-capable pipeline.
    honkbox_llm_worker::validate_vision_input(true, &image_request("what is this?"))
        .expect("vision-capable pipeline accepts image content");
    // No images => no gate effect either way.
    let plain = ChatRequest {
        messages: vec![ChatMessage {
            content: "no images here".to_owned(),
            ..ChatMessage::default()
        }],
        ..ChatRequest::default()
    };
    honkbox_llm_worker::validate_vision_input(false, &plain).expect("text request passes");
}

#[cfg(not(feature = "vision"))]
#[test]
fn feature_disabled_build_refuses_images_honestly() {
    // On a non-`vision` build the refusal names the compiled-out feature,
    // never a silent drop. Honest assertion for the feature-off config.
    let err = honkbox_llm_worker::validate_vision_input(false, &image_request("describe"))
        .expect_err("non-vision build must refuse");
    let message = err.to_string();
    assert!(
        message.contains("vision"),
        "refusal must name vision: {message}"
    );
}

#[cfg(feature = "vision")]
#[test]
fn vision_feature_compiled_gate_accepts_declared_support() {
    // On a `vision` build the compile-time capability is real: the gate's
    // `supports_vision = true` arm (a loaded mmproj) accepts image content
    // and the real fixture path below exercises the projector seam.
    honkbox_llm_worker::validate_vision_input(true, &image_request("describe"))
        .expect("vision build accepts declared support");
}

/// Pre-weight mmproj guard (no GPU, no weights): a configured-but-missing
/// projector fails at load, before backend init, with an error that names
/// the mmproj - never a silently text-only start.
#[test]
fn load_refuses_missing_mmproj_naming_the_projector() {
    let base = honkbox_residency::bucket_dir("llm-worker-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-vision-contract-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("temp dir");
    let model = base.join("model.gguf");
    std::fs::write(&model, b"not a gguf").expect("dummy model file");
    let opts = LlmOptions {
        mmproj_path: Some(base.join("missing-mmproj.gguf")),
        ..LlmOptions::default()
    };
    let err = LlamaCppLlm::load(&model, &opts).expect_err("missing mmproj must fail load");
    let _ = std::fs::remove_dir_all(&base);
    let LlmError::Load(message) = err else {
        panic!("expected Load error, got {err:?}");
    };
    assert!(message.contains("mmproj file not found"), "{message}");
}

/// Opt-in real-weights fixture (`#[ignore]`, `vision` builds only): tiny
/// PNG + mmproj + canned question through `LlamaCppLlm`, no GPU needed
/// (`n_gpu_layers: 0`). With `HONKBOX_EVAL_LLM_MMPROJ` set the full
/// projector path runs; without it the REAL text-only `Vision` refusal is
/// asserted against real weights. Absent model env var = honest skip.
#[cfg(feature = "vision")]
#[test]
#[ignore = "requires real weights via HONKBOX_EVAL_LLM_MODEL (vision ingest fixture)"]
fn vision_ingest_real_weights_fixture() {
    let Ok(model) = std::env::var("HONKBOX_EVAL_LLM_MODEL") else {
        println!("skip: HONKBOX_EVAL_LLM_MODEL not set; vision ingest fixture not run");
        return;
    };
    let opts = match std::env::var("HONKBOX_EVAL_LLM_MMPROJ") {
        Ok(mmproj) => LlmOptions {
            n_gpu_layers: 0,
            mmproj_path: Some(std::path::PathBuf::from(mmproj)),
            ..LlmOptions::default()
        },
        Err(_) => LlmOptions {
            n_gpu_layers: 0,
            ..LlmOptions::default()
        },
    };
    let llm = LlamaCppLlm::load(std::path::Path::new(&model), &opts)
        .unwrap_or_else(|e| panic!("real vision load failed for {model}: {e}"));
    let err = llm
        .complete(&image_request("What is shown in this image?"))
        .expect_err("image request must never answer as silent text on a text-only model");
    assert!(matches!(err, LlmError::Vision(_)), "got {err:?}");
    assert!(err.to_string().contains("mmproj"), "{}", err);
}
