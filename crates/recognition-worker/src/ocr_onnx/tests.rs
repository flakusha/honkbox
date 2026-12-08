use super::*;

fn req(kind: RecKind) -> RecognizeRequest {
    RecognizeRequest {
        kind,
        image: vec![1, 2, 3],
        language: None,
        mode: None,
        engine: None,
    }
}

/// CTC blank skipping + repeat collapse with a CJK dictionary. Class 0 is
/// the blank line; indices must not shift when the dictionary is loaded.
#[test]
fn ctc_greedy_decode_collapses_blanks_and_repeats() {
    let dictionary = ["", "你", "好"].map(str::to_owned);
    let classes = dictionary.len();
    let mut logits = vec![-10.0_f32; 4 * classes];
    for (column, class) in [(0, 0), (1, 1), (2, 1), (3, 2)] {
        logits[column * classes + class] = 10.0;
    }
    let (text, confidence) = ctc_decode(&logits, 4, classes, &dictionary);
    assert_eq!(text, "你好");
    assert!(confidence > 0.9, "confidence: {confidence}");
}

/// All-blank output is the honest empty result with zero confidence.
#[test]
fn ctc_all_blank_has_no_text_and_no_confidence() {
    let dictionary = ["", "a"].map(str::to_owned);
    let mut logits = vec![-10.0; 2];
    logits[0] = 10.0;
    let (text, confidence) = ctc_decode(&logits, 1, 2, &dictionary);
    assert_eq!(text.len(), 0);
    assert_eq!(confidence, 0.0);
}

/// 4-connected components: a diagonal touch is NOT one box (the DB
/// postprocess must not merge unrelated text lines).
#[test]
fn db_mask_uses_four_connected_components() {
    let (width, height) = (3, 3);
    let mask = [0, 1, 0, 1, 0, 1, 0, 1, 0];
    let components = components(&mask, width, height);
    assert_eq!(components.len(), 4);
    assert!(components.iter().all(|component| component.len() == 1));
}

/// A filled block is one component; unclip expands the oriented crop and
/// its reported bbox beyond the raw component.
#[test]
fn oriented_crop_expands_a_text_component() {
    let rgb = image::RgbImage::from_fn(32, 32, |x, y| image::Rgb([x as u8 * 8, y as u8 * 8, 0]));
    let mask = vec![1_u8; 32 * 32];
    let components = components(&mask, 32, 32);
    assert_eq!(components.len(), 1);
    let (crop, bbox) = oriented_crop(&rgb, &components[0], 2.0).expect("oriented crop");
    assert_eq!(crop.dimensions(), (35, 35));
    assert!(bbox[0] < 0.0 && bbox[2] > 32.0);
}

/// Missing weights are an absent engine, never stub text; the cache
/// fingerprint stays stable (empty identity) for the same absent engine.
#[test]
fn missing_weights_are_honestly_unserved() {
    let backend = OcrOnnxRecognition::new(None, None, None, None);
    assert!(!backend.available());
    assert!(!backend.serves(RecKind::Ocr));
    assert_eq!(backend.backend_id(), "paddle-onnx");
    assert_eq!(backend.kinds(), &[RecKind::Ocr]);
    assert!(!backend.model_fingerprint().is_empty());
    let err = backend.recognize(&req(RecKind::Ocr)).unwrap_err();
    assert!(matches!(
        err,
        RecError::Unsupported {
            kind: RecKind::Ocr,
            ..
        }
    ));
}
