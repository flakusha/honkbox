use super::*;

fn req(kind: RecKind) -> RecognizeRequest {
    RecognizeRequest {
        kind,
        // No weights in tests: this exercises the absent-engine path
        // without shipping model files (honest capability/501 seam).
        image: vec![1, 2, 3],
        language: None,
        mode: None,
        engine: None,
    }
}

#[test]
fn missing_weights_are_honestly_unserved() {
    let backend = OcrRecognition::new(None, None);
    assert!(!backend.available());
    assert!(!backend.serves(RecKind::Ocr));
    assert!(!backend.serves(RecKind::Barcode));
    assert_eq!(backend.backend_id(), "ocrs-rten");
    assert_eq!(backend.kinds(), &[RecKind::Ocr]);
    assert_eq!(OCRS_VERSION, "0.14.0");
    assert_eq!(RTEN_VERSION, "0.28.0");
}

#[test]
fn missing_weights_name_the_engine_in_the_unsupported_error() {
    let err = OcrRecognition::new(None, None)
        .recognize(&req(RecKind::Ocr))
        .unwrap_err();
    match err {
        RecError::Unsupported { kind, backend } => {
            assert_eq!(kind, RecKind::Ocr);
            assert_eq!(backend, "ocrs-rten");
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn unloaded_backend_refuses_barcode_by_name() {
    let err = OcrRecognition::new(None, None)
        .recognize(&req(RecKind::Barcode))
        .unwrap_err();
    assert!(matches!(
        err,
        RecError::Unsupported {
            kind: RecKind::Barcode,
            ..
        }
    ));
}

/// A tiny in-test PNG proves the container-decode path accepts a valid
/// image even when no weights are present (the engine gate still fires
/// first, so this never fabricates a result).
#[test]
fn tiny_generated_image_decodes_without_panicking() {
    use std::io::Cursor;
    let img = image::RgbImage::from_fn(8, 8, |x, y| image::Rgb([x as u8 * 31, y as u8 * 31, 0]));
    let mut png = Vec::new();
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
        .expect("encode PNG");
    let rgb = image::load_from_memory(&png).expect("decode PNG").to_rgb8();
    let source = ImageSource::from_bytes(rgb.as_raw(), rgb.dimensions());
    assert!(source.is_ok());
}
