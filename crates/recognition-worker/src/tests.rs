use super::*;
use image::GenericImageView;

fn req(kind: RecKind) -> RecognizeRequest {
    RecognizeRequest {
        kind,
        image: vec![1, 2, 3],
        language: None,
        mode: None,
        engine: None,
    }
}

/// A small image decodes through the shared limited reader (the one
/// container-decode seam every backend uses).
#[test]
fn decode_limited_accepts_small_images() {
    let img = image::RgbImage::from_fn(8, 8, |x, y| {
        image::Rgb([
            u8::try_from(x % 256).unwrap_or(0).saturating_mul(31),
            u8::try_from(y % 256).unwrap_or(0).saturating_mul(31),
            0,
        ])
    });
    let mut png = Vec::new();
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .expect("encode PNG");
    let decoded = decode_limited(&png).expect("small PNG must decode");
    assert_eq!(decoded.dimensions(), (8, 8));
}

/// An image beyond the 4096px edge cap is a named [`RecError::Invalid`]
/// rejected at the header — the decode never allocates past the cap (R3-8).
/// The fixture itself is tiny (4097x1 encodes to a few bytes).
#[test]
fn decode_limited_rejects_oversized_dimensions() {
    let img = image::RgbImage::from_fn(4097, 1, |x, _| {
        image::Rgb([u8::try_from(x % 256).unwrap_or(0), 0, 0])
    });
    let mut png = Vec::new();
    image::DynamicImage::ImageRgb8(img)
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .expect("encode PNG");
    let err = decode_limited(&png).unwrap_err();
    assert!(matches!(err, RecError::Invalid(_)), "got {err:?}");
    assert!(err.to_string().contains("decode cap"));
}

/// Undecodable bytes stay a named invalid input (the historical contract).
#[test]
fn decode_limited_rejects_garbage() {
    let err = decode_limited(&[1, 2, 3, 4]).unwrap_err();
    assert!(matches!(err, RecError::Invalid(_)));
}

/// The stub is deterministic: two identical requests produce byte-equal
/// outputs (client-visible replay shape for the future idempotency key).
#[test]
fn stub_output_is_deterministic() {
    let a = StubRecognition.recognize(&req(RecKind::Barcode)).unwrap();
    let b = StubRecognition.recognize(&req(RecKind::Barcode)).unwrap();
    assert_eq!(a, b);
    assert_eq!(a.pages.len(), 1);
    assert_eq!(a.pages[0].text, STUB_BARCODE_TEXT);
    assert_eq!(a.engine.id, "stub-recognition");
}

/// The stub honestly refuses kinds it does not serve, naming both the
/// kind and the backend — the shape the route's 501 maps from.
#[test]
fn stub_refuses_unserved_kinds_by_name() {
    let err = StubRecognition.recognize(&req(RecKind::Ocr)).unwrap_err();
    match err {
        RecError::Unsupported { kind, backend } => {
            assert_eq!(kind, RecKind::Ocr);
            assert_eq!(backend, "stub-recognition");
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

/// Empty image is a named invalid input, never a success or a panic.
#[test]
fn stub_rejects_empty_image() {
    let mut r = req(RecKind::Barcode);
    r.image.clear();
    assert!(matches!(
        StubRecognition.recognize(&r),
        Err(RecError::Invalid(_))
    ));
}

/// The probe matches the compiled feature set and the stub's honesty:
/// without the `barcode` feature the probe is false, yet the vocabulary
/// still lists Barcode (a kind is wire surface, not availability).
#[test]
fn vocabulary_and_probe_stay_stable() {
    assert_eq!(
        RecKind::ALL,
        &[RecKind::Barcode, RecKind::Ocr, RecKind::Face, RecKind::Tag,]
    );
    assert_eq!(RecKind::Barcode.as_str(), "barcode");
    assert_eq!(RecKind::Ocr.as_str(), "ocr");
    assert_eq!(RecKind::Face.as_str(), "face");
    assert_eq!(RecKind::Tag.as_str(), "tag");
    assert_eq!(BARCODE_COMPILED, cfg!(feature = "barcode"));
    assert_eq!(StubRecognition.kinds(), &[RecKind::Barcode]);
    assert!(!StubRecognition.serves(RecKind::Barcode));
    assert_eq!(OCR_COMPILED, cfg!(feature = "ocr-ocrs"));
    assert_eq!(FACE_COMPILED, cfg!(feature = "face"));
    assert_eq!(OCR_ONNX_COMPILED, cfg!(feature = "ocr-onnx"));
    assert_eq!(TAG_COMPILED, cfg!(feature = "tag"));
}

/// The ingest key covers the ticket's six inputs. A known version is
/// tagged `v`, an unknown identity is tagged `?`, and no literal version
/// string can collide with the unknown case.
#[test]
fn ocr_cache_key_inputs() {
    let key = OcrCacheKey {
        source_sha256: "abc123".to_owned(),
        engine: OCR_CACHE_ENGINE,
        model_version: Some("0.14.0".to_owned()),
        language: Some("en-US".to_owned()),
        dpi: Some(300),
        mode: Some("full_page".to_owned()),
    };
    let rendered = key.as_key();
    assert_eq!(
        rendered,
        "6:abc123\u{1f}4:ocrs\u{1f}7:v0.14.0\u{1f}5:en-US\u{1f}3:300\u{1f}9:full_page"
    );
    let mut other = key.clone();
    other.mode = Some("layout_regions".to_owned());
    assert_ne!(rendered, other.as_key());
    other.mode = key.mode.clone();
    other.dpi = None;
    assert_ne!(rendered, other.as_key());

    let mut unknown = key.clone();
    unknown.model_version = None;
    assert_ne!(rendered, unknown.as_key());
    let mut literal_question_mark = unknown.clone();
    literal_question_mark.model_version = Some("?".to_owned());
    assert_ne!(unknown.as_key(), literal_question_mark.as_key());

    // A free-form field can no longer imitate a field break: these two
    // tuples rendered the same key before.
    let mut aliased = key.clone();
    aliased.language = Some("en-US\u{1f}300".to_owned());
    aliased.dpi = None;
    aliased.mode = Some("full_page".to_owned());
    let mut other = key.clone();
    other.mode = Some("\u{1f}full_page".to_owned());
    assert_ne!(aliased.as_key(), other.as_key());

    assert_eq!(
        key.as_persistent_key("9.8.7"),
        format!("server\09.8.7\0{rendered}")
    );
    assert_ne!(
        key.as_persistent_key("9.8.7"),
        key.as_persistent_key("9.8.8")
    );
}
