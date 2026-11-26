use super::*;
use honkbox_recognition_worker::{BARCODE_COMPILED, RecError, RecKind, RecognizeRequest};

#[test]
fn absent_weights_are_unserved_and_name_the_engine() {
    let pipeline = make_recognition(&[]);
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
    let pipeline = make_recognition(&[]);
    assert_eq!(pipeline.backend_id_for(RecKind::Ocr), "ocrs-rten");
    if BARCODE_COMPILED {
        assert_eq!(pipeline.backend_id_for(RecKind::Barcode), "rxing");
    }
}
