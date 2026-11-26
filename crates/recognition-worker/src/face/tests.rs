use super::*;

/// Anchor-free decode is deterministic: one hot cell decodes to the
/// exact grid-center box (the compiled-build fixture contract).
#[test]
fn stride_decode_is_deterministic() {
    // Stride 8 over a 16×16 grid: 16*16*2 = 512 rows, single logit.
    let rows = 16 * 16 * 2;
    let mut scores = vec![-10.0f32; rows];
    // Cell (gx=2, gy=2) is row 2*16+2 = 34, second anchor.
    let hot = 34 * 2 + 1;
    scores[hot] = 10.0;
    let mut boxes = vec![0.0f32; rows * 4];
    boxes[hot * 4..hot * 4 + 4].copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
    let mut dets = Vec::new();
    decode_stride(&scores, 1, &boxes, None, 8, &mut dets);
    assert_eq!(dets.len(), 1);
    let d = &dets[0];
    assert_eq!(
        (d.x1, d.y1, d.x2, d.y2),
        (16.0 - 8.0, 16.0 - 16.0, 16.0 + 24.0, 16.0 + 32.0)
    );
    assert!(d.score > 0.999);
}

/// NMS keeps the hotter of two overlapping boxes.
#[test]
fn nms_keeps_hottest_overlap() {
    let a = RawDet {
        x1: 0.0,
        y1: 0.0,
        x2: 10.0,
        y2: 10.0,
        score: 0.9,
        kps: [0.0; 10],
    };
    let b = RawDet {
        x1: 1.0,
        y1: 1.0,
        x2: 10.0,
        y2: 10.0,
        score: 0.7,
        kps: [0.0; 10],
    };
    let kept = nms(vec![a, b]);
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].score, 0.9);
}

/// Missing weights stay absent: honest 501, never a fake detection.
#[test]
fn absent_engine_refuses_face() {
    let backend = FaceDetection::new(None);
    assert!(!backend.serves(RecKind::Face));
    let req = RecognizeRequest {
        kind: RecKind::Face,
        image: vec![1, 2, 3],
        language: None,
        mode: None,
        engine: None,
    };
    assert!(matches!(
        backend.recognize(&req),
        Err(RecError::Unsupported { .. })
    ));
}
