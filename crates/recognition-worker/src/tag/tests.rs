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

/// Softmax scores are descending, bounded and tied by class index; a
/// malformed output never yields an invented tag.
#[test]
fn top_k_is_bounded_and_ordered() {
    let labels = ["cat", "dog", "bird"].map(str::to_owned);
    let scored = top_k_scores(&[0.1, 2.0, 0.5], &labels, 2);
    assert_eq!(scored.len(), 2);
    assert_eq!(scored[0].0, 1);
    assert_eq!(scored[1].0, 2);
    assert!(scored[0].1 > scored[1].1);
    assert!(scored.iter().all(|(_, score)| (0.0..=1.0).contains(score)));
    assert_eq!(top_k_scores(&[0.1, 2.0], &labels, 2).len(), 0);
    assert_eq!(top_k_scores(&[f32::NAN, 0.0, 0.0], &labels, 2).len(), 0);
}

/// Missing weights/labels are an absent engine, not stub tags, and the
/// worker-only kind still refuses every other kind by name.
#[test]
fn missing_weights_are_honestly_unserved() {
    let backend = TagRecognition::new(None, None, None);
    assert!(!backend.available());
    assert!(!backend.serves(RecKind::Tag));
    assert_eq!(backend.backend_id(), "mobilenet-tag");
    assert_eq!(backend.kinds(), &[RecKind::Tag]);
    let err = backend.recognize(&req(RecKind::Tag)).unwrap_err();
    assert!(matches!(
        err,
        RecError::Unsupported {
            kind: RecKind::Tag,
            ..
        }
    ));
}
