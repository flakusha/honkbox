use super::rerank_backed;

#[test]
fn rerank_backed_needs_python_and_a_configured_slug() {
    let slug = ["ranker:stub".to_owned()];
    assert!(!rerank_backed(false, &slug));
    assert!(!rerank_backed(true, &[]));
    assert!(!rerank_backed(true, &[String::new()]));
    assert!(rerank_backed(true, &slug));
}
