use super::*;

#[test]
fn stubbed_scores_produce_a_valid_ranked_result() {
    let texts = ["alpha".to_owned(), "beta".to_owned(), "gamma".to_owned()];
    let result = scored_result(
        "ranker:stub".to_owned(),
        &texts,
        vec![0.1, 0.9, 0.5],
        Some(2),
        true,
    );
    assert_eq!(result.model, "ranker:stub");
    assert_eq!(result.results.len(), 2);
    assert_eq!(result.results[0].index, 1);
    assert_eq!(result.results[0].text.as_deref(), Some("beta"));
    assert_eq!(result.results[1].index, 2);
    assert_eq!(result.results[1].text.as_deref(), Some("gamma"));
}

#[tokio::test]
async fn unconfigured_rerank_route_returns_named_501() {
    // The 501 must be produced before any slot, job dir or child
    // process is touched; do not assert on global FACTS here, which
    // other tests may have configured first.
    let response = rerank(br#"{"query":"q","texts":["alpha","beta"]}"#.to_vec()).await;
    assert_eq!(response.status_code, Some(StatusCode::NOT_IMPLEMENTED));
    let ResBody::Once(body) = response.body else {
        panic!("plain-text 501 has a single body buffer")
    };
    assert!(
        String::from_utf8_lossy(&body).contains("no ranker model configured"),
        "{body:?}"
    );
}
