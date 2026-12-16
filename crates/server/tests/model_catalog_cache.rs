//! Integration coverage for the bounded provider-metadata cache
//! (`TASK-provider-auth-context-and-metadata-cache`). The route module is
//! included by path (the established fixture pattern) so the second query
//! is provably served from the in-process cache: a loopback provider counts
//! the requests that actually reach it, and a cache hit is a provider call
//! that never happens. No live provider calls.

#![allow(dead_code)]

#[path = "../src/routes/openai_constraints.rs"]
mod openai_constraints;

#[path = "../src/routes/model_catalog_search.rs"]
mod model_catalog_search;

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use honkbox_api_types::CatalogSource;

use model_catalog_search::{get_model_detail, search_models};

const SEARCH_PAGE: &str = r#"[{"id": "org/cache-probe", "downloads": 5}]"#;
const MODEL_DETAIL: &str = r#"{"id": "org/cache-probe", "downloads": 5}"#;

/// Loopback server answering the same canned body to several sequential
/// requests and counting how many reached it.
fn serve_counting(status_line: &str, body: &str) -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("loopback addr");
    let hits = Arc::new(AtomicUsize::new(0));
    let response = format!(
        "HTTP/1.1 {status_line}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
    let counter = Arc::clone(&hits);
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten().take(4) {
            let mut stream = stream;
            counter.fetch_add(1, Ordering::SeqCst);
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let _ = stream.write_all(response.as_bytes());
        }
    });
    (format!("http://{addr}"), hits)
}

/// Loopback server serving each listed response once, in order.
fn serve_sequence(responses: &[(&str, &str)]) -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("loopback addr");
    let hits = Arc::new(AtomicUsize::new(0));
    let queue: Vec<String> = responses
        .iter()
        .map(|(status, body)| {
            format!(
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            )
        })
        .collect();
    let counter = Arc::clone(&hits);
    std::thread::spawn(move || {
        for (stream, response) in listener.incoming().flatten().zip(queue) {
            let mut stream = stream;
            counter.fetch_add(1, Ordering::SeqCst);
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let _ = stream.write_all(response.as_bytes());
        }
    });
    (format!("http://{addr}"), hits)
}

#[tokio::test]
async fn second_identical_search_query_never_reaches_the_provider() {
    let (base, hits) = serve_counting("200 OK", SEARCH_PAGE);
    let first = search_models(&base, "integration probe", 1)
        .await
        .expect("first search serves");
    let second = search_models(&base, "integration probe", 1)
        .await
        .expect("second search serves from cache");
    assert_eq!(hits.load(Ordering::SeqCst), 1, "provider called once");
    assert_eq!(first, second);
}

#[tokio::test]
async fn second_identical_detail_lookup_never_reaches_the_provider() {
    let (base, hits) = serve_counting("200 OK", MODEL_DETAIL);
    let first = get_model_detail(&base, CatalogSource::Hf, "org/cache-probe")
        .await
        .expect("first detail serves");
    let second = get_model_detail(&base, CatalogSource::Hf, "org/cache-probe")
        .await
        .expect("second detail serves from cache");
    assert_eq!(hits.load(Ordering::SeqCst), 1, "provider called once");
    assert_eq!(first, second);
}

#[tokio::test]
async fn provider_error_is_not_cached() {
    let (base, hits) =
        serve_sequence(&[("500 Internal Server Error", "[]"), ("200 OK", SEARCH_PAGE)]);
    let first = search_models(&base, "integration failure probe", 5).await;
    assert!(first.is_err(), "upstream 500 maps to an error");
    let second = search_models(&base, "integration failure probe", 5).await;
    assert!(second.is_ok(), "retry reaches the provider again");
    assert_eq!(hits.load(Ordering::SeqCst), 2, "error was not cached");
}
