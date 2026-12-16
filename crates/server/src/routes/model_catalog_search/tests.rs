//! Fixture-backed tests for the remote catalog search adapter: a loopback
//! HTTP server replays recorded HF-shaped JSON — no live provider calls.

use std::io::{Read, Write};
use std::net::TcpListener;

use super::*;

/// One-shot loopback server answering a canned HTTP response.
fn serve_once(status_line: &str, body: &str) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("loopback addr");
    let response = format!(
        "HTTP/1.1 {status_line}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
    std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let _ = stream.write_all(response.as_bytes());
        }
    });
    format!("http://{addr}")
}

/// One-shot loopback server that records the request path it received and
/// answers a canned body, so tests can assert the exact provider URL.
fn serve_recording(status_line: &str, body: &str) -> (String, std::thread::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("loopback addr");
    let response = format!(
        "HTTP/1.1 {status_line}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
    let handle = std::thread::spawn(move || {
        let mut seen = String::new();
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buf = [0u8; 4096];
            if let Ok(read) = stream.read(&mut buf) {
                let text = String::from_utf8_lossy(&buf[..read]).into_owned();
                if let Some(rest) = text.split_once(' ')
                    && let Some((path, _)) = rest.1.split_once(' ')
                {
                    seen = path.to_owned();
                }
            }
            let _ = stream.write_all(response.as_bytes());
        }
        seen
    });
    (format!("http://{addr}"), handle)
}

const SEARCH_PAGE: &str = r#"[
  {"id": "org/first-model", "pipeline_tag": "text-generation", "likes": 10,
   "downloads": 1000, "last_modified": "2026-12-01T00:00:00Z", "gated": false,
   "card_data": {"license": "apache-2.0"}},
  {"id": "org/second-model", "gated": "manual"}
]"#;

const MODEL_DETAIL: &str = r#"{
  "id": "org/first-model",
  "pipeline_tag": "text-generation",
  "likes": 10,
  "downloads": 1000,
  "gated": false,
  "card_data": {"license": "apache-2.0"},
  "sha": "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0",
  "siblings": [
    {"rfilename": "model-Q4_K_M.gguf", "size": 4096,
     "lfs": {"sha256": "deadbeef", "size": 4096}},
    {"rfilename": "config.json"}
  ]
}"#;

#[tokio::test]
async fn search_normalizes_and_reports_truncation() {
    let (base, handle) = serve_recording("200 OK", SEARCH_PAGE);
    let page = search_models(&base, "tiny llama", 1)
        .await
        .expect("search serves");
    let seen = handle.join().expect("server done");
    assert_eq!(page.source, CatalogSource::Hf);
    assert_eq!(page.query, "tiny llama");
    assert_eq!(page.limit, 1);
    assert!(
        page.truncated,
        "two fixtures behind limit 1 must report truncation"
    );
    assert_eq!(page.results.len(), 1);
    let first = &page.results[0];
    assert_eq!(first.model_id, "org/first-model");
    assert_eq!(first.kind.as_deref(), Some("text-generation"));
    assert_eq!(first.license.as_deref(), Some("apache-2.0"));
    assert_eq!(first.gated, Some(false));
    assert_eq!(first.downloads, Some(1000));
    assert!(first.files.is_empty(), "list pages carry no files");
    // Documented endpoint shape: search + limit + provider-native sort.
    assert_eq!(
        seen,
        "/api/models?search=tiny%20llama&limit=2&sort=downloads&direction=-1"
    );
}

#[tokio::test]
async fn search_maps_ambiguous_gated_tag_to_unknown() {
    let base = serve_once("200 OK", SEARCH_PAGE);
    let page = search_models(&base, "q", 50).await.expect("search serves");
    let second = &page.results[1];
    assert_eq!(second.gated, None, "gated tag is not a definite answer");
    assert_eq!(second.kind, None, "absent provider fields stay absent");
}

#[tokio::test]
async fn empty_query_is_a_named_bad_request() {
    let err = search_models("http://127.0.0.1:1", "   ", 10)
        .await
        .expect_err("empty query rejected");
    assert!(matches!(err, CatalogSearchError::BadRequest(_)));
}

#[tokio::test]
async fn detail_view_normalizes_files_and_quant() {
    let base = serve_once("200 OK", MODEL_DETAIL);
    let model = get_model_detail(&base, CatalogSource::Hf, "org/first-model")
        .await
        .expect("detail serves");
    assert_eq!(model.files.len(), 2);
    let gguf = &model.files[0];
    assert_eq!(gguf.path, "model-Q4_K_M.gguf");
    assert_eq!(gguf.quant.as_deref(), Some("Q4_K_M"));
    assert_eq!(gguf.size_bytes, Some(4096));
    assert_eq!(gguf.sha256.as_deref(), Some("deadbeef"));
    assert_eq!(gguf.download_ref.repo, "org/first-model");
    assert_eq!(gguf.download_ref.file, "model-Q4_K_M.gguf");
    assert_eq!(
        gguf.download_ref.revision.as_deref(),
        Some("a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0")
    );
    let plain = &model.files[1];
    assert_eq!(plain.quant, None);
    assert_eq!(plain.sha256, None);
}

#[tokio::test]
async fn provider_statuses_map_to_named_classes() {
    let cases = [
        (
            "429 Too Many Requests",
            CatalogSearchError::RateLimited(String::new()),
        ),
        ("404 Not Found", CatalogSearchError::NotFound(String::new())),
        (
            "500 Internal Server Error",
            CatalogSearchError::Unavailable(String::new()),
        ),
    ];
    for (status_line, probe) in cases {
        let base = serve_once(status_line, "{}");
        let err = get_model_detail(&base, CatalogSource::Hf, "org/first-model")
            .await
            .expect_err("non-success maps to named error");
        assert_eq!(
            std::mem::discriminant(&err),
            std::mem::discriminant(&probe),
            "{status_line} must map to the named class"
        );
    }
}

#[tokio::test]
async fn unsupported_source_and_bad_ids_are_bad_requests() {
    let base = serve_once("200 OK", MODEL_DETAIL);
    let err = get_model_detail(&base, CatalogSource::Hf, "no-slash")
        .await
        .expect_err("id without owner rejected");
    assert!(matches!(err, CatalogSearchError::BadRequest(_)));
    let err = get_model_detail(&base, CatalogSource::Hf, "a//b")
        .await
        .expect_err("empty path segment rejected");
    assert!(matches!(err, CatalogSearchError::BadRequest(_)));
}

#[test]
fn handoff_builds_a_valid_download_request() {
    let reference = RemoteCatalogDownloadRef {
        source: CatalogSource::Hf,
        repo: "org/first-model".to_owned(),
        file: "model-Q4_K_M.gguf".to_owned(),
        revision: Some("a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0".to_owned()),
    };
    let request = handoff_request(&reference, DownloadKind::Llm);
    assert_eq!(request.repo.as_deref(), Some("org/first-model"));
    assert_eq!(request.file.as_deref(), Some("model-Q4_K_M.gguf"));
    assert_eq!(request.url, None, "handoff never invents a direct URL");
    assert_eq!(request.kind, DownloadKind::Llm);
    assert_eq!(
        request.revision.as_deref(),
        Some("a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0")
    );
    // The existing contract accepts this request via serde and infers the
    // HF resolve URL from repo + file + revision (`DownloadRequest` is not
    // `PartialEq`, so compare the wire shapes).
    let json = serde_json::to_string(&request).expect("serializes");
    let round_trip: DownloadRequest = serde_json::from_str(&json).expect("deserializes");
    let origin = serde_json::to_value(&request).expect("origin serializes");
    let parsed = serde_json::to_value(&round_trip).expect("round-trip serializes");
    assert_eq!(parsed, origin);
}

#[test]
fn handoff_drops_non_sha_revisions() {
    let reference = RemoteCatalogDownloadRef {
        source: CatalogSource::Hf,
        repo: "org/first-model".to_owned(),
        file: "model.gguf".to_owned(),
        revision: Some("main".to_owned()),
    };
    let request = handoff_request(&reference, DownloadKind::Llm);
    assert_eq!(
        request.revision, None,
        "mutable refs are dropped, never invented"
    );
}

#[test]
fn search_params_decode_query_and_source() {
    let (q, source, limit) =
        parse_search_params(Some("q=tiny%20llama&source=hf&limit=7")).expect("params parse");
    assert_eq!(q, "tiny llama");
    assert_eq!(source, Some(CatalogSource::Hf));
    assert_eq!(limit, Some(7));
    // Plus-encoded space and the query alias.
    let (q, _, _) = parse_search_params(Some("query=sdxl+base")).expect("params parse");
    assert_eq!(q, "sdxl base");
    let err = parse_search_params(Some("q=x&source=civitai")).expect_err("unknown source rejected");
    assert!(matches!(err, CatalogSearchError::BadRequest(_)));
    let err = parse_search_params(Some("source=hf")).expect_err("missing q rejected");
    assert!(matches!(err, CatalogSearchError::BadRequest(_)));
    let err = parse_search_params(Some("q=x&limit=abc")).expect_err("bad limit rejected");
    assert!(matches!(err, CatalogSearchError::BadRequest(_)));
}

#[tokio::test]
async fn detail_route_captures_slashed_owner_name_id() {
    use salvo::prelude::*;
    use salvo::test::{ResponseExt, TestClient};

    #[handler]
    async fn echo_id(req: &mut Request) -> String {
        req.param::<String>("id").unwrap_or_default()
    }

    let service = Service::new(Router::with_path(super::MODEL_CATALOG_DETAIL_PATH).get(echo_id));

    // Slashed HF owner/name id must resolve (the reported defect).
    let mut res = TestClient::get(
        "http://127.0.0.1/v1/model-catalog/hf/hf-internal-testing/tiny-random-gpt2",
    )
    .send(&service)
    .await;
    assert_eq!(res.status_code, Some(StatusCode::OK));
    assert_eq!(
        res.take_string().await.unwrap(),
        "hf-internal-testing/tiny-random-gpt2"
    );

    // Plain single-segment id still resolves.
    let mut res = TestClient::get("http://127.0.0.1/v1/model-catalog/hf/gpt2")
        .send(&service)
        .await;
    assert_eq!(res.status_code, Some(StatusCode::OK));
    assert_eq!(res.take_string().await.unwrap(), "gpt2");
}
