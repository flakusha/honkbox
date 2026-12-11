//! Loopback-fixture tests for the HF tree-API lookup adapter: status-code
//! taxonomy mapping, digest matching, and the hintless no-crawl refusal.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::thread::JoinHandle;

use super::{HfHashLookup, hf_api_base};
use honkbox_registry::{HashLookup, LookupOutcome};

const DIGEST: &str = "a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0";
const OTHER: &str = "b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1b1";

/// Loopback fake provider: one connection, one canned HTTP response.
fn serve_once(response: &[u8]) -> (SocketAddr, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("loopback addr");
    let owned = response.to_vec();
    let handle = std::thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let _ = stream.write_all(&owned);
        }
    });
    (addr, handle)
}

fn http_response(status_line: &str, body: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 {status_line}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

fn tree_entry(path: &str, oid: &str) -> String {
    format!(
        r#"{{"type": "file", "path": "{path}", "size": 1, "lfs": {{"oid": "{oid}", "size": 1}}}}"#
    )
}

fn adapter(addr: SocketAddr) -> HfHashLookup {
    HfHashLookup::new(format!("http://{addr}"), None)
}

#[test]
fn hintless_digest_is_refused_without_a_provider_call() {
    // No fixture server at all: reaching the network would fail the lookup
    // with Unavailable, not the hintless reason asserted below.
    let lookup = HfHashLookup::new("http://127.0.0.1:1".to_owned(), None);
    match lookup.lookup(DIGEST, None) {
        LookupOutcome::Unavailable(reason) => {
            assert!(reason.contains("repository hint"), "{reason}");
        }
        other => panic!("expected Unavailable, got {other:?}"),
    }
}

#[test]
fn single_digest_match_is_found_with_source_path() {
    let body = format!("[{}]", tree_entry("weights/model.gguf", DIGEST));
    let (addr, handle) = serve_once(&http_response("200 OK", &body));
    let outcome = adapter(addr).lookup(DIGEST, Some("owner/model"));
    assert!(handle.join().is_ok());
    match outcome {
        LookupOutcome::Found(source) => {
            assert_eq!(source.provider, "hf");
            assert_eq!(source.repo_id, "owner/model");
            assert_eq!(source.source_path.as_deref(), Some("weights/model.gguf"));
            // No revision is invented for a mutable default branch.
            assert_eq!(source.revision, None);
            assert_eq!(source.license, None);
        }
        other => panic!("expected Found, got {other:?}"),
    }
}

#[test]
fn two_matches_are_ambiguous_and_non_lfs_files_never_match() {
    let body = format!(
        "[{}, {}, {}]",
        tree_entry("a.gguf", DIGEST),
        tree_entry("b.gguf", DIGEST),
        format!(r#"{{"type": "file", "path": "plain.bin", "size": 1}}"#),
    );
    let (addr, handle) = serve_once(&http_response("200 OK", &body));
    let outcome = adapter(addr).lookup(DIGEST, Some("owner/model"));
    assert!(handle.join().is_ok());
    match outcome {
        LookupOutcome::Ambiguous(list) => assert_eq!(list.len(), 2),
        other => panic!("expected Ambiguous, got {other:?}"),
    }
}

#[test]
fn digest_mismatch_or_no_lfs_is_not_found() {
    let body = format!("[{}]", tree_entry("weights/model.gguf", OTHER));
    let (addr, handle) = serve_once(&http_response("200 OK", &body));
    let outcome = adapter(addr).lookup(DIGEST, Some("owner/model"));
    assert!(handle.join().is_ok());
    assert_eq!(outcome, LookupOutcome::NotFound);
}

#[test]
fn provider_status_codes_map_to_the_taxonomy() {
    let cases = [
        ("404 Not Found", "{}", LookupOutcome::NotFound),
        ("429 Too Many Requests", "{}", LookupOutcome::RateLimited),
    ];
    for (status_line, body, expected) in cases {
        let (addr, handle) = serve_once(&http_response(status_line, body));
        let outcome = adapter(addr).lookup(DIGEST, Some("owner/model"));
        assert!(handle.join().is_ok());
        assert_eq!(outcome, expected, "{status_line}");
    }
    let (addr, handle) = serve_once(&http_response("503 Service Unavailable", "{}"));
    let outcome = adapter(addr).lookup(DIGEST, Some("owner/model"));
    assert!(handle.join().is_ok());
    assert!(matches!(outcome, LookupOutcome::Unavailable(_)));
}

#[test]
fn api_base_default_is_documented_host() {
    assert!(hf_api_base().starts_with("https://"));
}
