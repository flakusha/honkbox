//! Read-only browse endpoints for the repository `docs/` tree.
//!
//! The tree root is `HONKBOX_DOCS_DIR` when that variable is set and
//! non-empty, else the repository `docs/` directory resolved at compile
//! time. Only `*.md` files are listed or served, and a requested path must
//! stay inside the root after canonicalization (symlinks included).

use std::fs;
use std::path::{Path, PathBuf};

use bytes::Bytes;
use salvo::http::{HeaderValue, ResBody, StatusCode, header};
use salvo::prelude::{Request, Response, Router};
use serde_json::json;

use super::openai_error_response;

/// Label of the browsed tree in the index payload.
const ROOT_LABEL: &str = "docs";

/// One markdown file under the docs root.
struct DocsEntry {
    /// Forward-slash path relative to the root.
    path: String,
    /// Text of the first `# ` heading, else the file stem.
    title: String,
    /// File length in bytes.
    bytes: u64,
}

/// The docs root: `HONKBOX_DOCS_DIR` when set, else the repo `docs/`.
fn docs_root() -> PathBuf {
    match std::env::var("HONKBOX_DOCS_DIR") {
        Ok(dir) if !dir.trim().is_empty() => PathBuf::from(dir),
        _ => Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs"),
    }
}

/// The canonical docs root, or `None` when it is missing or not a directory.
fn canonical_root() -> Option<PathBuf> {
    let root = docs_root().canonicalize().ok()?;
    root.is_dir().then_some(root)
}

/// `GET /v1/docs`: every markdown file under the docs root.
#[utoipa::path(
    get,
    path = "/v1/docs",
    responses((
        status = 200,
        description = "Every markdown file under the docs root, sorted by relative path",
        content_type = "application/json"
    ))
)]
#[salvo::handler]
pub(crate) async fn docs_index(res: &mut Response) {
    // The recursive walk reads a heading from every markdown file under the
    // root: blocking work, so it runs on the blocking pool (same pattern as
    // `job_records::get_job_records`).
    let entries = tokio::task::spawn_blocking(move || match canonical_root() {
        Some(root) => list_entries(&root),
        None => Vec::new(),
    })
    .await
    .unwrap_or_default();
    let payload = json!({
        "root": ROOT_LABEL,
        "entries": entries
            .iter()
            .map(|entry| json!({
                "path": entry.path.as_str(),
                "title": entry.title.as_str(),
                "bytes": entry.bytes,
            }))
            .collect::<Vec<_>>(),
    });
    let body = serde_json::to_vec(&payload)
        .unwrap_or_else(|_| br#"{"root":"docs","entries":[]}"#.to_vec());
    let mut response = Response::new();
    response.status_code(StatusCode::OK);
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    response.body = ResBody::Once(Bytes::from(body));
    *res = response;
}

/// `GET /v1/docs/{**path}`: the raw markdown bytes of one file.
// The tail wildcard is documented as one OpenAPI path parameter (`{path}`);
// its value may contain slashes.
#[utoipa::path(
    get,
    path = "/v1/docs/{path}",
    params(("path" = String, Path, description = "Markdown file path relative to the docs root")),
    responses(
        (
            status = 200,
            description = "Raw markdown bytes",
            content_type = "text/markdown"
        ),
        (status = 404, description = "Not a markdown file under the docs root")
    )
)]
#[salvo::handler]
pub(crate) async fn docs_file(req: &mut Request, res: &mut Response) {
    let Some(requested) = requested_path(req) else {
        *res = not_found();
        return;
    };
    let Some(segments) = safe_segments(&requested) else {
        *res = not_found();
        return;
    };
    // Canonicalize + confined resolve + file read are blocking: they run on
    // the blocking pool, keeping the identical not-found mapping on every
    // refusal path.
    let read = tokio::task::spawn_blocking(move || {
        canonical_root()
            .and_then(|root| resolve_under(&root, &segments))
            .and_then(|resolved| fs::read(&resolved).ok())
    })
    .await
    .unwrap_or_else(|err| {
        tracing::warn!(error = %err, "docs file task failed");
        None
    });
    let Some(bytes) = read else {
        *res = not_found();
        return;
    };
    let mut response = Response::new();
    response.status_code(StatusCode::OK);
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/markdown; charset=utf-8"),
    );
    response.body = ResBody::Once(Bytes::from(bytes));
    *res = response;
}

/// Resolve `segments` under `root`, rejecting anything that escapes it.
fn resolve_under(root: &Path, segments: &[String]) -> Option<PathBuf> {
    let mut candidate = root.to_path_buf();
    for segment in segments {
        candidate.push(segment.as_str());
    }
    let resolved = candidate.canonicalize().ok()?;
    (resolved.starts_with(root) && resolved.is_file() && is_markdown(&resolved)).then_some(resolved)
}

/// The `/v1` not-found envelope, same shape as the sibling read-only routes.
fn not_found() -> Response {
    openai_error_response(
        StatusCode::NOT_FOUND,
        "docs file not found".to_string(),
        None,
    )
}

/// The requested relative path: the wildcard parameter, else the raw URI.
fn requested_path(req: &Request) -> Option<String> {
    if let Some(value) = req.param::<String>("path")
        && !value.is_empty()
    {
        return Some(value);
    }
    // Fallback: the raw URI path without the `/v1/docs/` prefix, decoded
    // per segment so a percent-encoded separator cannot smuggle a path.
    let raw = req.uri().path().strip_prefix("/v1/docs/")?;
    let mut segments = Vec::new();
    for segment in raw.split('/') {
        segments.push(percent_decode(segment)?);
    }
    Some(segments.join("/"))
}

/// Split a requested path into safe segments, or reject it.
fn safe_segments(raw: &str) -> Option<Vec<String>> {
    if raw.is_empty() || raw.contains('\0') || raw.contains('\\') || raw.starts_with('/') {
        return None;
    }
    let mut segments = Vec::new();
    for segment in raw.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return None;
        }
        segments.push(segment.to_string());
    }
    let last = segments.last()?;
    if !is_markdown(Path::new(last.as_str())) {
        return None;
    }
    Some(segments)
}

/// Percent-decode one path segment (`%XX` only).
fn percent_decode(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            let high = (*bytes.get(index + 1)? as char).to_digit(16)?;
            let low = (*bytes.get(index + 2)? as char).to_digit(16)?;
            let byte = u8::try_from(high * 16 + low).ok()?;
            out.push(byte);
            index += 3;
        } else {
            out.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// True for a markdown file name.
fn is_markdown(path: &Path) -> bool {
    path.extension()
        .is_some_and(|extension| extension.to_string_lossy().eq_ignore_ascii_case("md"))
}

/// Every markdown file under the root, sorted by relative path.
fn list_entries(root: &Path) -> Vec<DocsEntry> {
    let mut entries = Vec::new();
    collect_entries(root, root, &mut entries);
    entries.sort_by(|left, right| left.path.cmp(&right.path));
    entries
}

/// Walk one directory, collecting its markdown files.
fn collect_entries(root: &Path, dir: &Path, entries: &mut Vec<DocsEntry>) {
    let Ok(read_dir) = fs::read_dir(dir) else {
        return;
    };
    for entry in read_dir.flatten() {
        let path = entry.path();
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_dir() {
            collect_entries(root, &path, entries);
            continue;
        }
        if !file_type.is_file() {
            continue;
        }
        let name = entry.file_name();
        if !is_markdown(Path::new(&name)) {
            continue;
        }
        let Ok(relative) = path.strip_prefix(root) else {
            continue;
        };
        let relative = relative
            .components()
            .map(|component| component.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/");
        entries.push(DocsEntry {
            path: relative,
            title: title_of(&path),
            bytes: fs::metadata(&path).map_or(0, |metadata| metadata.len()),
        });
    }
}

/// Text of the first `# ` heading in the file, else the file stem.
fn title_of(path: &Path) -> String {
    if let Ok(text) = fs::read_to_string(path) {
        for line in text.lines() {
            let trimmed = line.trim_start();
            if let Some(rest) = trimmed.strip_prefix("# ") {
                let title = rest.trim();
                if !title.is_empty() {
                    return title.to_string();
                }
            }
        }
    }
    path.file_stem()
        .map_or_default(|stem| stem.to_string_lossy().into_owned())
}

/// The docs browse routes.
pub fn router() -> Router {
    Router::new()
        .push(Router::with_path("v1/docs").get(docs_index))
        .push(Router::with_path("v1/docs/{**path}").get(docs_file))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fixture tree under the worktree `.tmp/`, unique per test process.
    struct Fixture {
        path: PathBuf,
    }

    impl Fixture {
        /// Build an empty fixture root.
        fn new(name: &str) -> Self {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../.tmp")
                .join(format!("docs-fixture-{}-{name}", std::process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("fixture root");
            Self { path }
        }

        /// Write one file below the fixture root.
        fn write(&self, relative: &str, body: &str) {
            let file = self.path.join(relative);
            if let Some(parent) = file.parent() {
                fs::create_dir_all(parent).expect("fixture dir");
            }
            fs::write(file, body).expect("fixture file");
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn safe_segments_rejects_escapes_and_non_markdown() {
        assert!(safe_segments("guide/configuration.md").is_some());
        assert!(safe_segments("../secret.md").is_none());
        assert!(safe_segments("guide/../../secret.md").is_none());
        assert!(safe_segments("/etc/passwd.md").is_none());
        assert!(safe_segments("guide\\configuration.md").is_none());
        assert!(safe_segments("guide/configuration.txt").is_none());
        assert!(safe_segments("").is_none());
    }

    #[test]
    fn listing_sorts_paths_and_reads_titles() {
        let fixture = Fixture::new("listing");
        fixture.write("guide/nested/deep.md", "no heading here\n");
        fixture.write("guide/configuration.md", "# Configuration\n\nbody\n");
        fixture.write("guide/notes.txt", "# Not markdown\n");

        let entries = list_entries(&fixture.path);
        let paths = entries
            .iter()
            .map(|entry| entry.path.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            paths,
            vec!["guide/configuration.md", "guide/nested/deep.md"]
        );
        assert_eq!(entries[0].title, "Configuration");
        assert_eq!(entries[1].title, "deep");
        assert_eq!(entries[0].bytes, 22);
    }

    #[test]
    fn percent_decode_rejects_malformed_escapes() {
        assert_eq!(
            percent_decode("guide%2Fconfiguration.md").as_deref(),
            Some("guide/configuration.md")
        );
        assert_eq!(percent_decode("%2e%2e").as_deref(), Some(".."));
        assert!(percent_decode("%zz").is_none());
        assert!(percent_decode("%2").is_none());
    }

    #[test]
    fn resolution_rejects_symlink_escape() {
        let fixture = Fixture::new("resolve");
        fixture.write("guide/configuration.md", "# Configuration\n");
        let root = fixture.path.canonicalize().expect("canonical fixture root");
        let inside = safe_segments("guide/configuration.md").expect("safe inside path");
        assert!(resolve_under(&root, &inside).is_some());

        let outside = fixture
            .path
            .parent()
            .expect("fixture parent")
            .join(format!("docs-outside-{}.md", std::process::id()));
        fs::write(&outside, "secret\n").expect("outside file");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, fixture.path.join("escape.md"))
                .expect("escape symlink");
            let escape = safe_segments("escape.md").expect("safe escape path");
            assert!(resolve_under(&root, &escape).is_none());
        }
        let _ = fs::remove_file(&outside);
    }
}
