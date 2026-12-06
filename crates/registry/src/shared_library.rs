//! Shared model library semantics (`TASK-shared-model-library`).
//!
//! The library root is read-only to consumers: `LibraryCatalog::resolve`
//! reports a path, `admit` refuses a dangling/missing target, and
//! `plan_provision` describes the provisioning write without performing it.
//! User files are never copied or moved. Writing the library is the
//! provisioning route's job, not a consumer's.

use std::collections::HashMap;
use std::fmt;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::RootKind;

/// How one library entry is exposed to consumers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LibraryMethod {
    /// Filesystem symlink into the shared library root (Unix default).
    Symlink,
    /// JSON path reference where symlinks need privilege.
    ConfigPointer,
}

impl LibraryMethod {
    /// Stable wire label.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Symlink => "symlink",
            Self::ConfigPointer => "config-pointer",
        }
    }
}

/// Platform default: symlink on Unix, config pointer elsewhere.
#[must_use]
pub fn method_for_platform() -> LibraryMethod {
    if cfg!(unix) {
        LibraryMethod::Symlink
    } else {
        LibraryMethod::ConfigPointer
    }
}

/// Hash sidecar written next to a library target (`<target>.sha256.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibrarySidecar {
    /// Content digest of the target.
    pub sha256: String,
    /// Target byte length at hash time.
    pub bytes: u64,
    /// Target modification time in milliseconds since the Unix epoch.
    pub mtime: u64,
    /// Identity of the component that produced the sidecar.
    pub generator: String,
}

impl LibrarySidecar {
    /// Canonical JSON for the sidecar file.
    pub fn json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    /// Parse a sidecar file; derived-weight fingerprint schemas are [UNKNOWN]
    /// and deliberately not invented here.
    pub fn from_json(text: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(text)
    }
}

/// One typed error for library resolution and provisioning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LibraryError {
    code: &'static str,
    slug: String,
    detail: String,
}

impl LibraryError {
    fn new(code: &'static str, slug: &str, detail: impl Into<String>) -> Self {
        Self {
            code,
            slug: slug.to_owned(),
            detail: detail.into(),
        }
    }

    fn conflict(slug: &str, existing: &str, incoming: &str) -> Self {
        Self::new(
            "slug-conflict",
            slug,
            format!("existing digest {existing}, incoming digest {incoming}"),
        )
    }

    fn gone(slug: &str) -> Self {
        Self::new("gone", slug, "target is missing or a broken link")
    }

    fn missing(slug: &str) -> Self {
        Self::new("model-missing", slug, "no library target to admit")
    }

    fn invalid(slug: &str) -> Self {
        Self::new("invalid-slug", slug, "slug must be a relative path")
    }

    /// Stable named code (`slug-conflict`, `gone`, `model-missing`,
    /// `invalid-slug`).
    #[must_use]
    pub fn code(&self) -> &'static str {
        self.code
    }

    /// HTTP status the route should serve for this error.
    #[must_use]
    pub fn status(&self) -> u16 {
        match self.code {
            "slug-conflict" => 409,
            "gone" => 410,
            "model-missing" => 404,
            _ => 400,
        }
    }

    /// Whether the catalog should mark this entry `missing`.
    #[must_use]
    pub fn is_missing(&self) -> bool {
        self.code == "gone"
    }

    /// The slug that failed to resolve.
    #[must_use]
    pub fn slug(&self) -> &str {
        &self.slug
    }
}

impl fmt::Display for LibraryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: slug '{}' {}", self.code, self.slug, self.detail)
    }
}

impl std::error::Error for LibraryError {}

/// A resolved consumer view: identity and path only, never a write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedLibraryModel {
    /// Catalog slug.
    pub slug: String,
    /// Path the consumer may read.
    pub path: PathBuf,
    /// Content digest recorded at provisioning time.
    pub digest: String,
    /// Recorded hash sidecar.
    pub sidecar: LibrarySidecar,
    /// True when the catalog flagged a dangling target.
    pub missing: bool,
}

/// Read-only consumer catalog of shared library entries.
#[derive(Debug, Default)]
pub struct LibraryCatalog {
    records: HashMap<String, LibraryRecord>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LibraryRecord {
    target: PathBuf,
    digest: String,
    sidecar: LibrarySidecar,
    refcount: usize,
}

impl LibraryCatalog {
    /// Empty catalog.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one provisioned entry (the provisioning route owns this call).
    pub fn insert(
        &mut self,
        slug: impl Into<String>,
        target: impl Into<PathBuf>,
        digest: impl Into<String>,
        sidecar: LibrarySidecar,
    ) -> Result<(), LibraryError> {
        let slug = slug.into();
        if slug.is_empty() || slug.contains("..") {
            return Err(LibraryError::invalid(&slug));
        }
        self.records.insert(
            slug.clone(),
            LibraryRecord {
                target: target.into(),
                digest: digest.into(),
                sidecar,
                refcount: 1,
            },
        );
        Ok(())
    }

    /// Recorded digest of a slug, if present.
    #[must_use]
    pub fn digest(&self, slug: &str) -> Option<&str> {
        self.records.get(slug).map(|record| record.digest.as_str())
    }

    /// How many consumers reference the slug.
    #[must_use]
    pub fn refcount(&self, slug: &str) -> usize {
        self.records.get(slug).map_or(0, |record| record.refcount)
    }

    /// A repeat consumer of an already-provisioned slug dedupes by digest.
    pub fn note_reference(&mut self, slug: &str) {
        if let Some(record) = self.records.get_mut(slug) {
            record.refcount += 1;
        }
    }

    /// Resolve a catalog entry. A moved file or broken link is `410 gone`
    /// with the missing flag; there is no automatic re-download.
    pub fn resolve(&self, slug: &str) -> Result<ResolvedLibraryModel, LibraryError> {
        let record = self
            .records
            .get(slug)
            .ok_or_else(|| LibraryError::missing(slug))?;
        if !record.target.is_file() {
            return Err(LibraryError::gone(slug));
        }
        Ok(ResolvedLibraryModel {
            slug: slug.to_owned(),
            path: record.target.clone(),
            digest: record.digest.clone(),
            sidecar: record.sidecar.clone(),
            missing: false,
        })
    }

    /// Admission view: a dangling catalog entry is `404 model-missing`, never
    /// a silent fallback or an implicit download.
    pub fn admit(&self, slug: &str) -> Result<ResolvedLibraryModel, LibraryError> {
        match self.resolve(slug) {
            Err(err) if err.code == "gone" => Err(LibraryError::missing(slug)),
            other => other,
        }
    }
}

/// Describe a provisioning write without performing it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LibraryPlan {
    /// How the entry will be exposed to consumers.
    pub method: LibraryMethod,
    /// Library-root path of the new entry.
    pub path: PathBuf,
    /// True when the same digest was already provisioned.
    pub deduped: bool,
    /// Sidecar the provisioning route must write.
    pub sidecar: LibrarySidecar,
}

/// Route a slug into `<data>/Models/<category>/` and reject traversal;
/// the category is the registry scan root (`llm`, `comfy`, `stt`, `tts`, `ocr`).
pub fn library_path(data_dir: &Path, root: RootKind, slug: &str) -> Result<PathBuf, LibraryError> {
    let relative = slug.split_once(':').map_or(slug, |(_, rest)| rest);
    let path = Path::new(relative);
    if path.as_os_str().is_empty()
        || !path
            .components()
            .all(|component| matches!(component, Component::Normal(_)))
    {
        return Err(LibraryError::invalid(slug));
    }
    let category = match root {
        RootKind::Llm => "llm",
        RootKind::Comfy => "comfy",
        RootKind::Stt => "stt",
        RootKind::Tts => "tts",
        RootKind::Ocr => "ocr",
    };
    Ok(data_dir.join("Models").join(category).join(path))
}

/// Plan a provisioning write: same digest dedupes, a different digest for
/// the same slug conflicts, and a missing target is refused. No file is
/// created, copied or moved by this call.
pub fn plan_provision(
    data_dir: &Path,
    catalog: &LibraryCatalog,
    slug: &str,
    root: RootKind,
    target: &Path,
    digest: &str,
    sidecar: LibrarySidecar,
) -> Result<LibraryPlan, LibraryError> {
    let path = library_path(data_dir, root, slug)?;
    if !target.is_file() {
        return Err(LibraryError::missing(slug));
    }
    let deduped = match catalog.digest(slug) {
        Some(existing) if existing != digest => {
            return Err(LibraryError::conflict(slug, existing, digest));
        }
        Some(_) => true,
        None => false,
    };
    Ok(LibraryPlan {
        method: method_for_platform(),
        path,
        deduped,
        sidecar,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "honkbox-shared-library-{}-{tag}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sidecar() -> LibrarySidecar {
        LibrarySidecar {
            sha256: "digest-a".to_owned(),
            bytes: 7,
            mtime: 1_700_000_000_000,
            generator: "test-fixture".to_owned(),
        }
    }

    /// Platform method is selected without touching the user's file or the
    /// library root: planning is read-only.
    #[test]
    fn platform_method_and_plan_do_not_move_user_files() {
        let base = scratch("method");
        let target = base.join("payload.dat");
        std::fs::write(&target, b"payload").unwrap();
        let catalog = LibraryCatalog::new();
        let plan = plan_provision(
            &base.join("data"),
            &catalog,
            "comfy:shared/payload.dat",
            RootKind::Comfy,
            &target,
            "digest-a",
            sidecar(),
        )
        .unwrap();
        assert_eq!(plan.method, method_for_platform());
        assert_eq!(
            plan.method.label(),
            if cfg!(unix) {
                "symlink"
            } else {
                "config-pointer"
            }
        );
        assert_eq!(plan.path, base.join("data/Models/comfy/shared/payload.dat"));
        assert!(target.is_file(), "the user file stays where it was");
        assert!(!plan.path.exists(), "planning must not write the library");
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// Same digest dedupes and counts a second consumer.
    #[test]
    fn same_digest_dedupes_and_counts_references() {
        let base = scratch("dedupe");
        let target = base.join("payload.dat");
        std::fs::write(&target, b"payload").unwrap();
        let slug = "llm:shared/payload.dat";
        let mut catalog = LibraryCatalog::new();
        catalog
            .insert(slug, target.clone(), "digest-a", sidecar())
            .unwrap();
        let plan = plan_provision(
            &base.join("data"),
            &catalog,
            slug,
            RootKind::Llm,
            &target,
            "digest-a",
            sidecar(),
        )
        .unwrap();
        assert!(plan.deduped);
        catalog.note_reference(slug);
        assert_eq!(catalog.refcount(slug), 2);
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// A different digest under the same slug conflicts with a named code
    /// and both digests; the catalog is untouched.
    #[test]
    fn different_digest_conflict_names_both_digests() {
        let base = scratch("conflict");
        let target = base.join("payload.dat");
        std::fs::write(&target, b"payload").unwrap();
        let slug = "stt:shared/payload.dat";
        let mut catalog = LibraryCatalog::new();
        catalog
            .insert(slug, target.clone(), "digest-a", sidecar())
            .unwrap();
        let err = plan_provision(
            &base.join("data"),
            &catalog,
            slug,
            RootKind::Stt,
            &target,
            "digest-b",
            sidecar(),
        )
        .unwrap_err();
        assert_eq!(err.code(), "slug-conflict");
        assert_eq!(err.status(), 409);
        assert!(err.to_string().contains("digest-a"));
        assert!(err.to_string().contains("digest-b"));
        assert_eq!(catalog.digest(slug), Some("digest-a"));
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// A moved file is `410 gone` with the missing flag; admission refuses
    /// it with `404 model-missing` and never re-downloads.
    #[test]
    fn dangling_target_reports_gone_and_admission_refuses() {
        let base = scratch("dangling");
        let target = base.join("payload.dat");
        std::fs::write(&target, b"payload").unwrap();
        let slug = "tts:shared/payload.dat";
        let mut catalog = LibraryCatalog::new();
        catalog
            .insert(slug, target.clone(), "digest-a", sidecar())
            .unwrap();
        std::fs::remove_file(&target).unwrap();
        let gone = catalog.resolve(slug).unwrap_err();
        assert_eq!(gone.code(), "gone");
        assert_eq!(gone.status(), 410);
        assert!(gone.is_missing());
        let missing = catalog.admit(slug).unwrap_err();
        assert_eq!(missing.code(), "model-missing");
        assert_eq!(missing.status(), 404);
        assert!(!target.exists(), "no auto re-download");
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// Sidecar fields round-trip through the JSON file format.
    #[test]
    fn sidecar_fields_round_trip() {
        let json = sidecar().json().unwrap();
        for key in ["sha256", "bytes", "mtime", "generator"] {
            assert!(json.contains(&format!("\"{key}\"")));
        }
        assert_eq!(LibrarySidecar::from_json(&json).unwrap(), sidecar());
    }

    /// Library routing reuses the registry roots and rejects traversal.
    #[test]
    fn library_path_routes_by_root_and_rejects_unsafe_slug() {
        let data = Path::new("/data");
        for (root, slug, category) in [
            (RootKind::Llm, "llm:payload.dat", "llm"),
            (RootKind::Comfy, "comfy:payload.dat", "comfy"),
            (RootKind::Stt, "stt:payload.dat", "stt"),
            (RootKind::Tts, "tts:payload.dat", "tts"),
            (RootKind::Ocr, "ocr:payload.dat", "ocr"),
        ] {
            assert_eq!(
                library_path(data, root, slug).unwrap(),
                data.join("Models").join(category).join("payload.dat")
            );
        }
        assert!(library_path(data, RootKind::Comfy, "../outside").is_err());
        assert!(library_path(data, RootKind::Comfy, "comfy:").is_err());
    }
}
