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
    /// Filesystem hard link to a completed file on the same device.
    Hardlink,
    /// Staged, digest-verified copy with an atomic no-overwrite commit.
    VerifiedCopy,
    /// JSON path reference where symlinks need privilege.
    ConfigPointer,
}

impl LibraryMethod {
    /// Stable wire label.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Symlink => "symlink",
            Self::Hardlink => "hardlink",
            Self::VerifiedCopy => "verified-copy",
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

/// Suffix of the shared-library provisioning sidecar of a target.
///
/// Deliberately distinct from [`crate::artifact_meta::ARTIFACT_META_SUFFIX`]
/// (`.sha256.json`): the two files record different schemas about the same
/// target and must never collide or overwrite each other.
pub const LIBRARY_SIDECAR_SUFFIX: &str = ".library.json";

/// Provisioning sidecar written next to a library target
/// (`<target>.library.json`).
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

    fn invalid_source(slug: &str, detail: impl Into<String>) -> Self {
        Self::new("invalid-source", slug, detail)
    }

    fn symlink_escape(slug: &str, detail: impl Into<String>) -> Self {
        Self::new("symlink-escape", slug, detail)
    }

    fn cross_device_hardlink(slug: &str, detail: impl Into<String>) -> Self {
        Self::new("cross-device-hardlink", slug, detail)
    }

    fn no_replace_race(slug: &str, detail: impl Into<String>) -> Self {
        Self::new("no-replace-race", slug, detail)
    }

    fn dangling_export(slug: &str, detail: impl Into<String>) -> Self {
        Self::new("dangling-export", slug, detail)
    }

    fn verify_mismatch(slug: &str, detail: impl Into<String>) -> Self {
        Self::new("verify-mismatch", slug, detail)
    }

    fn io(slug: &str, op: &str, err: &std::io::Error) -> Self {
        Self::new("io-error", slug, format!("{op}: {err}"))
    }

    /// Stable named code (`slug-conflict`, `gone`, `model-missing`,
    /// `invalid-slug`, `invalid-source`, `symlink-escape`,
    /// `cross-device-hardlink`, `no-replace-race`, `dangling-export`,
    /// `verify-mismatch`, `io-error`, `unsupported-method`).
    #[must_use]
    pub fn code(&self) -> &'static str {
        self.code
    }

    /// HTTP status the route should serve for this error.
    #[must_use]
    pub fn status(&self) -> u16 {
        match self.code {
            "slug-conflict" | "cross-device-hardlink" | "no-replace-race" => 409,
            "gone" | "dangling-export" => 410,
            "model-missing" => 404,
            "io-error" | "verify-mismatch" => 500,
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

/// Describe a provisioning or export write without performing it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LibraryPlan {
    /// Slug the plan targets.
    pub slug: String,
    /// How the entry will be exposed to consumers.
    pub method: LibraryMethod,
    /// Library-root path of the new entry (destination for exports).
    pub path: PathBuf,
    /// True when the same digest was already provisioned.
    pub deduped: bool,
    /// Sidecar the provisioning route must write (or the export sidecar).
    pub sidecar: LibrarySidecar,
    /// Export only: canonical source path (never written or moved).
    pub source: Option<PathBuf>,
    /// Export only: SHA-256 hex of the source bytes.
    pub source_digest: Option<String>,
    /// Export only: byte length of the source file.
    pub source_bytes: Option<u64>,
    /// Export only: conflict action label (`create`, `skip`, `refuse`).
    pub conflict_action: &'static str,
    /// Export only: true when an existing destination is a dangling link.
    pub dangling: bool,
    /// Export only: true when execution created the destination.
    pub wrote: bool,
    /// Export only: sidecar path written next to the destination.
    pub sidecar_path: Option<PathBuf>,
    /// Export only: data dir used for containment re-checks.
    data_dir: Option<PathBuf>,
    /// Export only: digest already present at the destination on conflict.
    existing_digest: Option<String>,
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
    Ok(data_dir.join("Models").join(category_dir(root)).join(path))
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
        slug: slug.to_owned(),
        method: method_for_platform(),
        path,
        deduped,
        sidecar,
        source: None,
        source_digest: None,
        source_bytes: None,
        conflict_action: if deduped { "skip" } else { "create" },
        dangling: false,
        wrote: false,
        sidecar_path: None,
        data_dir: None,
        existing_digest: None,
    })
}

impl LibraryPlan {
    /// Plan an export (dry-run) without writing anything: validates the
    /// slug with [`library_path`], rejects symlinked destination ancestors
    /// that escape the library, hashes the source, and records the conflict
    /// action (`create`, `skip`, `refuse`) plus any dangling destination.
    pub fn plan_export(
        data_dir: &Path,
        root: RootKind,
        slug: &str,
        source: &Path,
        method: LibraryMethod,
    ) -> Result<Self, LibraryError> {
        let destination = library_path(data_dir, root, slug)?;
        validate_destination_parent(data_dir, &destination, slug)?;
        let link_meta = match std::fs::symlink_metadata(source) {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(LibraryError::missing(slug));
            }
            Err(err) => return Err(LibraryError::io(slug, "stat source", &err)),
        };
        let meta = match std::fs::metadata(source) {
            Ok(meta) => meta,
            Err(err)
                if err.kind() == std::io::ErrorKind::NotFound
                    && link_meta.file_type().is_symlink() =>
            {
                return Err(LibraryError::dangling_export(
                    slug,
                    format!("source symlink {} is dangling", source.display()),
                ));
            }
            Err(err) => return Err(LibraryError::io(slug, "stat source", &err)),
        };
        if !meta.is_file() {
            return Err(LibraryError::invalid_source(
                slug,
                format!("source {} is not a regular file", source.display()),
            ));
        }
        let canonical_source = std::fs::canonicalize(source)
            .map_err(|err| LibraryError::io(slug, "canonicalize source", &err))?;
        let (digest, bytes) = sha256_file(&canonical_source, slug)?;
        let mtime = meta
            .modified()
            .ok()
            .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |elapsed| {
                u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
            });
        let sidecar = LibrarySidecar {
            sha256: digest.clone(),
            bytes,
            mtime,
            generator: "honkbox-shared-library-export".to_owned(),
        };
        let sidecar_path = sidecar_path_for(&destination);
        let (conflict_action, dangling, existing_digest) =
            inspect_destination(&destination, &digest, slug)?;
        Ok(Self {
            slug: slug.to_owned(),
            method,
            path: destination,
            deduped: conflict_action == "skip",
            sidecar,
            source: Some(canonical_source),
            source_digest: Some(digest),
            source_bytes: Some(bytes),
            conflict_action,
            dangling,
            wrote: false,
            sidecar_path: Some(sidecar_path),
            data_dir: Some(data_dir.to_path_buf()),
            existing_digest,
        })
    }

    /// Execute a previously planned export. Fails closed on destination
    /// conflicts/races, dangling links, symlink escapes, cross-device
    /// hardlinks (never falling back to copy) and copy verification errors.
    /// The source is only read; nothing is written outside the library root.
    pub fn execute(&self) -> Result<Self, LibraryError> {
        let (Some(source), Some(digest), Some(bytes), Some(data_dir), Some(sidecar_path)) = (
            self.source.as_deref(),
            self.source_digest.as_deref(),
            self.source_bytes,
            self.data_dir.as_deref(),
            self.sidecar_path.as_deref(),
        ) else {
            return Err(LibraryError::new(
                "io-error",
                &self.slug,
                "plan is not an export plan",
            ));
        };
        validate_destination_parent(data_dir, &self.path, &self.slug)?;
        match self.conflict_action {
            "skip" => return self.verify_skip(digest),
            "refuse" => {
                if self.dangling {
                    return Err(LibraryError::dangling_export(
                        &self.slug,
                        format!("destination {} is a dangling symlink", self.path.display()),
                    ));
                }
                return Err(LibraryError::conflict(
                    &self.slug,
                    self.existing_digest.as_deref().unwrap_or("unknown"),
                    digest,
                ));
            }
            "create" => {}
            other => {
                return Err(LibraryError::new(
                    "io-error",
                    &self.slug,
                    format!("unknown conflict action {other}"),
                ));
            }
        }
        match std::fs::symlink_metadata(&self.path) {
            Ok(_) => {
                return Err(LibraryError::no_replace_race(
                    &self.slug,
                    format!(
                        "destination {} appeared after planning",
                        self.path.display()
                    ),
                ));
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(LibraryError::io(&self.slug, "stat destination", &err)),
        }
        ensure_parent_dirs(data_dir, &self.path, &self.slug)?;
        validate_destination_parent(data_dir, &self.path, &self.slug)?;
        match self.method {
            LibraryMethod::Symlink => create_symlink_export(self, source)?,
            LibraryMethod::Hardlink => create_hardlink_export(self, source)?,
            LibraryMethod::VerifiedCopy => create_copy_export(self, source, digest, bytes)?,
            LibraryMethod::ConfigPointer => create_pointer_export(self, source, digest, bytes)?,
        }
        if let Err(err) = write_sidecar(self, sidecar_path) {
            let _ = std::fs::remove_file(&self.path);
            return Err(err);
        }
        let mut outcome = self.clone();
        outcome.wrote = true;
        outcome.deduped = false;
        outcome.conflict_action = "create";
        Ok(outcome)
    }

    fn verify_skip(&self, digest: &str) -> Result<Self, LibraryError> {
        let meta = match std::fs::metadata(&self.path) {
            Ok(meta) => meta,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(LibraryError::no_replace_race(
                    &self.slug,
                    "planned skip target vanished",
                ));
            }
            Err(err) => return Err(LibraryError::io(&self.slug, "stat destination", &err)),
        };
        if !meta.is_file() {
            return Err(LibraryError::conflict(
                &self.slug,
                self.existing_digest.as_deref().unwrap_or("unknown"),
                digest,
            ));
        }
        let (existing, _) = sha256_file(&self.path, &self.slug)?;
        if existing != digest {
            return Err(LibraryError::conflict(&self.slug, &existing, digest));
        }
        Ok(self.clone())
    }
}

fn category_dir(root: RootKind) -> &'static str {
    match root {
        RootKind::Llm => "llm",
        RootKind::Comfy => "comfy",
        RootKind::Stt => "stt",
        RootKind::Tts => "tts",
        RootKind::Ocr => "ocr",
    }
}

fn sidecar_path_for(destination: &Path) -> PathBuf {
    let mut name = destination.as_os_str().to_os_string();
    name.push(LIBRARY_SIDECAR_SUFFIX);
    PathBuf::from(name)
}

fn sha256_file(path: &Path, slug: &str) -> Result<(String, u64), LibraryError> {
    use sha2::{Digest, Sha256};
    let mut file = std::fs::File::open(path)
        .map_err(|err| LibraryError::io(slug, "open for hashing", &err))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    let mut total = 0u64;
    loop {
        let read = std::io::Read::read(&mut file, &mut buffer)
            .map_err(|err| LibraryError::io(slug, "read for hashing", &err))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        total += u64::try_from(read).unwrap_or(u64::MAX);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    Ok((hex, total))
}

fn canonical_existing_prefix(path: &Path) -> PathBuf {
    let mut current = path;
    loop {
        if let Ok(canon) = std::fs::canonicalize(current) {
            return canon;
        }
        match current.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => current = parent,
            _ => return path.to_path_buf(),
        }
    }
}

/// Reject symlinked ancestors between `data_dir` and the destination parent,
/// and verify the resolved parent stays inside the resolved data dir.
fn validate_destination_parent(
    data_dir: &Path,
    destination: &Path,
    slug: &str,
) -> Result<(), LibraryError> {
    let parent = destination
        .parent()
        .ok_or_else(|| LibraryError::invalid_source(slug, "destination has no parent"))?;
    let relative = parent.strip_prefix(data_dir).map_err(|_| {
        LibraryError::symlink_escape(
            slug,
            format!(
                "destination {} is outside the data dir",
                destination.display()
            ),
        )
    })?;
    let mut current = data_dir.to_path_buf();
    for component in relative.components() {
        current.push(component);
        match std::fs::symlink_metadata(&current) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(LibraryError::symlink_escape(
                        slug,
                        format!("destination ancestor {} is a symlink", current.display()),
                    ));
                }
                if !meta.is_dir() {
                    return Err(LibraryError::io(
                        slug,
                        "destination ancestor is not a directory",
                        &std::io::Error::other(current.display().to_string()),
                    ));
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => break,
            Err(err) => return Err(LibraryError::io(slug, "stat destination ancestor", &err)),
        }
    }
    let base = canonical_existing_prefix(data_dir);
    let resolved = canonical_existing_prefix(parent);
    if !resolved.starts_with(&base) {
        return Err(LibraryError::symlink_escape(
            slug,
            format!(
                "destination parent {} resolves outside {}",
                parent.display(),
                data_dir.display()
            ),
        ));
    }
    Ok(())
}

fn ensure_parent_dirs(data_dir: &Path, destination: &Path, slug: &str) -> Result<(), LibraryError> {
    let parent = destination
        .parent()
        .ok_or_else(|| LibraryError::invalid_source(slug, "destination has no parent"))?;
    let relative = parent.strip_prefix(data_dir).map_err(|_| {
        LibraryError::symlink_escape(
            slug,
            format!(
                "destination {} is outside the data dir",
                destination.display()
            ),
        )
    })?;
    if let Err(err) = std::fs::create_dir_all(data_dir) {
        return Err(LibraryError::io(slug, "create data dir", &err));
    }
    let mut current = data_dir.to_path_buf();
    for component in relative.components() {
        current.push(component);
        match std::fs::symlink_metadata(&current) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(LibraryError::symlink_escape(
                        slug,
                        format!("destination ancestor {} is a symlink", current.display()),
                    ));
                }
                if !meta.is_dir() {
                    return Err(LibraryError::io(
                        slug,
                        "destination ancestor is not a directory",
                        &std::io::Error::other(current.display().to_string()),
                    ));
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                match std::fs::create_dir(&current) {
                    Ok(()) => {}
                    Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
                    Err(err) => {
                        return Err(LibraryError::io(slug, "create destination dir", &err));
                    }
                }
            }
            Err(err) => return Err(LibraryError::io(slug, "stat destination ancestor", &err)),
        }
    }
    Ok(())
}

fn inspect_destination(
    destination: &Path,
    source_digest: &str,
    slug: &str,
) -> Result<(&'static str, bool, Option<String>), LibraryError> {
    let meta = match std::fs::symlink_metadata(destination) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(("create", false, None));
        }
        Err(err) => return Err(LibraryError::io(slug, "stat destination", &err)),
    };
    if meta.file_type().is_symlink() {
        match std::fs::metadata(destination) {
            Ok(target) if target.is_file() => {}
            Ok(_) => return Ok(("refuse", false, None)),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok(("refuse", true, None));
            }
            Err(err) => return Err(LibraryError::io(slug, "stat destination symlink", &err)),
        }
    } else if !meta.is_file() {
        return Ok(("refuse", false, None));
    }
    let (existing, _) = sha256_file(destination, slug)?;
    if existing == source_digest {
        Ok(("skip", false, Some(existing)))
    } else {
        Ok(("refuse", false, Some(existing)))
    }
}

static EXPORT_SEQUENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const STAGING_ATTEMPTS: u32 = 16;

fn staging_path(
    destination: &Path,
    tag: &str,
    sequence: u64,
    slug: &str,
) -> Result<PathBuf, LibraryError> {
    let name = destination
        .file_name()
        .ok_or_else(|| LibraryError::invalid_source(slug, "destination has no file name"))?;
    let parent = destination
        .parent()
        .ok_or_else(|| LibraryError::invalid_source(slug, "destination has no parent"))?;
    Ok(parent.join(format!(
        "{}.export.{tag}.{}.{sequence}.tmp",
        name.to_string_lossy(),
        std::process::id()
    )))
}

fn create_staging_file(
    destination: &Path,
    tag: &str,
    slug: &str,
) -> Result<(PathBuf, std::fs::File), LibraryError> {
    for _ in 0..STAGING_ATTEMPTS {
        let sequence = EXPORT_SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let staging = staging_path(destination, tag, sequence, slug)?;
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&staging)
        {
            Ok(file) => return Ok((staging, file)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(LibraryError::io(slug, "create staging", &err)),
        }
    }
    Err(LibraryError::io(
        slug,
        "create staging",
        &std::io::Error::new(std::io::ErrorKind::AlreadyExists, "no unique staging name"),
    ))
}

fn commit_staged(staging: &Path, destination: &Path, slug: &str) -> Result<(), LibraryError> {
    match std::fs::hard_link(staging, destination) {
        Ok(()) => {
            sync_parent(destination);
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            Err(LibraryError::no_replace_race(
                slug,
                format!("destination {} already exists", destination.display()),
            ))
        }
        Err(err) => Err(LibraryError::io(slug, "commit staged export", &err)),
    }
}

#[cfg(unix)]
fn sync_parent(destination: &Path) {
    if let Some(parent) = destination.parent()
        && let Ok(dir) = std::fs::File::open(parent)
    {
        let _ = dir.sync_all();
    }
}

#[cfg(not(unix))]
fn sync_parent(_destination: &Path) {}

fn create_symlink_export(plan: &LibraryPlan, source: &Path) -> Result<(), LibraryError> {
    #[cfg(unix)]
    {
        for _ in 0..STAGING_ATTEMPTS {
            let sequence = EXPORT_SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let staging = staging_path(&plan.path, "symlink", sequence, &plan.slug)?;
            match std::os::unix::fs::symlink(source, &staging) {
                Ok(()) => {
                    let result = commit_staged(&staging, &plan.path, &plan.slug);
                    let _ = std::fs::remove_file(&staging);
                    return result;
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(err) => return Err(LibraryError::io(&plan.slug, "create symlink", &err)),
            }
        }
        Err(LibraryError::io(
            &plan.slug,
            "create symlink",
            &std::io::Error::new(std::io::ErrorKind::AlreadyExists, "no unique staging name"),
        ))
    }
    #[cfg(not(unix))]
    {
        let _ = source;
        Err(LibraryError::new(
            "unsupported-method",
            &plan.slug,
            "symlink export requires a Unix platform",
        ))
    }
}

fn create_hardlink_export(plan: &LibraryPlan, source: &Path) -> Result<(), LibraryError> {
    match std::fs::hard_link(source, &plan.path) {
        Ok(()) => {
            sync_parent(&plan.path);
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            Err(LibraryError::no_replace_race(
                &plan.slug,
                format!("destination {} already exists", plan.path.display()),
            ))
        }
        Err(err) if err.kind() == std::io::ErrorKind::CrossesDevices => {
            Err(LibraryError::cross_device_hardlink(
                &plan.slug,
                format!(
                    "hardlink {} -> {} crosses filesystems; no copy fallback",
                    source.display(),
                    plan.path.display()
                ),
            ))
        }
        Err(err) => Err(LibraryError::io(&plan.slug, "create hardlink", &err)),
    }
}

fn create_copy_export(
    plan: &LibraryPlan,
    source: &Path,
    expected_digest: &str,
    expected_bytes: u64,
) -> Result<(), LibraryError> {
    let (staging, mut out) = create_staging_file(&plan.path, "copy", &plan.slug)?;
    let result = (|| {
        copy_stream(source, &mut out, &plan.slug)?;
        out.sync_all()
            .map_err(|err| LibraryError::io(&plan.slug, "sync staging", &err))?;
        drop(out);
        let (actual_digest, actual_bytes) = sha256_file(&staging, &plan.slug)?;
        if actual_digest != expected_digest || actual_bytes != expected_bytes {
            return Err(LibraryError::verify_mismatch(
                &plan.slug,
                format!(
                    "staged copy digest {actual_digest} ({actual_bytes} bytes) does not match source {expected_digest} ({expected_bytes} bytes)"
                ),
            ));
        }
        commit_staged(&staging, &plan.path, &plan.slug)
    })();
    let _ = std::fs::remove_file(&staging);
    result
}

fn copy_stream(source: &Path, out: &mut std::fs::File, slug: &str) -> Result<(), LibraryError> {
    let mut src = std::fs::File::open(source)
        .map_err(|err| LibraryError::io(slug, "open source for copy", &err))?;
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let read = std::io::Read::read(&mut src, &mut buffer)
            .map_err(|err| LibraryError::io(slug, "read source for copy", &err))?;
        if read == 0 {
            break;
        }
        std::io::Write::write_all(out, &buffer[..read])
            .map_err(|err| LibraryError::io(slug, "write staged copy", &err))?;
    }
    std::io::Write::flush(out).map_err(|err| LibraryError::io(slug, "flush staged copy", &err))
}

fn create_pointer_export(
    plan: &LibraryPlan,
    source: &Path,
    digest: &str,
    bytes: u64,
) -> Result<(), LibraryError> {
    #[derive(serde::Serialize)]
    struct PointerDocument<'a> {
        target: String,
        sha256: &'a str,
        bytes: u64,
        method: &'static str,
    }
    let document = PointerDocument {
        target: source.display().to_string(),
        sha256: digest,
        bytes,
        method: plan.method.label(),
    };
    let content = serde_json::to_string(&document)
        .map_err(|err| LibraryError::new("io-error", &plan.slug, format!("pointer json: {err}")))?;
    let (staging, mut out) = create_staging_file(&plan.path, "pointer", &plan.slug)?;
    let result = (|| {
        std::io::Write::write_all(&mut out, content.as_bytes())
            .map_err(|err| LibraryError::io(&plan.slug, "write pointer", &err))?;
        std::io::Write::flush(&mut out)
            .and_then(|()| out.sync_all())
            .map_err(|err| LibraryError::io(&plan.slug, "sync pointer", &err))?;
        drop(out);
        commit_staged(&staging, &plan.path, &plan.slug)
    })();
    let _ = std::fs::remove_file(&staging);
    result
}

fn write_sidecar(plan: &LibraryPlan, sidecar_path: &Path) -> Result<(), LibraryError> {
    let content = plan
        .sidecar
        .json()
        .map_err(|err| LibraryError::new("io-error", &plan.slug, format!("sidecar json: {err}")))?;
    match std::fs::read(sidecar_path) {
        Ok(existing) if existing == content.as_bytes() => return Ok(()),
        Ok(_) => {
            return Err(LibraryError::no_replace_race(
                &plan.slug,
                format!("sidecar {} already exists", sidecar_path.display()),
            ));
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(LibraryError::io(&plan.slug, "read sidecar", &err)),
    }
    let (staging, mut out) = create_staging_file(sidecar_path, "sidecar", &plan.slug)?;
    let result = (|| {
        std::io::Write::write_all(&mut out, content.as_bytes())
            .map_err(|err| LibraryError::io(&plan.slug, "write sidecar", &err))?;
        std::io::Write::flush(&mut out)
            .and_then(|()| out.sync_all())
            .map_err(|err| LibraryError::io(&plan.slug, "sync sidecar", &err))?;
        drop(out);
        commit_staged(&staging, sidecar_path, &plan.slug)
    })();
    let _ = std::fs::remove_file(&staging);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        honkbox_residency::scratch_dir(&format!("shared-library-{tag}")).expect("scratch dir")
    }

    /// Admission-sidecar name for `target`, built from the public suffix.
    fn artifact_sidecar_path(target: &Path) -> PathBuf {
        let mut name = target.as_os_str().to_os_string();
        name.push(crate::artifact_meta::ARTIFACT_META_SUFFIX);
        PathBuf::from(name)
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

    /// An exported library target carries its provisioning sidecar under the
    /// distinct `.library.json` name; admitting the same target as a loose
    /// artifact writes the `.sha256.json` sidecar beside it. Both files
    /// coexist and both digests stay readable.
    #[test]
    fn library_and_admission_sidecars_coexist() {
        let base = scratch("coexist");
        let source = base.join("payload.dat");
        std::fs::write(&source, b"payload bytes").unwrap();
        let destination = base.join("data").join("Models/llm/payload.dat");
        let plan = LibraryPlan::plan_export(
            &base.join("data"),
            RootKind::Llm,
            "llm:payload.dat",
            &source,
            LibraryMethod::VerifiedCopy,
        )
        .unwrap();
        let digest = plan.source_digest.clone().unwrap();
        assert_ne!(
            plan.sidecar_path.as_deref().unwrap(),
            artifact_sidecar_path(&destination).as_path()
        );
        let executed = plan.execute().unwrap();
        assert!(executed.wrote);
        let library_sidecar = executed.sidecar_path.clone().unwrap();
        assert!(library_sidecar.ends_with("payload.dat.library.json"));

        let admitted = crate::artifact_meta::admit(&destination).unwrap();
        assert_eq!(admitted.sha256, digest);
        assert_eq!(
            admitted.state,
            crate::artifact_meta::ChecksumState::Verified
        );
        assert!(
            library_sidecar.is_file(),
            "library sidecar survives admission"
        );
        assert!(
            artifact_sidecar_path(&destination).is_file(),
            "admission sidecar exists beside it"
        );
        assert_eq!(
            crate::artifact_meta::checksum_state(&destination),
            crate::artifact_meta::ChecksumState::Verified
        );
        // A `local` admission record is never reused as publisher provenance.
        assert_eq!(crate::artifact_meta::sidecar_sha256(&destination), None);
        let parsed =
            LibrarySidecar::from_json(&std::fs::read_to_string(&library_sidecar).unwrap()).unwrap();
        assert_eq!(parsed.sha256, digest);
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// The admission reader stays fail-closed: a library-only sidecar (or
    /// garbage at the admission name) never satisfies `sidecar_sha256` /
    /// `checksum_state`, so a foreign schema can never pass as verified.
    #[test]
    fn admission_reader_refuses_foreign_and_garbage_sidecars() {
        let base = scratch("fail-closed");
        let target = base.join("payload.dat");
        std::fs::write(&target, b"payload bytes").unwrap();
        let library_sidecar = base.join("payload.dat.library.json");
        let foreign = LibrarySidecar {
            sha256: "aa".repeat(32),
            ..sidecar()
        };
        std::fs::write(&library_sidecar, foreign.json().unwrap()).unwrap();
        assert_eq!(
            crate::artifact_meta::checksum_state(&target),
            crate::artifact_meta::ChecksumState::Unknown
        );
        assert_eq!(crate::artifact_meta::sidecar_sha256(&target), None);
        std::fs::write(artifact_sidecar_path(&target), "{not json").unwrap();
        assert_eq!(
            crate::artifact_meta::checksum_state(&target),
            crate::artifact_meta::ChecksumState::Unknown
        );
        assert_eq!(crate::artifact_meta::sidecar_sha256(&target), None);
        std::fs::remove_dir_all(&base).unwrap();
    }
}
