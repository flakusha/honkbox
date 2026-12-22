//! SQLite-backed cache of the file-walk catalog (`db`).
//!
//! The file walk (`crate::catalog`) remains the **source of truth**; this
//! module is an incremental cache for offline reads only. After a successful
//! scan the caller upserts the fresh entries and prunes rows whose files no
//! longer exist. When roots are unavailable the server may fall back to
//! `load_entries` so `GET /v1/models` still reports the last-known catalog.
//!
//! Operator model bindings (REQ-2) round-trip the same way so a restart with
//! empty roots still serves cached aliases + capability overrides:
//! `sync_bindings` replace-all-writes the `aliases` (alias→slug) and
//! `entry_overrides` (per-slug kind + capabilities JSON) tables from the
//! server's operator config after a successful scan; `load_bindings` reads
//! them back for the offline fallback. The tables are caches of the operator
//! config — never derived from filenames. Orphan alias rows (slug pruned by
//! `prune_missing_roots`) are skipped by the caller when the slug has no
//! cached entry.
//!
//! DB path resolution: `HONKBOX_REGISTRY_DB` (absolute or relative path);
//! the values `"off"` and `""` disable persistence entirely (callers then
//! keep the exact pre-cache behavior). Unset falls back to a caller-supplied
//! default (the server passes `<data_dir>/registry.sqlite3`), so this crate
//! stays std-only and platform-neutral (no raw `HOME` read, which is unset
//! on Windows).
//!
//! Cached rows store the catalog identity columns only — `metadata`
//! (`GGUF`/safetensors headers) is re-probed from live files on the next real
//! scan and is `None` for cached entries. All failures are best-effort: the
//! cache never panics and never fails a scan; a corrupted DB file is deleted
//! and recreated on the next open (logged, not fatal).
//!
//! Follow-up (out of scope here): hf-hub integration for remote catalog
//! sources (network, user-agent, rate limits).

use std::path::{Path, PathBuf};

use rusqlite::Connection;

/// Current schema version of the `entries`/`aliases`/`entry_overrides`/`provenance` layout.
///
/// 4 adds the nullable `entries.components_json` column so split-GGUF part
/// components survive a restart; the 3 → 4 migration alters `entries` in
/// place, older/foreign schemas are dropped and recreated (the cache is
/// rebuildable).
pub const SCHEMA_VERSION: u32 = 4;

/// Env var selecting the cache DB path; `"off"` or `""` disables persistence.
pub const DB_ENV: &str = "HONKBOX_REGISTRY_DB";

/// Cache errors. Best-effort by contract: callers log and continue.
#[derive(Debug)]
pub enum DbError {
    /// SQLite failure (open, schema setup, or statement execution).
    Sqlite(rusqlite::Error),
    /// Filesystem failure (creating the DB parent dir, removing a corrupted
    /// file).
    Io(std::io::Error),
}

impl std::fmt::Display for DbError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DbError::Sqlite(e) => write!(f, "registry db: {e}"),
            DbError::Io(e) => write!(f, "registry db io: {e}"),
        }
    }
}

impl std::error::Error for DbError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            DbError::Sqlite(e) => Some(e),
            DbError::Io(e) => Some(e),
        }
    }
}

impl From<rusqlite::Error> for DbError {
    fn from(e: rusqlite::Error) -> Self {
        DbError::Sqlite(e)
    }
}

impl From<std::io::Error> for DbError {
    fn from(e: std::io::Error) -> Self {
        DbError::Io(e)
    }
}

/// Cache result alias.
pub type DbResult<T> = Result<T, DbError>;

/// Test/embedder override for the cache DB path.
enum Override {
    /// Normal resolution: env var, else the caller-supplied default.
    Auto,
    /// Forced resolution: `Set(None)` disables persistence outright (no
    /// env, no default read); `Set(Some(path))` forces the path.
    Set(Option<PathBuf>),
}

static DB_OVERRIDE: std::sync::RwLock<Override> = std::sync::RwLock::new(Override::Auto);

/// Override the cache DB resolution (see `Override` docs). Idempotent;
/// thread-safe.
pub fn set_db_override(path: Option<PathBuf>) {
    if let Ok(mut guard) = DB_OVERRIDE.write() {
        *guard = Override::Set(path);
    }
}

/// Pure core of [`env_db_path`] (testable without env mutation).
/// An unset `HONKBOX_REGISTRY_DB` falls back to `default`; a relative or
/// empty default is ignored (never a relative path in an arbitrary cwd).
fn db_path_from(value: Option<std::ffi::OsString>, default: Option<PathBuf>) -> Option<PathBuf> {
    match value {
        Some(v) if v == "off" || v.is_empty() => None,
        Some(v) => Some(PathBuf::from(v)),
        None => default.filter(|p| p.is_absolute()),
    }
}

/// Resolve the cache DB path from the environment.
///
/// A [`set_db_override`] value wins. Returns `None` when persistence is
/// disabled (`HONKBOX_REGISTRY_DB` is `"off"` or empty, or no usable
/// default was supplied); otherwise the configured path or `default`.
#[must_use]
pub fn env_db_path(default: Option<PathBuf>) -> Option<PathBuf> {
    if let Ok(guard) = DB_OVERRIDE.read()
        && let Override::Set(path) = &*guard
    {
        return path.clone();
    }
    db_path_from(std::env::var_os(DB_ENV), default)
}

/// Handle to the registry cache DB (WAL mode, schema-validated on open).
pub struct Db {
    conn: Connection,
}

/// DDL shared by bootstrap and version migration.
const SCHEMA_SQL: &str = "CREATE TABLE IF NOT EXISTS meta (
     key TEXT PRIMARY KEY,
     value TEXT NOT NULL
 ) WITHOUT ROWID;
 CREATE TABLE IF NOT EXISTS entries (
     slug TEXT PRIMARY KEY,
     kind TEXT NOT NULL,
     category TEXT NOT NULL,
     path TEXT NOT NULL,
     bytes INTEGER NOT NULL,
     size_ts INTEGER NOT NULL,
     components_json TEXT
 );
 CREATE TABLE IF NOT EXISTS aliases (
     alias TEXT PRIMARY KEY,
     slug TEXT NOT NULL
 );
 CREATE TABLE IF NOT EXISTS entry_overrides (
     slug TEXT PRIMARY KEY,
     capabilities TEXT NOT NULL
 );
 CREATE TABLE IF NOT EXISTS provenance (
     slug TEXT PRIMARY KEY,
     schema_version INTEGER NOT NULL,
     probe_version INTEGER NOT NULL,
     probed_at INTEGER NOT NULL,
     record_json TEXT NOT NULL
 );";

/// One cached alias binding: `alias` resolves to the entry with `slug`
/// (operator-declared; never filename-derived). Rows are stored per slug in
/// declaration order so the first row of a slug is the served `id`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AliasRow {
    /// The operator-declared request alias.
    pub alias: String,
    /// Registry slug owning the alias.
    pub slug: String,
}

/// One cached per-entry override: the operator capability declaration as a
/// JSON object (`{"chat":false,…}`; only the declared keys are present).
/// Parsed by the caller — the cache stays schema-agnostic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntryOverride {
    /// Registry slug the override applies to.
    pub slug: String,
    /// Serialized [`crate`] caller capability declaration.
    pub capabilities_json: String,
}

impl Db {
    /// Open (creating if missing) the cache DB at `path`.
    ///
    /// Parent dirs are created as needed. A corrupted DB file is removed
    /// (plus its `-wal`/`-shm` siblings) and recreated with a warning —
    /// opening never fails hard on a bad cache file. A foreign or older
    /// schema version is dropped and recreated.
    pub fn open(path: &Path) -> DbResult<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        match Self::open_valid(path) {
            Ok(db) => Ok(db),
            Err(e) => {
                tracing::warn!(%e, path = %path.display(), "registry cache db unusable; recreating");
                for suffix in ["", "-wal", "-shm"] {
                    let mut p = path.as_os_str().to_owned();
                    p.push(suffix);
                    match std::fs::remove_file(Path::new(&p)) {
                        Ok(()) | Err(_) => {}
                    }
                }
                Self::open_valid(path)
            }
        }
    }

    /// Open the DB from [`env_db_path`]; `Ok(None)` when persistence is
    /// disabled (callers keep the exact no-cache behavior). `default` is
    /// the caller's `<data_dir>/registry.sqlite3` (absolute; see the module
    /// docs).
    pub fn open_from_env(default: Option<&Path>) -> DbResult<Option<Self>> {
        env_db_path(default.map(Path::to_path_buf)).map_or(Ok(None), |p| Self::open(&p).map(Some))
    }

    /// Raw open + schema bootstrap; errors distinguish corruption for [`Db::open`].
    fn open_valid(path: &Path) -> DbResult<Self> {
        let conn = Connection::open(path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.execute_batch(SCHEMA_SQL)?;
        let version = conn
            .query_row(
                "SELECT value FROM meta WHERE key = 'schema_version'",
                [],
                |r| r.get::<_, String>(0),
            )
            .map(Some)
            .or_else(|e| {
                if e == rusqlite::Error::QueryReturnedNoRows {
                    Ok(None)
                } else {
                    Err(e)
                }
            })
            .map_or(None, |v| v.and_then(|s| s.parse::<u32>().ok()));
        if version == Some(SCHEMA_VERSION - 1) {
            // 3 → 4: add `entries.components_json` in place; cached entries
            // (and their provenance) survive the bump.
            migrate_entries_add_components(&conn)?;
            conn.execute(
                "INSERT OR REPLACE INTO meta VALUES ('schema_version', ?1)",
                [SCHEMA_VERSION.to_string()],
            )?;
        } else if version != Some(SCHEMA_VERSION) {
            // From-empty bootstraps here (no version row); older/foreign
            // schemas are dropped wholesale — the cache is rebuildable.
            conn.execute_batch(&format!(
                "DROP TABLE IF EXISTS entries; DROP TABLE IF EXISTS aliases; \
                 DROP TABLE IF EXISTS entry_overrides; DROP TABLE IF EXISTS provenance; \
                 DROP TABLE IF EXISTS meta; {SCHEMA_SQL}\
                 INSERT OR REPLACE INTO meta VALUES ('schema_version', '{SCHEMA_VERSION}');"
            ))?;
        }
        Ok(Self { conn })
    }

    /// Upsert catalog entries keyed by slug. Path, size, kind, or the
    /// file's modification-time stamp changes invalidate provenance — a
    /// same-size in-place replacement moves the mtime, so its verdict must
    /// re-validate. The stamp lives in the existing `size_ts` column (its
    /// meaning tightens from "scan wall-clock" to "observed file mtime in
    /// nanoseconds"; databases from older builds re-validate once on the
    /// first scan after the change). A missing or unreadable file stamps
    /// `0`. The whole batch is one transaction; `now_ts` is superseded by
    /// the per-file stamp and kept for call-site compatibility.
    pub fn upsert_entries(&self, entries: &[crate::CatalogEntry], _now_ts: u64) -> DbResult<()> {
        let tx = self.conn.unchecked_transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO entries (slug, kind, category, path, bytes, size_ts, components_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                 ON CONFLICT(slug) DO UPDATE SET
                     kind = excluded.kind,
                     category = excluded.category,
                     path = excluded.path,
                     bytes = excluded.bytes,
                     size_ts = excluded.size_ts,
                     components_json = excluded.components_json",
            )?;
            for e in entries {
                let path = e.path.to_string_lossy();
                // Empty vec → NULL: ungrouped entries carry no components row.
                let components_json = components_json_for(e);
                let bytes = i64::try_from(e.bytes).unwrap_or(i64::MAX);
                // SQLite (rusqlite ToSql) has no u64 binding: clamp the
                // nanosecond mtime stamp to i64 like the bytes field above.
                let stamp = i64::try_from(entry_mtime_nanos(&e.path)).unwrap_or(i64::MAX);
                let unchanged = tx
                    .query_row(
                        "SELECT 1 FROM entries WHERE slug = ?1 AND path = ?2 AND bytes = ?3 \
                         AND kind = ?4 AND size_ts = ?5",
                        rusqlite::params![
                            e.slug.as_str(),
                            path.as_ref(),
                            bytes,
                            kind_str(e.kind),
                            stamp
                        ],
                        |_| Ok(()),
                    )
                    .is_ok();
                if !unchanged {
                    tx.execute("DELETE FROM provenance WHERE slug = ?1", [&e.slug])?;
                }
                stmt.execute((
                    e.slug.as_str(),
                    kind_str(e.kind),
                    e.category.as_str(),
                    path.as_ref(),
                    bytes,
                    stamp,
                    components_json.as_deref(),
                ))?;
            }
            // Orphan verdicts (entry removed) must not outlive the catalog.
            tx.execute(
                "DELETE FROM provenance WHERE NOT EXISTS (
                     SELECT 1 FROM entries WHERE entries.slug = provenance.slug
                 )",
                [],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Load all cached entries (slug-sorted; `metadata` is `None` — see the
    /// module docs). An empty cache yields an empty vector.
    pub fn load_entries(&self) -> DbResult<Vec<crate::CatalogEntry>> {
        let mut stmt = self.conn.prepare(
            "SELECT slug, kind, category, path, bytes, components_json
                 FROM entries ORDER BY slug",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, i64>(4)?,
                r.get::<_, Option<String>>(5)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (slug, kind, category, path, bytes, components_json) = row?;
            let components = parse_components_json(&slug, components_json);
            out.push(crate::CatalogEntry {
                slug,
                kind: parse_kind(&kind),
                category,
                path: PathBuf::from(path),
                bytes: u64::try_from(bytes.max(0)).unwrap_or(0),
                metadata: None,
                detection: None,
                components,
            });
        }
        Ok(out)
    }

    /// Replace-all write of provenance verdicts keyed by registry slug.
    /// `probed_at` lives in its own column because canonical JSON excludes it.
    pub fn upsert_provenance(
        &self,
        records: &[crate::provenance::ProvenanceRecord],
    ) -> DbResult<()> {
        let tx = self.conn.unchecked_transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO provenance (slug, schema_version, probe_version, probed_at, record_json)
                 VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT(slug) DO UPDATE SET
                     schema_version = excluded.schema_version,
                     probe_version = excluded.probe_version,
                     probed_at = excluded.probed_at,
                     record_json = excluded.record_json",
            )?;
            for record in records {
                stmt.execute((
                    record.slug.as_str(),
                    i64::from(record.schema_version),
                    i64::from(record.probe_version),
                    i64::try_from(record.probed_at).unwrap_or(i64::MAX),
                    record.canonical_json().as_str(),
                ))?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Load cached verdicts (slug-sorted). `slug` and `probed_at` are restored
    /// from their columns, independent of the JSON projection.
    pub fn load_provenance(&self) -> DbResult<Vec<crate::provenance::ProvenanceRecord>> {
        let mut stmt = self
            .conn
            .prepare("SELECT slug, probed_at, record_json FROM provenance ORDER BY slug")?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, String>(2)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (slug, probed_at, json) = row?;
            let mut record: crate::provenance::ProvenanceRecord = serde_json::from_str(&json)
                .map_err(|e| {
                    DbError::Sqlite(rusqlite::Error::FromSqlConversionFailure(
                        2,
                        rusqlite::types::Type::Text,
                        Box::new(e),
                    ))
                })?;
            record.slug = slug;
            record.probed_at = u64::try_from(probed_at.max(0)).unwrap_or(0);
            out.push(record);
        }
        Ok(out)
    }

    /// Replace-all write of the operator bindings: the `aliases` and
    /// `entry_overrides` tables mirror the caller's operator config after a
    /// successful scan, so the last-known bindings survive a restart with
    /// empty roots. One transaction: the pair is always consistent.
    pub fn sync_bindings(&self, aliases: &[AliasRow], overrides: &[EntryOverride]) -> DbResult<()> {
        let tx = self.conn.unchecked_transaction()?;
        tx.execute_batch("DELETE FROM aliases; DELETE FROM entry_overrides;")?;
        {
            let mut stmt = tx.prepare("INSERT INTO aliases (alias, slug) VALUES (?1, ?2)")?;
            for row in aliases {
                stmt.execute((row.alias.as_str(), row.slug.as_str()))?;
            }
        }
        {
            let mut stmt =
                tx.prepare("INSERT INTO entry_overrides (slug, capabilities) VALUES (?1, ?2)")?;
            for o in overrides {
                stmt.execute((o.slug.as_str(), o.capabilities_json.as_str()))?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Load the cached operator bindings (row-id sorted for determinism).
    /// Orphan alias rows (their slug was pruned) are dropped here so callers
    /// never see bindings without a cached entry.
    pub fn load_bindings(&self) -> DbResult<(Vec<AliasRow>, Vec<EntryOverride>)> {
        let live: std::collections::HashSet<String> = {
            let mut stmt = self.conn.prepare("SELECT slug FROM entries")?;
            let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
            rows.collect::<Result<_, _>>()?
        };
        let mut aliases: Vec<AliasRow> = {
            let mut stmt = self
                .conn
                .prepare("SELECT alias, slug FROM aliases ORDER BY rowid")?;
            let rows = stmt.query_map([], |r| {
                Ok(AliasRow {
                    alias: r.get(0)?,
                    slug: r.get(1)?,
                })
            })?;
            rows.collect::<Result<Vec<_>, _>>()?
        };
        aliases.retain(|row| live.contains(&row.slug));
        let mut overrides: Vec<EntryOverride> = {
            let mut stmt = self
                .conn
                .prepare("SELECT slug, capabilities FROM entry_overrides ORDER BY rowid")?;
            let rows = stmt.query_map([], |r| {
                Ok(EntryOverride {
                    slug: r.get(0)?,
                    capabilities_json: r.get(1)?,
                })
            })?;
            rows.collect::<Result<Vec<_>, _>>()?
        };
        overrides.retain(|o| live.contains(&o.slug));
        Ok((aliases, overrides))
    }

    /// Remove rows whose file no longer exists on disk; returns the number
    /// pruned.
    pub fn prune_missing_roots(&self) -> DbResult<usize> {
        let paths: Vec<(String, String)> = {
            let mut stmt = self.conn.prepare("SELECT slug, path FROM entries")?;
            let rows =
                stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
            rows.collect::<Result<Vec<_>, _>>()?
        };
        let mut pruned = 0;
        for (slug, path) in paths {
            if !Path::new(&path).exists() {
                self.conn
                    .execute("DELETE FROM entries WHERE slug = ?1", [&slug])?;
                self.conn
                    .execute("DELETE FROM provenance WHERE slug = ?1", [&slug])?;
                pruned += 1;
            }
        }
        Ok(pruned)
    }

    /// Row count (tests and diagnostics).
    #[must_use]
    pub fn count(&self) -> usize {
        self.conn
            .query_row("SELECT COUNT(*) FROM entries", [], |r| r.get::<_, i64>(0))
            .map_or(0, |n| usize::try_from(n).unwrap_or(0))
    }
}

/// The file's modification time in nanoseconds since the Unix epoch, or
/// `0` when the file is missing or its stamp is unavailable (an unreadable
/// stamp invalidates provenance like any other change: fail towards
/// re-validation, never towards stale trust).
fn entry_mtime_nanos(path: &std::path::Path) -> u64 {
    path.metadata()
        .and_then(|meta| meta.modified())
        .ok()
        .and_then(|modified| modified.duration_since(std::time::UNIX_EPOCH).ok())
        .and_then(|elapsed| u64::try_from(elapsed.as_nanos()).ok())
        .unwrap_or(0)
}

/// 3 → 4 migration: add the nullable `components_json` column to `entries`
/// when it is missing (guarded by `PRAGMA table_info`), preserving rows.
fn migrate_entries_add_components(conn: &Connection) -> DbResult<()> {
    let has_column = {
        let mut stmt = conn.prepare("PRAGMA table_info(entries)")?;
        let mut rows = stmt.query([])?;
        let mut found = false;
        while let Some(row) = rows.next()? {
            if row.get::<_, String>(1)? == "components_json" {
                found = true;
                break;
            }
        }
        found
    };
    if !has_column {
        conn.execute_batch("ALTER TABLE entries ADD COLUMN components_json TEXT;")?;
    }
    Ok(())
}

/// Serialize an entry’s split-GGUF components for the `components_json`
/// column; an empty list stores `NULL`. A serialization failure (cannot
/// happen for the plain field types) degrades to `NULL` with a warning — the
/// cache never fails a scan.
fn components_json_for(entry: &crate::CatalogEntry) -> Option<String> {
    if entry.components.is_empty() {
        return None;
    }
    match serde_json::to_string(&entry.components) {
        Ok(json) => Some(json),
        Err(err) => {
            tracing::warn!(%err, slug = %entry.slug, "registry cache: components_json encode failed; storing NULL");
            None
        }
    }
}

/// Deserialize the `components_json` column. `None` (absent column value) or
/// undecodable JSON yields an empty list — a load never fails on cache
/// content; the next scan repopulates.
fn parse_components_json(
    slug: &str,
    json: Option<String>,
) -> Vec<crate::split_gguf::SplitGgufComponent> {
    let Some(json) = json else {
        return Vec::new();
    };
    match serde_json::from_str(&json) {
        Ok(components) => components,
        Err(err) => {
            tracing::warn!(%err, slug, "registry cache: undecodable components_json; ignoring");
            Vec::new()
        }
    }
}

/// Canonical string for a [`crate::ModelKind`] (mirrors its `Serialize` impl).
fn kind_str(kind: crate::ModelKind) -> &'static str {
    match kind {
        crate::ModelKind::Llm => "llm",
        crate::ModelKind::Sd => "sd",
        crate::ModelKind::ControlNet => "controlnet",
        crate::ModelKind::Lora => "lora",
        crate::ModelKind::Embedding => "embedding",
        crate::ModelKind::Vae => "vae",
        crate::ModelKind::Stt => "stt",
        crate::ModelKind::Tts => "tts",
        crate::ModelKind::Ocr => "ocr",
        crate::ModelKind::TextEncoder => "text-encoder",
        crate::ModelKind::Tae => "tae",
        crate::ModelKind::VisionProjector => "vision-projector",
        crate::ModelKind::SpeculativeDecoder => "speculative-decoder",
        crate::ModelKind::Upscaler => "upscaler",
        crate::ModelKind::ControlLora => "control-lora",
        crate::ModelKind::IpAdapter => "ip-adapter",
        crate::ModelKind::Unknown => "unknown",
    }
}

/// Inverse of [`kind_str`]; unknown strings degrade to
/// [`crate::ModelKind::Unknown`] (the cache is advisory and the next scan
/// corrects it) instead of misfiling as `Sd`.
fn parse_kind(s: &str) -> crate::ModelKind {
    match s {
        "llm" => crate::ModelKind::Llm,
        "sd" => crate::ModelKind::Sd,
        "controlnet" => crate::ModelKind::ControlNet,
        "lora" => crate::ModelKind::Lora,
        "embedding" => crate::ModelKind::Embedding,
        "vae" => crate::ModelKind::Vae,
        "stt" => crate::ModelKind::Stt,
        "tts" => crate::ModelKind::Tts,
        "ocr" => crate::ModelKind::Ocr,
        "text-encoder" => crate::ModelKind::TextEncoder,
        "tae" => crate::ModelKind::Tae,
        "vision-projector" => crate::ModelKind::VisionProjector,
        "speculative-decoder" => crate::ModelKind::SpeculativeDecoder,
        "upscaler" => crate::ModelKind::Upscaler,
        "control-lora" => crate::ModelKind::ControlLora,
        "ip-adapter" => crate::ModelKind::IpAdapter,
        _ => crate::ModelKind::Unknown,
    }
}

#[cfg(test)]
#[path = "db/tests.rs"]
mod tests;
