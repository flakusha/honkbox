//! Private, bounded, content-addressed cache entries.
//!
//! One JSON envelope is the atomic commit record. Payload checksums, schema,
//! caller key, and TTL are verified on every read; corrupt state is a miss.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const CACHE_SCHEMA: &str = "honkbox.persistent-cache.v1";
const STALE_PART_AGE: Duration = Duration::from_hours(1);
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Serialize, Deserialize)]
struct Envelope<T> {
    schema: String,
    key: String,
    created_at_ms: u64,
    payload_sha256: String,
    payload: T,
}

pub(crate) struct PersistentCache {
    root: PathBuf,
    max_entries: usize,
    max_bytes: u64,
    ttl: Duration,
}

impl PersistentCache {
    pub(crate) fn try_new(
        data_dir: &Path,
        namespace: &str,
        max_entries: usize,
        max_bytes: u64,
        ttl: Duration,
    ) -> Result<Self, String> {
        if namespace.is_empty()
            || !namespace
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        {
            return Err(
                "cache namespace must contain only ASCII alphanumeric, '-' or '_'".to_owned(),
            );
        }
        if max_entries == 0 || max_bytes == 0 || ttl.is_zero() {
            return Err("cache entry, byte, and TTL limits must be nonzero".to_owned());
        }
        Ok(Self {
            root: data_dir.join("cache").join(namespace),
            max_entries,
            max_bytes,
            ttl,
        })
    }

    pub(crate) fn get<T: DeserializeOwned + Serialize>(
        &self,
        key: &str,
    ) -> Result<Option<T>, String> {
        let path = self.path_for(key);
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(format!("cannot read cache entry: {err}")),
        };
        let envelope: Envelope<T> = match serde_json::from_slice(&bytes) {
            Ok(envelope) => envelope,
            Err(err) => {
                let _ = fs::remove_file(&path);
                return Err(format!("invalid cache envelope: {err}"));
            }
        };
        if envelope.schema != CACHE_SCHEMA || envelope.key != key {
            let _ = fs::remove_file(&path);
            return Err("cache schema or key mismatch".to_owned());
        }
        let payload = serde_json::to_vec(&envelope.payload)
            .map_err(|err| format!("cannot encode cache payload for verification: {err}"))?;
        if sha256_hex(&payload) != envelope.payload_sha256 {
            let _ = fs::remove_file(&path);
            return Err("cache payload checksum mismatch".to_owned());
        }
        let now = now_ms();
        if envelope.created_at_ms > now.saturating_add(60_000) {
            let _ = fs::remove_file(&path);
            return Err("cache entry timestamp is in the future".to_owned());
        }
        if u128::from(now.saturating_sub(envelope.created_at_ms)) >= self.ttl.as_millis() {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }
        Ok(Some(envelope.payload))
    }

    pub(crate) fn put<T: Serialize>(&self, key: &str, payload: &T) -> Result<(), String> {
        let payload_bytes = serde_json::to_vec(payload)
            .map_err(|err| format!("cannot encode cache payload: {err}"))?;
        let envelope = Envelope {
            schema: CACHE_SCHEMA.to_owned(),
            key: key.to_owned(),
            created_at_ms: now_ms(),
            payload_sha256: sha256_hex(&payload_bytes),
            payload,
        };
        let bytes = serde_json::to_vec(&envelope)
            .map_err(|err| format!("cannot encode cache envelope: {err}"))?;
        if bytes.len() as u64 > self.max_bytes {
            return Err("cache entry exceeds the namespace byte budget".to_owned());
        }
        let path = self.path_for(key);
        write_atomic(&path, &bytes)?;
        self.cleanup_stale_parts();
        self.enforce_limits(key)
    }

    fn path_for(&self, key: &str) -> PathBuf {
        let digest =
            Sha256::digest(format!("honkbox/cache/v1\0{}\0{key}", self.root.display()).as_bytes());
        self.root.join(format!("{}.json", sha256_hex(&digest)))
    }

    fn cleanup_stale_parts(&self) {
        let Ok(entries) = fs::read_dir(&self.root) else {
            return;
        };
        let cutoff = SystemTime::now() - STALE_PART_AGE;
        for entry in entries.flatten() {
            let path = entry.path();
            if !path
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("part"))
            {
                continue;
            }
            if entry
                .metadata()
                .and_then(|meta| meta.modified())
                .is_ok_and(|modified| modified < cutoff)
            {
                let _ = fs::remove_file(path);
            }
        }
    }

    fn enforce_limits(&self, current_key: &str) -> Result<(), String> {
        let mut entries = Vec::new();
        let mut total_bytes = 0_u64;
        let Ok(files) = fs::read_dir(&self.root) else {
            return Ok(());
        };
        for file in files.flatten() {
            let path = file.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
                continue;
            }
            let Ok(metadata) = file.metadata() else {
                continue;
            };
            let Ok(bytes) = fs::read(&path) else {
                continue;
            };
            let Ok(envelope) = serde_json::from_slice::<Envelope<serde_json::Value>>(&bytes) else {
                let _ = fs::remove_file(path);
                continue;
            };
            if envelope.schema != CACHE_SCHEMA || self.path_for(&envelope.key) != path {
                let _ = fs::remove_file(path);
                continue;
            }
            total_bytes = total_bytes.saturating_add(metadata.len());
            entries.push((
                envelope.created_at_ms,
                envelope.key == current_key,
                envelope.key,
                path,
            ));
        }
        entries.sort_by(|left, right| {
            left.0
                .cmp(&right.0)
                .then_with(|| left.1.cmp(&right.1))
                .then_with(|| left.2.cmp(&right.2))
        });
        let mut count = entries.len();
        for (_, _, _, path) in entries {
            if count <= self.max_entries && total_bytes <= self.max_bytes {
                break;
            }
            let size = fs::metadata(&path).map_or(0, |meta| meta.len());
            if fs::remove_file(path).is_ok() {
                count = count.saturating_sub(1);
                total_bytes = total_bytes.saturating_sub(size);
            }
        }
        if count > self.max_entries || total_bytes > self.max_bytes {
            return Err("cache quota could not be enforced".to_owned());
        }
        Ok(())
    }
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| "cache path has no parent".to_owned())?;
    fs::create_dir_all(parent).map_err(|err| format!("cannot create cache directory: {err}"))?;
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| "cache path has no filename".to_owned())?;
    let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temp = parent.join(format!(".{name}.{}.{counter}.part", std::process::id()));
    let result: Result<(), String> = (|| {
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        let mut file = options
            .open(&temp)
            .map_err(|err| format!("cannot create cache temp file: {err}"))?;
        file.write_all(bytes)
            .map_err(|err| format!("cannot write cache temp file: {err}"))?;
        file.sync_all()
            .map_err(|err| format!("cannot sync cache temp file: {err}"))?;
        drop(file);
        fs::rename(&temp, path)
            .or_else(|err| {
                if cfg!(windows) && path.exists() {
                    fs::remove_file(path)?;
                    fs::rename(&temp, path)
                } else {
                    Err(err)
                }
            })
            .map_err(|err| format!("cannot commit cache entry: {err}"))?;
        #[cfg(unix)]
        if let Ok(directory) = File::open(parent) {
            let _ = directory.sync_all();
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn now_ms() -> u64 {
    u64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis(),
    )
    .unwrap_or(u64::MAX)
}
