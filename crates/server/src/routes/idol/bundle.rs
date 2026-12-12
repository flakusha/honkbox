//! Bundle bookkeeping: the sha256 chain over every artifact (name + digest
//! + bytes) and the turntable ring packing behind the splat job.

use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};
use tokio_util::sync::CancellationToken;

use super::IdolError;

#[cfg(unix)]
use super::{IdolSettings, OUTPUT_CAMERA, OUTPUT_PLY, TURNTABLE_EDGE, TURNTABLE_VIEWS};

/// One bundle file recorded as name + sha256 + bytes (the sha chain links).
pub(super) fn record(path: &Path) -> Result<Value, IdolError> {
    let bytes = std::fs::read(path)
        .map_err(|err| IdolError::Io(format!("read {}: {err}", path.display())))?;
    let name = path
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or_default()
        .to_owned();
    Ok(json!({ "name": name, "sha256": sha256_hex(&bytes), "bytes": bytes.len() }))
}

/// Lowercase hex SHA-256 of `bytes` (the same digest form the artifacts
/// store and the other bundle sidecars use).
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut hex = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

/// Render the turntable ring from the bundle's `.ply` + camera seed and
/// pack it into `turntable/output_turntable.webp` (the splat job), off the
/// async runtime; the caller's cancel state seeds the pack's stop flag.
///
/// # Errors
/// [`IdolError::Io`] when the packing task cannot run;
/// [`IdolError::Turntable`] when the splat job fails.
#[cfg(unix)]
pub(super) async fn pack_turntable(
    bundle: &Path,
    settings: &IdolSettings,
    cancel: &CancellationToken,
) -> Result<Value, IdolError> {
    let turntable_dir: PathBuf = bundle.join("turntable");
    let splat_job = honkbox_external_tools::splat_turntable::SplatJob {
        ply: bundle.join(OUTPUT_PLY),
        camera_seed: Some(bundle.join(OUTPUT_CAMERA)),
        output_dir: turntable_dir,
        views: TURNTABLE_VIEWS,
        width: TURNTABLE_EDGE,
        height: TURNTABLE_EDGE,
        binary: settings.vkgs.clone(),
        ffmpeg: settings.ffmpeg.clone(),
    };
    let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(cancel.is_cancelled()));
    let watcher = {
        let flag = flag.clone();
        let cancel = cancel.clone();
        tokio::spawn(async move {
            while !cancel.is_cancelled() {
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            }
            flag.store(true, std::sync::atomic::Ordering::SeqCst);
        })
    };
    let packed = tokio::task::spawn_blocking(move || {
        honkbox_external_tools::splat_turntable::run(&splat_job, &flag)
    })
    .await;
    watcher.abort();
    packed
        .map_err(|err| IdolError::Io(format!("turntable task failed: {err}")))?
        .map_err(|err| IdolError::Turntable(err.to_string()))
}
