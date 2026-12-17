use std::fmt::Write as _;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};

use honkbox_api_types::DownloadKind;

/// Download kinds, in metrics-slot order.
const KIND_LABELS: [&str; 6] = ["llm", "sd", "stt", "tts", "upscaler", "asset"];

/// `honkbox_download_bytes_total{kind}` grid (`llm`, `sd`, `stt`, `tts`, `upscaler`).
pub(super) static DOWNLOAD_BYTES: LazyLock<[AtomicU64; 6]> =
    LazyLock::new(|| [const { AtomicU64::new(0) }; 6]);
/// `honkbox_download_failures_total{kind}` grid, same slot order.
pub(super) static DOWNLOAD_FAILURES: LazyLock<[AtomicU64; 6]> =
    LazyLock::new(|| [const { AtomicU64::new(0) }; 6]);

/// Metrics slot for a download kind (index into `KIND_LABELS`/grids).
pub(super) fn kind_slot(kind: DownloadKind) -> usize {
    match kind {
        DownloadKind::Llm => 0,
        DownloadKind::Sd => 1,
        DownloadKind::Stt => 2,
        DownloadKind::Tts => 3,
        DownloadKind::Upscaler => 4,
        DownloadKind::Asset => 5,
    }
}

/// Prometheus exposition fragment for the download metric families; the
/// routes layer appends it to the `metrics::exposition` body.
pub(crate) fn exposition() -> String {
    let mut out = String::new();
    push_family(
        &mut out,
        "honkbox_download_bytes_total",
        "Bytes fetched into the managed models root, by kind.",
        "counter",
    );
    for (slot, label) in KIND_LABELS.iter().enumerate() {
        let _ = writeln!(
            out,
            "honkbox_download_bytes_total{{kind=\"{label}\"}} {}",
            DOWNLOAD_BYTES[slot].load(Ordering::Relaxed)
        );
    }
    push_family(
        &mut out,
        "honkbox_download_failures_total",
        "Failed downloads (transfer errors and checksum mismatches), by kind.",
        "counter",
    );
    for (slot, label) in KIND_LABELS.iter().enumerate() {
        let _ = writeln!(
            out,
            "honkbox_download_failures_total{{kind=\"{label}\"}} {}",
            DOWNLOAD_FAILURES[slot].load(Ordering::Relaxed)
        );
    }
    out
}

/// HELP + TYPE header lines for one metric family (mirrors `metrics.rs`).
fn push_family(out: &mut String, name: &str, help: &str, kind: &str) {
    let _ = write!(out, "# HELP {name} {help}\n# TYPE {name} {kind}\n");
}
