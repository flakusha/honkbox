use std::fmt::Write as _;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};

use honkbox_api_types::DownloadKind;

/// Download kinds, in metrics-slot order.
const KIND_LABELS: [&str; 7] = ["llm", "sd", "stt", "tts", "upscaler", "asset", "ocr"];

/// `honkbox_download_bytes_total{kind}` grid (`llm`, `sd`, `stt`, `tts`,
/// `upscaler`, `asset`, `ocr`).
pub(super) static DOWNLOAD_BYTES: LazyLock<[AtomicU64; 7]> =
    LazyLock::new(|| [const { AtomicU64::new(0) }; 7]);
/// `honkbox_download_failures_total{kind}` grid, same slot order.
pub(super) static DOWNLOAD_FAILURES: LazyLock<[AtomicU64; 7]> =
    LazyLock::new(|| [const { AtomicU64::new(0) }; 7]);

/// Metrics slot for a download kind (index into `KIND_LABELS`/grids).
pub(super) fn kind_slot(kind: DownloadKind) -> usize {
    match kind {
        DownloadKind::Llm => 0,
        DownloadKind::Sd => 1,
        DownloadKind::Stt => 2,
        DownloadKind::Tts => 3,
        DownloadKind::Upscaler => 4,
        DownloadKind::Asset => 5,
        DownloadKind::Ocr => 6,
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

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use honkbox_api_types::DownloadKind;

    use super::{KIND_LABELS, kind_slot};

    /// Every `DownloadKind` variant, listed explicitly so a newly added
    /// variant breaks this test until it is updated.
    const ALL_KINDS: [DownloadKind; 7] = [
        DownloadKind::Llm,
        DownloadKind::Sd,
        DownloadKind::Stt,
        DownloadKind::Tts,
        DownloadKind::Upscaler,
        DownloadKind::Asset,
        DownloadKind::Ocr,
    ];

    /// Exhaustive match over `DownloadKind`; adding a variant fails to
    /// compile here, forcing the slot map and label list to be revisited.
    fn exhaustive_slot(k: DownloadKind) -> usize {
        match k {
            DownloadKind::Llm => 0,
            DownloadKind::Sd => 1,
            DownloadKind::Stt => 2,
            DownloadKind::Tts => 3,
            DownloadKind::Upscaler => 4,
            DownloadKind::Asset => 5,
            DownloadKind::Ocr => 6,
        }
    }

    #[test]
    fn kind_labels_match_slot_order() {
        assert_eq!(
            KIND_LABELS,
            ["llm", "sd", "stt", "tts", "upscaler", "asset", "ocr"]
        );
    }

    #[test]
    fn kind_slots_cover_all_variants() {
        // Wire labels come from `serde(rename_all = "lowercase")` on the
        // enum, so each variant serializes to its lowercased name.
        let expected = ["llm", "sd", "stt", "tts", "upscaler", "asset", "ocr"];
        for kind in ALL_KINDS {
            let slot = kind_slot(kind);
            assert!(
                slot < KIND_LABELS.len(),
                "slot {slot} out of range for {kind:?}"
            );
            assert_eq!(KIND_LABELS[slot], expected[slot], "slot {slot} label");
            assert_eq!(exhaustive_slot(kind), slot);
        }
    }

    #[test]
    fn kind_slots_are_distinct() {
        let slots: HashSet<usize> = ALL_KINDS.into_iter().map(kind_slot).collect();
        assert_eq!(slots.len(), KIND_LABELS.len());
    }
}
