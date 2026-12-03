//! A bundle's durable terminal publication, read the way consumers read it.
//! Publication writes artifacts, then the manifest, then the terminal
//! `status.json` LAST; the journal only trusts a `done` that still has its
//! manifest, so partial output is never promoted to success.

use std::path::Path;

/// The terminal publication state of one job bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Terminal {
    /// `status.json` is `done` and `manifest.json` is published.
    Done,
    /// `status.json` is `failed`.
    Failed,
    /// `status.json` is `cancelled`.
    Cancelled,
    /// `status.json` claims `done` while `manifest.json` is missing or
    /// unreadable: partial output, never a published result.
    Unpublished,
}

/// Read a bundle's terminal publication; `None` when it has no readable
/// terminal record (not written yet, still running, or corrupt).
pub fn terminal_status(bundle: &Path) -> Option<Terminal> {
    let bytes = std::fs::read(bundle.join("status.json")).ok()?;
    let status = serde_json::from_slice::<serde_json::Value>(&bytes)
        .ok()?
        .get("status")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)?;
    let published = std::fs::read(bundle.join("manifest.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .is_some_and(serde_json::Value::is_object);
    match status.as_str() {
        "done" if published => Some(Terminal::Done),
        "done" => Some(Terminal::Unpublished),
        "failed" => Some(Terminal::Failed),
        "cancelled" => Some(Terminal::Cancelled),
        _ => None,
    }
}
