use super::*;
use honkbox_external_tools::scratch_dir;

/// Prod naming: `<path>.1` (os-string push, not an extension swap).
fn backup_of(path: &Path) -> PathBuf {
    let mut b = path.to_owned().into_os_string();
    b.push(".1");
    PathBuf::from(b)
}

fn temp_log(tag: &str) -> PathBuf {
    scratch_dir("log-rotate")
        .expect("scratch dir")
        .join(format!("{tag}.log"))
}

#[test]
fn small_file_not_rotated() {
    let path = temp_log("small");
    fs::write(&path, b"tiny").expect("write log");
    rotate_if_large(&path, 1024);
    assert!(path.exists(), "log kept");
    assert!(!backup_of(&path).exists(), "no backup");
    fs::remove_dir_all(path.parent().expect("parent")).ok();
}

#[test]
fn large_file_rotates_to_single_backup() {
    let path = temp_log("large");
    fs::write(&path, [0u8; 2048]).expect("write log");
    // Pre-seed an old backup: it must be overwritten, not merged.
    fs::write(backup_of(&path), b"old-backup").expect("seed backup");
    rotate_if_large(&path, 1024);
    assert!(!path.exists(), "oversized log rotated away");
    let backup = fs::read(backup_of(&path)).expect("backup");
    assert_eq!(backup.len(), 2048, "backup holds the rotated log");
    fs::remove_dir_all(path.parent().expect("parent")).ok();
}

#[test]
fn missing_file_is_noop() {
    let path = temp_log("missing");
    let _ = fs::remove_file(&path);
    rotate_if_large(&path, 0);
    assert!(!path.exists());
    fs::remove_dir_all(path.parent().expect("parent")).ok();
}

#[test]
fn writer_rotates_when_crossing_cap() {
    let path = temp_log("writer");
    let _ = fs::remove_file(&path);
    let _ = fs::remove_file(backup_of(&path));
    let mut w = RotatingLogFile::open(&path, 16).expect("open log");
    w.write_all(b"0123456789").expect("write");
    // This write crosses the 16-byte cap: the first 10 bytes move to
    // the backup, the new bytes land in a fresh file.
    w.write_all(b"abcdefghij").expect("write");
    w.flush().expect("flush");
    assert_eq!(fs::read(backup_of(&path)).expect("backup").len(), 10);
    assert_eq!(fs::read(&path).expect("current").len(), 10);
    fs::remove_dir_all(path.parent().expect("parent")).ok();
}

/// Log path derivation: arg > env-independent default under the data
/// dir; no data dir → `None` (stderr-only).
#[test]
fn log_file_resolves_under_data_dir() {
    let base = scratch_dir("log-base").expect("scratch dir");
    assert_eq!(
        resolve_log_file(Some(PathBuf::from("/explicit/log")), Some(&base)),
        Some(PathBuf::from("/explicit/log"))
    );
    assert_eq!(
        resolve_log_file(None, Some(&base)),
        Some(base.join("logs/honkbox.log"))
    );
    assert_eq!(resolve_log_file(None, None), None);
}
