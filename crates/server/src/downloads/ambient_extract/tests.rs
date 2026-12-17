use super::{ExtractError, extract_zip};
use std::io::Write;
use std::path::{Path, PathBuf};

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "honkbox-ambient-extract-{}-{label}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

fn write_zip(path: &Path, entries: &[(&str, &[u8])]) {
    let file = std::fs::File::create(path).expect("zip file");
    let mut writer = zip::ZipWriter::new(file);
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    for (name, data) in entries {
        writer.start_file(*name, options).expect("start entry");
        writer.write_all(data).expect("entry data");
    }
    writer.finish().expect("finish zip");
}

fn error_text(err: &ExtractError) -> String {
    err.to_string()
}

#[test]
fn extracts_files_into_subdirs_and_lists_them() {
    let dir = scratch("happy");
    let zip = dir.join("asset.zip");
    write_zip(
        &zip,
        &[
            ("Facade021A_4K_BaseColor.png", b"png-bytes"),
            ("maps/Facade021A_4K_Normal.png", b"normal-bytes"),
        ],
    );
    let out = dir.join("out");
    std::fs::create_dir_all(&out).expect("out dir");
    let size = std::fs::metadata(&zip).expect("zip meta").len();
    let rels = extract_zip(&zip, Some(size), &out).expect("extract");
    assert_eq!(
        rels,
        vec![
            "Facade021A_4K_BaseColor.png".to_owned(),
            "maps/Facade021A_4K_Normal.png".to_owned()
        ]
    );
    assert_eq!(
        std::fs::read(out.join("maps/Facade021A_4K_Normal.png")).expect("read back"),
        b"normal-bytes"
    );
}

#[test]
fn refuses_size_mismatch_against_listing() {
    let dir = scratch("size");
    let zip = dir.join("asset.zip");
    write_zip(&zip, &[("a.png", b"data")]);
    let out = dir.join("out");
    std::fs::create_dir_all(&out).expect("out dir");
    let err = extract_zip(&zip, Some(999), &out).expect_err("must refuse");
    assert!(
        error_text(&err).contains("does not match listing size"),
        "{err}"
    );
    assert!(!out.join("a.png").exists());
}

#[test]
fn refuses_parent_traversal_entry() {
    let dir = scratch("traversal");
    let zip = dir.join("asset.zip");
    write_zip(&zip, &[("../evil.png", b"evil")]);
    let out = dir.join("out");
    std::fs::create_dir_all(&out).expect("out dir");
    let err = extract_zip(&zip, None, &out).expect_err("must refuse");
    assert!(error_text(&err).contains("parent_traversal"), "{err}");
    assert!(!dir.join("evil.png").exists());
}

#[test]
fn refuses_symlink_entry_mode() {
    let dir = scratch("symlink");
    let zip = dir.join("asset.zip");
    write_zip(&zip, &[("link.png", b"/etc/passwd")]);
    // Repoint the central-directory external attributes at a symlink
    // mode (0o120777 << 16); ZipArchive reads modes from the central
    // directory, so this is exactly the metadata a hostile ZIP carries.
    let mut bytes = std::fs::read(&zip).expect("read zip");
    let signature = b"PK\x01\x02";
    let at = bytes
        .windows(4)
        .position(|window| window == signature)
        .expect("central directory");
    let external = ((0o120_777u32) << 16).to_le_bytes();
    bytes[at + 38..at + 42].copy_from_slice(&external);
    std::fs::write(&zip, &bytes).expect("rewrite zip");
    let out = dir.join("out");
    std::fs::create_dir_all(&out).expect("out dir");
    let err = extract_zip(&zip, None, &out).expect_err("must refuse");
    assert!(error_text(&err).contains("symlink"), "{err}");
    assert!(!out.join("link.png").exists());
}

#[test]
fn duplicate_entries_collapse_to_one_file() {
    let dir = scratch("dup");
    let zip = dir.join("asset.zip");
    // zip-rs refuses duplicate names at write time; rename the second
    // entry's header bytes (local + central) to collide instead —
    // exactly what a hostile archive would carry.
    write_zip(&zip, &[("a.png", b"one"), ("b.png", b"two")]);
    let mut bytes = std::fs::read(&zip).expect("read zip");
    let offsets: Vec<usize> = bytes
        .windows(5)
        .enumerate()
        .filter_map(|(i, w)| (w == b"b.png").then_some(i))
        .collect();
    for at in offsets {
        bytes[at] = b'a';
    }
    std::fs::write(&zip, &bytes).expect("rewrite zip");
    let out = dir.join("out");
    std::fs::create_dir_all(&out).expect("out dir");
    // zip-rs keys its central-directory map by entry name, so the
    // duplicate collapses at parse: exactly one `a.png` can land
    // (and the `seen` guard in `extract_zip` refuses any duplicate
    // that ever reaches the write loop). No second file, no error.
    let rels = extract_zip(&zip, None, &out).expect("extract");
    assert_eq!(rels, vec!["a.png".to_owned()]);
    let landed = std::fs::read(out.join("a.png")).expect("landed");
    assert!(landed == b"one" || landed == b"two", "{landed:?}");
}

#[test]
fn refuses_crc_corruption() {
    let dir = scratch("crc");
    let zip = dir.join("asset.zip");
    write_zip(
        &zip,
        &[("a.png", b"some compressible payload payload payload")],
    );
    let mut bytes = std::fs::read(&zip).expect("read zip");
    // Local header: PK\x03\x04, name len at +26, extra len at +28.
    let name_len = u16::from_le_bytes([bytes[26], bytes[27]]) as usize;
    let extra_len = u16::from_le_bytes([bytes[28], bytes[29]]) as usize;
    let data_at = 30 + name_len + extra_len;
    bytes[data_at + 2] ^= 0xFF;
    std::fs::write(&zip, &bytes).expect("rewrite zip");
    let out = dir.join("out");
    std::fs::create_dir_all(&out).expect("out dir");
    let err = extract_zip(&zip, None, &out).expect_err("must refuse");
    assert!(
        matches!(err, ExtractError::Malformed(_)),
        "expected malformed refusal, got {err}"
    );
}

#[test]
fn refuses_compression_bomb_ratio() {
    let dir = scratch("bomb");
    let zip = dir.join("asset.zip");
    let zeros = vec![0u8; 1 << 20];
    write_zip(&zip, &[("zeros.bin", &zeros)]);
    let out = dir.join("out");
    std::fs::create_dir_all(&out).expect("out dir");
    let err = extract_zip(&zip, None, &out).expect_err("must refuse");
    assert!(error_text(&err).contains("compression ratio"), "{err}");
    assert!(!out.join("zeros.bin").exists());
}
