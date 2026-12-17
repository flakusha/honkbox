use bytes::Bytes;

use super::multipart::MultipartParts;
use super::store::Registry;

#[test]
fn put_bytes_publishes_blob_and_dedups() {
    let base = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-artifacts-putbytes-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let reg = Registry::new(Some(base.clone()), 1024 * 1024);

    let bytes = b"the quick brown fox jumps over the lazy dog";
    let info = reg.put_bytes(bytes, "text/plain").expect("store bytes");
    assert_eq!(info.id, info.sha256);
    assert_eq!(info.size_bytes, bytes.len() as u64);
    assert_eq!(info.chunk_count, 1);
    assert_eq!(info.content_type, "text/plain");

    // Read back through the existing read path.
    let (path, size) = reg.stored_blob(&info.id).expect("stored blob");
    assert_eq!(size, bytes.len() as u64);
    assert_eq!(std::fs::read(&path).expect("read blob"), bytes.as_slice());

    // Sidecar published alongside the blob.
    let sidecar = Registry::sidecar_path(&base.join("artifacts"), &info.sha256);
    assert!(sidecar.exists());

    // Identical bytes are idempotent: still exactly one blob on disk.
    let again = reg.put_bytes(bytes, "text/plain").expect("store again");
    assert_eq!(again.id, info.id);
    let shard = path.parent().expect("shard dir");
    let blob_files: Vec<_> = std::fs::read_dir(shard)
        .expect("read shard")
        .filter_map(Result::ok)
        .filter(|entry| entry.file_name().to_string_lossy() == info.sha256.as_str())
        .collect();
    assert_eq!(blob_files.len(), 1, "identical bytes must leave one blob");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn multipart_parts_keep_binary_and_explicit_index() {
    let boundary = b"test-boundary".to_vec();
    let mut raw = b"--test-boundary\r\nx-chunk-index: 3\r\n\r\n".to_vec();
    raw.extend_from_slice(b"ab\r\n--test-boundary-not-a-delimiter\r\ncd");
    raw.extend_from_slice(b"\r\n--test-boundary\r\n\r\n\r\nlast");
    raw.extend_from_slice(b"\r\n--test-boundary--\r\n");
    let mut parser = MultipartParts::new(Bytes::from(raw), boundary);
    let first = parser.next_part().expect("first part").expect("some");
    assert_eq!(first.explicit_index, Some(3));
    assert_eq!(
        &first.data[..],
        b"ab\r\n--test-boundary-not-a-delimiter\r\ncd"
    );
    let second = parser.next_part().expect("second part").expect("some");
    assert_eq!(second.explicit_index, None);
    assert_eq!(&second.data[..], b"last");
    assert!(parser.next_part().expect("end").is_none());
}
