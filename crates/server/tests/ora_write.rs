//! Focused tests for the deterministic ORA writer (TASK-ora-output).
//!
//! Everything is built in memory; the round-trip test includes the real
//! bounded reader so a writer change cannot silently produce an ORA the
//! server itself rejects.

#![allow(dead_code)]

#[path = "../src/container.rs"]
mod container;
#[path = "../src/ora.rs"]
mod ora;
#[path = "../src/ora_write.rs"]
mod ora_write;
#[path = "../src/raster.rs"]
mod raster;

use sha2::Digest as _;
use std::fmt::Write as _;
use std::io::{Cursor, Read as _};

use crate::ora::{OraLimits, flatten_ora, read_ora};
use crate::ora_write::{OraWriteError, OraWriteLimits, write_ora};

/// Writer caps used by the fixtures.
fn write_limits() -> OraWriteLimits {
    OraWriteLimits {
        max_layers: 16,
        max_pixels: 1 << 20,
        max_entry_bytes: 1 << 20,
        max_total_bytes: 4 << 20,
    }
}

/// Reader caps used by the round-trip fixtures.
fn read_limits() -> OraLimits {
    OraLimits {
        max_entries: 32,
        max_entry_bytes: 1 << 20,
        max_total_bytes: 4 << 20,
        max_layers: 16,
        max_pixels: 1 << 20,
    }
}

/// A solid-colour PNG.
fn png_solid(width: u32, height: u32, rgba: [u8; 4]) -> Vec<u8> {
    let pixels = image::RgbaImage::from_pixel(width, height, image::Rgba(rgba));
    let mut out = Vec::new();
    image::DynamicImage::ImageRgba8(pixels)
        .write_to(&mut Cursor::new(&mut out), image::ImageFormat::Png)
        .expect("fixture PNG");
    out
}

/// Two layers, bottom opaque red and top half-transparent green.
fn images() -> Vec<Vec<u8>> {
    vec![
        png_solid(3, 2, [255, 0, 0, 255]),
        png_solid(3, 2, [0, 255, 0, 128]),
    ]
}

/// Borrow a set of images as the writer's input.
fn refs(images: &[Vec<u8>]) -> Vec<&[u8]> {
    images.iter().map(Vec::as_slice).collect()
}

/// The SHA-256 of `bytes`, lowercase hex.
fn sha256_hex(bytes: &[u8]) -> String {
    sha2::Sha256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut out, byte| {
            write!(out, "{byte:02x}").expect("writing to a String cannot fail");
            out
        })
}

/// Read one archive entry to the end.
fn entry_bytes(archive: &mut zip::ZipArchive<Cursor<&Vec<u8>>>, name: &str) -> Vec<u8> {
    let mut entry = archive.by_name(name).expect("archive entry");
    let mut bytes = Vec::new();
    entry.read_to_end(&mut bytes).expect("entry bytes");
    bytes
}

#[test]
fn rerun_is_byte_identical() {
    let images = images();
    let first = write_ora(&refs(&images), &write_limits()).expect("first ORA");
    let second = write_ora(&refs(&images), &write_limits()).expect("second ORA");
    assert_eq!(first.bytes, second.bytes);
    assert_eq!(first.sha256, second.sha256);
    assert_eq!(first.layers.len(), second.layers.len());
}

#[test]
fn archive_entry_order_and_metadata_are_fixed() {
    let images = images();
    let result = write_ora(&refs(&images), &write_limits()).expect("ORA");
    let mut archive = zip::ZipArchive::new(Cursor::new(&result.bytes)).expect("ORA archive");
    let names = (0..archive.len())
        .map(|index| archive.by_index(index).expect("entry").name().to_owned())
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        [
            "mimetype",
            "stack.xml",
            "data/layer_0000.png",
            "data/layer_0001.png"
        ]
    );

    let mut mimetype = archive.by_index(0).expect("mimetype entry");
    assert_eq!(mimetype.compression(), zip::CompressionMethod::Stored);
    assert_eq!(mimetype.last_modified(), Some(zip::DateTime::default()));
    assert_eq!(mimetype.unix_mode().unwrap_or(0) & 0o777, 0o644);
    let mut bytes = Vec::new();
    mimetype.read_to_end(&mut bytes).expect("mimetype bytes");
    assert_eq!(bytes, b"image/openraster");
    drop(mimetype);

    // zip offers indexed mutable access only, so the index loop is intentional.
    #[allow(clippy::needless_range_loop)]
    for index in 1..archive.len() {
        let entry = archive.by_index(index).expect("layer entry");
        assert_eq!(entry.compression(), zip::CompressionMethod::Deflated);
        assert_eq!(entry.last_modified(), Some(zip::DateTime::default()));
        assert_eq!(entry.unix_mode().unwrap_or(0) & 0o777, 0o644);
    }
}

#[test]
fn stack_paths_are_relative_and_order_is_stable() {
    let images = (0..12)
        .map(|index| png_solid(2, 2, [index, 0, 0, 255]))
        .collect::<Vec<_>>();
    let result = write_ora(&refs(&images), &write_limits()).expect("ORA");
    let mut archive = zip::ZipArchive::new(Cursor::new(&result.bytes)).expect("ORA archive");
    let stack = String::from_utf8(entry_bytes(&mut archive, "stack.xml")).expect("UTF-8 stack");
    assert!(stack.contains("width=\"2\" height=\"2\""), "{stack}");
    for (index, layer) in result.layers.iter().take(12).enumerate() {
        let name = format!("layer_{index:04}");
        let src = format!("data/{name}.png");
        assert_eq!(layer.name, name);
        assert_eq!(layer.src, src);
        assert!(
            stack.contains(&format!("name=\"{name}\" src=\"{src}\"")),
            "{stack}"
        );
        assert!(entry_bytes(&mut archive, &src).starts_with(b"\x89PNG"));
    }
    for path in result.layers.iter().map(|layer| layer.src.as_str()) {
        assert!(!path.starts_with('/') && !path.starts_with('\\'), "{path}");
        assert!(!path.contains('\\') && !path.contains(".."), "{path}");
        assert!(
            !path
                .split('/')
                .next()
                .is_some_and(|head| head.contains(':')),
            "{path}"
        );
    }

    let document = read_ora(&result.bytes, &read_limits()).expect("writer output is readable");
    let names = document
        .layers
        .iter()
        .map(|layer| layer.name.as_str())
        .collect::<Vec<_>>();
    let expected = result
        .layers
        .iter()
        .map(|layer| layer.name.as_str())
        .collect::<Vec<_>>();
    assert_eq!(names, expected);
}

#[test]
fn layer_and_archive_hashes_are_recorded() {
    let images = images();
    let result = write_ora(&refs(&images), &write_limits()).expect("ORA");
    assert_eq!(result.sha256, sha256_hex(&result.bytes));
    let mut archive = zip::ZipArchive::new(Cursor::new(&result.bytes)).expect("ORA archive");
    for layer in &result.layers {
        let bytes = entry_bytes(&mut archive, &layer.src);
        assert_eq!(sha256_hex(&bytes), layer.sha256);
        assert_eq!((layer.width, layer.height), (3, 2));
    }
}

#[test]
fn caps_and_bad_images_reject_before_writing() {
    let images = images();
    let refs = refs(&images);

    let narrow = OraWriteLimits {
        max_layers: 1,
        ..write_limits()
    };
    assert!(matches!(
        write_ora(&refs, &narrow),
        Err(OraWriteError::TooManyLayers { limit: 1, found: 2 })
    ));
    let small = OraWriteLimits {
        max_pixels: 1,
        ..write_limits()
    };
    assert!(matches!(
        write_ora(&refs, &small),
        Err(OraWriteError::TooLarge { .. })
    ));
    let narrow_entry = OraWriteLimits {
        max_entry_bytes: 1,
        ..write_limits()
    };
    assert!(matches!(
        write_ora(&refs, &narrow_entry),
        Err(OraWriteError::TooLarge { .. })
    ));
    let small_total = OraWriteLimits {
        max_total_bytes: 16,
        ..write_limits()
    };
    assert!(matches!(
        write_ora(&refs, &small_total),
        Err(OraWriteError::TooLarge { .. })
    ));
    let bad: [&[u8]; 1] = [b"not an image"];
    assert!(matches!(
        write_ora(&bad, &write_limits()),
        Err(OraWriteError::InvalidImage { index: 0, .. })
    ));
    assert!(matches!(
        write_ora(&[], &write_limits()),
        Err(OraWriteError::NoLayers)
    ));
}

#[test]
fn round_trip_accepts_written_ora_and_flattens_it() {
    let images = images();
    let result = write_ora(&refs(&images), &write_limits()).expect("ORA");
    let document = read_ora(&result.bytes, &read_limits()).expect("ORA accepted by reader");
    assert_eq!((document.width, document.height), (3, 2));
    assert_eq!(document.layers.len(), 2);
    for (read, written) in document.layers.iter().zip(&result.layers) {
        assert_eq!(read.name, written.name);
        assert_eq!(read.src, written.src);
        assert_eq!(read.sha256, written.sha256);
        assert_eq!((read.width, read.height), (3, 2));
    }

    let flat = flatten_ora(&result.bytes, &read_limits()).expect("ORA flattened");
    assert_eq!((flat.width, flat.height), (3, 2));
    assert_eq!(flat.pixels.len(), 3 * 2 * 4);
    assert!(flat.pixels[3] > 250, "the opaque bottom layer keeps alpha");
}
