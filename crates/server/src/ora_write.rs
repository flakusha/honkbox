//! Deterministic `OpenRaster` (ORA) writer for produced image outputs.
//!
//! The archive is additive: the flat outputs stay untouched and this writer
//! bundles them as PNG layers, in production order, under relative paths.
//! Nothing reads the clock or the host's umask -- the same images always
//! produce the same bytes, including entry order and ZIP metadata.

use std::fmt;
use std::fmt::Write as _;
use std::io::{Cursor, Write as _};

use sha2::{Digest as _, Sha256};

/// The `mimetype` entry must be the FIRST entry of the archive.
const MIMETYPE_ENTRY: &str = "mimetype";
/// The exact `mimetype` content required by `OpenRaster`.
const ORA_MIMETYPE: &[u8] = b"image/openraster";
/// The stack description entry.
const STACK_ENTRY: &str = "stack.xml";

/// Reject-not-clamp caps applied before a single archive byte is written.
#[allow(clippy::struct_field_names)] // every cap is a maximum; the prefix says so
#[derive(Debug, Clone)]
pub(crate) struct OraWriteLimits {
    /// The maximum number of layers.
    pub max_layers: u64,
    /// The maximum pixel count of the canvas and of a single layer.
    pub max_pixels: u64,
    /// The maximum uncompressed size of a single archive entry.
    pub max_entry_bytes: u64,
    /// The maximum total uncompressed size of the archive.
    pub max_total_bytes: u64,
}

impl Default for OraWriteLimits {
    fn default() -> Self {
        Self {
            max_layers: 64,
            max_pixels: 4096 * 4096,
            max_entry_bytes: 64 * 1024 * 1024,
            max_total_bytes: 256 * 1024 * 1024,
        }
    }
}

/// Everything that can reject an ORA write.
#[derive(Debug)]
pub(crate) enum OraWriteError {
    /// There are no produced images to layer.
    NoLayers,
    /// More layers than the cap allows.
    TooManyLayers {
        /// The layer limit.
        limit: u64,
        /// The layer count found.
        found: u64,
    },
    /// One produced output is not a decodable image.
    InvalidImage {
        /// The zero-based layer index.
        index: usize,
        /// The decoder error.
        detail: String,
    },
    /// A dimension or byte cap was breached.
    TooLarge {
        /// What was too large.
        detail: String,
    },
    /// The ZIP writer failed.
    Zip(String),
}

impl fmt::Display for OraWriteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OraWriteError::NoLayers => write!(f, "ORA needs at least one layer"),
            OraWriteError::TooManyLayers { limit, found } => {
                write!(f, "{found} ORA layers exceed the limit of {limit}")
            }
            OraWriteError::InvalidImage { index, detail } => {
                write!(f, "ORA layer {index} is not a decodable image: {detail}")
            }
            OraWriteError::TooLarge { detail } => write!(f, "ORA size cap: {detail}"),
            OraWriteError::Zip(detail) => write!(f, "ORA archive write failed: {detail}"),
        }
    }
}

impl std::error::Error for OraWriteError {}

/// One layer as recorded in the sidecar (and in `ops.json`).
#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct OraLayerRecord {
    /// Stable layer name, derived only from the layer index.
    pub name: String,
    /// Archive-relative path of the layer PNG.
    pub src: String,
    /// SHA-256 of the encoded layer PNG bytes.
    pub sha256: String,
    /// Decoded layer width.
    pub width: u32,
    /// Decoded layer height.
    pub height: u32,
}

/// The finished artifact plus the metadata needed by the job sidecars.
#[derive(Debug)]
pub(crate) struct OraWriteResult {
    /// The complete ORA archive bytes.
    pub bytes: Vec<u8>,
    /// SHA-256 of the ORA archive bytes.
    pub sha256: String,
    /// Canvas width (the widest layer).
    pub width: u32,
    /// Canvas height (the tallest layer).
    pub height: u32,
    /// Layers in stack order; the first one is the bottom layer.
    pub layers: Vec<OraLayerRecord>,
}

/// Encode `images` as a deterministic ORA archive, one PNG layer per image.
///
/// # Errors
///
/// Returns [`OraWriteError`] when an image cannot be decoded, when there are
/// too many layers, or when a dimension/byte cap is breached.
#[allow(clippy::too_many_lines)] // one linear encode: cap, encode, stack, entries
pub(crate) fn write_ora(
    images: &[&[u8]],
    limits: &OraWriteLimits,
) -> Result<OraWriteResult, OraWriteError> {
    if images.is_empty() {
        return Err(OraWriteError::NoLayers);
    }
    if images.len() as u64 > limits.max_layers {
        return Err(OraWriteError::TooManyLayers {
            limit: limits.max_layers,
            found: images.len() as u64,
        });
    }

    let mut encoded: Vec<(OraLayerRecord, Vec<u8>)> = Vec::with_capacity(images.len());
    let mut total = ORA_MIMETYPE.len() as u64;
    let mut width = 0u32;
    let mut height = 0u32;
    for (index, image_bytes) in images.iter().enumerate() {
        let decoded =
            image::load_from_memory(image_bytes).map_err(|err| OraWriteError::InvalidImage {
                index,
                detail: err.to_string(),
            })?;
        let (layer_width, layer_height) = (decoded.width(), decoded.height());
        let pixels = u64::from(layer_width) * u64::from(layer_height);
        if pixels > limits.max_pixels {
            return Err(OraWriteError::TooLarge {
                detail: format!(
                    "layer {index} has {pixels} pixels, exceeding the limit of {}",
                    limits.max_pixels
                ),
            });
        }
        width = width.max(layer_width);
        height = height.max(layer_height);

        let mut png = Vec::new();
        image::DynamicImage::ImageRgba8(decoded.to_rgba8())
            .write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
            .map_err(|err| OraWriteError::InvalidImage {
                index,
                detail: format!("cannot encode layer PNG: {err}"),
            })?;
        let png_bytes = png.len() as u64;
        if png_bytes > limits.max_entry_bytes {
            return Err(OraWriteError::TooLarge {
                detail: format!(
                    "layer {index} is {png_bytes} bytes, exceeding the per-entry limit of {}",
                    limits.max_entry_bytes
                ),
            });
        }
        total = total.saturating_add(png_bytes);
        if total > limits.max_total_bytes {
            return Err(OraWriteError::TooLarge {
                detail: format!(
                    "layers are {total} bytes, exceeding the total limit of {}",
                    limits.max_total_bytes
                ),
            });
        }

        // Four digits keep the archive paths and the stack order identical
        // for every run, including past 10 layers.
        let name = format!("layer_{index:04}");
        let src = format!("data/{name}.png");
        encoded.push((
            OraLayerRecord {
                src,
                sha256: sha256_hex(&png),
                name,
                width: layer_width,
                height: layer_height,
            },
            png,
        ));
    }

    let mut stack = String::new();
    writeln!(
        stack,
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<image version=\"0.0.3\" width=\"{width}\" height=\"{height}\" name=\"result\">\n  <stack>"
    )
    .expect("writing to a String cannot fail");
    for (record, _) in &encoded {
        writeln!(
            stack,
            "    <layer name=\"{}\" src=\"{}\" x=\"0\" y=\"0\" opacity=\"1.0\"/>",
            record.name, record.src
        )
        .expect("writing to a String cannot fail");
    }
    stack.push_str("  </stack>\n</image>\n");
    let stack_bytes = stack.len() as u64;
    if stack_bytes > limits.max_entry_bytes
        || total.saturating_add(stack_bytes) > limits.max_total_bytes
    {
        return Err(OraWriteError::TooLarge {
            detail: "the stack description exceeds the archive caps".to_owned(),
        });
    }

    let stored = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Stored)
        .last_modified_time(zip::DateTime::default())
        .unix_permissions(0o644)
        .large_file(false);
    let deflated = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated)
        .compression_level(Some(6))
        .last_modified_time(zip::DateTime::default())
        .unix_permissions(0o644)
        .large_file(false);

    let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
    writer
        .start_file(MIMETYPE_ENTRY, stored)
        .map_err(|err| OraWriteError::Zip(err.to_string()))?;
    writer
        .write_all(ORA_MIMETYPE)
        .map_err(|err| OraWriteError::Zip(err.to_string()))?;
    writer
        .start_file(STACK_ENTRY, deflated)
        .map_err(|err| OraWriteError::Zip(err.to_string()))?;
    writer
        .write_all(stack.as_bytes())
        .map_err(|err| OraWriteError::Zip(err.to_string()))?;
    for (record, png) in &encoded {
        writer
            .start_file(&record.src, deflated)
            .map_err(|err| OraWriteError::Zip(err.to_string()))?;
        writer
            .write_all(png)
            .map_err(|err| OraWriteError::Zip(err.to_string()))?;
    }
    let bytes = writer
        .finish()
        .map_err(|err| OraWriteError::Zip(err.to_string()))?
        .into_inner();

    Ok(OraWriteResult {
        sha256: sha256_hex(&bytes),
        bytes,
        width,
        height,
        layers: encoded.into_iter().map(|(record, _)| record).collect(),
    })
}

/// The SHA-256 of `bytes`, lowercase hex.
fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut out, byte| {
            write!(out, "{byte:02x}").expect("writing to a String cannot fail");
            out
        })
}
