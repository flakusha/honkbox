//! imatrix artifact readers: the legacy binary form and the GGUF form.
//!
//! Upstream (`common/imatrix-loader.cpp`) accepts two forms:
//!
//! - **legacy `.dat`** (`IMatrixCollector::save_imatrix_legacy` in
//!   `tools/imatrix/imatrix.cpp`): `int32 n_entries`, then per entry
//!   `int32 name_len, name, int32 ncall, int32 nval, float[nval]`, then an
//!   optional trailer `int32 chunk_count, int32 dataset_len, dataset`. A file
//!   that ends right after the entries is valid.
//! - **GGUF**: `imatrix.datasets` (string array), `imatrix.chunk_count`,
//!   `imatrix.chunk_size`, `imatrix.n_layer_nextn` and `imatrix.stats_schema`
//!   metadata, plus `<tensor>.in_sum2`, `<tensor>.counts` (and optionally
//!   `<tensor>.in_sum` activation sums and `<tensor>.stats`).
//!
//! Values are the accumulated squared input activations; expert-merged tensors
//! keep the full expert axis in [`ImatrixEntry::values`].
//!
//! `.stats` is not merged into the importance values: it holds the per-tensor
//! summary columns named by `stats_schema` (upstream's default order is
//! [`DEFAULT_STATS_SCHEMA`]). `.in_sum2` is preferred over `.in_sum`, and
//! activation sums are not exposed here.

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};
use std::io::{self, Read as _};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use super::{GgufMap, GgufTensor, GgufType, GgufValue};

/// Upstream default `imatrix.stats_schema` when the key is absent.
pub const DEFAULT_STATS_SCHEMA: [&str; 12] = [
    "sum_sq",
    "mean",
    "elements",
    "std_deviation",
    "skewness",
    "kurtosis",
    "gain",
    "h_norm",
    "l2_dist",
    "cossim",
    "pearson",
    "covariance",
];

/// Named failure modes of an imatrix read.
#[derive(Debug)]
pub enum ImatrixError {
    /// Filesystem or GGUF container failure.
    Io(io::Error),
    /// A field violates the format contract.
    Malformed(String),
    /// A declared length runs past the available bytes.
    Truncated(String),
}

impl fmt::Display for ImatrixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "imatrix: {error}"),
            Self::Malformed(message) => write!(f, "imatrix: malformed: {message}"),
            Self::Truncated(message) => write!(f, "imatrix: truncated: {message}"),
        }
    }
}

impl std::error::Error for ImatrixError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for ImatrixError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// Per-tensor importance statistics.
#[derive(Debug, Clone, PartialEq)]
pub struct ImatrixEntry {
    /// Per-input-channel importance values in file order; expert-merged
    /// tensors keep the full expert axis (`in_sum2` row-major layout).
    pub values: Vec<f32>,
    /// Legacy `ncall` (chunks), or the largest per-expert count in the GGUF
    /// form.
    pub count: u64,
}

/// Metadata carried by the GGUF form; defaults for the legacy form.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImatrixMetadata {
    /// Calibration dataset names (`imatrix.datasets`).
    pub datasets: Vec<String>,
    /// Chunks processed (`imatrix.chunk_count`).
    pub chunk_count: u32,
    /// Tokens per chunk (`imatrix.chunk_size`).
    pub chunk_size: u32,
    /// Top layers that are `NextN` layers (`imatrix.n_layer_nextn`).
    pub n_layer_nextn: u32,
    /// Names of the `.stats` columns (`imatrix.stats_schema`).
    pub stats_schema: Vec<String>,
}

/// One legacy `.dat` imatrix artifact.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Imatrix {
    /// Tensor name -> statistics, sorted by name.
    pub entries: BTreeMap<String, ImatrixEntry>,
    /// Trailer metadata when present.
    pub metadata: ImatrixMetadata,
}

/// Read a legacy `.dat` imatrix file into memory and parse it.
///
/// # Errors
///
/// [`ImatrixError::Io`] when the file cannot be read, or the malformed/
/// truncated variants from [`parse_legacy`].
pub fn read_legacy(path: &Path) -> Result<Imatrix, ImatrixError> {
    parse_legacy(&std::fs::read(path)?)
}

/// Parse the legacy binary form from `bytes`.
///
/// The layout matches the `imatrix.cpp` writer exactly; the trailing chunk
/// count and dataset name are optional.
///
/// # Errors
///
/// [`ImatrixError::Malformed`] for negative/zero lengths, a negative call
/// count or a non-UTF-8 name; [`ImatrixError::Truncated`] when a declared
/// length runs past the end of `bytes`.
pub fn parse_legacy(bytes: &[u8]) -> Result<Imatrix, ImatrixError> {
    let mut cursor = Cursor { bytes, pos: 0 };
    let n_entries = cursor.i32("entry count")?;
    if n_entries < 1 {
        return Err(malformed("legacy: entry count must be positive"));
    }
    let mut entries = BTreeMap::new();
    for index in 0..n_entries {
        let name_len = cursor.i32("entry name length")?;
        let name_len = usize::try_from(name_len)
            .map_err(|_| malformed(format!("legacy: entry {index}: negative name length")))?;
        let name = cursor.take(name_len, "entry name")?;
        let name = std::str::from_utf8(name)
            .map_err(|_| malformed(format!("legacy: entry {index}: name is not UTF-8")))?
            .to_owned();
        let ncall = cursor.i32("entry call count")?;
        let count = u64::try_from(ncall)
            .map_err(|_| malformed(format!("legacy: entry {index}: negative call count")))?;
        let nval = cursor.i32("entry value count")?;
        let nval = usize::try_from(nval)
            .ok()
            .filter(|nval| *nval > 0)
            .ok_or_else(|| {
                malformed(format!(
                    "legacy: entry {index}: value count must be positive"
                ))
            })?;
        let raw_len = nval
            .checked_mul(4)
            .ok_or_else(|| malformed(format!("legacy: entry {index}: value count overflow")))?;
        let raw = cursor.take(raw_len, "entry values")?;
        let values = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();
        entries.insert(name, ImatrixEntry { values, count });
    }
    let mut metadata = ImatrixMetadata::default();
    if cursor.remaining() > 0 {
        let chunk_count = cursor.i32("chunk count")?;
        metadata.chunk_count =
            u32::try_from(chunk_count).map_err(|_| malformed("legacy: negative chunk count"))?;
        if cursor.remaining() >= 4 {
            let dataset_len = cursor.i32("dataset name length")?;
            if dataset_len > 0 {
                let dataset_len = usize::try_from(dataset_len)
                    .map_err(|_| malformed("legacy: dataset name length exceeds usize"))?;
                let dataset = cursor.take(dataset_len, "dataset name")?;
                // Upstream treats this as a C string; never fail a read on it.
                metadata
                    .datasets
                    .push(String::from_utf8_lossy(dataset).into_owned());
            }
        }
    }
    Ok(Imatrix { entries, metadata })
}

/// One GGUF imatrix artifact, resolved per tensor on demand.
///
/// [`GgufMap`] exposes tensor lookup but not tensor enumeration, so entries are
/// read by base tensor name instead of being eagerly materialized.
#[derive(Debug, Clone)]
pub struct GgufImatrix {
    path: PathBuf,
    map: GgufMap,
    metadata: ImatrixMetadata,
}

impl GgufImatrix {
    /// Read the GGUF header and `imatrix.*` metadata from `path`.
    ///
    /// # Errors
    ///
    /// [`ImatrixError::Io`] for an unreadable or invalid GGUF container;
    /// [`ImatrixError::Malformed`] for mistyped `imatrix.*` metadata.
    pub fn open(path: &Path) -> Result<Self, ImatrixError> {
        let map = GgufMap::read(path)?;
        let metadata = ImatrixMetadata {
            datasets: metadata_strings(&map, path, "imatrix.datasets")?.unwrap_or_default(),
            chunk_count: metadata_u32(&map, "imatrix.chunk_count")?,
            chunk_size: metadata_u32(&map, "imatrix.chunk_size")?,
            n_layer_nextn: metadata_u32(&map, "imatrix.n_layer_nextn")?,
            stats_schema: metadata_strings(&map, path, "imatrix.stats_schema")?
                .unwrap_or_else(default_stats_schema),
        };
        Ok(Self {
            path: path.to_path_buf(),
            map,
            metadata,
        })
    }

    /// Metadata from the GGUF header.
    pub fn metadata(&self) -> &ImatrixMetadata {
        &self.metadata
    }

    /// Resolve one base tensor name from its `.in_sum2`/`.counts` tensors.
    ///
    /// `.in_sum2` is preferred over `.in_sum`; activation sums are not exposed
    /// and `.stats` summary tensors are described by `stats_schema`.
    ///
    /// # Errors
    ///
    /// [`ImatrixError::Malformed`] when only part of the tensor group exists,
    /// a payload is not F32, or the expert rows do not divide the values;
    /// [`ImatrixError::Io`] when the payload cannot be read.
    pub fn entry(&self, tensor: &str) -> Result<Option<ImatrixEntry>, ImatrixError> {
        let activation_sum = self.map.get(&format!("{tensor}.in_sum"));
        let squared_sum = self.map.get(&format!("{tensor}.in_sum2"));
        let count_tensor = self.map.get(&format!("{tensor}.counts"));
        let (Some(sum2), Some(counts)) = (squared_sum, count_tensor) else {
            if activation_sum.is_none() && squared_sum.is_none() && count_tensor.is_none() {
                return Ok(None);
            }
            return Err(malformed(format!(
                "GGUF imatrix: tensor '{tensor}' needs both .in_sum2 and .counts"
            )));
        };
        let values = self.read_f32(sum2)?;
        let counts = self.read_f32(counts)?;
        if activation_sum.is_some_and(|sum| elements(sum) != elements(sum2)) {
            return Err(malformed(format!(
                "GGUF imatrix: tensor '{tensor}': .in_sum and .in_sum2 element counts differ"
            )));
        }
        if counts.is_empty() || !values.len().is_multiple_of(counts.len()) {
            return Err(malformed(format!(
                "GGUF imatrix: tensor '{tensor}': {} values do not split into {} expert rows",
                values.len(),
                counts.len()
            )));
        }
        let mut count = 0;
        for value in &counts {
            count = count.max(rounded_count(*value)?);
        }
        Ok(Some(ImatrixEntry { values, count }))
    }

    fn read_f32(&self, tensor: &GgufTensor) -> Result<Vec<f32>, ImatrixError> {
        if tensor.dtype != 0 {
            return Err(malformed(format!(
                "GGUF imatrix: tensor '{}' must be F32, found dtype {}",
                tensor.name, tensor.dtype
            )));
        }
        let bytes = self.map.read_tensor(&self.path, &tensor.name)?;
        let expected = elements(tensor)
            .checked_mul(4)
            .and_then(|len| usize::try_from(len).ok());
        if expected != Some(bytes.len()) {
            return Err(malformed(format!(
                "GGUF imatrix: tensor '{}': payload length {} does not match shape",
                tensor.name,
                bytes.len()
            )));
        }
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect())
    }
}

/// Lowercase hex SHA-256 over the raw artifact bytes.
///
/// Reuses the workspace `sha2` pin (already a dependency of this crate); the
/// existing `sha256_file_hex` helper lives in the `ash-llm`-gated module, which
/// this `ash-compute` module cannot depend on.
///
/// # Errors
///
/// [`ImatrixError::Io`] when the file cannot be opened or read.
pub fn sha256_file(path: &Path) -> Result<String, ImatrixError> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0_u8; 16 * 1024];
    loop {
        let read = file.read(&mut buf)?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Ok(hex)
}

fn default_stats_schema() -> Vec<String> {
    DEFAULT_STATS_SCHEMA
        .iter()
        .map(|name| (*name).to_owned())
        .collect()
}

fn metadata_u32(map: &GgufMap, key: &str) -> Result<u32, ImatrixError> {
    match map.get_metadata(key) {
        None => Ok(0),
        Some(GgufValue::Uint32(value)) => Ok(*value),
        Some(other) => Err(malformed(format!(
            "GGUF imatrix: metadata '{key}' must be uint32, found {:?}",
            other.kind()
        ))),
    }
}

fn metadata_strings(
    map: &GgufMap,
    path: &Path,
    key: &str,
) -> Result<Option<Vec<String>>, ImatrixError> {
    match map.get_metadata(key) {
        None => Ok(None),
        Some(GgufValue::Array { elem_type, .. }) if *elem_type == GgufType::String => {
            let values = map.read_array(path, key)?.ok_or_else(|| {
                malformed(format!(
                    "GGUF imatrix: metadata '{key}' array is unreadable"
                ))
            })?;
            values
                .into_iter()
                .map(|value| match value {
                    GgufValue::String(text) => Ok(text),
                    _ => Err(malformed(format!(
                        "GGUF imatrix: metadata '{key}' must be a string array"
                    ))),
                })
                .collect::<Result<Vec<_>, _>>()
                .map(Some)
        }
        Some(_) => Err(malformed(format!(
            "GGUF imatrix: metadata '{key}' must be a string array"
        ))),
    }
}

fn elements(tensor: &GgufTensor) -> u64 {
    tensor.shape.iter().fold(1, |acc, dim| {
        acc.saturating_mul(u64::try_from(*dim).unwrap_or(u64::MAX))
    })
}

fn rounded_count(value: f32) -> Result<u64, ImatrixError> {
    let rounded = value.round();
    if !rounded.is_finite() || rounded < 0.0 || f64::from(rounded) >= 2_f64.powi(64) {
        return Err(malformed(format!("GGUF imatrix: invalid count {value}")));
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "range checked above"
    )]
    let count = rounded as u64;
    Ok(count)
}

fn malformed(message: impl Into<String>) -> ImatrixError {
    ImatrixError::Malformed(message.into())
}

/// Sequential reader over the legacy byte layout.
struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, len: usize, field: &'static str) -> Result<&'a [u8], ImatrixError> {
        let remaining = self.remaining();
        if len > remaining {
            return Err(ImatrixError::Truncated(format!(
                "legacy: {field}: need {len} bytes, {remaining} remain"
            )));
        }
        let value = &self.bytes[self.pos..self.pos + len];
        self.pos += len;
        Ok(value)
    }

    fn i32(&mut self, field: &'static str) -> Result<i32, ImatrixError> {
        let raw = self.take(4, field)?;
        Ok(i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::fixture::{Scratch, Tensor, kv_str, kv_u32, tensor, write_gguf};

    fn push_i32(out: &mut Vec<u8>, value: i32) {
        out.extend_from_slice(&value.to_le_bytes());
    }

    fn push_name(out: &mut Vec<u8>, name: &str) {
        push_i32(out, i32::try_from(name.len()).expect("fixture name fits"));
        out.extend_from_slice(name.as_bytes());
    }

    fn legacy(entries: &[(&str, i32, &[f32])], trailer: Option<(i32, &str)>) -> Vec<u8> {
        let mut out = Vec::new();
        push_i32(
            &mut out,
            i32::try_from(entries.len()).expect("fixture entry count fits"),
        );
        for (name, ncall, values) in entries {
            push_name(&mut out, name);
            push_i32(&mut out, *ncall);
            push_i32(
                &mut out,
                i32::try_from(values.len()).expect("fixture value count fits"),
            );
            for value in *values {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        if let Some((chunks, dataset)) = trailer {
            push_i32(&mut out, chunks);
            push_name(&mut out, dataset);
        }
        out
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    #[test]
    fn legacy_round_trips_names_values_and_counts() {
        let bytes = legacy(
            &[
                ("blk.0.attn_q.weight", 9, &[1.5, -2.0]),
                ("blk.0.ffn_gate_exps.weight", 4, &[0.5, 1.0, 2.0, 3.0]),
            ],
            Some((12, "calibration.txt")),
        );
        let imatrix = parse_legacy(&bytes).expect("legacy parse");
        assert_eq!(imatrix.metadata.chunk_count, 12);
        assert_eq!(imatrix.metadata.datasets, ["calibration.txt"]);
        assert_eq!(imatrix.entries.len(), 2);
        let experts = imatrix
            .entries
            .get("blk.0.ffn_gate_exps.weight")
            .expect("expert entry");
        // Expert-merged values keep their full shape, not a per-expert mean.
        assert_eq!(experts.values, [0.5, 1.0, 2.0, 3.0]);
        assert_eq!(experts.count, 4);
    }

    #[test]
    fn legacy_without_trailer_is_valid() {
        let imatrix = parse_legacy(&legacy(&[("t", 1, &[0.25])], None)).expect("legacy parse");
        assert_eq!(imatrix.metadata.chunk_count, 0);
        assert_eq!(imatrix.metadata.datasets, Vec::<String>::new());
    }

    #[test]
    fn legacy_truncated_values_are_rejected() {
        let mut bytes = legacy(&[("t", 1, &[0.25, 0.5])], None);
        bytes.truncate(bytes.len() - 2);
        assert!(matches!(
            parse_legacy(&bytes),
            Err(ImatrixError::Truncated(_))
        ));
    }

    #[test]
    fn legacy_zero_value_count_is_rejected() {
        assert!(matches!(
            parse_legacy(&legacy(&[("t", 1, &[])], None)),
            Err(ImatrixError::Malformed(_))
        ));
    }

    #[test]
    fn legacy_empty_file_is_rejected() {
        assert!(matches!(parse_legacy(&[]), Err(ImatrixError::Truncated(_))));
    }

    #[test]
    fn gguf_reads_importance_and_counts() {
        let scratch = Scratch::new("imatrix");
        let tensors = vec![
            tensor(
                "blk.0.attn_q.weight.in_sum2",
                &[2, 2],
                0,
                f32_bytes(&[1.0, 2.0, 3.0, 4.0]),
            ),
            tensor(
                "blk.0.attn_q.weight.counts",
                &[2],
                0,
                f32_bytes(&[3.0, 5.0]),
            ),
        ];
        let kvs = [
            kv_str("general.architecture", "imatrix"),
            kv_u32("imatrix.chunk_count", 7),
        ];
        write_gguf(&scratch.path, &kvs, &tensors);

        let imatrix = GgufImatrix::open(&scratch.path).expect("GGUF open");
        assert_eq!(imatrix.metadata().chunk_count, 7);
        assert_eq!(imatrix.metadata().stats_schema.len(), 12);
        let entry = imatrix
            .entry("blk.0.attn_q.weight")
            .expect("entry read")
            .expect("entry present");
        assert_eq!(entry.values, [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(entry.count, 5); // largest per-expert count
        assert!(
            imatrix
                .entry("blk.9.attn_q.weight")
                .expect("lookup")
                .is_none()
        );
    }

    #[test]
    fn gguf_missing_counts_is_a_named_error() {
        let scratch = Scratch::new("imatrix-missing");
        let tensors = vec![tensor("t.in_sum2", &[2], 0, f32_bytes(&[1.0, 2.0]))];
        write_gguf(
            &scratch.path,
            &[kv_str("general.architecture", "imatrix")],
            &tensors,
        );
        let imatrix = GgufImatrix::open(&scratch.path).expect("GGUF open");
        assert!(matches!(
            imatrix.entry("t"),
            Err(ImatrixError::Malformed(message)) if message.contains(".counts")
        ));
    }

    #[test]
    fn gguf_non_f32_payload_is_a_named_error() {
        let scratch = Scratch::new("imatrix-f16");
        let tensors: Vec<Tensor> = vec![
            tensor("t.in_sum2", &[2], 0, f32_bytes(&[1.0, 2.0])),
            // F16 counts: admitted by the container, rejected by the imatrix reader.
            tensor("t.counts", &[2], 1, vec![0, 0, 0, 0]),
        ];
        write_gguf(
            &scratch.path,
            &[kv_str("general.architecture", "imatrix")],
            &tensors,
        );
        let imatrix = GgufImatrix::open(&scratch.path).expect("GGUF open");
        assert!(matches!(
            imatrix.entry("t"),
            Err(ImatrixError::Malformed(message)) if message.contains("must be F32")
        ));
    }

    #[test]
    fn gguf_truncated_file_is_an_io_error() {
        let scratch = Scratch::new("imatrix-truncated");
        let tensors = vec![
            tensor("t.in_sum2", &[2], 0, f32_bytes(&[1.0, 2.0])),
            tensor("t.counts", &[1], 0, f32_bytes(&[3.0])),
        ];
        write_gguf(
            &scratch.path,
            &[kv_str("general.architecture", "imatrix")],
            &tensors,
        );
        let len = std::fs::metadata(&scratch.path)
            .expect("fixture metadata")
            .len();
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(&scratch.path)
            .expect("fixture open");
        file.set_len(len - 4).expect("truncate fixture");
        assert!(matches!(
            GgufImatrix::open(&scratch.path),
            Err(ImatrixError::Io(_))
        ));
    }

    #[test]
    fn sha256_matches_the_known_abc_vector() {
        let scratch = Scratch::new("imatrix-sha");
        std::fs::write(&scratch.path, b"abc").expect("fixture write");
        assert_eq!(
            sha256_file(&scratch.path).expect("digest"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
