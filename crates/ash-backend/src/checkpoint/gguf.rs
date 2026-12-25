//! Strict GGUF v2/v3 metadata and tensor reader.
//!
//! Same contract as the safetensors [`super::CheckpointMap`]: metadata only at
//! construction, exact/alias-aware lookup, on-demand payload reads. This is a
//! container reader only — no dequantization, tokenizer, model graph or
//! readiness claim.

use crate::dequant_q8_0::{Q8_0_BLOCK_BYTES, Q8_0_BLOCK_VALUES};
use std::collections::BTreeMap;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Max metadata key/value pairs in one file.
const MAX_KVS: u64 = 4096;
/// Max bytes in one string (keys and values).
const MAX_STRING: u64 = 64 * 1024;
/// Max nested array levels (the outer array counts as one).
const MAX_ARRAY_DEPTH: u8 = 4;
/// Minimum bytes a tensor-info entry can occupy; bounds the count before work.
const MIN_TENSOR_BYTES: u64 = 8 + 4 + 4 + 8;
/// GGUF default alignment when `general.alignment` is absent.
const DEFAULT_ALIGNMENT: u32 = 32;
/// Fail-closed bound: larger alignments cannot describe a sane data section.
const MAX_ALIGNMENT: u32 = 1024 * 1024;
/// `GGML_MAX_DIMS` from the pinned ggml header.
const MAX_DIMS: u32 = 4;

/// A GGUF metadata value type (the `gguf_type` IDs 0–12).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufType {
    /// `uint8` (0).
    Uint8,
    /// `int8` (1).
    Int8,
    /// `uint16` (2).
    Uint16,
    /// `int16` (3).
    Int16,
    /// `uint32` (4).
    Uint32,
    /// `int32` (5).
    Int32,
    /// `float32` (6).
    Float32,
    /// `bool` (7), stored as one byte with values 0 or 1.
    Bool,
    /// UTF-8 string (8).
    String,
    /// Array (9), with a declared element type and count.
    Array,
    /// `uint64` (10).
    Uint64,
    /// `int64` (11).
    Int64,
    /// `float64` (12).
    Float64,
}

impl GgufType {
    fn from_id(id: u32) -> Option<Self> {
        Some(match id {
            0 => Self::Uint8,
            1 => Self::Int8,
            2 => Self::Uint16,
            3 => Self::Int16,
            4 => Self::Uint32,
            5 => Self::Int32,
            6 => Self::Float32,
            7 => Self::Bool,
            8 => Self::String,
            9 => Self::Array,
            10 => Self::Uint64,
            11 => Self::Int64,
            12 => Self::Float64,
            _ => return None,
        })
    }

    /// Numeric type ID as stored in GGUF files.
    pub fn id(self) -> u32 {
        match self {
            Self::Uint8 => 0,
            Self::Int8 => 1,
            Self::Uint16 => 2,
            Self::Int16 => 3,
            Self::Uint32 => 4,
            Self::Int32 => 5,
            Self::Float32 => 6,
            Self::Bool => 7,
            Self::String => 8,
            Self::Array => 9,
            Self::Uint64 => 10,
            Self::Int64 => 11,
            Self::Float64 => 12,
        }
    }

    fn width(self) -> Option<u64> {
        match self {
            Self::Uint8 | Self::Int8 | Self::Bool => Some(1),
            Self::Uint16 | Self::Int16 => Some(2),
            Self::Uint32 | Self::Int32 | Self::Float32 => Some(4),
            Self::Uint64 | Self::Int64 | Self::Float64 => Some(8),
            Self::String | Self::Array => None,
        }
    }
}

/// One parsed GGUF metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    /// `uint8` value.
    Uint8(u8),
    /// `int8` value.
    Int8(i8),
    /// `uint16` value.
    Uint16(u16),
    /// `int16` value.
    Int16(i16),
    /// `uint32` value.
    Uint32(u32),
    /// `int32` value.
    Int32(i32),
    /// `float32` value.
    Float32(f32),
    /// `bool` value.
    Bool(bool),
    /// UTF-8 string value.
    String(String),
    /// Array declaration: element type and element count. Values are
    /// materialized on demand by [`GgufMap::read_array`].
    Array {
        /// Declared element type (`Array` for nested arrays).
        elem_type: GgufType,
        /// Declared element count.
        len: u64,
    },
    /// `uint64` value.
    Uint64(u64),
    /// `int64` value.
    Int64(i64),
    /// `float64` value.
    Float64(f64),
}

impl GgufValue {
    /// GGUF type of this value.
    pub fn kind(&self) -> GgufType {
        match self {
            Self::Uint8(_) => GgufType::Uint8,
            Self::Int8(_) => GgufType::Int8,
            Self::Uint16(_) => GgufType::Uint16,
            Self::Int16(_) => GgufType::Int16,
            Self::Uint32(_) => GgufType::Uint32,
            Self::Int32(_) => GgufType::Int32,
            Self::Float32(_) => GgufType::Float32,
            Self::Bool(_) => GgufType::Bool,
            Self::String(_) => GgufType::String,
            Self::Array { .. } => GgufType::Array,
            Self::Uint64(_) => GgufType::Uint64,
            Self::Int64(_) => GgufType::Int64,
            Self::Float64(_) => GgufType::Float64,
        }
    }
}

/// One tensor located in a GGUF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensor {
    /// Tensor name from the GGUF tensor-info table.
    pub name: String,
    /// ggml type ID (0 F32, 1 F16, 8 `Q8_0`, 12 `Q4_K`, 30 BF16).
    pub dtype: u32,
    /// Dimensions in file (`ne`) order, never reversed.
    pub shape: Vec<usize>,
    /// Byte offset relative to the aligned tensor-data section.
    pub offset: usize,
    /// Exact payload byte length computed from shape and dtype.
    pub byte_len: usize,
}

/// One sibling shard of a split GGUF holding tensors merged into a map.
#[derive(Debug, Clone, PartialEq)]
struct GgufShard {
    path: PathBuf,
    data_start: u64,
    file_len: u64,
}

/// Validated metadata and tensor map for one GGUF v2/v3 file. A split
/// checkpoint (`split.count > 1`) merges every sibling shard's tensors;
/// [`Self::read_inheriting`] stays the single-file primitive.
#[derive(Debug, Clone, PartialEq)]
pub struct GgufMap {
    metadata: BTreeMap<String, GgufValue>,
    tensors: BTreeMap<String, GgufTensor>,
    architecture: String,
    alignment: u32,
    version: u32,
    data_start: u64,
    file_len: u64,
    arrays: BTreeMap<String, u64>,
    shards: Vec<GgufShard>,
    tensor_shard: BTreeMap<String, usize>,
}

/// ggml type ID → (values per block, bytes per block).
///
/// ponytail: storage layout only; S2 extends this table when adding decoders.
fn storage_layout(dtype: u32) -> Option<(u64, u64)> {
    match dtype {
        0 => Some((1, 4)),                                              // F32
        1 | 30 => Some((1, 2)),                                         // F16, BF16
        2 | 20 => Some((32, 18)),                                       // Q4_0, IQ4_NL
        3 => Some((32, 20)),                                            // Q4_1
        6 => Some((32, 22)),                                            // Q5_0
        7 => Some((32, 24)),                                            // Q5_1
        8 => Some((Q8_0_BLOCK_VALUES as u64, Q8_0_BLOCK_BYTES as u64)), // Q8_0
        10 => Some((256, 84)),                                          // Q2_K
        11 => Some((256, 110)),                                         // Q3_K
        12 => Some((256, 144)),                                         // Q4_K
        13 => Some((256, 176)),                                         // Q5_K
        14 => Some((256, 210)),                                         // Q6_K
        17 => Some((256, 74)),                                          // IQ2_XS
        18 => Some((256, 98)),                                          // IQ3_XXS
        23 => Some((256, 136)),                                         // IQ4_XS
        39 => Some((32, 17)),                                           // MXFP4
        40 => Some((64, 36)),                                           // NVFP4
        _ => None,
    }
}

fn align_up(value: u64, alignment: u32) -> io::Result<u64> {
    let step = u64::from(alignment);
    let remainder = value % step;
    if remainder == 0 {
        Ok(value)
    } else {
        value
            .checked_add(step - remainder)
            .ok_or_else(|| super::invalid("GGUF: tensor data alignment overflow"))
    }
}

/// `(prefix, index, count, total_digits)` of a `-NNNNN-of-NNNNN.gguf` name.
fn split_name(path: &Path) -> Option<(PathBuf, usize, usize, usize)> {
    let stem = path.file_name()?.to_str()?.strip_suffix(".gguf")?;
    let of = stem.rfind("-of-")?;
    let (before, total) = (&stem[..of], &stem[of + 4..]);
    let last = before.rfind('-')?;
    let index = &before[last + 1..];
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(index) || !digits(total) {
        return None;
    }
    Some((
        path.with_file_name(&before[..last]),
        index.parse().ok()?,
        total.parse().ok()?,
        total.len(),
    ))
}

fn split_path(prefix: &Path, index: usize, count: usize, width: usize) -> PathBuf {
    let name = format!(
        "{}-{index:0width$}-of-{count:0width$}.gguf",
        prefix.file_name().unwrap_or_default().to_string_lossy(),
        width = width
    );
    prefix.with_file_name(name)
}

fn validate_key(key: &str, kind: &str) -> io::Result<()> {
    if key.is_empty() || !key.bytes().all(|byte| byte.is_ascii_graphic()) {
        return Err(super::invalid(format!("GGUF: invalid {kind} '{key}'")));
    }
    Ok(())
}

fn validate_architecture(architecture: &str) -> io::Result<()> {
    let mut bytes = architecture.bytes();
    let valid = bytes.next().is_some_and(|first| first.is_ascii_lowercase())
        && bytes.all(|byte| {
            byte.is_ascii_lowercase()
                || byte.is_ascii_digit()
                || byte == b'_'
                || byte == b'-'
                || byte == b'.'
        });
    if !valid {
        return Err(super::invalid(format!(
            "GGUF: invalid general.architecture '{architecture}'"
        )));
    }
    Ok(())
}

/// Sequential prologue reader: every declaration is charged against both the
/// prologue budget and the observed file length before any allocation.
struct Bounded<'a> {
    file: &'a mut std::fs::File,
    pos: u64,
    file_len: u64,
    budget: u64,
}

impl Bounded<'_> {
    fn charge(&mut self, bytes: u64, ctx: &str) -> io::Result<()> {
        if bytes > self.budget {
            return Err(super::invalid(format!(
                "GGUF: {ctx}: exceeds {} MiB prologue budget",
                super::MAX_HEADER / (1024 * 1024)
            )));
        }
        if bytes > self.file_len.saturating_sub(self.pos) {
            return Err(super::invalid(format!(
                "GGUF: {ctx}: truncated at end of file"
            )));
        }
        self.budget -= bytes;
        self.pos += bytes;
        Ok(())
    }

    fn fixed<const N: usize>(&mut self, ctx: &str) -> io::Result<[u8; N]> {
        self.charge(N as u64, ctx)?;
        let mut bytes = [0u8; N];
        self.file.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn bytes(&mut self, len: u64, ctx: &str) -> io::Result<Vec<u8>> {
        self.charge(len, ctx)?;
        let len = usize::try_from(len)
            .map_err(|_| super::invalid(format!("GGUF: {ctx}: size exceeds usize")))?;
        let mut bytes = vec![0u8; len];
        self.file.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn skip(&mut self, len: u64, ctx: &str) -> io::Result<()> {
        self.charge(len, ctx)?;
        let delta = i64::try_from(len)
            .map_err(|_| super::invalid(format!("GGUF: {ctx}: skip exceeds i64")))?;
        self.file.seek(SeekFrom::Current(delta))?;
        Ok(())
    }

    fn u8(&mut self, ctx: &str) -> io::Result<u8> {
        Ok(self.fixed::<1>(ctx)?[0])
    }

    fn u32(&mut self, ctx: &str) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.fixed::<4>(ctx)?))
    }

    fn u64(&mut self, ctx: &str) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.fixed::<8>(ctx)?))
    }

    fn i64(&mut self, ctx: &str) -> io::Result<i64> {
        Ok(i64::from_le_bytes(self.fixed::<8>(ctx)?))
    }

    fn string(&mut self, ctx: &str) -> io::Result<String> {
        let len = self.u64(ctx)?;
        if len > MAX_STRING {
            return Err(super::invalid(format!(
                "GGUF: {ctx}: string length {len} exceeds 64 KiB"
            )));
        }
        let bytes = self.bytes(len, ctx)?;
        String::from_utf8(bytes).map_err(|_| super::invalid(format!("GGUF: {ctx}: invalid UTF-8")))
    }

    /// Array element type and count from the prologue at the current offset.
    fn array_header(&mut self, depth: u8, ctx: &str) -> io::Result<(GgufType, u64, usize)> {
        if depth >= MAX_ARRAY_DEPTH {
            return Err(super::invalid(format!(
                "GGUF: {ctx}: array nesting exceeds {MAX_ARRAY_DEPTH} levels"
            )));
        }
        let elem_id = self.u32(ctx)?;
        let elem_type = GgufType::from_id(elem_id).ok_or_else(|| {
            super::invalid(format!("GGUF: {ctx}: unsupported array type {elem_id}"))
        })?;
        let count = self.u64(ctx)?;
        let count_usize = usize::try_from(count)
            .map_err(|_| super::invalid(format!("GGUF: {ctx}: array count exceeds usize")))?;
        Ok((elem_type, count, count_usize))
    }

    /// Read one value, checking array counts against the remaining budget
    /// before entering a loop or reserving memory.
    fn value(&mut self, kind: GgufType, depth: u8, ctx: &str) -> io::Result<GgufValue> {
        Ok(match kind {
            GgufType::Uint8 => GgufValue::Uint8(self.u8(ctx)?),
            GgufType::Int8 => GgufValue::Int8(self.u8(ctx)?.cast_signed()),
            GgufType::Uint16 => GgufValue::Uint16(u16::from_le_bytes(self.fixed::<2>(ctx)?)),
            GgufType::Int16 => GgufValue::Int16(i16::from_le_bytes(self.fixed::<2>(ctx)?)),
            GgufType::Uint32 => GgufValue::Uint32(self.u32(ctx)?),
            GgufType::Int32 => GgufValue::Int32(self.u32(ctx)?.cast_signed()),
            GgufType::Float32 => GgufValue::Float32(f32::from_le_bytes(self.fixed::<4>(ctx)?)),
            GgufType::Bool => {
                let raw = self.u8(ctx)?;
                if raw > 1 {
                    return Err(super::invalid(format!(
                        "GGUF: {ctx}: invalid boolean {raw}"
                    )));
                }
                GgufValue::Bool(raw == 1)
            }
            GgufType::String => GgufValue::String(self.string(ctx)?),
            GgufType::Array => {
                let (elem_type, count, count_usize) = self.array_header(depth, ctx)?;
                if let Some(width) = elem_type.width() {
                    let bytes = width.checked_mul(count).ok_or_else(|| {
                        super::invalid(format!("GGUF: {ctx}: array byte size overflow"))
                    })?;
                    if bytes > self.budget {
                        return Err(super::invalid(format!(
                            "GGUF: {ctx}: array byte size exceeds prologue budget"
                        )));
                    }
                    if elem_type == GgufType::Bool {
                        for _ in 0..count_usize {
                            let raw = self.u8(ctx)?;
                            if raw > 1 {
                                return Err(super::invalid(format!(
                                    "GGUF: {ctx}: invalid boolean {raw}"
                                )));
                            }
                        }
                    } else {
                        self.skip(bytes, ctx)?;
                    }
                } else {
                    if count > self.budget {
                        return Err(super::invalid(format!(
                            "GGUF: {ctx}: array count exceeds prologue budget"
                        )));
                    }
                    for _ in 0..count_usize {
                        self.value(elem_type, depth + 1, ctx)?;
                    }
                }
                GgufValue::Array {
                    elem_type,
                    len: count,
                }
            }
            GgufType::Uint64 => GgufValue::Uint64(self.u64(ctx)?),
            GgufType::Int64 => GgufValue::Int64(self.i64(ctx)?),
            GgufType::Float64 => GgufValue::Float64(f64::from_le_bytes(self.fixed::<8>(ctx)?)),
        })
    }
}

impl GgufMap {
    /// Read and validate the metadata and tensor table of `path`. No payload
    /// bytes are decoded or copied.
    pub fn read(path: &Path) -> io::Result<Self> {
        match Self::read_inheriting(path, None) {
            Ok(mut map) => {
                map.resolve_split(path)?;
                Ok(map)
            }
            Err(error) => {
                // A metadata-less later shard resolves through shard 1,
                // which carries the metadata and rebuilds the merged map.
                if let Some((prefix, index, count, width)) = split_name(path)
                    && index > 1
                    && index <= count
                {
                    let first = split_path(&prefix, 1, count, width);
                    if first != path {
                        return Self::read(&first);
                    }
                }
                Err(error)
            }
        }
    }

    fn split_u64(&self, key: &str) -> Option<u64> {
        // GGUF writers store split.* counts as u16; accept every uint width.
        match self.metadata.get(key) {
            Some(GgufValue::Uint8(value)) => Some(u64::from(*value)),
            Some(GgufValue::Uint16(value)) => Some(u64::from(*value)),
            Some(GgufValue::Uint32(value)) => Some(u64::from(*value)),
            Some(GgufValue::Uint64(value)) => Some(*value),
            _ => None,
        }
    }

    /// Merge sibling shards declared by `split.count` metadata. Shard
    /// files follow the llama.cpp `-NNNNN-of-NNNNN.gguf` naming; anything
    /// else is a named refusal, never a silently partial tensor table.
    fn resolve_split(&mut self, primary_path: &Path) -> io::Result<()> {
        let Some(count) = self.split_u64("split.count") else {
            return Ok(());
        };
        if count <= 1 {
            return Ok(());
        }
        let count = usize::try_from(count)
            .map_err(|_| super::invalid("GGUF: split.count exceeds usize"))?;
        let Some((prefix, primary_index, name_count, width)) = split_name(primary_path) else {
            return Err(super::invalid(format!(
                "GGUF: split.count={count} but '{}' carries no '-NNNNN-of-NNNNN.gguf' suffix; cannot resolve sibling shards (keep split GGUF shard names)",
                primary_path.display()
            )));
        };
        if name_count != count {
            return Err(super::invalid(format!(
                "GGUF: split.count={count} disagrees with filename shard count {name_count} in '{}'",
                primary_path.display()
            )));
        }
        let primary_shard = self.shards.len();
        self.shards.push(GgufShard {
            path: primary_path.to_path_buf(),
            data_start: self.data_start,
            file_len: self.file_len,
        });
        for name in self.tensors.keys().cloned().collect::<Vec<_>>() {
            self.tensor_shard.insert(name, primary_shard);
        }
        for index in 1..=count {
            if index == primary_index {
                continue;
            }
            let sibling = split_path(&prefix, index, count, width);
            if !sibling.exists() {
                return Err(super::invalid(format!(
                    "GGUF: split shard {index}/{count} missing: '{}' (declared by split.count in '{}')",
                    sibling.display(),
                    primary_path.display()
                )));
            }
            let shard = Self::read_inheriting(&sibling, Some(self))?;
            if let Some(no) = shard.split_u64("split.no")
                && no != u64::try_from(index - 1).expect("shard index fits u64")
            {
                return Err(super::invalid(format!(
                    "GGUF: split shard '{}' declares split.no={no}, expected {}",
                    sibling.display(),
                    index - 1
                )));
            }
            let shard_index = self.shards.len();
            self.shards.push(GgufShard {
                path: sibling.clone(),
                data_start: shard.data_start,
                file_len: shard.file_len,
            });
            for (name, tensor) in shard.tensors {
                if self.tensors.insert(name.clone(), tensor).is_some() {
                    return Err(super::invalid(format!(
                        "GGUF: duplicate tensor name '{name}' across split shards"
                    )));
                }
                self.tensor_shard.insert(name, shard_index);
            }
        }
        if let Some(total) = self.split_u64("split.tensors.count") {
            let total = usize::try_from(total)
                .map_err(|_| super::invalid("GGUF: split.tensors.count exceeds usize"))?;
            if total != self.tensors.len() {
                return Err(super::invalid(format!(
                    "GGUF: split.tensors.count={total} but merged shards hold {} tensors",
                    self.tensors.len()
                )));
            }
        }
        Ok(())
    }

    /// Source `(path, data_start, file_len)` when `name` lives in a sibling
    /// split shard; `None` for tensors in the file passed to read calls.
    pub(crate) fn tensor_location(&self, name: &str) -> Option<(PathBuf, u64, u64)> {
        let shard = &self.shards[*self.tensor_shard.get(name)?];
        Some((shard.path.clone(), shard.data_start, shard.file_len))
    }

    /// Read a split shard that may carry no metadata of its own: `primary`'s
    /// metadata and array offsets are inherited when the shard lacks them.
    ///
    /// # Errors
    ///
    /// The same [`std::io::Error`]s as [`Self::read`].
    #[expect(
        clippy::too_many_lines,
        reason = "one bounded sequential pass keeps GGUF header validation order explicit"
    )]
    pub fn read_inheriting(path: &Path, primary: Option<&Self>) -> io::Result<Self> {
        let file_len = std::fs::metadata(path)?.len();
        let mut file = std::fs::File::open(path)?;
        let mut reader = Bounded {
            file: &mut file,
            pos: 0,
            file_len,
            budget: super::MAX_HEADER,
        };

        if reader.fixed::<4>("magic")? != *b"GGUF" {
            return Err(super::invalid("GGUF: bad magic"));
        }
        let version = reader.u32("version")?;
        if version != 2 && version != 3 {
            return Err(super::invalid(format!(
                "GGUF: unsupported version {version}"
            )));
        }
        let tensor_count = reader.u64("tensor count")?;
        let kv_count = reader.u64("KV count")?;
        if kv_count > MAX_KVS {
            return Err(super::invalid(format!(
                "GGUF: KV count {kv_count} exceeds {MAX_KVS}"
            )));
        }
        if tensor_count > reader.budget / MIN_TENSOR_BYTES {
            return Err(super::invalid(format!(
                "GGUF: tensor count {tensor_count} exceeds prologue budget"
            )));
        }
        let tensor_count = usize::try_from(tensor_count)
            .map_err(|_| super::invalid("GGUF: tensor count exceeds usize"))?;

        let mut metadata = primary.map_or_else(BTreeMap::new, |primary| primary.metadata.clone());
        let mut arrays = primary.map_or_else(BTreeMap::new, |primary| primary.arrays.clone());
        let mut local = std::collections::BTreeSet::new();
        for _ in 0..kv_count {
            let key = reader.string("metadata key")?;
            validate_key(&key, "metadata key")?;
            if !local.insert(key.clone()) {
                return Err(super::invalid(format!(
                    "GGUF: duplicate metadata key '{key}'"
                )));
            }
            let ctx = format!("metadata '{key}'");
            let type_id = reader.u32(&ctx)?;
            let kind = GgufType::from_id(type_id).ok_or_else(|| {
                super::invalid(format!("GGUF: {ctx}: unsupported type {type_id}"))
            })?;
            // Inherited offsets belong to the primary file: never shadow them
            // with this shard's positions.
            if kind == GgufType::Array && !arrays.contains_key(&key) {
                arrays.insert(key.clone(), reader.pos);
            }
            let value = reader.value(kind, 0, &ctx)?;
            metadata.insert(key, value);
        }

        let architecture = match metadata.get("general.architecture") {
            Some(GgufValue::String(value)) => value.clone(),
            Some(_) => {
                return Err(super::invalid(
                    "GGUF: 'general.architecture' must be a string",
                ));
            }
            None => return Err(super::invalid("GGUF: missing 'general.architecture'")),
        };
        validate_architecture(&architecture)?;
        let alignment = match metadata.get("general.alignment") {
            None => DEFAULT_ALIGNMENT,
            Some(GgufValue::Uint32(value))
                if *value != 0 && *value % 8 == 0 && *value <= MAX_ALIGNMENT =>
            {
                *value
            }
            Some(_) => {
                return Err(super::invalid(
                    "GGUF: 'general.alignment' must be a nonzero uint32 multiple of 8",
                ));
            }
        };

        let mut tensors = BTreeMap::new();
        for _ in 0..tensor_count {
            let name = reader.string("tensor name")?;
            validate_key(&name, "tensor name")?;
            if tensors.contains_key(&name) {
                return Err(super::invalid(format!(
                    "GGUF: duplicate tensor name '{name}'"
                )));
            }
            let ctx = format!("tensor '{name}'");
            let dims = reader.u32(&ctx)?;
            if dims == 0 || dims > MAX_DIMS {
                return Err(super::invalid(format!(
                    "GGUF: {ctx}: unsupported dimension count {dims}"
                )));
            }
            let mut shape = Vec::with_capacity(dims as usize);
            let mut elements = 1u64;
            for _ in 0..dims {
                let dim = reader.i64(&ctx)?;
                if dim <= 0 {
                    return Err(super::invalid(format!(
                        "GGUF: {ctx}: nonpositive dimension"
                    )));
                }
                let dim = u64::try_from(dim)
                    .map_err(|_| super::invalid(format!("GGUF: {ctx}: invalid dimension")))?;
                elements = elements.checked_mul(dim).ok_or_else(|| {
                    super::invalid(format!("GGUF: {ctx}: shape element overflow"))
                })?;
                shape.push(usize::try_from(dim).map_err(|_| {
                    super::invalid(format!("GGUF: {ctx}: dimension exceeds usize"))
                })?);
            }
            let dtype = reader.u32(&ctx)?;
            let (values_per_block, block_bytes) = storage_layout(dtype)
                .ok_or_else(|| super::invalid(format!("GGUF: {ctx}: unsupported dtype {dtype}")))?;
            if !elements.is_multiple_of(values_per_block) {
                return Err(super::invalid(format!(
                    "GGUF: {ctx}: element count not a multiple of {values_per_block}"
                )));
            }
            let byte_len = elements
                .checked_div(values_per_block)
                .and_then(|blocks| blocks.checked_mul(block_bytes))
                .ok_or_else(|| super::invalid(format!("GGUF: {ctx}: byte length overflow")))?;
            let offset = reader.u64(&ctx)?;
            if offset % u64::from(alignment) != 0 {
                return Err(super::invalid(format!(
                    "GGUF: {ctx}: offset {offset} not aligned to {alignment}"
                )));
            }
            tensors.insert(
                name.clone(),
                GgufTensor {
                    name,
                    dtype,
                    shape,
                    offset: usize::try_from(offset).map_err(|_| {
                        super::invalid(format!("GGUF: {ctx}: offset exceeds usize"))
                    })?,
                    byte_len: usize::try_from(byte_len).map_err(|_| {
                        super::invalid(format!("GGUF: {ctx}: byte length exceeds usize"))
                    })?,
                },
            );
        }

        let data_start = align_up(reader.pos, alignment)?;
        let mut ranges = Vec::with_capacity(tensors.len());
        for tensor in tensors.values() {
            let ctx = format!("tensor '{}'", tensor.name);
            let offset = u64::try_from(tensor.offset)
                .map_err(|_| super::invalid(format!("GGUF: {ctx}: offset exceeds u64")))?;
            let start = data_start
                .checked_add(offset)
                .ok_or_else(|| super::invalid(format!("GGUF: {ctx}: tensor offset overflow")))?;
            let byte_len = u64::try_from(tensor.byte_len)
                .map_err(|_| super::invalid(format!("GGUF: {ctx}: byte length exceeds u64")))?;
            let end = start
                .checked_add(byte_len)
                .ok_or_else(|| super::invalid(format!("GGUF: {ctx}: tensor range overflow")))?;
            if end > file_len {
                return Err(super::invalid(format!(
                    "GGUF: {ctx}: tensor data exceeds file length"
                )));
            }
            ranges.push((start, end, tensor.name.as_str()));
        }
        ranges.sort_unstable();
        let mut cursor = 0u64;
        for (start, end, name) in ranges {
            if start < cursor {
                return Err(super::invalid(format!(
                    "GGUF: tensor ranges overlap at '{name}'"
                )));
            }
            cursor = end;
        }

        Ok(Self {
            metadata,
            tensors,
            architecture,
            alignment,
            version,
            data_start,
            file_len,
            arrays,
            shards: Vec::new(),
            tensor_shard: BTreeMap::new(),
        })
    }

    /// Look up one tensor by exact GGUF name.
    pub fn get(&self, name: &str) -> Option<&GgufTensor> {
        self.tensors.get(name)
    }

    /// Look up one tensor by exact name, then caller-supplied aliases in order.
    /// The shared reader has no family alias table.
    pub fn get_aliased<'a>(&'a self, name: &str, aliases: &[&str]) -> Option<&'a GgufTensor> {
        self.get(name)
            .or_else(|| aliases.iter().find_map(|alias| self.get(alias)))
    }

    /// All tensors in the map, by exact GGUF name.
    pub fn tensors(&self) -> &BTreeMap<String, GgufTensor> {
        &self.tensors
    }

    /// Number of tensors in the map.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// True when the file declares no tensors.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// GGUF container version (2 or 3).
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Validated `general.architecture` identifier.
    pub fn architecture(&self) -> &str {
        &self.architecture
    }

    /// Effective alignment used for the tensor-data section.
    pub fn alignment(&self) -> u32 {
        self.alignment
    }

    /// Byte offset of the aligned tensor-data section in the file.
    pub fn data_start(&self) -> u64 {
        self.data_start
    }

    /// Total file length observed at read time.
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    /// All parsed metadata values, including unknown keys.
    pub fn metadata(&self) -> &BTreeMap<String, GgufValue> {
        &self.metadata
    }

    /// Look up one metadata value by exact key.
    pub fn get_metadata(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    /// Materialize one array-valued metadata key from `path`. [`Self::read`]
    /// bounds and skips array elements; this seeks back to the declaration.
    /// `None` when `key` is absent or not an array; nested arrays come back
    /// as bare declarations.
    pub fn read_array(&self, path: &Path, key: &str) -> io::Result<Option<Vec<GgufValue>>> {
        let Some(offset) = self.arrays.get(key) else {
            return Ok(None);
        };
        if std::fs::metadata(path)?.len() != self.file_len {
            return Err(super::invalid("GGUF: file length changed since read"));
        }
        let mut file = std::fs::File::open(path)?;
        file.seek(SeekFrom::Start(*offset))?;
        let mut reader = Bounded {
            file: &mut file,
            pos: *offset,
            file_len: self.file_len,
            budget: self.data_start.saturating_sub(*offset),
        };
        let ctx = format!("metadata '{key}'");
        let (elem_type, _, count) = reader.array_header(0, &ctx)?;
        let mut values = Vec::new();
        values.try_reserve_exact(count).map_err(|_| {
            super::invalid(format!("GGUF: {ctx}: array count exceeds available memory"))
        })?;
        for _ in 0..count {
            values.push(reader.value(elem_type, 1, &ctx)?);
        }
        Ok(Some(values))
    }

    /// Read a typed `<architecture>.<field>` integer (uint32/uint64 only).
    /// Missing fields yield `None`; wrong types are an error, never coerced.
    pub fn arch_u64(&self, field: &str) -> io::Result<Option<u64>> {
        let key = format!("{}.{}", self.architecture, field);
        match self.metadata.get(&key) {
            None => Ok(None),
            Some(GgufValue::Uint32(value)) => Ok(Some(u64::from(*value))),
            Some(GgufValue::Uint64(value)) => Ok(Some(*value)),
            Some(_) => Err(super::invalid(format!(
                "GGUF: metadata '{key}': expected uint32 or uint64"
            ))),
        }
    }

    /// `<architecture>.context_length`, when present and correctly typed.
    pub fn context_length(&self) -> io::Result<Option<u64>> {
        self.arch_u64("context_length")
    }

    /// `<architecture>.embedding_length`, when present and correctly typed.
    pub fn embedding_length(&self) -> io::Result<Option<u64>> {
        self.arch_u64("embedding_length")
    }

    /// `<architecture>.block_count`, when present and correctly typed.
    pub fn block_count(&self) -> io::Result<Option<u64>> {
        self.arch_u64("block_count")
    }

    /// `<architecture>.feed_forward_length`, when present and correctly typed.
    pub fn feed_forward_length(&self) -> io::Result<Option<u64>> {
        self.arch_u64("feed_forward_length")
    }

    /// `<architecture>.attention_head_count`, when present and typed.
    pub fn attention_head_count(&self) -> io::Result<Option<u64>> {
        self.arch_u64("attention_head_count")
    }

    /// `<architecture>.attention_head_count_kv`, when present and typed.
    pub fn attention_head_count_kv(&self) -> io::Result<Option<u64>> {
        self.arch_u64("attention_head_count_kv")
    }

    /// Read exactly one tensor's payload bytes from `path`.
    pub fn read_tensor(&self, path: &Path, name: &str) -> io::Result<Vec<u8>> {
        let tensor = self
            .get(name)
            .ok_or_else(|| super::invalid(format!("GGUF: no tensor named '{name}'")))?;
        self.read_range(path, name, tensor)
    }

    /// Read exactly one payload by exact name, then caller-supplied aliases.
    pub fn read_tensor_aliased(
        &self,
        path: &Path,
        name: &str,
        aliases: &[&str],
    ) -> io::Result<Vec<u8>> {
        if let Some(tensor) = self.get(name) {
            return self.read_range(path, name, tensor);
        }
        for alias in aliases {
            if let Some(tensor) = self.get(alias) {
                return self.read_range(path, alias, tensor);
            }
        }
        Err(super::invalid(format!(
            "GGUF: no tensor named '{name}' or aliases"
        )))
    }

    fn read_range(&self, path: &Path, name: &str, tensor: &GgufTensor) -> io::Result<Vec<u8>> {
        let (path_buf, data_start, file_len) = self
            .tensor_location(name)
            .unwrap_or_else(|| (path.to_path_buf(), self.data_start, self.file_len));
        Self::read_range_at(&path_buf, data_start, file_len, name, tensor)
    }

    fn read_range_at(
        path: &Path,
        data_start: u64,
        file_len: u64,
        name: &str,
        tensor: &GgufTensor,
    ) -> io::Result<Vec<u8>> {
        let observed = std::fs::metadata(path)?.len();
        if observed != file_len {
            return Err(super::invalid("GGUF: file length changed since read"));
        }
        let offset = u64::try_from(tensor.offset)
            .map_err(|_| super::invalid(format!("GGUF: tensor '{name}': offset exceeds u64")))?;
        let byte_len = u64::try_from(tensor.byte_len).map_err(|_| {
            super::invalid(format!("GGUF: tensor '{name}': byte length exceeds u64"))
        })?;
        let start = data_start
            .checked_add(offset)
            .ok_or_else(|| super::invalid(format!("GGUF: tensor '{name}': offset overflow")))?;
        let end = start
            .checked_add(byte_len)
            .ok_or_else(|| super::invalid(format!("GGUF: tensor '{name}': range overflow")))?;
        if end > observed {
            return Err(super::invalid(format!(
                "GGUF: tensor '{name}': tensor data exceeds file length"
            )));
        }
        let mut file = std::fs::File::open(path)?;
        file.seek(SeekFrom::Start(start))?;
        let mut bytes = vec![0u8; tensor.byte_len];
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }
}
