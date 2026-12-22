//! Checkpoint-backed sparse row reads: any row of a tensor payload on demand.
//!
//! The reader holds only tensor geometry, never payload: callers pass their own
//! bounded staging buffer, so a multi-gigabyte table costs one row per read.
//! Offsets are checked u64 arithmetic and every read verifies the file length
//! is still the one validated at header time.
//!
//! Strictly read-only: the file is opened for reading, bytes are copied into
//! caller-owned staging, and no reference into file contents (shared or
//! mutable) is ever handed out, so there is no aliasing to reason about.
//! There is no mmap layer: reads go through the OS page cache, whose pages are
//! reclaimable and therefore not part of any in-process memory budget. A
//! read-only mapping would only remove the copy, not change these ownership
//! rules.

use super::{GgufMap, invalid};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// One tensor payload addressed row by row, read-only.
#[derive(Debug, Clone)]
pub struct SparseRows {
    path: PathBuf,
    data_start: u64,
    tensor_offset: u64,
    tensor_len: u64,
    row_bytes: u64,
    rows: u64,
    file_len: u64,
}

impl SparseRows {
    /// Validate that `tensor` exists and splits exactly into `row_bytes` rows.
    pub fn open(path: &Path, map: &GgufMap, tensor: &str, row_bytes: u64) -> std::io::Result<Self> {
        let entry = map
            .get(tensor)
            .ok_or_else(|| invalid(format!("GGUF: no tensor named '{tensor}'")))?;
        if row_bytes == 0 {
            return Err(invalid(format!(
                "GGUF: tensor '{tensor}': row width is zero"
            )));
        }
        let tensor_len = u64::try_from(entry.byte_len)
            .map_err(|_| invalid(format!("GGUF: tensor '{tensor}': byte length exceeds u64")))?;
        let tensor_offset = u64::try_from(entry.offset)
            .map_err(|_| invalid(format!("GGUF: tensor '{tensor}': offset exceeds u64")))?;
        if !tensor_len.is_multiple_of(row_bytes) {
            return Err(invalid(format!(
                "GGUF: tensor '{tensor}': {tensor_len} bytes is not a multiple of {row_bytes}"
            )));
        }
        let (path, data_start, file_len) = map
            .tensor_location(tensor)
            .unwrap_or_else(|| (path.to_path_buf(), map.data_start(), map.file_len()));
        Ok(Self {
            path,
            data_start,
            tensor_offset,
            tensor_len,
            row_bytes,
            rows: tensor_len / row_bytes,
            file_len,
        })
    }

    /// Row count in the tensor.
    #[must_use]
    pub fn rows(&self) -> u64 {
        self.rows
    }

    /// Bytes per row.
    #[must_use]
    pub fn row_bytes(&self) -> u64 {
        self.row_bytes
    }

    /// Read `rows.len()` rows into caller-owned `staging` (`rows.len() * row_bytes`).
    ///
    /// The file is opened read-only and nothing is written back; consecutive
    /// row indices are coalesced into one seek and read.
    pub fn read_rows<T>(&self, rows: &[T], staging: &mut [u8]) -> std::io::Result<()>
    where
        T: Copy + TryInto<u64>,
    {
        let row_bytes = usize::try_from(self.row_bytes)
            .map_err(|_| invalid("GGUF: row width exceeds usize"))?;
        let expected = rows
            .len()
            .checked_mul(row_bytes)
            .ok_or_else(|| invalid("GGUF: staging length overflow"))?;
        if staging.len() != expected {
            return Err(invalid(format!(
                "GGUF: staging has {} bytes, expected {expected}",
                staging.len()
            )));
        }
        self.check_file()?;
        let mut file = std::fs::File::open(&self.path)?;
        let mut index = 0;
        while index < rows.len() {
            let row: u64 = rows[index]
                .try_into()
                .map_err(|_| invalid("GGUF: row index exceeds u64"))?;
            if row >= self.rows {
                return Err(invalid(format!(
                    "GGUF: row {row} is outside the {} rows of the tensor",
                    self.rows
                )));
            }
            let mut count = 1;
            while index + count < rows.len()
                && rows[index + count].try_into().ok() == row.checked_add(count as u64)
            {
                count += 1;
            }
            let start = row
                .checked_mul(self.row_bytes)
                .and_then(|offset| self.tensor_offset.checked_add(offset))
                .and_then(|offset| self.data_start.checked_add(offset))
                .ok_or_else(|| invalid("GGUF: row offset overflow"))?;
            let target = &mut staging[index * row_bytes..(index + count) * row_bytes];
            file.seek(SeekFrom::Start(start))?;
            file.read_exact(target)?;
            index += count;
        }
        Ok(())
    }

    /// Read `out.len()` bytes at `offset` inside the tensor payload, read-only.
    pub fn read_range(&self, offset: u64, out: &mut [u8]) -> std::io::Result<()> {
        let len = u64::try_from(out.len()).map_err(|_| invalid("GGUF: range exceeds u64"))?;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| invalid("GGUF: range overflow"))?;
        if end > self.tensor_len {
            return Err(invalid(format!(
                "GGUF: range {offset}..{end} is outside the {} byte tensor",
                self.tensor_len
            )));
        }
        self.check_file()?;
        let start = self
            .data_start
            .checked_add(self.tensor_offset)
            .and_then(|start| start.checked_add(offset))
            .ok_or_else(|| invalid("GGUF: range offset overflow"))?;
        let mut file = std::fs::File::open(&self.path)?;
        file.seek(SeekFrom::Start(start))?;
        file.read_exact(out)
    }

    fn check_file(&self) -> std::io::Result<()> {
        if std::fs::metadata(&self.path)?.len() != self.file_len {
            return Err(invalid("GGUF: file length changed since read"));
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "sparse_rows/tests.rs"]
mod tests;
