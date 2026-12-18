//! PLE n-gram hash embedding: sparse `IQ4_NL` table rows, hash lookup and the
//! dilated convolution that feeds one Qwen4 layer.
//!
//! Mirrors llama.cpp `qwen4exp` (`build_inp_ple`/`build_ple`): the head count is
//! `(ngram_size - 1) * heads_per_ngram`; the causal window is the current token
//! first, then its predecessors, with EOS (or a missing predecessor) resetting
//! every older position to EOS. Each gram `n` hashes to
//! `mixed = t0*m[0] ^ ... ^ t(n-1)*m[n-1]` (wrapping u64) and each head `h` of
//! that gram maps to row `mixed % vocab[h] + offset[h]`.
//!
//! The table is a standard GGUF `IQ4_NL` tensor: rows are read on demand,
//! read-only, into caller-owned staging, never materialized as a whole, so a
//! 20.5B table costs one row per lookup.

use super::{Qwen4Geometry, area, invalid, require_finite, require_len, silu};
use crate::VkError;
use crate::checkpoint::{GgufMap, SparseRows, decode_gguf_row, row_block};
use std::path::Path;

/// Values in one `IQ4_NL` block.
const IQ4_NL_VALUES: usize = 32;

/// Metadata-derived PLE geometry of one model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleGeometry {
    /// N-gram length; the window is the current token plus `ngram_size - 1`
    /// predecessors.
    pub ngram_size: usize,
    /// Hash heads per gram level.
    pub heads_per_ngram: usize,
    /// Depthwise convolution kernel width.
    pub conv_kernel: usize,
    /// Width of one table row and one head embedding.
    pub head_dim: usize,
    /// Per-gram multipliers `[ngram_size]`.
    pub layer_multipliers: Vec<u64>,
    /// Per-head row offset `[heads]`.
    pub head_offsets: Vec<u32>,
    /// Per-head hash vocabulary `[heads]`.
    pub head_vocab_sizes: Vec<u32>,
    /// Token that resets the n-gram window.
    pub eos_token: u32,
}

impl PleGeometry {
    /// Total hash heads: one per gram level times the per-gram head count.
    #[must_use]
    pub fn heads(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    /// Reject inconsistent geometry against the model hidden width.
    pub fn validate(&self, hidden: usize) -> Result<(), VkError> {
        if self.ngram_size < 2 {
            return Err(invalid("ple.ngram_size", "must be at least two"));
        }
        if self.heads_per_ngram == 0 {
            return Err(invalid("ple.heads_per_ngram", "must be non-zero"));
        }
        if self.conv_kernel == 0 {
            return Err(invalid("ple.conv_kernel", "must be non-zero"));
        }
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(IQ4_NL_VALUES) {
            return Err(invalid(
                "ple.head_dim",
                "must be a non-zero multiple of the IQ4_NL block",
            ));
        }
        let heads = self.heads();
        if heads == 0 || heads.checked_mul(self.head_dim) != Some(hidden) {
            return Err(invalid(
                "ple.heads * head_dim",
                "must equal the model hidden width",
            ));
        }
        require_len(
            self.layer_multipliers.len(),
            self.ngram_size,
            "ple.layer_multipliers",
        )?;
        require_len(self.head_offsets.len(), heads, "ple.head_offsets")?;
        require_len(self.head_vocab_sizes.len(), heads, "ple.head_vocab_sizes")?;
        for (head, (&offset, &vocab)) in self
            .head_offsets
            .iter()
            .zip(&self.head_vocab_sizes)
            .enumerate()
        {
            if vocab == 0 || offset.checked_add(vocab).is_none() {
                return Err(invalid(
                    "ple.head range",
                    &format!("head {head} must be a non-zero range inside u32"),
                ));
            }
        }
        Ok(())
    }

    /// Smallest table row count covering every head range.
    #[must_use]
    pub fn table_rows(&self) -> u64 {
        self.head_offsets
            .iter()
            .zip(&self.head_vocab_sizes)
            .map(|(&offset, &vocab)| u64::from(offset) + u64::from(vocab))
            .max()
            .unwrap_or(0)
    }
}

/// Hash rows of one token into `out` (`geometry.heads()` entries).
///
/// `previous` is the token sequence before `token`; only its last
/// `ngram_size - 1` entries are read, oldest first.
pub fn token_indices(
    token: u32,
    previous: &[u32],
    geometry: &PleGeometry,
    out: &mut [u32],
) -> Result<(), VkError> {
    require_len(out.len(), geometry.heads(), "ple indices")?;
    require_len(
        geometry.layer_multipliers.len(),
        geometry.ngram_size,
        "ple.layer_multipliers",
    )?;
    let per_gram = geometry.heads_per_ngram;
    for gram in 2..=geometry.ngram_size {
        let mut mixed = u64::from(token).wrapping_mul(geometry.layer_multipliers[0]);
        let mut cut = false;
        for position in 1..gram {
            let value = if cut || position > previous.len() {
                geometry.eos_token
            } else {
                previous[previous.len() - position]
            };
            cut = value == geometry.eos_token;
            mixed ^= u64::from(value).wrapping_mul(geometry.layer_multipliers[position]);
        }
        for head in 0..per_gram {
            let index = (gram - 2) * per_gram + head;
            let vocab = u64::from(geometry.head_vocab_sizes[index]);
            let row = mixed % vocab + u64::from(geometry.head_offsets[index]);
            out[index] = u32::try_from(row).map_err(|_| invalid("ple row", "index exceeds u32"))?;
        }
    }
    Ok(())
}

/// One table row index per head for every token, causally.
pub fn row_indices(tokens: &[u32], geometry: &PleGeometry) -> Result<Vec<u32>, VkError> {
    let heads = geometry.heads();
    let mut out = vec![0; area(tokens.len(), heads, "ple indices")?];
    for (index, &token) in tokens.iter().enumerate() {
        token_indices(
            token,
            &tokens[..index],
            geometry,
            &mut out[index * heads..(index + 1) * heads],
        )?;
    }
    Ok(out)
}

/// Sparse `IQ4_NL` PLE table: one row per hash bucket, read on demand.
#[derive(Debug, Clone)]
pub struct PleTable {
    rows: SparseRows,
    geometry: PleGeometry,
    dtype: u32,
}

impl PleTable {
    /// Open `tensor` as the `[head_dim, table_rows]` quantized table.
    pub fn open(
        path: &Path,
        map: &GgufMap,
        tensor: &str,
        geometry: PleGeometry,
        hidden: usize,
    ) -> Result<Self, VkError> {
        geometry.validate(hidden)?;
        let entry = map
            .get(tensor)
            .ok_or_else(|| invalid("ple.table", &format!("tensor '{tensor}' missing")))?;
        let (values_per_block, bytes_per_block) = row_block(entry.dtype).ok_or_else(|| {
            invalid(
                "ple.table",
                &format!("dtype {} has no decodable row layout", entry.dtype),
            )
        })?;
        if !geometry.head_dim.is_multiple_of(values_per_block) {
            return Err(invalid(
                "ple.table",
                &format!(
                    "head_dim {} is not a multiple of the dtype block {values_per_block}",
                    geometry.head_dim
                ),
            ));
        }
        let row_bytes = (geometry.head_dim / values_per_block * bytes_per_block) as u64;
        let rows = SparseRows::open(path, map, tensor, row_bytes)
            .map_err(|error| invalid("ple.table", &format!("sparse rows: {error}")))?;
        let needed = geometry.table_rows();
        if rows.rows() < needed {
            return Err(invalid(
                "ple.table",
                &format!("has {} rows but the head ranges need {needed}", rows.rows()),
            ));
        }
        let count = usize::try_from(rows.rows())
            .map_err(|_| invalid("ple.table", "row count exceeds usize"))?;
        if entry.shape != [geometry.head_dim, count] {
            return Err(invalid(
                "ple.table",
                &format!("shape {:?} must be [head_dim, rows]", entry.shape),
            ));
        }
        Ok(Self {
            rows,
            geometry,
            dtype: entry.dtype,
        })
    }

    /// Bytes of one table row.
    #[must_use]
    pub fn row_bytes(&self) -> u64 {
        self.rows.row_bytes()
    }

    /// Read and decode one row per index into `out` (`indices.len() * head_dim`).
    pub fn gather(
        &self,
        indices: &[u32],
        staging: &mut [u8],
        out: &mut [f32],
    ) -> Result<(), VkError> {
        let row_bytes = usize::try_from(self.rows.row_bytes())
            .map_err(|_| invalid("ple.table", "row width exceeds usize"))?;
        require_len(
            staging.len(),
            area(indices.len(), row_bytes, "ple staging")?,
            "ple staging",
        )?;
        require_len(
            out.len(),
            area(indices.len(), self.geometry.head_dim, "ple rows")?,
            "ple rows",
        )?;
        self.rows
            .read_rows(indices, staging)
            .map_err(|error| invalid("ple.table", &format!("read: {error}")))?;
        for (row, (bytes, values)) in staging
            .chunks_exact(row_bytes)
            .zip(out.chunks_exact_mut(self.geometry.head_dim))
            .enumerate()
        {
            decode_gguf_row(self.dtype, bytes, values)
                .map_err(|error| invalid("ple.table", &format!("row {row} decode: {error}")))?;
        }
        require_finite(out, "ple rows")
    }
}

/// Runtime PLE weights of one layer.
#[derive(Debug, Clone)]
pub struct PleWeights {
    /// Hash and convolution geometry.
    pub geometry: PleGeometry,
    /// Sparse table.
    pub table: PleTable,
    /// `[hc_dim, conv_kernel]` channel-major convolution weights (GGUF `ne`
    /// order of `ple_conv1d.weight`).
    pub conv: Vec<f32>,
}

impl PleWeights {
    /// Reject weights that do not match the model geometry.
    pub fn validate(&self, geometry: &Qwen4Geometry) -> Result<(), VkError> {
        self.geometry.validate(geometry.hidden)?;
        require_len(
            self.conv.len(),
            area(geometry.hc_dim(), self.geometry.conv_kernel, "ple.conv")?,
            "ple.conv",
        )?;
        require_finite(&self.conv, "ple.conv")
    }

    /// Staging bytes one [`Self::step`] needs.
    pub fn staging_bytes(&self) -> usize {
        self.geometry.heads() * self.table.row_bytes() as usize
    }

    /// Contribution of a token run with no prior state: `[tokens.len(), hc_dim]`.
    pub fn prefill(&self, tokens: &[u32], geometry: &Qwen4Geometry) -> Result<Vec<f32>, VkError> {
        self.validate(geometry)?;
        if tokens.is_empty() {
            return Err(invalid("tokens", "PLE run must be non-empty"));
        }
        let heads = self.geometry.heads();
        let hidden = geometry.hidden;
        let hc_dim = geometry.hc_dim();
        let row_bytes = usize::try_from(self.table.row_bytes())
            .map_err(|_| invalid("ple.table", "row width exceeds usize"))?;
        let mut indices = vec![0; area(tokens.len(), heads, "ple indices")?];
        let mut staging = vec![0u8; area(indices.len(), row_bytes, "ple staging")?];
        let mut gathered = vec![0.0; area(tokens.len(), hidden, "ple gathered")?];
        for (index, &token) in tokens.iter().enumerate() {
            token_indices(
                token,
                &tokens[..index],
                &self.geometry,
                &mut indices[index * heads..(index + 1) * heads],
            )?;
        }
        self.table.gather(&indices, &mut staging, &mut gathered)?;
        let mut inputs = vec![0.0; area(tokens.len(), hc_dim, "ple inputs")?];
        broadcast(&gathered, geometry, &mut inputs)?;
        let mut history = Vec::new();
        let mut out = vec![0.0; area(tokens.len(), hc_dim, "ple out")?];
        conv_silu(
            &inputs,
            &self.conv,
            hc_dim,
            self.geometry.conv_kernel,
            self.geometry.ngram_size,
            &mut history,
            &mut out,
        )?;
        require_finite(&out, "ple out")?;
        Ok(out)
    }

    /// One token with `history` of the previous conv inputs; returns its
    /// `[hc_dim]` contribution and appends the token input to `history`.
    pub fn step(
        &self,
        previous: &[u32],
        token: u32,
        geometry: &Qwen4Geometry,
        history: &mut Vec<f32>,
        staging: &mut [u8],
    ) -> Result<Vec<f32>, VkError> {
        self.validate(geometry)?;
        let heads = self.geometry.heads();
        let hidden = geometry.hidden;
        let hc_dim = geometry.hc_dim();
        require_len(staging.len(), self.staging_bytes(), "ple staging")?;
        let mut indices = vec![0; heads];
        token_indices(token, previous, &self.geometry, &mut indices)?;
        let mut gathered = vec![0.0; hidden];
        self.table.gather(&indices, staging, &mut gathered)?;
        let mut inputs = vec![0.0; hc_dim];
        broadcast(&gathered, geometry, &mut inputs)?;
        let mut out = vec![0.0; hc_dim];
        conv_silu(
            &inputs,
            &self.conv,
            hc_dim,
            self.geometry.conv_kernel,
            self.geometry.ngram_size,
            history,
            &mut out,
        )?;
        require_finite(&out, "ple out")?;
        Ok(out)
    }
}

/// Broadcast every gathered `[tokens, hidden]` row to all hyper-connection
/// streams: `[tokens, hc_dim]`.
fn broadcast(gathered: &[f32], geometry: &Qwen4Geometry, out: &mut [f32]) -> Result<(), VkError> {
    let hidden = geometry.hidden;
    let hc = geometry.hc_count;
    let hc_dim = geometry.hc_dim();
    if gathered.is_empty() || !gathered.len().is_multiple_of(hidden) {
        return Err(invalid(
            "ple gathered",
            "must be a non-empty [tokens, hidden] run",
        ));
    }
    let tokens = gathered.len() / hidden;
    require_len(out.len(), area(tokens, hc_dim, "ple inputs")?, "ple inputs")?;
    for row in 0..tokens {
        for stream in 0..hc {
            let target = row * hc_dim + stream * hidden;
            out[target..target + hidden]
                .copy_from_slice(&gathered[row * hidden..(row + 1) * hidden]);
        }
    }
    Ok(())
}

/// Depthwise causal convolution dilated by the n-gram size, then SiLU.
///
/// `out[c, t] = silu(sum_k w[k, c] * x[c, t - (K-1-k)*dilation])` with `w`
/// stored channel-major (`[channels, kernel]`); positions before the start of
/// the run come from `history` (zero before the sequence start). `history` is
/// extended with every input row, so a request rewind is a truncation.
pub fn conv_silu(
    values: &[f32],
    weights: &[f32],
    channels: usize,
    kernel: usize,
    dilation: usize,
    history: &mut Vec<f32>,
    out: &mut [f32],
) -> Result<(), VkError> {
    if channels == 0 || kernel == 0 || dilation == 0 {
        return Err(invalid(
            "ple.conv",
            "channels, kernel and dilation must be non-zero",
        ));
    }
    if values.is_empty() || !values.len().is_multiple_of(channels) {
        return Err(invalid(
            "ple.conv",
            "values must be a non-empty [tokens, channels] run",
        ));
    }
    require_len(
        weights.len(),
        area(channels, kernel, "ple.conv weights")?,
        "ple.conv weights",
    )?;
    require_len(out.len(), values.len(), "ple out")?;
    require_finite(values, "ple inputs")?;
    require_finite(weights, "ple.conv weights")?;
    if !history.len().is_multiple_of(channels) {
        return Err(invalid("ple history", "must be whole rows"));
    }
    let tokens = values.len() / channels;
    let past = history.len() / channels;
    for token in 0..tokens {
        for channel in 0..channels {
            let mut sum = 0.0;
            for tap in 0..kernel {
                let back = (kernel - 1 - tap) * dilation;
                let position = token.cast_signed() - back.cast_signed();
                let value = if position < 0 {
                    let index = past.cast_signed() + position;
                    if index < 0 {
                        0.0
                    } else {
                        history[index as usize * channels + channel]
                    }
                } else {
                    values[position as usize * channels + channel]
                };
                sum += weights[channel * kernel + tap] * value;
            }
            out[token * channels + channel] = silu(sum);
        }
    }
    history.extend_from_slice(values);
    Ok(())
}

/// Exact per-request PLE history: committed tokens and conv input rows.
///
/// Kept per token so rewinding to a token count restores the exact n-gram
/// context and convolution window; bounded by the request token cap.
#[derive(Debug, Clone)]
pub struct PleHistory {
    tokens: Vec<u32>,
    rows: Vec<f32>,
    channels: usize,
}

impl PleHistory {
    /// Empty history for a model with `hc_dim` conv channels.
    #[must_use]
    pub fn new(hc_dim: usize) -> Self {
        Self {
            tokens: Vec::new(),
            rows: Vec::new(),
            channels: hc_dim,
        }
    }

    /// Committed token count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether no token has been committed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Persistent history bytes (token ids and convolution input rows).
    pub fn bytes(&self) -> u64 {
        let bytes = self
            .tokens
            .capacity()
            .saturating_mul(std::mem::size_of::<u32>())
            .saturating_add(
                self.rows
                    .capacity()
                    .saturating_mul(std::mem::size_of::<f32>()),
            );
        u64::try_from(bytes).unwrap_or(u64::MAX)
    }

    /// Drop everything at or after `target` tokens.
    pub fn rewind(&mut self, target: usize) -> Result<(), VkError> {
        if target > self.tokens.len() {
            return Err(invalid("ple history", "rewind target exceeds state"));
        }
        let rows = target
            .checked_mul(self.channels)
            .ok_or_else(|| invalid("ple history", "row count overflow"))?;
        self.tokens.truncate(target);
        self.rows.truncate(rows);
        Ok(())
    }

    /// Reset while keeping the allocation.
    pub fn clear(&mut self) {
        self.tokens.clear();
        self.rows.clear();
    }

    /// Append one token: its n-gram context and its conv input row.
    pub fn step(
        &mut self,
        weights: &PleWeights,
        token: u32,
        geometry: &Qwen4Geometry,
        staging: &mut [u8],
    ) -> Result<Vec<f32>, VkError> {
        let Self { tokens, rows, .. } = self;
        let out = weights.step(tokens, token, geometry, rows, staging)?;
        tokens.push(token);
        Ok(out)
    }
}

#[cfg(test)]
#[path = "ple/tests.rs"]
mod tests;
