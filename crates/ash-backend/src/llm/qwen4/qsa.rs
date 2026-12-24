//! Qwen Sparse Attention (QSA): lightning-indexer group selection and the
//! sparse attention pack over the Qwen3.5 KV machinery.
//!
//! Reference numerics mirror llama.cpp's `qwen4exp` graph at the vendored
//! revision (`llama-cpp-sys-4` 0.12.0 -> llama.cpp `1c2adc75f`):
//!
//! - `build_qsa_sel` (`src/models/qwen4exp.cpp`): a pool is the mean of
//!   `group` consecutive raw indexer keys, RMS-normed with the indexer key
//!   gain and rotated at the pool's first position. The indexer query is
//!   RMS-normed per head and rotated at the token position. A token scores
//!   only pools that end before its own group and always keeps its own
//!   partial group (the tail).
//! - `ggml_compute_forward_lightning_indexer` (`ggml/src/ggml-cpu/ops.cpp`):
//!   the lightning-indexer formula with uniform head weights,
//!   `score(pool) = sum_h relu(q_h . k_pool) * 1 / sqrt(indexer_head_dim)`.
//! - `llama_kv_cache::set_input_kpool` (`src/llama-kv-cache.cpp`): the top
//!   `indexer_top_k / group` pools expand to their cells and the tail group is
//!   kept up to the current token.
//!
//! The sparse consumer reuses the Qwen3.5 attention state: the gathered cells
//! become sorted half-open key ranges handed to
//! [`Qwen35AttentionState::append_sparse_masked`], which walks the key axis in
//! fixed tiles with an online softmax. Per-token mask memory is therefore
//! `O(selected entries + key block)` - one range per selected pool plus the
//! partial own group - instead of one additive value per context token.

use super::{Qwen4Geometry, area, invalid, require_finite, require_len};
use crate::VkError;
use crate::llm::qwen35::{Qwen35AttentionState, Qwen35AttentionWeights};
use crate::matmul::MatMul;
use crate::model::decoder_ops::{qk_norm, rms_norm, rope};
use honkbox_llm_worker::RequestCancel;

#[cfg(test)]
#[path = "qsa/tests.rs"]
mod tests;

/// Hard cap on selected groups: 512 groups is the 2048-token indexer budget at
/// group 4, the largest Qwen4-35B-A3B shape.
pub const MAX_SELECTED_GROUPS: usize = 512;

/// Additive mask value for a blocked cell: large enough to underflow the
/// softmax, finite so an all-blocked row stays numerically valid (the same
/// sentinel the dense Qwen3.5 path uses).
pub const BLOCKED: f32 = -1.0e30;

/// Indexer and pooling geometry of one QSA block, from `<arch>.attention.*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaGeometry {
    /// Tokens per pooled indexer key (`attention.compress_ratios`).
    pub group: usize,
    /// Token budget kept by top-k (`attention.indexer.top_k`).
    pub top_k: usize,
    /// Indexer query head count (`attention.indexer.head_count`).
    pub heads: usize,
    /// Indexer key width (`attention.indexer.key_length`).
    pub head_dim: usize,
}

impl QsaGeometry {
    /// Most groups one token can select, `top_k / group`, at most 512.
    #[must_use]
    pub fn selected_groups(&self) -> usize {
        self.top_k.checked_div(self.group).unwrap_or(0)
    }

    /// Entries one fully gathered row holds: every selected pool plus the tail.
    #[must_use]
    pub fn selected_entries(&self) -> usize {
        self.group.saturating_mul(self.selected_groups() + 1)
    }

    /// Uniform lightning-indexer head weight, `1 / sqrt(head_dim)`.
    #[must_use]
    pub fn score_scale(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }

    /// Width of one indexer query row across all heads.
    #[must_use]
    pub fn query_width(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Reject a geometry the selection pack cannot represent.
    pub fn validate(&self) -> Result<(), VkError> {
        for (name, value) in [
            ("qsa.group", self.group),
            ("qsa.top_k", self.top_k),
            ("qsa.heads", self.heads),
            ("qsa.head_dim", self.head_dim),
        ] {
            if value == 0 {
                return Err(invalid(name, "must be non-zero"));
            }
        }
        if self.group < 2 {
            return Err(invalid("qsa.group", "must be greater than one"));
        }
        if !self.top_k.is_multiple_of(self.group) {
            return Err(invalid("qsa.top_k", "must be a multiple of qsa.group"));
        }
        if self.selected_groups() > MAX_SELECTED_GROUPS {
            return Err(invalid("qsa.top_k", "selects more than 512 groups"));
        }
        Ok(())
    }
}

/// Indexer projections of one QSA block.
#[derive(Debug, Clone)]
pub struct QsaIndexerWeights {
    /// `[hidden, heads * head_dim]` query projection.
    pub q_proj: Vec<f32>,
    /// `[hidden, head_dim]` key projection: one shared key head.
    pub k_proj: Vec<f32>,
    /// `[head_dim]` per-head query RMSNorm gain.
    pub q_norm: Vec<f32>,
    /// `[head_dim]` pooled-key RMSNorm gain.
    pub k_norm: Vec<f32>,
}

impl QsaIndexerWeights {
    /// Reject weights that do not match the metadata-derived geometry.
    pub fn validate(&self, geometry: &Qwen4Geometry) -> Result<(), VkError> {
        let qsa = &geometry.qsa;
        let hidden = geometry.hidden;
        require_len(
            self.q_proj.len(),
            area(hidden, qsa.query_width(), "indexer.q_proj")?,
            "indexer.q_proj",
        )?;
        require_len(
            self.k_proj.len(),
            area(hidden, qsa.head_dim, "indexer.k_proj")?,
            "indexer.k_proj",
        )?;
        require_len(self.q_norm.len(), qsa.head_dim, "indexer.q_norm")?;
        require_len(self.k_norm.len(), qsa.head_dim, "indexer.k_norm")?;
        for (name, values) in [
            ("indexer.q_proj", &self.q_proj),
            ("indexer.k_proj", &self.k_proj),
            ("indexer.q_norm", &self.q_norm),
            ("indexer.k_norm", &self.k_norm),
        ] {
            require_finite(values, name)?;
        }
        Ok(())
    }
}

/// Raw indexer keys `[tokens, head_dim]`, un-normed and un-rotated: the
/// reference pools before applying either.
pub fn raw_keys(
    x: &[f32],
    tokens: usize,
    geometry: &Qwen4Geometry,
    weights: &QsaIndexerWeights,
) -> Result<Vec<f32>, VkError> {
    raw_keys_on(x, tokens, geometry, weights, None)
}

/// GPU twin of [`raw_keys`]: the key projection dispatches on the caller's
/// device-bound [`MatMul`]. GPU errors propagate - no CPU fallback.
///
/// # Errors
///
/// The same [`VkError`]s as [`raw_keys`], plus any dispatch or device-admission
/// failure from [`MatMul::run`].
pub fn raw_keys_gpu(
    x: &[f32],
    tokens: usize,
    geometry: &Qwen4Geometry,
    weights: &QsaIndexerWeights,
    matmul: &MatMul,
) -> Result<Vec<f32>, VkError> {
    raw_keys_on(x, tokens, geometry, weights, Some(matmul))
}

fn raw_keys_on(
    x: &[f32],
    tokens: usize,
    geometry: &Qwen4Geometry,
    weights: &QsaIndexerWeights,
    matmul: Option<&MatMul>,
) -> Result<Vec<f32>, VkError> {
    let hidden = geometry.hidden;
    let head_dim = geometry.qsa.head_dim;
    require_len(x.len(), area(tokens, hidden, "x")?, "x")?;
    super::project(x, &weights.k_proj, tokens, hidden, head_dim, matmul, None)
}

/// Per-head RMS-normed and rotated indexer queries `[tokens, heads * head_dim]`,
/// row `r` rotated at `position_start + r`.
pub fn queries(
    x: &[f32],
    tokens: usize,
    position_start: u64,
    geometry: &Qwen4Geometry,
    weights: &QsaIndexerWeights,
) -> Result<Vec<f32>, VkError> {
    queries_on(x, tokens, position_start, geometry, weights, None)
}

/// GPU twin of [`queries`]: the query projection dispatches on the caller's
/// device-bound [`MatMul`]; per-head norm and rotation stay on the host. GPU
/// errors propagate — no CPU fallback.
///
/// # Errors
///
/// The same [`VkError`]s as [`queries`], plus any dispatch or device-admission
/// failure from [`MatMul::run`].
pub fn queries_gpu(
    x: &[f32],
    tokens: usize,
    position_start: u64,
    geometry: &Qwen4Geometry,
    weights: &QsaIndexerWeights,
    matmul: &MatMul,
) -> Result<Vec<f32>, VkError> {
    queries_on(x, tokens, position_start, geometry, weights, Some(matmul))
}

fn queries_on(
    x: &[f32],
    tokens: usize,
    position_start: u64,
    geometry: &Qwen4Geometry,
    weights: &QsaIndexerWeights,
    matmul: Option<&MatMul>,
) -> Result<Vec<f32>, VkError> {
    let qsa = &geometry.qsa;
    let hidden = geometry.hidden;
    require_len(x.len(), area(tokens, hidden, "x")?, "x")?;
    let width = qsa.query_width();
    let projected = super::project(x, &weights.q_proj, tokens, hidden, width, matmul, None)?;
    let mut normed = vec![0.0; projected.len()];
    qk_norm(
        &projected,
        &mut normed,
        tokens,
        qsa.heads,
        qsa.head_dim,
        &weights.q_norm,
        geometry.eps,
    )?;
    let mut out = vec![0.0; normed.len()];
    for row in 0..tokens {
        let position = position_start
            .checked_add(row as u64)
            .ok_or_else(|| invalid("position", "overflow"))?;
        rope(
            &normed[row * width..(row + 1) * width],
            &mut out[row * width..(row + 1) * width],
            1,
            qsa.heads,
            qsa.head_dim,
            position,
            geometry.rotary_dim,
            geometry.theta,
        )?;
    }
    Ok(out)
}

/// Mean of each complete group of raw keys, `[tokens / group, head_dim]`.
pub fn pool_means(
    raw: &[f32],
    tokens: usize,
    head_dim: usize,
    group: usize,
) -> Result<Vec<f32>, VkError> {
    if group == 0 {
        return Err(invalid("group", "must be non-zero"));
    }
    require_len(raw.len(), area(tokens, head_dim, "raw")?, "raw")?;
    let pools = tokens / group;
    let mut out = vec![0.0; area(pools, head_dim, "pools")?];
    for pool in 0..pools {
        let row = &mut out[pool * head_dim..(pool + 1) * head_dim];
        for member in 0..group {
            let source = (pool * group + member) * head_dim;
            for (value, &raw) in row.iter_mut().zip(&raw[source..source + head_dim]) {
                *value += raw;
            }
        }
    }
    let scale = 1.0 / group as f32;
    for value in &mut out {
        *value *= scale;
    }
    Ok(out)
}

/// RMS-norm one pooled key and rotate it at its group's first position.
pub fn rotate_pool(
    pool: &mut [f32],
    position: u64,
    geometry: &Qwen4Geometry,
    weights: &QsaIndexerWeights,
) -> Result<(), VkError> {
    let head_dim = geometry.qsa.head_dim;
    require_len(pool.len(), head_dim, "pool")?;
    let mut normed = vec![0.0; head_dim];
    rms_norm(
        pool,
        &mut normed,
        1,
        head_dim,
        &weights.k_norm,
        geometry.eps,
    )?;
    rope(
        &normed,
        pool,
        1,
        1,
        head_dim,
        position,
        geometry.rotary_dim,
        geometry.theta,
    )
}

/// Lightning-indexer pool scores for one query row:
/// `sum_h relu(q_h . k_pool) * 1 / sqrt(head_dim)`.
pub fn score_pools(
    query: &[f32],
    pooled: &[f32],
    geometry: &QsaGeometry,
) -> Result<Vec<f32>, VkError> {
    let dim = geometry.head_dim;
    require_len(query.len(), geometry.query_width(), "query")?;
    if !pooled.len().is_multiple_of(dim) {
        return Err(invalid("pooled", "must be whole key rows"));
    }
    let scale = geometry.score_scale();
    Ok(pooled
        .chunks_exact(dim)
        .map(|key| {
            let rectified: f32 = (0..geometry.heads)
                .map(|head| {
                    let q = &query[head * dim..(head + 1) * dim];
                    let dot: f32 = q.iter().zip(key).map(|(a, b)| a * b).sum();
                    dot.max(0.0)
                })
                .sum();
            rectified * scale
        })
        .collect())
}

/// Top `n_top` pool ids by score, best first, ties to the lower id.
///
/// The reference `ggml_top_k` returns an unordered set with unspecified tie
/// order; the selected mask is order-independent, and this deterministic
/// order is what the golden tests pin.
#[must_use]
pub fn top_pools(scores: &[f32], n_top: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order.truncate(n_top.min(scores.len()));
    order
}

/// Expand selected pools to their KV cells plus the query's own partial
/// group, `[group * (groups.len() + 1)]`.
///
/// Tail slots the token does not have yet are `u32::MAX`; the reference packs
/// them with the token's own cell so a scatter stays in bounds, which selects
/// the same distinct cells.
pub fn gather_cells(
    groups: &[usize],
    position: usize,
    geometry: &QsaGeometry,
) -> Result<Vec<u32>, VkError> {
    let group = geometry.group;
    let own = position / group;
    let tail = position % group + 1;
    let mut cells = Vec::with_capacity(group * (groups.len() + 1));
    for &pool in groups {
        if pool >= own {
            return Err(invalid("groups", "must precede the query's own group"));
        }
        for member in 0..group {
            cells.push((pool * group + member) as u32);
        }
    }
    for member in 0..group {
        cells.push(if member < tail {
            (own * group + member) as u32
        } else {
            u32::MAX
        });
    }
    Ok(cells)
}

/// Additive mask row over `keys` cells: keeps every gathered cell.
#[must_use]
pub fn mask_row(cells: &[u32], keys: usize) -> Vec<f32> {
    let mut mask = vec![BLOCKED; keys];
    for &cell in cells {
        if (cell as usize) < keys {
            mask[cell as usize] = 0.0;
        }
    }
    mask
}

/// One token's QSA selection as sorted, merged, half-open KV cell ranges.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QsaSparseSelection {
    /// Selected pool ids, best first.
    pub groups: Vec<usize>,
    /// Sorted, merged, half-open key ranges actually attended.
    pub ranges: Vec<(u32, u32)>,
}

/// Sorted, merged, half-open KV cell ranges for the selected pools plus the
/// query's own partial group.
///
/// The ranges name exactly the cells [`gather_cells`] returns (minus its
/// `u32::MAX` tail padding), so a consumer attends the same keys without a
/// dense mask row. Memory is one range per selected pool plus the tail, at
/// most `selected_groups + 1` entries.
pub fn cell_ranges(
    groups: &[usize],
    position: usize,
    geometry: &QsaGeometry,
) -> Result<Vec<(u32, u32)>, VkError> {
    let group = geometry.group;
    let own = position / group;
    let tail = position % group + 1;
    let mut pools = Vec::with_capacity(groups.len() + 1);
    for &pool in groups {
        if pool >= own {
            return Err(invalid("groups", "must precede the query's own group"));
        }
        pools.push(pool);
    }
    pools.push(own);
    pools.sort_unstable();
    let mut ranges: Vec<(u32, u32)> = Vec::with_capacity(pools.len());
    for pool in pools {
        let start = pool * group;
        let end = if pool == own {
            own * group + tail
        } else {
            (pool + 1) * group
        };
        match ranges.last_mut() {
            Some(last) if last.1 as usize == start => last.1 = end as u32,
            _ => ranges.push((start as u32, end as u32)),
        }
    }
    Ok(ranges)
}

/// Intersect sorted half-open ranges with the valid key cells.
///
/// Padding cells stay in the KV cache but are dropped from the attended
/// ranges, matching the dense prefill mask that blocks them. A run of
/// padding cells inside a range splits it, so the result is still sorted
/// and merged.
pub(crate) fn clip_ranges(ranges: &[(u32, u32)], valid: &[bool]) -> Vec<(u32, u32)> {
    let mut kept: Vec<(u32, u32)> = Vec::with_capacity(ranges.len());
    for &(start, stop) in ranges {
        let mut cursor = start as usize;
        while cursor < stop as usize {
            if !valid[cursor] {
                cursor += 1;
                continue;
            }
            let run = cursor;
            while cursor < stop as usize && valid[cursor] {
                cursor += 1;
            }
            kept.push((run as u32, cursor as u32));
        }
    }
    kept
}

/// One token's QSA selection.
#[derive(Debug, Clone, PartialEq)]
pub struct QsaSelection {
    /// Selected pool ids, best first.
    pub groups: Vec<usize>,
    /// Gathered KV cells, `u32::MAX` for tail slots the token lacks.
    pub cells: Vec<u32>,
    /// Additive attention-mask row over the token's causal key prefix.
    pub mask: Vec<f32>,
}

/// Incremental indexer cache for one QSA block of one sequence: raw keys for
/// every token and normalized/rotated pooled keys for every complete group.
#[derive(Debug, Clone, PartialEq)]
pub struct QsaIndexerState {
    geometry: QsaGeometry,
    raw: Vec<f32>,
    pooled: Vec<f32>,
    tokens: usize,
}

impl QsaIndexerState {
    /// Validate the geometry and allocate empty caches.
    pub fn new(geometry: &Qwen4Geometry) -> Result<Self, VkError> {
        geometry.validate()?;
        Ok(Self {
            geometry: geometry.qsa,
            raw: Vec::new(),
            pooled: Vec::new(),
            tokens: 0,
        })
    }

    /// Number of tokens whose raw keys are cached.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tokens
    }

    /// Whether no token has been cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens == 0
    }

    /// Number of complete pooled groups.
    #[must_use]
    pub fn pools(&self) -> usize {
        self.tokens / self.geometry.group
    }

    /// Reset every cache while retaining the validated geometry.
    pub fn clear(&mut self) {
        self.raw.clear();
        self.pooled.clear();
        self.tokens = 0;
    }

    /// Truncate to an exact token count; pooled keys are recomputed
    /// deterministically when those tokens are pushed again.
    pub fn rewind(&mut self, target: usize) -> Result<(), VkError> {
        if target > self.tokens {
            return Err(invalid("indexer", "rewind target exceeds state"));
        }
        let dim = self.geometry.head_dim;
        self.raw.truncate(target * dim);
        self.pooled.truncate((target / self.geometry.group) * dim);
        self.tokens = target;
        Ok(())
    }

    /// Append one raw key; completes a pooled key every `group` tokens.
    pub fn push_key(
        &mut self,
        raw_key: &[f32],
        position: u64,
        geometry: &Qwen4Geometry,
        weights: &QsaIndexerWeights,
    ) -> Result<(), VkError> {
        let qsa = &self.geometry;
        require_len(raw_key.len(), qsa.head_dim, "indexer.raw_key")?;
        require_finite(raw_key, "indexer.raw_key")?;
        if position as usize != self.tokens {
            return Err(invalid("indexer", "position must follow the cached prefix"));
        }
        self.raw.extend_from_slice(raw_key);
        self.tokens += 1;
        if self.tokens.is_multiple_of(qsa.group) {
            let start = (self.tokens - qsa.group) * qsa.head_dim;
            let mut pool = pool_means(
                &self.raw[start..self.tokens * qsa.head_dim],
                qsa.group,
                qsa.head_dim,
                qsa.group,
            )?;
            let first = position + 1 - qsa.group as u64;
            rotate_pool(&mut pool, first, geometry, weights)?;
            self.pooled.extend_from_slice(&pool);
        }
        Ok(())
    }

    /// Pool scores visible to the token at `position`: every pool that ends
    /// before the token's own group, in pool order.
    pub fn scores(&self, query: &[f32], position: u64) -> Result<Vec<f32>, VkError> {
        let qsa = &self.geometry;
        if position as usize + 1 != self.tokens {
            return Err(invalid("indexer", "must hold exactly the causal prefix"));
        }
        let visible = position as usize / qsa.group;
        score_pools(query, &self.pooled[..visible * qsa.head_dim], qsa)
    }

    /// Select the visible top pools and gather their cells plus the tail.
    pub fn select(&self, query: &[f32], position: u64) -> Result<QsaSelection, VkError> {
        let qsa = &self.geometry;
        let scores = self.scores(query, position)?;
        let groups = top_pools(&scores, qsa.selected_groups());
        let cells = gather_cells(&groups, position as usize, qsa)?;
        let mask = mask_row(&cells, position as usize + 1);
        Ok(QsaSelection {
            groups,
            cells,
            mask,
        })
    }

    /// Select the visible top pools as bounded key ranges.
    ///
    /// Equivalent to [`Self::select`] but the result costs one range per
    /// selected pool instead of one mask value per context token.
    pub fn select_ranges(
        &self,
        query: &[f32],
        position: u64,
    ) -> Result<QsaSparseSelection, VkError> {
        let scores = self.scores(query, position)?;
        let groups = top_pools(&scores, self.geometry.selected_groups());
        let ranges = cell_ranges(&groups, position as usize, &self.geometry)?;
        Ok(QsaSparseSelection { groups, ranges })
    }
}

/// One QSA block's request state: the Qwen3.5 KV cache plus its indexer cache.
#[derive(Debug, Clone)]
pub struct QsaState {
    attention: Qwen35AttentionState,
    indexer: QsaIndexerState,
}

impl QsaState {
    /// Allocate an empty KV and indexer cache for one geometry.
    pub fn new(geometry: &Qwen4Geometry) -> Result<Self, VkError> {
        Ok(Self {
            attention: Qwen35AttentionState::new(&geometry.hybrid_geometry())?,
            indexer: QsaIndexerState::new(geometry)?,
        })
    }

    /// Number of committed tokens.
    #[must_use]
    pub fn len(&self) -> usize {
        self.attention.len()
    }

    /// Whether no token has been committed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.attention.is_empty()
    }

    /// Rewind the KV cache and the indexer to an exact token count.
    pub fn rewind(&mut self, target: usize) -> Result<(), VkError> {
        self.attention.rewind(target)?;
        self.indexer.rewind(target)
    }

    /// Reset both caches.
    pub fn clear(&mut self) {
        self.attention.clear();
        self.indexer.clear();
    }

    /// Persistent attention KV element bytes (indexer state excluded).
    pub fn bytes(&self) -> Result<u64, VkError> {
        self.attention.kv_bytes()
    }

    /// Append one valid token: index it, select the sparse key ranges, and run
    /// the gated attention over exactly those keys.
    pub fn attend(
        &mut self,
        x: &[f32],
        geometry: &Qwen4Geometry,
        attention: &Qwen35AttentionWeights,
        weights: &QsaIndexerWeights,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, VkError> {
        self.attend_with(x, geometry, attention, weights, None, cancel)
    }

    /// GPU twin of [`Self::attend`]: the indexer projections and the attention
    /// input/output projections dispatch on `matmul`; pooling, selection and
    /// softmax stay on the host. GPU errors propagate - no CPU fallback.
    ///
    /// # Errors
    ///
    /// The same [`VkError`]s as [`Self::attend`], plus any dispatch or
    /// device-admission failure from [`MatMul::run`].
    pub fn attend_gpu(
        &mut self,
        x: &[f32],
        geometry: &Qwen4Geometry,
        attention: &Qwen35AttentionWeights,
        weights: &QsaIndexerWeights,
        matmul: &MatMul,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, VkError> {
        self.attend_with(x, geometry, attention, weights, Some(matmul), cancel)
    }

    fn attend_with(
        &mut self,
        x: &[f32],
        geometry: &Qwen4Geometry,
        attention: &Qwen35AttentionWeights,
        weights: &QsaIndexerWeights,
        matmul: Option<&MatMul>,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, VkError> {
        let position = self.attention.len() as u64;
        let checkpoint = self.indexer.len();
        let result = (|| {
            let query = queries_on(x, 1, position, geometry, weights, matmul)?;
            let raw = raw_keys_on(x, 1, geometry, weights, matmul)?;
            self.indexer.push_key(&raw, position, geometry, weights)?;
            let selection = self.indexer.select_ranges(&query, position)?;
            let hybrid = geometry.hybrid_geometry();
            match matmul {
                Some(matmul) => self.attention.append_sparse_masked_gpu(
                    x,
                    &hybrid,
                    attention,
                    &selection.ranges,
                    matmul,
                    cancel,
                ),
                None => self.attention.append_sparse_masked(
                    x,
                    &hybrid,
                    attention,
                    &selection.ranges,
                    cancel,
                ),
            }
        })();
        match result {
            Ok(out) => Ok(out),
            Err(error) => {
                self.indexer.rewind(checkpoint)?;
                Err(error)
            }
        }
    }
}

/// Dense prefill of one QSA block: every row's selection is built from the
/// rows before it exactly as [`QsaState::attend`] builds it token by token.
///
/// Padding rows stay in the KV cache (they occupy cells, like the reference
/// cache) but are blocked as queries and keys in the attention mask.
pub fn prefill(
    x: &[f32],
    valid: &[bool],
    geometry: &Qwen4Geometry,
    attention: &Qwen35AttentionWeights,
    weights: &QsaIndexerWeights,
) -> Result<Vec<f32>, VkError> {
    prefill_with(x, valid, geometry, attention, weights, None)
}

/// GPU twin of [`prefill`]: the indexer projections and every row attention
/// input/output projections dispatch on `matmul`; pooling, selection, mask and
/// softmax stay on the host. GPU errors propagate - no CPU fallback.
///
/// # Errors
///
/// The same [`VkError`]s as [`prefill`], plus any dispatch or device-admission
/// failure from [`MatMul::run`].
pub fn prefill_gpu(
    x: &[f32],
    valid: &[bool],
    geometry: &Qwen4Geometry,
    attention: &Qwen35AttentionWeights,
    weights: &QsaIndexerWeights,
    matmul: &MatMul,
) -> Result<Vec<f32>, VkError> {
    prefill_with(x, valid, geometry, attention, weights, Some(matmul))
}

fn prefill_with(
    x: &[f32],
    valid: &[bool],
    geometry: &Qwen4Geometry,
    attention: &Qwen35AttentionWeights,
    weights: &QsaIndexerWeights,
    matmul: Option<&MatMul>,
) -> Result<Vec<f32>, VkError> {
    geometry.validate()?;
    let rows = valid.len();
    if rows == 0 || rows > geometry.max_tokens {
        return Err(invalid("tokens", "outside 1..=max_tokens"));
    }
    let hidden = geometry.hidden;
    require_len(x.len(), area(rows, hidden, "x")?, "x")?;
    require_finite(x, "x")?;
    weights.validate(geometry)?;
    let qsa = &geometry.qsa;
    let query_rows = queries_on(x, rows, 0, geometry, weights, matmul)?;
    let raw_rows = raw_keys_on(x, rows, geometry, weights, matmul)?;
    let hybrid = geometry.hybrid_geometry();
    let mut indexer = QsaIndexerState::new(geometry)?;
    let mut attention_state = Qwen35AttentionState::new(&hybrid)?;
    let cancel = RequestCancel::new();
    let dim = qsa.head_dim;
    let width = qsa.query_width();
    let padded = valid.iter().any(|ok| !ok);
    let mut out = vec![0.0; rows * hidden];
    for row in 0..rows {
        let position = row as u64;
        indexer.push_key(
            &raw_rows[row * dim..(row + 1) * dim],
            position,
            geometry,
            weights,
        )?;
        let query = &query_rows[row * width..(row + 1) * width];
        let row_x = &x[row * hidden..(row + 1) * hidden];
        let attended = if valid[row] {
            let selection = indexer.select_ranges(query, position)?;
            let kept = if padded {
                clip_ranges(&selection.ranges, valid)
            } else {
                selection.ranges
            };
            match matmul {
                Some(matmul) => attention_state
                    .append_sparse_masked_gpu(row_x, &hybrid, attention, &kept, matmul, &cancel)?,
                None => attention_state
                    .append_sparse_masked(row_x, &hybrid, attention, &kept, &cancel)?,
            }
        } else {
            // A padding row is blocked as a query, so its dense row is
            // entirely `BLOCKED`; the reference softmax then stays uniform
            // over the prefix, exactly as before.
            let mask = vec![BLOCKED; row + 1];
            match matmul {
                Some(matmul) => attention_state.append_masked_gpu(
                    row_x,
                    &hybrid,
                    attention,
                    Some(&mask),
                    matmul,
                    &cancel,
                )?,
                None => attention_state.append_masked(
                    row_x,
                    &hybrid,
                    attention,
                    Some(&mask),
                    &cancel,
                )?,
            }
        };
        out[row * hidden..(row + 1) * hidden].copy_from_slice(&attended);
    }
    Ok(out)
}
