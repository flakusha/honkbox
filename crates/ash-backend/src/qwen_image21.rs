// size-allow: 640 — CPU attention reference plus request-scoped prefix proof.
//! CPU proof for Qwen-Image/Edit 2.1 segment attention and prefix `K`/`V` reuse.
//!
//! This is a diffusion-step proof, not autoregressive token sampling. It opens
//! no Vulkan device, reads no checkpoint and exposes no generation surface.
//! Query and value tensors are token-major (`[token, head, width]`); key
//! tensors are head-blocked (`[head, head_dim, token]`), matching
//! `attention` (feature-gated). Additive masks are row-major (`[query, key]`).

use std::collections::HashMap;
use std::fmt;

/// Visibility mode of one ordered segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentKind {
    /// Each query sees only keys at or before its own position in this segment.
    Text,
    /// Every query sees the whole segment.
    Bidirectional,
}

/// Weight-independent byte accounting for one stored prefix layer.
///
/// This mirrors the shared request-local state accounting fields without
/// depending on the feature-gated LLM state module.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixBytes {
    /// Exact stored key/value element bytes.
    pub kv_bytes: u64,
    /// Cache key and layout metadata bytes.
    pub metadata_bytes: u64,
    /// Host-resident persistent bytes.
    pub ram_bytes: u64,
}

/// One half-open, non-empty, contiguous segment in the packed sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    /// Query/key visibility inside the segment.
    pub kind: SegmentKind,
    /// First packed token index, inclusive.
    pub start: usize,
    /// One past the last packed token index.
    pub end: usize,
}

impl Segment {
    /// Construct a segment after rejecting an empty or reversed range.
    pub fn new(kind: SegmentKind, start: usize, end: usize) -> Result<Self, ProofError> {
        if end <= start {
            return Err(ProofError::Malformed("segment range must be non-empty"));
        }
        Ok(Self { kind, start, end })
    }

    /// Number of packed tokens in the segment.
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    /// Whether the segment contains no tokens. Constructed segments never do.
    pub fn is_empty(&self) -> bool {
        self.start >= self.end
    }
}

/// Per-head geometry shared by the mask builder and the CPU reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AttentionLayout {
    /// Positive head count.
    pub heads: usize,
    /// Positive per-head query/key width.
    pub head_dim: usize,
    /// Positive per-head value width.
    pub value_dim: usize,
}

/// Named failure from segment validation or prefix reuse.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProofError {
    /// A required collection has no elements.
    Empty(&'static str),
    /// A declared shape, range or layout is inconsistent.
    Malformed(&'static str),
    /// A checked size computation overflowed or allocation failed.
    Overflow(&'static str),
    /// An input tensor contains a non-finite value.
    NonFinite(&'static str),
    /// A tensor or mask does not match the declared shape.
    Length(&'static str),
    /// Stored prefix state is absent, stale or does not match the request.
    CacheMiss(&'static str),
}

impl fmt::Display for ProofError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty(name) => write!(f, "{name}: must not be empty"),
            Self::Malformed(name) => write!(f, "{name}: malformed or inconsistent"),
            Self::Overflow(name) => write!(f, "{name}: overflow or allocation failure"),
            Self::NonFinite(name) => write!(f, "{name}: contains non-finite values"),
            Self::Length(name) => write!(f, "{name}: length does not match declared shape"),
            Self::CacheMiss(name) => write!(f, "prefix cache miss: {name}"),
        }
    }
}

impl std::error::Error for ProofError {}

fn product(a: usize, b: usize, name: &'static str) -> Result<usize, ProofError> {
    a.checked_mul(b).ok_or(ProofError::Overflow(name))
}

fn require_finite(values: &[f32], name: &'static str) -> Result<(), ProofError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(ProofError::NonFinite(name));
    }
    Ok(())
}

fn validate(
    segments: &[Segment],
    seq_len: usize,
    layout: AttentionLayout,
) -> Result<(), ProofError> {
    if segments.is_empty() {
        return Err(ProofError::Empty("segments"));
    }
    if seq_len == 0 {
        return Err(ProofError::Empty("sequence"));
    }
    if layout.heads == 0 || layout.head_dim == 0 || layout.value_dim == 0 {
        return Err(ProofError::Malformed("attention layout"));
    }
    product(seq_len, seq_len, "additive mask elements")?;
    product(layout.heads, layout.head_dim, "key width")?;
    product(layout.heads, layout.value_dim, "value width")?;
    let mut cursor = 0;
    for segment in segments {
        if segment.start != cursor || segment.end <= segment.start || segment.end > seq_len {
            return Err(ProofError::Malformed("segment gaps, overlap or bound"));
        }
        cursor = segment.end;
    }
    if cursor != seq_len {
        return Err(ProofError::Malformed(
            "segments must cover the whole sequence",
        ));
    }
    Ok(())
}

fn segment_at(segments: &[Segment], token: usize) -> usize {
    segments
        .iter()
        .position(|segment| token < segment.end)
        .unwrap_or(segments.len() - 1)
}

/// Build the additive block-causal mask used by Qwen-Image-2.1.
///
/// A query in segment `i` sees every key through the end of segment `i`.
/// Text queries additionally cannot see later keys in the same segment;
/// bidirectional queries see their entire segment. No query sees a later
/// segment.
pub fn build_segment_mask(
    segments: &[Segment],
    seq_len: usize,
    layout: AttentionLayout,
) -> Result<Vec<f32>, ProofError> {
    validate(segments, seq_len, layout)?;
    let elements = product(seq_len, seq_len, "additive mask elements")?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(elements)
        .map_err(|_| ProofError::Overflow("additive mask allocation"))?;
    for query in 0..seq_len {
        let query_segment = segment_at(segments, query);
        for key in 0..seq_len {
            let key_segment = segment_at(segments, key);
            let allowed = key_segment < query_segment
                || (key_segment == query_segment
                    && (segments[query_segment].kind == SegmentKind::Bidirectional
                        || key <= query));
            values.push(if allowed { 0.0 } else { f32::NEG_INFINITY });
        }
    }
    Ok(values)
}

/// Independent F32 masked attention reference over one head-split tensor set.
///
/// Output is token-major `[seq_q, heads, value_dim]`. Mask rows are selected by
/// `query`, columns by `key`; `-INFINITY` entries are excluded before softmax.
pub fn cpu_attention(
    q: &[f32],
    k_t: &[f32],
    v: &[f32],
    seq_q: usize,
    seq_k: usize,
    layout: AttentionLayout,
    mask: &[f32],
) -> Result<Vec<f32>, ProofError> {
    if seq_q == 0 || seq_k == 0 {
        return Err(ProofError::Empty("attention sequence"));
    }
    if layout.heads == 0 || layout.head_dim == 0 || layout.value_dim == 0 {
        return Err(ProofError::Malformed("attention layout"));
    }
    let q_len = product(
        product(seq_q, layout.heads, "query elements")?,
        layout.head_dim,
        "query elements",
    )?;
    let k_len = product(
        product(layout.heads, layout.head_dim, "key elements")?,
        seq_k,
        "key elements",
    )?;
    let v_len = product(
        product(seq_k, layout.heads, "value elements")?,
        layout.value_dim,
        "value elements",
    )?;
    let mask_len = product(seq_q, seq_k, "additive mask elements")?;
    if q.len() != q_len || k_t.len() != k_len || v.len() != v_len || mask.len() != mask_len {
        return Err(ProofError::Length("attention inputs or mask"));
    }
    require_finite(q, "query")?;
    require_finite(k_t, "key")?;
    require_finite(v, "value")?;
    if mask.iter().any(|value| value.is_nan()) {
        return Err(ProofError::NonFinite("additive mask"));
    }
    let head_dim =
        u16::try_from(layout.head_dim).map_err(|_| ProofError::Overflow("head_dim scaling"))?;
    let scale = 1.0 / f32::from(head_dim).sqrt();
    let mut out = vec![
        0.0;
        product(
            seq_q,
            product(layout.heads, layout.value_dim, "output row")?,
            "output elements"
        )?
    ];
    for token in 0..seq_q {
        for head in 0..layout.heads {
            let mut scores = Vec::with_capacity(seq_k);
            for key in 0..seq_k {
                let gate = mask[token * seq_k + key];
                if gate == f32::NEG_INFINITY {
                    scores.push(None);
                    continue;
                }
                let mut score = 0.0;
                for dim in 0..layout.head_dim {
                    let q_index = (token * layout.heads + head) * layout.head_dim + dim;
                    let k_index = (head * layout.head_dim + dim) * seq_k + key;
                    score += q[q_index] * k_t[k_index];
                }
                scores.push(Some(score * scale));
            }
            let peak = scores
                .iter()
                .flatten()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            if peak == f32::NEG_INFINITY {
                return Err(ProofError::Malformed("attention row has no visible key"));
            }
            let denominator: f32 = scores
                .iter()
                .flatten()
                .map(|score| (score - peak).exp())
                .sum();
            for (key, score) in scores.iter().enumerate() {
                let Some(score) = score else { continue };
                let probability = (score - peak).exp() / denominator;
                for column in 0..layout.value_dim {
                    let v_index = (key * layout.heads + head) * layout.value_dim + column;
                    let out_index = (token * layout.heads + head) * layout.value_dim + column;
                    out[out_index] += probability * v[v_index];
                }
            }
        }
    }
    Ok(out)
}

/// Exact identity of one stored diffusion-step prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrefixKey {
    /// Model/fixture identity supplied by the caller.
    pub fixture: u64,
    /// `DiT` layer index; two layers never alias.
    pub layer: usize,
    /// Per-head geometry; a geometry change misses the cache.
    pub layout: AttentionLayout,
}

#[derive(Debug, Clone)]
struct PrefixEntry {
    segments: Vec<Segment>,
    k_t: Vec<f32>,
    v: Vec<f32>,
    checksum: u64,
}

fn checksum(k_t: &[f32], v: &[f32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for value in k_t.iter().chain(v) {
        hash ^= u64::from(value.to_bits());
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

/// Request-scoped diffusion-step prefix `K`/`V` state.
///
/// The cache owns deep copies of stored tensors. A miss never fabricates a
/// partial result: callers must run complete uncached attention themselves.
#[derive(Debug)]
pub struct PrefixCache {
    entries: HashMap<PrefixKey, PrefixEntry>,
    capacity_limit: usize,
}

impl Default for PrefixCache {
    fn default() -> Self {
        Self::with_capacity_limit(usize::MAX)
    }
}

impl PrefixCache {
    /// Construct an empty request-scoped cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct a cache that refuses a new layer past `capacity_limit`.
    ///
    /// This is the deterministic, device-free stand-in for allocation failure:
    /// callers see the same overflow error and must run uncached attention.
    // ponytail: capacity proxy, not a real OOM; swap for a fallible allocator if a device ever reports one
    pub fn with_capacity_limit(capacity_limit: usize) -> Self {
        Self {
            entries: HashMap::new(),
            capacity_limit,
        }
    }

    /// Store one layer's prefix, returning exact weight-independent byte
    /// accounting in [`PrefixBytes`].
    pub fn store(
        &mut self,
        key: PrefixKey,
        segments: &[Segment],
        k_t: &[f32],
        v: &[f32],
    ) -> Result<PrefixBytes, ProofError> {
        let layout = key.layout;
        let last = segments.last().ok_or(ProofError::Empty("segments"))?;
        let prefix_len = last.end;
        validate(segments, prefix_len, layout)?;
        let k_len = product(
            product(layout.heads, layout.head_dim, "key width")?,
            prefix_len,
            "key elements",
        )?;
        let v_len = product(
            product(prefix_len, layout.heads, "value width")?,
            layout.value_dim,
            "value elements",
        )?;
        if k_t.len() != k_len || v.len() != v_len {
            return Err(ProofError::Length("prefix tensors"));
        }
        require_finite(k_t, "prefix key")?;
        require_finite(v, "prefix value")?;
        if !self.entries.contains_key(&key) && self.entries.len() >= self.capacity_limit {
            return Err(ProofError::Overflow("prefix cache allocation"));
        }
        self.entries
            .try_reserve(1)
            .map_err(|_| ProofError::Overflow("prefix cache allocation"))?;
        let tensor_bytes = u64::try_from(k_len.saturating_add(v_len).saturating_mul(4))
            .map_err(|_| ProofError::Overflow("prefix byte accounting"))?;
        let metadata_bytes = u64::try_from(size_of::<PrefixKey>())
            .map_err(|_| ProofError::Overflow("prefix byte accounting"))?;
        let bytes = PrefixBytes {
            kv_bytes: tensor_bytes,
            metadata_bytes,
            ram_bytes: tensor_bytes,
        };
        self.entries.insert(
            key,
            PrefixEntry {
                segments: segments.to_vec(),
                k_t: k_t.to_vec(),
                v: v.to_vec(),
                checksum: checksum(k_t, v),
            },
        );
        Ok(bytes)
    }

    /// Evaluate only target queries against the stored prefix plus target.
    ///
    /// A missing, stale or corrupt entry returns [`ProofError::CacheMiss`]; no
    /// target bytes are cached and no cross-request state is retained.
    pub fn reuse(
        &self,
        key: PrefixKey,
        target_kind: SegmentKind,
        target_q: &[f32],
        target_k_t: &[f32],
        target_v: &[f32],
    ) -> Result<Vec<f32>, ProofError> {
        let layout = key.layout;
        let entry = self
            .entries
            .get(&key)
            .ok_or(ProofError::CacheMiss("no stored prefix for fixture/layer"))?;
        let prefix_len = entry
            .segments
            .last()
            .ok_or(ProofError::CacheMiss("empty layout"))?
            .end;
        let query_row = product(layout.heads, layout.head_dim, "query row")?;
        if !target_q.len().is_multiple_of(query_row) {
            return Err(ProofError::Length("target query row"));
        }
        let target_len = target_q.len() / query_row;
        if target_len == 0 {
            return Err(ProofError::Empty("target sequence"));
        }
        let seq_k = prefix_len
            .checked_add(target_len)
            .ok_or(ProofError::Overflow("sequence length"))?;
        let target_segment = Segment::new(target_kind, prefix_len, seq_k)
            .map_err(|_| ProofError::Malformed("target segment"))?;
        let mut full_segments = entry.segments.clone();
        full_segments.push(target_segment);
        validate(&full_segments, seq_k, layout)?;
        if checksum(&entry.k_t, &entry.v) != entry.checksum {
            return Err(ProofError::CacheMiss("stored prefix failed checksum"));
        }
        let key_elements = product(
            product(layout.heads, layout.head_dim, "stored key width")?,
            prefix_len,
            "stored key elements",
        )?;
        let value_elements = product(
            product(prefix_len, layout.heads, "stored value width")?,
            layout.value_dim,
            "stored value elements",
        )?;
        if entry.k_t.len() != key_elements || entry.v.len() != value_elements {
            return Err(ProofError::CacheMiss("stored prefix shape"));
        }
        require_finite(target_q, "target query")?;
        require_finite(target_k_t, "target key")?;
        require_finite(target_v, "target value")?;
        let q_len = product(
            product(target_len, layout.heads, "query elements")?,
            layout.head_dim,
            "query elements",
        )?;
        let tk_len = product(
            product(layout.heads, layout.head_dim, "key width")?,
            target_len,
            "target key elements",
        )?;
        let target_value_len = product(
            product(target_len, layout.heads, "value width")?,
            layout.value_dim,
            "target value elements",
        )?;
        if target_q.len() != q_len
            || target_k_t.len() != tk_len
            || target_v.len() != target_value_len
        {
            return Err(ProofError::Length("target tensors"));
        }
        let k_elements = product(layout.heads, layout.head_dim, "key rows")?;
        let mut k_t = Vec::with_capacity(product(k_elements, seq_k, "combined key elements")?);
        for head in 0..layout.heads {
            for dim in 0..layout.head_dim {
                let offset = (head * layout.head_dim + dim) * prefix_len;
                k_t.extend_from_slice(&entry.k_t[offset..offset + prefix_len]);
                let offset = (head * layout.head_dim + dim) * target_len;
                k_t.extend_from_slice(&target_k_t[offset..offset + target_len]);
            }
        }
        let value_row = product(layout.heads, layout.value_dim, "value row")?;
        let mut v = Vec::with_capacity(product(value_row, seq_k, "combined value elements")?);
        v.extend_from_slice(&entry.v);
        v.extend_from_slice(target_v);
        let full_mask = build_segment_mask(&full_segments, seq_k, layout)?;
        let rows = product(target_len, seq_k, "target mask rows")?;
        let start = product(prefix_len, seq_k, "prefix mask rows")?;
        let end = start
            .checked_add(rows)
            .ok_or(ProofError::Overflow("target mask range"))?;
        let mask = full_mask
            .get(start..end)
            .ok_or(ProofError::Length("target mask rows"))?;
        cpu_attention(target_q, &k_t, &v, target_len, seq_k, layout, mask)
    }

    /// Drop one stored layer, forcing a complete uncached fallback.
    pub fn invalidate(&mut self, key: PrefixKey) {
        self.entries.remove(&key);
    }
}

#[cfg(test)]
#[path = "qwen_image21/tests.rs"]
mod tests;
