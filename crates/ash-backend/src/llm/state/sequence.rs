//! Request-local KV/recurrent storage, exact rewind and attention dispatch.

use super::kv::{HostKvSpill, HostSpillStats};
use super::mask::{
    AdditiveMask, MaskMode, TokenPosition, build_mask, build_mask_rows, mask_block_rows,
};
use super::plan::{
    KvPlan, LayerPlan, MatrixPlan, RecurrentPlan, StatePlan, checked_add, checked_mul, error,
    nonzero, u32_shape,
};
use crate::attention::{Attention, AttentionShape};
use honkbox_llm_worker::{LlmError, RequestCancel};
use std::collections::VecDeque;
use std::sync::Arc;

/// Exact rewind spacing for recurrent layers: snapshots at every multiple of
/// this interval are retained, and the most recent `RECURRENT_CHECKPOINT_INTERVAL`
/// tokens are always retained per-token.
const RECURRENT_CHECKPOINT_INTERVAL: usize = 32;

/// Caller-produced state for one layer at one token.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LayerUpdate {
    /// Unique-head K in `[kv_head, head_dim]` order.
    pub key: Vec<f32>,
    /// Unique-head V in `[kv_head, value_dim]` order.
    pub value: Vec<f32>,
    /// Complete post-token convolution history in `[channel, history]` order.
    pub convolution: Vec<f32>,
    /// Complete post-token row-major matrix slots in plan order.
    pub matrices: Vec<Vec<f32>>,
}

/// Caller-produced updates for one logical token.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenUpdate {
    /// Packed segment containing this token.
    pub segment: u32,
    /// One update per plan layer, in plan order.
    pub layers: Vec<LayerUpdate>,
}

/// Unique-head attention inputs in transient token-major layout.
#[derive(Debug, Clone, PartialEq)]
pub struct KvAttentionViews {
    /// One `[token, head_dim]` buffer per unique KV head.
    pub keys: Vec<Vec<f32>>,
    /// One `[token, value_dim]` buffer per unique KV head.
    pub values: Vec<Vec<f32>>,
    /// Absolute positions of the retained keys.
    pub positions: Vec<TokenPosition>,
}

/// Unique-head attention inputs as raw f16 bits (stored form, no decode).
#[derive(Debug, Clone, PartialEq)]
pub struct KvHalfAttentionViews {
    /// One `[token, head_dim]` f16-bit buffer per unique KV head.
    pub keys: Vec<Vec<u16>>,
    /// One `[token, value_dim]` f16-bit buffer per unique KV head.
    pub values: Vec<Vec<u16>>,
    /// Absolute positions of the retained keys.
    pub positions: Vec<TokenPosition>,
}

/// Unique-head attention inputs as raw Q8_0 blocks (stored form, no decode).
#[derive(Debug, Clone, PartialEq)]
pub struct KvQ8AttentionViews {
    /// One `[token, head_dim]` Q8_0 block buffer per unique KV head.
    pub keys: Vec<Vec<u8>>,
    /// One `[token, value_dim]` Q8_0 block buffer per unique KV head.
    pub values: Vec<Vec<u8>>,
    /// Absolute positions of the retained keys.
    pub positions: Vec<TokenPosition>,
}

/// Borrowed current recurrent slots for caller-owned update equations.
#[derive(Debug, Clone, Copy)]
pub struct RecurrentViews<'a> {
    /// Complete post-token convolution history in `[channel, history]` order.
    pub convolution: &'a [f32],
    /// Complete post-token row-major matrix slots in plan order.
    pub matrices: &'a [Vec<f32>],
}

/// Exact weight-independent state and state-owned scratch byte accounting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StateBytes {
    /// Allocated unique-head K/V element storage.
    pub kv_bytes: u64,
    /// COW-shared recurrent slots and retained exact rewind snapshots.
    pub recurrent_bytes: u64,
    /// Token positions and per-segment position counters.
    pub position_bytes: u64,
    /// Plan/container metadata and diagnostic names.
    pub metadata_bytes: u64,
    /// State-owned host/device-visible scratch for the requested query shape.
    pub scratch_bytes: u64,
    /// Persistent state plus state-owned scratch resident in host memory.
    pub ram_bytes: u64,
    /// State-owned scratch crossing the device residency seam.
    pub vram_bytes: u64,
}

#[derive(Debug, Clone)]
pub(super) enum LayerState {
    Stateless,
    Kv(KvState),
    Recurrent(RecurrentState),
}

#[derive(Debug, Clone)]
pub(super) enum KvState {
    // Append journal: one COW block per committed token per unique head.
    F32 {
        keys: Vec<VecDeque<Arc<[f32]>>>,
        values: Vec<VecDeque<Arc<[f32]>>>,
    },
    /// F16 storage (element_bytes=2): encode-on-append, decode-on-read.
    F16 {
        keys: Vec<VecDeque<Arc<[u16]>>>,
        values: Vec<VecDeque<Arc<[u16]>>>,
    },
    /// Q8_0 storage (element_bytes=0): block-quantized (f16 scale + 32*i8 per 32 values).
    Q8_0 {
        keys: Vec<VecDeque<Arc<[u8]>>>,
        values: Vec<VecDeque<Arc<[u8]>>>,
    },
}

impl KvState {
    fn len(&self) -> usize {
        match self {
            Self::F32 { keys, .. } => keys[0].len(),
            Self::F16 { keys, .. } => keys[0].len(),
            Self::Q8_0 { keys, .. } => keys[0].len(),
        }
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn clear(&mut self) {
        match self {
            Self::F32 { keys, values } => {
                for head in keys {
                    head.clear();
                }
                for head in values {
                    head.clear();
                }
            }
            Self::F16 { keys, values } => {
                for head in keys {
                    head.clear();
                }
                for head in values {
                    head.clear();
                }
            }
            Self::Q8_0 { keys, values } => {
                for head in keys {
                    head.clear();
                }
                for head in values {
                    head.clear();
                }
            }
        }
    }

    fn pop_front(&mut self) {
        match self {
            Self::F32 { keys, values } => {
                for head in keys {
                    head.pop_front();
                }
                for head in values {
                    head.pop_front();
                }
            }
            Self::F16 { keys, values } => {
                for head in keys {
                    head.pop_front();
                }
                for head in values {
                    head.pop_front();
                }
            }
            Self::Q8_0 { keys, values } => {
                for head in keys {
                    head.pop_front();
                }
                for head in values {
                    head.pop_front();
                }
            }
        }
    }

    fn pop_back(&mut self) {
        match self {
            Self::F32 { keys, values } => {
                for head in keys {
                    head.pop_back();
                }
                for head in values {
                    head.pop_back();
                }
            }
            Self::F16 { keys, values } => {
                for head in keys {
                    head.pop_back();
                }
                for head in values {
                    head.pop_back();
                }
            }
            Self::Q8_0 { keys, values } => {
                for head in keys {
                    head.pop_back();
                }
                for head in values {
                    head.pop_back();
                }
            }
        }
    }

    fn decode_key_head(&self, head: usize, dim: usize, out: &mut Vec<f32>) {
        match self {
            Self::F32 { keys, .. } => {
                for row in &keys[head] {
                    out.extend_from_slice(row);
                }
            }
            Self::F16 { keys, .. } => {
                for row in &keys[head] {
                    super::kv::decode_f16_into(row, out);
                }
            }
            Self::Q8_0 { keys, .. } => {
                for row in &keys[head] {
                    super::kv::decode_q8_0_into(row, dim, out);
                }
            }
        }
    }

    fn decode_value_head(&self, head: usize, dim: usize, out: &mut Vec<f32>) {
        match self {
            Self::F32 { values, .. } => {
                for row in &values[head] {
                    out.extend_from_slice(row);
                }
            }
            Self::F16 { values, .. } => {
                for row in &values[head] {
                    super::kv::decode_f16_into(row, out);
                }
            }
            Self::Q8_0 { values, .. } => {
                for row in &values[head] {
                    super::kv::decode_q8_0_into(row, dim, out);
                }
            }
        }
    }

    /// Serialize the front token of every head into `out` without popping.
    fn front_block(&self, plan: &KvPlan, out: &mut Vec<u8>) -> Result<(), LlmError> {
        match self {
            Self::F32 { keys, values } => {
                for head in 0..plan.kv_heads {
                    let key = keys[head]
                        .front()
                        .ok_or_else(|| error("spill", &plan.name, "key", "is empty"))?;
                    out.extend(key.iter().flat_map(|value| value.to_le_bytes()));
                    let value = values[head]
                        .front()
                        .ok_or_else(|| error("spill", &plan.name, "value", "is empty"))?;
                    out.extend(value.iter().flat_map(|value| value.to_le_bytes()));
                }
            }
            Self::F16 { keys, values } => {
                for head in 0..plan.kv_heads {
                    let key = keys[head]
                        .front()
                        .ok_or_else(|| error("spill", &plan.name, "key", "is empty"))?;
                    out.extend(key.iter().flat_map(|bits| bits.to_le_bytes()));
                    let value = values[head]
                        .front()
                        .ok_or_else(|| error("spill", &plan.name, "value", "is empty"))?;
                    out.extend(value.iter().flat_map(|bits| bits.to_le_bytes()));
                }
            }
            Self::Q8_0 { keys, values } => {
                for head in 0..plan.kv_heads {
                    let key = keys[head]
                        .front()
                        .ok_or_else(|| error("spill", &plan.name, "key", "is empty"))?;
                    out.extend_from_slice(key);
                    let value = values[head]
                        .front()
                        .ok_or_else(|| error("spill", &plan.name, "value", "is empty"))?;
                    out.extend_from_slice(value);
                }
            }
        }
        Ok(())
    }

    /// Inverse of [`Self::front_block`]: push one token block at the front.
    fn push_front_block(&mut self, plan: &KvPlan, bytes: &[u8]) -> Result<(), LlmError> {
        let expected = kv_token_bytes(plan)?;
        if bytes.len() != expected {
            return Err(error(
                "restore",
                &plan.name,
                "block",
                &format!("is {} bytes, expected {expected}", bytes.len()),
            ));
        }
        let mut cursor = 0;
        match self {
            Self::F32 { keys, values } => {
                for head in 0..plan.kv_heads {
                    let key = read_f32_block(bytes, &mut cursor, plan.head_dim, &plan.name, "key")?;
                    let value =
                        read_f32_block(bytes, &mut cursor, plan.value_dim, &plan.name, "value")?;
                    reserve_front(&mut keys[head], &plan.name, "key")?;
                    keys[head].push_front(Arc::from(key));
                    reserve_front(&mut values[head], &plan.name, "value")?;
                    values[head].push_front(Arc::from(value));
                }
            }
            Self::F16 { keys, values } => {
                for head in 0..plan.kv_heads {
                    let key = read_u16_block(bytes, &mut cursor, plan.head_dim, &plan.name, "key")?;
                    let value =
                        read_u16_block(bytes, &mut cursor, plan.value_dim, &plan.name, "value")?;
                    reserve_front(&mut keys[head], &plan.name, "key")?;
                    keys[head].push_front(Arc::from(key));
                    reserve_front(&mut values[head], &plan.name, "value")?;
                    values[head].push_front(Arc::from(value));
                }
            }
            Self::Q8_0 { keys, values } => {
                for head in 0..plan.kv_heads {
                    let key_len = super::kv::q8_0_encoded_len(plan.head_dim);
                    let key = take_block(bytes, &mut cursor, key_len, &plan.name, "key")?;
                    let value_len = super::kv::q8_0_encoded_len(plan.value_dim);
                    let value = take_block(bytes, &mut cursor, value_len, &plan.name, "value")?;
                    reserve_front(&mut keys[head], &plan.name, "key")?;
                    keys[head].push_front(Arc::from(key));
                    reserve_front(&mut values[head], &plan.name, "value")?;
                    values[head].push_front(Arc::from(value));
                }
            }
        }
        if cursor != bytes.len() {
            return Err(error("restore", &plan.name, "block", "has trailing bytes"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct RecurrentSnapshot {
    convolution: Arc<Vec<f32>>,
    matrices: Arc<Vec<Vec<f32>>>,
}

#[derive(Debug, Clone)]
pub(super) struct RecurrentState {
    // COW slots: appends move the caller vectors into fresh Arcs and journal
    // entries share them by refcount instead of deep-copying per token.
    convolution: Arc<Vec<f32>>,
    matrices: Arc<Vec<Vec<f32>>>,
    // Exact checkpoints at token indices that are multiples of
    // RECURRENT_CHECKPOINT_INTERVAL and have left the recent window:
    // checkpoints[i] is the state after token RECURRENT_CHECKPOINT_INTERVAL*i.
    checkpoints: Vec<RecurrentSnapshot>,
    // Sliding window of exact per-token snapshots covering
    // `window_base..=len`; every token in the window can be rewound to.
    window: VecDeque<RecurrentSnapshot>,
    window_base: usize,
}

#[derive(Debug, Clone, Copy)]
enum RecurrentRewind {
    /// Offset into the recent per-token window.
    Window(usize),
    /// Index into the checkpoint list.
    Checkpoint(usize),
}

impl RecurrentState {
    /// Append one post-token state: payloads move into COW slots, the recent
    /// window journals them by refcount, and a snapshot leaving the window is
    /// kept only when it lands on a checkpoint.
    fn append(
        &mut self,
        convolution: Vec<f32>,
        matrices: Vec<Vec<f32>>,
        op: &str,
        layer: &str,
    ) -> Result<(), LlmError> {
        self.convolution = Arc::new(convolution);
        self.matrices = Arc::new(matrices);
        let snapshot = snapshot_from_current(self);
        self.window
            .try_reserve(1)
            .map_err(|_| error(op, layer, "recurrent window", "allocation failed"))?;
        self.window.push_back(snapshot);
        if self.window.len() > RECURRENT_CHECKPOINT_INTERVAL {
            let index = self.window_base;
            let evicted = self.window.pop_front().expect("window exceeds interval");
            self.window_base += 1;
            if index.is_multiple_of(RECURRENT_CHECKPOINT_INTERVAL) {
                self.checkpoints
                    .try_reserve(1)
                    .map_err(|_| error(op, layer, "recurrent checkpoint", "allocation failed"))?;
                self.checkpoints.push(evicted);
            }
        }
        Ok(())
    }

    /// Resolve an exact rewind target without mutating: the recent window is
    /// always exact, older targets only at checkpoint multiples.
    fn rewind_target(&self, target: usize) -> Option<RecurrentRewind> {
        if target >= self.window_base {
            Some(RecurrentRewind::Window(target - self.window_base))
        } else if target.is_multiple_of(RECURRENT_CHECKPOINT_INTERVAL) {
            let checkpoint = target / RECURRENT_CHECKPOINT_INTERVAL;
            (checkpoint < self.checkpoints.len()).then_some(RecurrentRewind::Checkpoint(checkpoint))
        } else {
            None
        }
    }

    fn apply_rewind(&mut self, target: usize, action: RecurrentRewind) {
        match action {
            RecurrentRewind::Window(index) => {
                let snapshot = self.window[index].clone();
                restore_recurrent(self, &snapshot);
                self.window.truncate(index + 1);
            }
            RecurrentRewind::Checkpoint(index) => {
                let snapshot = self.checkpoints[index].clone();
                restore_recurrent(self, &snapshot);
                self.checkpoints.truncate(index + 1);
                self.window.clear();
                self.window_base = target + 1;
            }
        }
    }
}

/// One sequence's complete request-local state.
///
/// Cloning is cheap: token payloads are copy-on-write shared and not duplicated.
/// The runtime stores caller-supplied values; it deliberately contains no
/// family update equations, tokenizer or sampler.
#[derive(Debug, Clone)]
pub struct SequenceState {
    plan: StatePlan,
    position_offset: u64,
    positions: Vec<TokenPosition>,
    segment_positions: Vec<(u32, u64)>,
    layers: Vec<LayerState>,
    host_spill: HostKvSpill,
}

impl SequenceState {
    /// Allocate validated empty state for one request.
    pub fn new(plan: StatePlan, position_offset: u64) -> Result<Self, LlmError> {
        position_offset
            .checked_add(u64::from(u32::MAX))
            .ok_or_else(|| error("construct", "sequence", "position_offset", "overflow"))?;
        let layers = empty_layers(&plan)?;
        Ok(Self {
            plan,
            position_offset,
            positions: Vec::new(),
            segment_positions: Vec::new(),
            layers,
            host_spill: HostKvSpill::new(0),
        })
    }

    /// Enable the bounded host-RAM KV spill tier with a hard `cap_bytes` budget.
    ///
    /// `0` leaves the tier disabled, which is the default and changes nothing.
    /// A positive budget caps retained KV payload bytes: once an append would
    /// exceed it, the oldest token is moved from the resident KV deques into
    /// the spill tier (or dropped FIFO once the tier is full). Spilled tokens
    /// stay recoverable by [`Self::rewind`] until the tier evicts them.
    ///
    /// The budget counts payload bytes, not deque capacity: popping the front
    /// token does not shrink a deque's allocation (the existing sliding-window
    /// retention has the same property).
    pub fn with_host_spill_budget(mut self, cap_bytes: usize) -> Result<Self, LlmError> {
        if cap_bytes == 0 {
            self.host_spill = HostKvSpill::new(0);
            return Ok(self);
        }
        let block_bytes = self.token_block_bytes()?;
        if block_bytes > cap_bytes {
            return Err(error(
                "spill",
                "sequence",
                "budget",
                &format!(
                    "cap {cap_bytes} bytes cannot hold one token block of {block_bytes} bytes"
                ),
            ));
        }
        self.host_spill = HostKvSpill::new(cap_bytes);
        Ok(self)
    }

    /// Host spill-tier counters for this sequence.
    #[must_use]
    #[allow(dead_code)] // consumer-facing: no in-tree caller until attention wiring lands
    pub(crate) fn host_spill_stats(&self) -> HostSpillStats {
        self.host_spill.stats()
    }

    /// Configured host spill byte cap (`0` = disabled).
    #[must_use]
    #[allow(dead_code)] // consumer-facing: no in-tree caller until attention wiring lands
    pub(crate) fn host_spill_cap_bytes(&self) -> usize {
        self.host_spill.cap_bytes()
    }

    /// The immutable validated plan.
    #[must_use]
    pub fn plan(&self) -> &StatePlan {
        &self.plan
    }

    /// Number of committed logical tokens.
    #[must_use]
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Whether no token has been committed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Next sequence-wide absolute position, independent of physical slots.
    #[must_use]
    pub fn next_position(&self) -> u64 {
        self.position_offset + self.len() as u64
    }

    /// Base offset applied independently inside every packed segment.
    #[must_use]
    pub fn position_offset(&self) -> u64 {
        self.position_offset
    }

    /// Committed token positions in logical order.
    #[must_use]
    pub fn positions(&self) -> &[TokenPosition] {
        &self.positions
    }

    /// Clone this sequence; payloads are copy-on-write shared, not duplicated.
    #[must_use]
    pub fn copy(&self) -> Self {
        self.clone()
    }

    /// Reset this sequence while retaining its validated plan and allocations.
    pub fn clear(&mut self) {
        self.host_spill.clear();
        self.positions.clear();
        self.segment_positions.clear();
        for state in &mut self.layers {
            match state {
                LayerState::Stateless => {}
                LayerState::Kv(kv) => kv.clear(),
                LayerState::Recurrent(recurrent) => {
                    // Drop snapshot sharing first so make_mut reuses the slots.
                    recurrent.checkpoints.clear();
                    recurrent.window.clear();
                    recurrent.window_base = 0;
                    Arc::make_mut(&mut recurrent.convolution).fill(0.0);
                    for matrix in Arc::make_mut(&mut recurrent.matrices).iter_mut() {
                        matrix.fill(0.0);
                    }
                    let snapshot = snapshot_from_current(recurrent);
                    recurrent.window.push_back(snapshot);
                }
            }
        }
    }

    /// Append one decode token atomically.
    pub fn decode(&mut self, update: TokenUpdate, cancel: &RequestCancel) -> Result<(), LlmError> {
        self.append_chunk(vec![update], "decode", cancel, |_| {})
    }

    /// Append a prefill chunk atomically, checking cancellation before every token.
    pub fn append_prefill(
        &mut self,
        updates: Vec<TokenUpdate>,
        cancel: &RequestCancel,
    ) -> Result<(), LlmError> {
        self.append_prefill_impl(updates, cancel, |_| {})
    }

    fn append_prefill_impl(
        &mut self,
        updates: Vec<TokenUpdate>,
        cancel: &RequestCancel,
        before_append: impl FnMut(usize),
    ) -> Result<(), LlmError> {
        self.append_chunk(updates, "prefill", cancel, before_append)
    }

    fn append_chunk(
        &mut self,
        updates: Vec<TokenUpdate>,
        op: &str,
        cancel: &RequestCancel,
        mut before_append: impl FnMut(usize),
    ) -> Result<(), LlmError> {
        check_cancel(cancel)?;
        nonzero(updates.len(), op, "sequence", "updates")?;
        self.validate_updates(&updates, op)?;
        // ponytail: whole-chunk checkpoint (COW clone, no payload deep-copy);
        // replace with an undo log if profiling shows metadata copies dominate.
        let checkpoint = self.clone();
        for (index, update) in updates.into_iter().enumerate() {
            if let Err(e) = check_cancel(cancel) {
                *self = checkpoint;
                return Err(e);
            }
            before_append(index);
            if let Err(e) = check_cancel(cancel) {
                *self = checkpoint;
                return Err(e);
            }
            if let Err(failure) = self.append_validated(update, op) {
                *self = checkpoint;
                return Err(failure);
            }
        }
        Ok(())
    }

    fn validate_updates(&self, updates: &[TokenUpdate], op: &str) -> Result<(), LlmError> {
        let count = checked_add(self.len(), updates.len(), op, "sequence", "token count")?;
        u32_shape(count, op, "sequence", "token count")?;
        self.next_position()
            .checked_add(updates.len() as u64)
            .ok_or_else(|| error(op, "sequence", "position", "overflow"))?;
        for update in updates {
            if update.layers.len() != self.plan.layers().len() {
                return Err(error(
                    op,
                    "sequence",
                    "layers",
                    &format!(
                        "update count {} must be {}",
                        update.layers.len(),
                        self.plan.layers().len()
                    ),
                ));
            }
            for (layer_index, (layer_plan, values)) in
                self.plan.layers().iter().zip(&update.layers).enumerate()
            {
                let name = layer_plan.name();
                match (layer_plan, &self.layers[layer_index]) {
                    (LayerPlan::Stateless { .. }, LayerState::Stateless) => {
                        require_empty(values, op, name)?;
                    }
                    (LayerPlan::Kv(plan), LayerState::Kv(kv)) => {
                        require_empty_recurrent(values, op, name)?;
                        let key_len = checked_mul(plan.kv_heads, plan.head_dim, op, name, "key")?;
                        let value_len =
                            checked_mul(plan.kv_heads, plan.value_dim, op, name, "value")?;
                        require_values(&values.key, key_len, op, name, "key")?;
                        require_values(&values.value, value_len, op, name, "value")?;
                        let remaining = updates.len();
                        let retained = kv.len();
                        let final_len =
                            checked_add(retained, remaining, op, name, "context length")?;
                        if plan.sliding_window.is_none() && final_len > plan.context_capacity {
                            return Err(error(
                                op,
                                name,
                                "context_capacity",
                                &format!("{final_len} exceeds {}", plan.context_capacity),
                            ));
                        }
                    }
                    (LayerPlan::Recurrent(plan), LayerState::Recurrent(_)) => {
                        require_empty_kv(values, op, name)?;
                        validate_recurrent_update(values, plan, op)?;
                    }
                    _ => return Err(error(op, name, "layer", "plan/storage kind mismatch")),
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)] // one validated append dispatch over all layer states
    fn append_validated(&mut self, update: TokenUpdate, op: &str) -> Result<(), LlmError> {
        self.evict_for_budget(op)?;
        let position = TokenPosition {
            segment: update.segment,
            position: self.segment_next(update.segment),
        };
        for (layer_index, (layer_plan, values)) in
            self.plan.layers().iter().zip(update.layers).enumerate()
        {
            let state = &mut self.layers[layer_index];
            match (layer_plan, state, values) {
                (LayerPlan::Stateless { .. }, LayerState::Stateless, _) => {}
                (LayerPlan::Kv(plan), LayerState::Kv(kv), LayerUpdate { key, value, .. }) => {
                    let retention = plan.sliding_window.unwrap_or(plan.context_capacity);
                    if kv.len() >= retention {
                        kv.pop_front();
                    }
                    match kv {
                        KvState::F32 { keys, values } => {
                            for (src, head) in key.chunks_exact(plan.head_dim).zip(keys.iter_mut())
                            {
                                head.try_reserve(1).map_err(|_| {
                                    error(op, &plan.name, "key", "allocation failed")
                                })?;
                                head.push_back(Arc::<[f32]>::from(src));
                            }
                            for (src, head) in
                                value.chunks_exact(plan.value_dim).zip(values.iter_mut())
                            {
                                head.try_reserve(1).map_err(|_| {
                                    error(op, &plan.name, "value", "allocation failed")
                                })?;
                                head.push_back(Arc::<[f32]>::from(src));
                            }
                        }
                        KvState::F16 { keys, values } => {
                            for (src, head) in key.chunks_exact(plan.head_dim).zip(keys.iter_mut())
                            {
                                head.try_reserve(1).map_err(|_| {
                                    error(op, &plan.name, "key", "allocation failed")
                                })?;
                                head.push_back(Arc::<[u16]>::from(super::kv::encode_f16(src)));
                            }
                            for (src, head) in
                                value.chunks_exact(plan.value_dim).zip(values.iter_mut())
                            {
                                head.try_reserve(1).map_err(|_| {
                                    error(op, &plan.name, "value", "allocation failed")
                                })?;
                                head.push_back(Arc::<[u16]>::from(super::kv::encode_f16(src)));
                            }
                        }
                        KvState::Q8_0 { keys, values } => {
                            for (src, head) in key.chunks_exact(plan.head_dim).zip(keys.iter_mut())
                            {
                                head.try_reserve(1).map_err(|_| {
                                    error(op, &plan.name, "key", "allocation failed")
                                })?;
                                head.push_back(Arc::<[u8]>::from(super::kv::encode_q8_0(src)));
                            }
                            for (src, head) in
                                value.chunks_exact(plan.value_dim).zip(values.iter_mut())
                            {
                                head.try_reserve(1).map_err(|_| {
                                    error(op, &plan.name, "value", "allocation failed")
                                })?;
                                head.push_back(Arc::<[u8]>::from(super::kv::encode_q8_0(src)));
                            }
                        }
                    }
                }
                (
                    LayerPlan::Recurrent(plan),
                    LayerState::Recurrent(recurrent),
                    LayerUpdate {
                        convolution,
                        matrices,
                        ..
                    },
                ) => {
                    // Move the caller payloads into COW slots; the window and
                    // checkpoints share them by refcount, never a deep copy.
                    recurrent.append(convolution, matrices, op, &plan.name)?;
                }
                _ => {
                    return Err(error(
                        op,
                        layer_plan.name(),
                        "layer",
                        "plan/storage kind mismatch",
                    ));
                }
            }
        }
        self.positions
            .try_reserve(1)
            .map_err(|_| error(op, "sequence", "positions", "allocation failed"))?;
        if !self
            .segment_positions
            .iter()
            .any(|(segment, _)| *segment == position.segment)
        {
            self.segment_positions
                .try_reserve(1)
                .map_err(|_| error(op, "sequence", "segment positions", "allocation failed"))?;
            self.segment_positions
                .push((position.segment, self.position_offset));
        }
        if let Some((_, next)) = self
            .segment_positions
            .iter_mut()
            .find(|(segment, _)| *segment == position.segment)
        {
            *next = next
                .checked_add(1)
                .ok_or_else(|| error(op, "sequence", "segment position", "overflow"))?;
        }
        self.positions.push(position);
        Ok(())
    }

    /// Move the oldest token of every non-empty KV layer into the spill tier
    /// while one more resident token would exceed the configured budget.
    fn evict_for_budget(&mut self, op: &str) -> Result<(), LlmError> {
        if !self.host_spill.is_enabled() {
            return Ok(());
        }
        let cap = self.host_spill.cap_bytes();
        let block_bytes = self.token_block_bytes()?;
        while self.kv_len_max() > 0
            && checked_add(
                self.kv_resident_bytes()?,
                block_bytes,
                "spill",
                "sequence",
                "budget",
            )? > cap
        {
            self.evict_oldest_token(op)?;
        }
        Ok(())
    }

    /// Spill and pop the oldest token of every non-empty KV layer.
    fn evict_oldest_token(&mut self, op: &str) -> Result<(), LlmError> {
        let committed = self.positions.len();
        let mut blocks: Vec<(u64, Vec<u8>)> = Vec::new();
        for (layer_index, (layer_plan, state)) in
            self.plan.layers().iter().zip(&self.layers).enumerate()
        {
            let (LayerPlan::Kv(plan), LayerState::Kv(kv)) = (layer_plan, state) else {
                continue;
            };
            if kv.is_empty() {
                continue;
            }
            let token = (committed - kv.len()) as u64;
            let mut bytes = Vec::new();
            kv.front_block(plan, &mut bytes)?;
            blocks.push((spill_key(layer_index, token), bytes));
        }
        for (block, bytes) in blocks {
            self.host_spill
                .spill(block, bytes)
                .map_err(|failure| error(op, "sequence", "host spill", &failure.to_string()))?;
        }
        for state in &mut self.layers {
            if let LayerState::Kv(kv) = state {
                kv.pop_front();
            }
        }
        Ok(())
    }

    /// Oldest token recoverable for one KV layer, scanning down from the
    /// resident `oldest` and stopping at the first gap.
    fn spill_oldest(&self, layer_index: usize, oldest: usize) -> usize {
        let mut recoverable = oldest;
        while recoverable > 0
            && self
                .host_spill
                .contains(spill_key(layer_index, (recoverable - 1) as u64))
        {
            recoverable -= 1;
        }
        recoverable
    }

    fn kv_len_max(&self) -> usize {
        self.plan
            .layers()
            .iter()
            .zip(&self.layers)
            .filter_map(|(layer, state)| match (layer, state) {
                (LayerPlan::Kv(_), LayerState::Kv(kv)) => Some(kv.len()),
                _ => None,
            })
            .max()
            .unwrap_or(0)
    }

    fn kv_resident_bytes(&self) -> Result<usize, LlmError> {
        let mut total = 0;
        for (layer_plan, state) in self.plan.layers().iter().zip(&self.layers) {
            let (LayerPlan::Kv(plan), LayerState::Kv(kv)) = (layer_plan, state) else {
                continue;
            };
            total = checked_add(
                total,
                checked_mul(
                    kv.len(),
                    kv_token_bytes(plan)?,
                    "spill",
                    "sequence",
                    "resident bytes",
                )?,
                "spill",
                "sequence",
                "resident bytes",
            )?;
        }
        Ok(total)
    }

    fn token_block_bytes(&self) -> Result<usize, LlmError> {
        let mut total = 0;
        for layer in self.plan.layers() {
            if let LayerPlan::Kv(plan) = layer {
                total = checked_add(
                    total,
                    kv_token_bytes(plan)?,
                    "spill",
                    "sequence",
                    "token block bytes",
                )?;
            }
        }
        Ok(total)
    }

    fn segment_next(&self, segment: u32) -> u64 {
        self.segment_positions
            .iter()
            .find(|(candidate, _)| *candidate == segment)
            .map_or(self.position_offset, |(_, next)| *next)
    }

    /// Restore exactly `target` committed tokens.
    ///
    /// KV rewind is exact within each layer's retained context. Recurrent
    /// rewind is exact for the most recent `RECURRENT_CHECKPOINT_INTERVAL`
    /// tokens and for every checkpoint multiple; any other older target is
    /// rejected by layer name rather than guessed. A rejected target leaves
    /// the whole sequence unchanged.
    pub fn rewind(&mut self, target: usize) -> Result<(), LlmError> {
        if target > self.len() {
            return Err(error(
                "rewind",
                "sequence",
                "target",
                &format!("{} exceeds committed {}", target, self.len()),
            ));
        }
        let committed = self.positions.len();
        // Validate every layer before mutating: a rejected target must leave
        // the whole sequence unchanged, not only the layers checked so far.
        for (layer_index, (layer_plan, state)) in
            self.plan.layers().iter().zip(&self.layers).enumerate()
        {
            match (layer_plan, state) {
                (LayerPlan::Kv(plan), LayerState::Kv(kv)) => {
                    let oldest = committed - kv.len();
                    if target < oldest {
                        let recoverable = self.spill_oldest(layer_index, oldest);
                        if target < recoverable {
                            return Err(error(
                                "rewind",
                                &plan.name,
                                "target",
                                &format!(
                                    "token {target} was evicted; oldest retained is {recoverable}"
                                ),
                            ));
                        }
                    }
                }
                (LayerPlan::Recurrent(plan), LayerState::Recurrent(recurrent))
                    if recurrent.rewind_target(target).is_none() =>
                {
                    return Err(error(
                        "rewind",
                        &plan.name,
                        "target",
                        &format!(
                            "token {target} is not retained exactly; checkpoints are every \
                             {RECURRENT_CHECKPOINT_INTERVAL} tokens and the last \
                             {RECURRENT_CHECKPOINT_INTERVAL} tokens stay exact"
                        ),
                    ));
                }
                _ => {}
            }
        }
        self.rewind_layers(target, committed)?;
        self.positions.truncate(target);
        self.segment_positions.clear();
        for position in &self.positions {
            let next = position
                .position
                .checked_add(1)
                .ok_or_else(|| error("rewind", "sequence", "segment position", "overflow"))?;
            if let Some((_, existing)) = self
                .segment_positions
                .iter_mut()
                .find(|(segment, _)| *segment == position.segment)
            {
                *existing = next;
            } else {
                self.segment_positions.push((position.segment, next));
            }
        }
        Ok(())
    }

    /// Rewind each layer's payloads to `target`; KV layers recover spilled
    /// blocks first when the target predates the resident window.
    fn rewind_layers(&mut self, target: usize, committed: usize) -> Result<(), LlmError> {
        for (layer_index, (layer_plan, state)) in
            self.plan.layers().iter().zip(&mut self.layers).enumerate()
        {
            match (layer_plan, state) {
                (LayerPlan::Kv(plan), LayerState::Kv(kv)) => {
                    let oldest = committed - kv.len();
                    let keep = if target < oldest {
                        let mut recoverable = oldest;
                        while recoverable > 0
                            && self
                                .host_spill
                                .contains(spill_key(layer_index, (recoverable - 1) as u64))
                        {
                            recoverable -= 1;
                        }
                        // Validated by the caller: every block in this range is resident.
                        for token in (recoverable..target).rev() {
                            let bytes = self
                                .host_spill
                                .fetch(spill_key(layer_index, token as u64))
                                .map_err(|failure| {
                                    error("rewind", &plan.name, "spill", &failure.to_string())
                                })?;
                            kv.push_front_block(plan, &bytes)?;
                        }
                        target - recoverable
                    } else {
                        target - oldest
                    };
                    while kv.len() > keep {
                        kv.pop_back();
                    }
                }
                (LayerPlan::Recurrent(_), LayerState::Recurrent(recurrent)) => {
                    if let Some(action) = recurrent.rewind_target(target) {
                        recurrent.apply_rewind(target, action);
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Build a mask for committed query rows against this layer's retained keys.
    pub fn mask(
        &self,
        layer: &str,
        query_start: usize,
        query_len: usize,
        mode: MaskMode,
    ) -> Result<AdditiveMask, LlmError> {
        check_cancel_boundary(query_start, query_len, self.len(), "mask", layer)?;
        let plan = self.plan.kv(layer)?;
        let queries = &self.positions[query_start..query_start + query_len];
        let keys = self.visible_positions(layer)?;
        build_mask(plan, queries, &keys, mode)
    }

    /// Materialize unique-head K/V views without expanding grouped heads.
    pub fn attention_views(&self, layer: &str) -> Result<KvAttentionViews, LlmError> {
        let plan = self.plan.kv(layer)?;
        let layer_index = self
            .plan
            .layers()
            .iter()
            .position(|plan| plan.name() == layer)
            .ok_or_else(|| error("views", layer, "layer", "is not in the plan"))?;
        let LayerState::Kv(kv) = &self.layers[layer_index] else {
            return Err(error("views", layer, "layer", "must be KV"));
        };
        let len = kv.len();
        let mut keys = Vec::new();
        let mut values = Vec::new();
        keys.try_reserve_exact(plan.kv_heads)
            .map_err(|_| error("views", layer, "keys", "allocation failed"))?;
        values
            .try_reserve_exact(plan.kv_heads)
            .map_err(|_| error("views", layer, "values", "allocation failed"))?;
        for head in 0..plan.kv_heads {
            let key_len = checked_mul(len, plan.head_dim, "views", layer, "key")?;
            let value_len = checked_mul(len, plan.value_dim, "views", layer, "value")?;
            u32_shape(key_len, "views", layer, "key")?;
            u32_shape(value_len, "views", layer, "value")?;
            let mut key = Vec::new();
            let mut value = Vec::new();
            key.try_reserve_exact(key_len)
                .map_err(|_| error("views", layer, "key", "allocation failed"))?;
            value
                .try_reserve_exact(value_len)
                .map_err(|_| error("views", layer, "value", "allocation failed"))?;
            kv.decode_key_head(head, plan.head_dim, &mut key);
            kv.decode_value_head(head, plan.value_dim, &mut value);
            keys.push(key);
            values.push(value);
        }
        Ok(KvAttentionViews {
            keys,
            values,
            positions: self.visible_positions(layer)?,
        })
    }

    /// Materialize unique-head K/V views as raw f16 bits without decoding.
    ///
    /// Only F16 KV storage has a raw view; f32 and q8_0 keep the decoded
    /// [`Self::attention_views`] contract.
    pub fn attention_half_views(&self, layer: &str) -> Result<KvHalfAttentionViews, LlmError> {
        let plan = self.plan.kv(layer)?;
        if plan.element_bytes != 2 {
            return Err(error("views", layer, "kv", "must be f16 storage"));
        }
        let layer_index = self
            .plan
            .layers()
            .iter()
            .position(|plan| plan.name() == layer)
            .ok_or_else(|| error("views", layer, "layer", "is not in the plan"))?;
        let LayerState::Kv(KvState::F16 { keys, values }) = &self.layers[layer_index] else {
            return Err(error("views", layer, "layer", "must be f16 KV"));
        };
        let len = keys[0].len();
        let mut key_heads = Vec::new();
        let mut value_heads = Vec::new();
        key_heads
            .try_reserve_exact(plan.kv_heads)
            .map_err(|_| error("views", layer, "keys", "allocation failed"))?;
        value_heads
            .try_reserve_exact(plan.kv_heads)
            .map_err(|_| error("views", layer, "values", "allocation failed"))?;
        for head in 0..plan.kv_heads {
            let key_len = checked_mul(len, plan.head_dim, "views", layer, "key")?;
            let value_len = checked_mul(len, plan.value_dim, "views", layer, "value")?;
            u32_shape(key_len, "views", layer, "key")?;
            u32_shape(value_len, "views", layer, "value")?;
            let mut key = Vec::new();
            let mut value = Vec::new();
            key.try_reserve_exact(key_len)
                .map_err(|_| error("views", layer, "key", "allocation failed"))?;
            value
                .try_reserve_exact(value_len)
                .map_err(|_| error("views", layer, "value", "allocation failed"))?;
            for token in 0..len {
                key.extend_from_slice(&keys[head][token]);
                value.extend_from_slice(&values[head][token]);
            }
            key_heads.push(key);
            value_heads.push(value);
        }
        Ok(KvHalfAttentionViews {
            keys: key_heads,
            values: value_heads,
            positions: self.visible_positions(layer)?,
        })
    }

    /// Materialize unique-head K/V views as raw Q8_0 blocks without decoding.
    ///
    /// Only Q8_0 KV storage has this view; f32 and f16 keep the decoded
    /// [`Self::attention_views`] and raw [`Self::attention_half_views`]
    /// contracts.
    pub fn attention_q8_views(&self, layer: &str) -> Result<KvQ8AttentionViews, LlmError> {
        let plan = self.plan.kv(layer)?;
        if plan.element_bytes != 0 {
            return Err(error("views", layer, "kv", "must be q8_0 storage"));
        }
        let layer_index = self
            .plan
            .layers()
            .iter()
            .position(|plan| plan.name() == layer)
            .ok_or_else(|| error("views", layer, "layer", "is not in the plan"))?;
        let LayerState::Kv(KvState::Q8_0 { keys, values }) = &self.layers[layer_index] else {
            return Err(error("views", layer, "layer", "must be q8_0 KV"));
        };
        let len = keys[0].len();
        let key_bytes = super::kv::q8_0_encoded_len(plan.head_dim);
        let value_bytes = super::kv::q8_0_encoded_len(plan.value_dim);
        let mut key_heads = Vec::new();
        let mut value_heads = Vec::new();
        key_heads
            .try_reserve_exact(plan.kv_heads)
            .map_err(|_| error("views", layer, "keys", "allocation failed"))?;
        value_heads
            .try_reserve_exact(plan.kv_heads)
            .map_err(|_| error("views", layer, "values", "allocation failed"))?;
        for head in 0..plan.kv_heads {
            let key_len = checked_mul(len, key_bytes, "views", layer, "key")?;
            let value_len = checked_mul(len, value_bytes, "views", layer, "value")?;
            u32_shape(key_len, "views", layer, "key")?;
            u32_shape(value_len, "views", layer, "value")?;
            let mut key = Vec::new();
            let mut value = Vec::new();
            key.try_reserve_exact(key_len)
                .map_err(|_| error("views", layer, "key", "allocation failed"))?;
            value
                .try_reserve_exact(value_len)
                .map_err(|_| error("views", layer, "value", "allocation failed"))?;
            for token in 0..len {
                key.extend_from_slice(&keys[head][token]);
                value.extend_from_slice(&values[head][token]);
            }
            key_heads.push(key);
            value_heads.push(value);
        }
        Ok(KvQ8AttentionViews {
            keys: key_heads,
            values: value_heads,
            positions: self.visible_positions(layer)?,
        })
    }

    /// Borrow current recurrent convolution and matrix slots without copying.
    pub fn recurrent_views(&self, layer: &str) -> Result<RecurrentViews<'_>, LlmError> {
        let layer_index = self
            .plan
            .layers()
            .iter()
            .position(|plan| plan.name() == layer)
            .ok_or_else(|| error("views", layer, "layer", "is not in the plan"))?;
        if !matches!(self.plan.layers()[layer_index], LayerPlan::Recurrent(_)) {
            return Err(error("views", layer, "layer", "must be recurrent"));
        }
        let LayerState::Recurrent(recurrent) = &self.layers[layer_index] else {
            return Err(error("views", layer, "layer", "must be recurrent"));
        };
        Ok(RecurrentViews {
            convolution: recurrent.convolution.as_slice(),
            matrices: recurrent.matrices.as_slice(),
        })
    }

    /// Map one query head to the single unique KV head it reads.
    pub fn query_to_kv_head(&self, layer: &str, query_head: usize) -> Result<usize, LlmError> {
        let plan = self.plan.kv(layer)?;
        if query_head >= plan.query_heads {
            return Err(error(
                "attend",
                layer,
                "query_head",
                &format!("{} exceeds {}", query_head, plan.query_heads),
            ));
        }
        Ok(plan.kv_head(query_head))
    }

    /// Run existing masked attention once per KV group over unique-head views.
    ///
    /// Query layout is `[token, query_head, head_dim]`; output layout is
    /// `[token, query_head, value_dim]`. No expanded K/V copy is retained.
    pub fn attend(
        &self,
        layer: &str,
        query_start: usize,
        query: &[f32],
        mode: MaskMode,
        attention: &Attention,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, LlmError> {
        self.attend_impl(layer, query_start, query, mode, attention, cancel, || {})
    }

    // Flat dispatch ladder: one block loop over bounded mask rows.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn attend_impl(
        &self,
        layer: &str,
        query_start: usize,
        query: &[f32],
        mode: MaskMode,
        attention: &Attention,
        cancel: &RequestCancel,
        after_readback: impl FnOnce(),
    ) -> Result<Vec<f32>, LlmError> {
        check_cancel(cancel)?;
        let plan = self.plan.kv(layer)?;
        let per_token = checked_mul(plan.query_heads, plan.head_dim, "attend", layer, "query")?;
        if per_token == 0 || !query.len().is_multiple_of(per_token) {
            return Err(error(
                "attend",
                layer,
                "query",
                "length must be token_count * query_heads * head_dim",
            ));
        }
        let query_len = query.len() / per_token;
        check_cancel_boundary(query_start, query_len, self.len(), "attend", layer)?;
        require_values(query, query.len(), "attend", layer, "query")?;
        let queries = &self.positions[query_start..query_start + query_len];
        let views = self.attention_views(layer)?;
        let key_len = views.positions.len();
        let block_rows = mask_block_rows(key_len);
        let output_len = checked_mul(query_len, plan.query_heads, "attend", layer, "output")?
            .checked_mul(plan.value_dim)
            .ok_or_else(|| error("attend", layer, "output", "element count overflow"))?;
        u32_shape(output_len, "attend", layer, "output")?;
        let mut output = zero_vec(output_len, "attend", layer, "output")?;
        for kv_head in 0..plan.kv_heads {
            check_cancel(cancel)?;
            let first_query_head = kv_head * plan.group_size();
            let q_len = checked_mul(query_len, plan.group_size(), "attend", layer, "query group")?
                .checked_mul(plan.head_dim)
                .ok_or_else(|| error("attend", layer, "query group", "element count overflow"))?;
            u32_shape(q_len, "attend", layer, "query group")?;
            let mut q_group = Vec::new();
            q_group
                .try_reserve_exact(q_len)
                .map_err(|_| error("attend", layer, "query group", "allocation failed"))?;
            for token in 0..query_len {
                for query_head in first_query_head..first_query_head + plan.group_size() {
                    let start = (token * plan.query_heads + query_head) * plan.head_dim;
                    q_group.extend_from_slice(&query[start..start + plan.head_dim]);
                }
            }
            let k_stride = checked_mul(plan.head_dim, key_len, "attend", layer, "key stride")?;
            let k_t_len = checked_mul(
                k_stride,
                plan.group_size(),
                "attend",
                layer,
                "key transpose",
            )?;
            u32_shape(k_t_len, "attend", layer, "key transpose")?;
            let mut k_t = zero_vec(k_t_len, "attend", layer, "key transpose")?;
            for head in 0..plan.group_size() {
                for dim in 0..plan.head_dim {
                    for token in 0..key_len {
                        k_t[head * k_stride + dim * key_len + token] =
                            views.keys[kv_head][token * plan.head_dim + dim];
                    }
                }
            }
            let v_len = checked_mul(key_len, plan.group_size(), "attend", layer, "values")?
                .checked_mul(plan.value_dim)
                .ok_or_else(|| error("attend", layer, "values", "element count overflow"))?;
            u32_shape(v_len, "attend", layer, "values")?;
            let mut v_group = zero_vec(v_len, "attend", layer, "values")?;
            for token in 0..key_len {
                for head in 0..plan.group_size() {
                    for dim in 0..plan.value_dim {
                        v_group[(token * plan.group_size() + head) * plan.value_dim + dim] =
                            views.values[kv_head][token * plan.value_dim + dim];
                    }
                }
            }
            let group_stride = plan.group_size() * plan.head_dim;
            for row_start in (0..query_len).step_by(block_rows) {
                check_cancel(cancel)?;
                let rows = block_rows.min(query_len - row_start);
                let mask = build_mask_rows(
                    plan,
                    queries,
                    &views.positions,
                    mode,
                    row_start..row_start + rows,
                )?;
                let shape = AttentionShape {
                    seq_q: rows,
                    seq_k: key_len,
                    head_dim: plan.head_dim,
                    value_dim: plan.value_dim,
                    heads: plan.group_size(),
                };
                let q_block = &q_group[row_start * group_stride..(row_start + rows) * group_stride];
                let group_output = attention
                    .run_masked(q_block, &k_t, &v_group, shape, Some(&mask))
                    .map_err(|failure| {
                        LlmError::Decode(format!(
                            "state attend: layer '{layer}': attention {failure}"
                        ))
                    })?;
                for row in 0..rows {
                    for head in 0..plan.group_size() {
                        let src = (row * plan.group_size() + head) * plan.value_dim;
                        let dst = ((row_start + row) * plan.query_heads + first_query_head + head)
                            * plan.value_dim;
                        output[dst..dst + plan.value_dim]
                            .copy_from_slice(&group_output[src..src + plan.value_dim]);
                    }
                }
            }
        }
        after_readback();
        check_cancel(cancel)?;
        Ok(output)
    }

    /// Append and attend one decode token; cancellation after readback rolls it back.
    pub fn decode_attention(
        &mut self,
        layer: &str,
        update: TokenUpdate,
        query: &[f32],
        mode: MaskMode,
        attention: &Attention,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, LlmError> {
        check_cancel(cancel)?;
        let start = self.len();
        let checkpoint = self.clone();
        self.decode(update, cancel)?;
        match self.attend(layer, start, query, mode, attention, cancel) {
            Ok(output) => Ok(output),
            Err(failure) => {
                *self = checkpoint;
                Err(failure)
            }
        }
    }

    /// Append and attend one prefill chunk atomically.
    pub fn prefill_attention(
        &mut self,
        layer: &str,
        updates: Vec<TokenUpdate>,
        queries: &[f32],
        mode: MaskMode,
        attention: &Attention,
        cancel: &RequestCancel,
    ) -> Result<Vec<f32>, LlmError> {
        check_cancel(cancel)?;
        let start = self.len();
        let checkpoint = self.clone();
        self.append_prefill(updates, cancel)?;
        match self.attend(layer, start, queries, mode, attention, cancel) {
            Ok(output) => Ok(output),
            Err(failure) => {
                *self = checkpoint;
                Err(failure)
            }
        }
    }

    /// Retained positions for one KV layer in physical key order.
    pub fn visible_positions(&self, layer: &str) -> Result<Vec<TokenPosition>, LlmError> {
        let layer_index = self
            .plan
            .layers()
            .iter()
            .position(|plan| plan.name() == layer)
            .ok_or_else(|| error("positions", layer, "layer", "is not in the plan"))?;
        let LayerState::Kv(kv) = &self.layers[layer_index] else {
            return Err(error("positions", layer, "layer", "must be KV"));
        };
        let len = kv.len();
        Ok(self.positions[self.len() - len..].to_vec())
    }

    /// Exact allocated state bytes plus scratch for `query_tokens` rows.
    #[allow(clippy::too_many_lines)]
    pub fn bytes_for(&self, query_tokens: usize) -> Result<StateBytes, LlmError> {
        nonzero(query_tokens, "bytes", "sequence", "query_tokens")?;
        u32_shape(query_tokens, "bytes", "sequence", "query_tokens")?;
        let mut kv_bytes = 0;
        let mut recurrent_bytes = 0;
        for (layer_plan, state) in self.plan.layers().iter().zip(&self.layers) {
            let name = layer_plan.name();
            match (layer_plan, state) {
                (LayerPlan::Kv(plan), LayerState::Kv(kv)) => match kv {
                    KvState::F32 { keys, values } => {
                        for cap in keys.iter().map(std::collections::VecDeque::capacity) {
                            kv_bytes = add_bytes(
                                kv_bytes,
                                allocated_bytes(
                                    cap,
                                    plan.head_dim * size_of::<f32>(),
                                    "bytes",
                                    name,
                                    "key",
                                )?,
                                name,
                                "key",
                            )?;
                        }
                        for cap in values.iter().map(std::collections::VecDeque::capacity) {
                            kv_bytes = add_bytes(
                                kv_bytes,
                                allocated_bytes(
                                    cap,
                                    plan.value_dim * size_of::<f32>(),
                                    "bytes",
                                    name,
                                    "value",
                                )?,
                                name,
                                "value",
                            )?;
                        }
                    }
                    KvState::F16 { keys, values } => {
                        for cap in keys.iter().map(std::collections::VecDeque::capacity) {
                            kv_bytes = add_bytes(
                                kv_bytes,
                                allocated_bytes(
                                    cap,
                                    plan.head_dim * size_of::<u16>(),
                                    "bytes",
                                    name,
                                    "key",
                                )?,
                                name,
                                "key",
                            )?;
                        }
                        for cap in values.iter().map(std::collections::VecDeque::capacity) {
                            kv_bytes = add_bytes(
                                kv_bytes,
                                allocated_bytes(
                                    cap,
                                    plan.value_dim * size_of::<u16>(),
                                    "bytes",
                                    name,
                                    "value",
                                )?,
                                name,
                                "value",
                            )?;
                        }
                    }
                    KvState::Q8_0 { keys, values } => {
                        let key_bytes = super::kv::q8_0_encoded_len(plan.head_dim);
                        let value_bytes = super::kv::q8_0_encoded_len(plan.value_dim);
                        for cap in keys.iter().map(std::collections::VecDeque::capacity) {
                            kv_bytes = add_bytes(
                                kv_bytes,
                                allocated_bytes(cap, key_bytes, "bytes", name, "key")?,
                                name,
                                "key",
                            )?;
                        }
                        for cap in values.iter().map(std::collections::VecDeque::capacity) {
                            kv_bytes = add_bytes(
                                kv_bytes,
                                allocated_bytes(cap, value_bytes, "bytes", name, "value")?,
                                name,
                                "value",
                            )?;
                        }
                    }
                },
                (LayerPlan::Recurrent(_), LayerState::Recurrent(recurrent)) => {
                    // Snapshot payloads live exactly once across the window and
                    // checkpoints; the current slots share the window tip.
                    for (capacity, field) in [
                        (recurrent.checkpoints.capacity(), "recurrent checkpoints"),
                        (recurrent.window.capacity(), "recurrent window"),
                    ] {
                        recurrent_bytes = add_bytes(
                            recurrent_bytes,
                            allocated_bytes(
                                capacity,
                                size_of::<RecurrentSnapshot>(),
                                "bytes",
                                name,
                                field,
                            )?,
                            name,
                            field,
                        )?;
                    }
                    for snapshot in recurrent.checkpoints.iter().chain(&recurrent.window) {
                        // ArcInner strong/weak counters: one header per Arc
                        // payload (convolution and outer matrix-slot buffer).
                        recurrent_bytes = add_bytes(
                            recurrent_bytes,
                            allocated_bytes(
                                2,
                                size_of::<usize>(),
                                "bytes",
                                name,
                                "snapshot arc headers",
                            )?,
                            name,
                            "snapshot arc headers",
                        )?;
                        recurrent_bytes = add_bytes(
                            recurrent_bytes,
                            allocated_bytes(
                                snapshot.convolution.capacity(),
                                size_of::<f32>(),
                                "bytes",
                                name,
                                "convolution snapshot",
                            )?,
                            name,
                            "convolution snapshot",
                        )?;
                        recurrent_bytes = add_bytes(
                            recurrent_bytes,
                            allocated_bytes(
                                snapshot.matrices.capacity(),
                                size_of::<Vec<f32>>(),
                                "bytes",
                                name,
                                "matrix snapshot slots",
                            )?,
                            name,
                            "matrix snapshot slots",
                        )?;
                        for matrix in snapshot.matrices.as_slice() {
                            recurrent_bytes = add_bytes(
                                recurrent_bytes,
                                allocated_bytes(
                                    matrix.capacity(),
                                    size_of::<f32>(),
                                    "bytes",
                                    name,
                                    "matrix snapshot",
                                )?,
                                name,
                                "matrix snapshot",
                            )?;
                        }
                    }
                }
                _ => {}
            }
        }
        kv_bytes = add_bytes(
            kv_bytes,
            self.host_spill.stats().bytes_resident as u64,
            "sequence",
            "host spill",
        )?;
        let position_bytes = allocated_bytes(
            self.positions.capacity(),
            size_of::<TokenPosition>(),
            "bytes",
            "sequence",
            "positions",
        )?
        .checked_add(allocated_bytes(
            self.segment_positions.capacity(),
            size_of::<(u32, u64)>(),
            "bytes",
            "sequence",
            "segment positions",
        )?)
        .ok_or_else(|| error("bytes", "sequence", "position_bytes", "overflow"))?;
        let metadata_bytes = self.metadata_bytes()?;
        let scratch_bytes = self.scratch_bytes(query_tokens)?;
        let persistent = [kv_bytes, recurrent_bytes, position_bytes, metadata_bytes]
            .into_iter()
            .try_fold(0_u64, u64::checked_add)
            .ok_or_else(|| error("bytes", "sequence", "ram_bytes", "overflow"))?;
        let ram_bytes = persistent
            .checked_add(scratch_bytes)
            .ok_or_else(|| error("bytes", "sequence", "ram_bytes", "overflow"))?;
        Ok(StateBytes {
            kv_bytes,
            recurrent_bytes,
            position_bytes,
            metadata_bytes,
            scratch_bytes,
            ram_bytes,
            vram_bytes: scratch_bytes,
        })
    }

    /// Exact bytes for a full-context scratch bound.
    pub fn bytes(&self) -> Result<StateBytes, LlmError> {
        let query_tokens = self
            .plan
            .layers()
            .iter()
            .filter_map(|layer| match layer {
                LayerPlan::Kv(plan) => Some(plan.context_capacity),
                _ => None,
            })
            .max()
            .unwrap_or(1);
        self.bytes_for(query_tokens)
    }

    #[allow(clippy::too_many_lines)] // flat per-layer byte accounting ladder
    fn metadata_bytes(&self) -> Result<u64, LlmError> {
        let mut bytes =
            allocated_bytes(size_of::<Self>(), 1, "bytes", "sequence", "inline metadata")?;
        bytes = add_bytes(
            bytes,
            allocated_bytes(
                self.layers.capacity(),
                size_of::<LayerState>(),
                "bytes",
                "sequence",
                "layers",
            )?,
            "sequence",
            "layers",
        )?;
        bytes = add_bytes(bytes, self.plan.metadata_bytes()?, "sequence", "plan")?;
        for state in &self.layers {
            match state {
                LayerState::Stateless | LayerState::Recurrent(_) => {}
                LayerState::Kv(kv) => {
                    let (key_heads, value_heads, slot_size) = match kv {
                        KvState::F32 { keys, values } => (
                            keys.capacity(),
                            values.capacity(),
                            size_of::<VecDeque<Arc<[f32]>>>(),
                        ),
                        KvState::F16 { keys, values } => (
                            keys.capacity(),
                            values.capacity(),
                            size_of::<VecDeque<Arc<[u16]>>>(),
                        ),
                        KvState::Q8_0 { keys, values } => (
                            keys.capacity(),
                            values.capacity(),
                            size_of::<VecDeque<Arc<[u8]>>>(),
                        ),
                    };
                    bytes = add_bytes(
                        bytes,
                        allocated_bytes(key_heads, slot_size, "bytes", "sequence", "key heads")?,
                        "sequence",
                        "key heads",
                    )?;
                    bytes = add_bytes(
                        bytes,
                        allocated_bytes(
                            value_heads,
                            slot_size,
                            "bytes",
                            "sequence",
                            "value heads",
                        )?,
                        "sequence",
                        "value heads",
                    )?;
                }
            }
        }
        Ok(bytes)
    }

    fn scratch_bytes(&self, query_tokens: usize) -> Result<u64, LlmError> {
        let mut total = 0;
        for layer in self.plan.layers() {
            let LayerPlan::Kv(plan) = layer else { continue };
            let name = plan.name.as_str();
            let visible = query_tokens.min(plan.context_capacity);
            let heads = u64::from(u32::try_from(plan.kv_heads).expect("validated u32"));
            let query = u64::from(u32::try_from(query_tokens).expect("validated u32"));
            let keys = u64::from(u32::try_from(visible).expect("validated u32"));
            let mut scratch = 0;
            scratch = add_bytes(
                scratch,
                keys * heads
                    * u64::from(u32::try_from(plan.head_dim).expect("validated u32"))
                    * size_of::<f32>() as u64,
                name,
                "key views",
            )?;
            scratch = add_bytes(
                scratch,
                keys * heads
                    * u64::from(u32::try_from(plan.value_dim).expect("validated u32"))
                    * size_of::<f32>() as u64,
                name,
                "value views",
            )?;
            let mask_rows = u64::try_from(mask_block_rows(visible)).expect("block rows fit u64");
            scratch = add_bytes(
                scratch,
                query.min(mask_rows) * keys * size_of::<f32>() as u64,
                name,
                "mask",
            )?;
            scratch = add_bytes(
                scratch,
                (query + keys) * size_of::<TokenPosition>() as u64,
                name,
                "mask/view positions",
            )?;
            let group = u64::from(u32::try_from(plan.group_size()).expect("validated u32"));
            scratch = add_bytes(
                scratch,
                query
                    * group
                    * u64::from(u32::try_from(plan.head_dim).expect("validated u32"))
                    * size_of::<f32>() as u64,
                name,
                "query group",
            )?;
            scratch = add_bytes(
                scratch,
                keys * u64::from(u32::try_from(plan.head_dim).expect("validated u32"))
                    * size_of::<f32>() as u64,
                name,
                "key transpose",
            )?;
            scratch = add_bytes(
                scratch,
                query
                    * group
                    * u64::from(u32::try_from(plan.value_dim).expect("validated u32"))
                    * size_of::<f32>() as u64,
                name,
                "group output",
            )?;
            scratch = add_bytes(
                scratch,
                query
                    * u64::from(u32::try_from(plan.query_heads).expect("validated u32"))
                    * u64::from(u32::try_from(plan.value_dim).expect("validated u32"))
                    * size_of::<f32>() as u64,
                name,
                "output",
            )?;
            total = add_bytes(total, scratch, name, "scratch")?;
        }
        Ok(total)
    }
}

/// Spill key for one KV layer's token block; token counts are u32-bounded.
fn spill_key(layer_index: usize, token: u64) -> u64 {
    ((layer_index as u64) << 32) | token
}

/// Bytes one token occupies in one KV layer's payload storage.
fn kv_token_bytes(plan: &KvPlan) -> Result<usize, LlmError> {
    let (key, value) = match plan.element_bytes {
        0 => (
            super::kv::q8_0_encoded_len(plan.head_dim),
            super::kv::q8_0_encoded_len(plan.value_dim),
        ),
        element_bytes => (
            checked_mul(
                plan.head_dim,
                element_bytes,
                "spill",
                &plan.name,
                "key bytes",
            )?,
            checked_mul(
                plan.value_dim,
                element_bytes,
                "spill",
                &plan.name,
                "value bytes",
            )?,
        ),
    };
    let per_head = checked_add(key, value, "spill", &plan.name, "token bytes")?;
    checked_mul(plan.kv_heads, per_head, "spill", &plan.name, "token bytes")
}

fn take_block<'a>(
    bytes: &'a [u8],
    cursor: &mut usize,
    len: usize,
    layer: &str,
    field: &str,
) -> Result<&'a [u8], LlmError> {
    let end = (*cursor)
        .checked_add(len)
        .ok_or_else(|| error("restore", layer, field, "offset overflow"))?;
    let slice = bytes
        .get(*cursor..end)
        .ok_or_else(|| error("restore", layer, field, "block is truncated"))?;
    *cursor = end;
    Ok(slice)
}

fn read_f32_block(
    bytes: &[u8],
    cursor: &mut usize,
    len: usize,
    layer: &str,
    field: &str,
) -> Result<Vec<f32>, LlmError> {
    let width = size_of::<f32>();
    let raw = take_block(bytes, cursor, len * width, layer, field)?;
    Ok(raw
        .chunks_exact(width)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}

fn read_u16_block(
    bytes: &[u8],
    cursor: &mut usize,
    len: usize,
    layer: &str,
    field: &str,
) -> Result<Vec<u16>, LlmError> {
    let width = size_of::<u16>();
    let raw = take_block(bytes, cursor, len * width, layer, field)?;
    Ok(raw
        .chunks_exact(width)
        .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]))
        .collect())
}

fn reserve_front<T>(
    queue: &mut VecDeque<Arc<[T]>>,
    layer: &str,
    field: &str,
) -> Result<(), LlmError> {
    queue
        .try_reserve(1)
        .map_err(|_| error("restore", layer, field, "allocation failed"))
}

fn snapshot_from_current(recurrent: &RecurrentState) -> RecurrentSnapshot {
    // COW: refcount bumps only; no payload is copied per token.
    RecurrentSnapshot {
        convolution: Arc::clone(&recurrent.convolution),
        matrices: Arc::clone(&recurrent.matrices),
    }
}

fn restore_recurrent(recurrent: &mut RecurrentState, snapshot: &RecurrentSnapshot) {
    // COW: rewind re-points the slots at the journal entry, no payload copy.
    recurrent.convolution = Arc::clone(&snapshot.convolution);
    recurrent.matrices = Arc::clone(&snapshot.matrices);
}

#[cfg(test)]
#[path = "sequence/tests.rs"]
mod tests;

#[path = "sequence/plan_support.rs"]
mod plan_support;

pub(crate) use plan_support::*;

#[cfg(test)]
mod host_spill_tests {
    use super::*;
    use crate::llm::state::plan::KvPlan;

    fn kv_plan(element_bytes: usize) -> StatePlan {
        StatePlan::new(vec![LayerPlan::Kv(KvPlan {
            name: "kv".into(),
            query_heads: 1,
            kv_heads: 1,
            head_dim: 2,
            value_dim: 2,
            context_capacity: 64,
            sliding_window: None,
            element_bytes,
        })])
        .expect("plan")
    }

    #[allow(clippy::cast_precision_loss)] // tiny test steps are exact in f32
    fn update(step: usize) -> TokenUpdate {
        TokenUpdate {
            segment: 0,
            layers: vec![LayerUpdate {
                key: vec![step as f32; 2],
                value: vec![-(step as f32) - 0.5; 2],
                convolution: Vec::new(),
                matrices: Vec::new(),
            }],
        }
    }

    fn append(state: &mut SequenceState, steps: std::ops::Range<usize>) {
        let cancel = RequestCancel::new();
        for step in steps {
            state.decode(update(step), &cancel).expect("decode");
        }
    }

    #[test]
    fn zero_budget_is_a_noop() {
        let mut state = SequenceState::new(kv_plan(4), 0).expect("state");
        append(&mut state, 0..8);
        assert_eq!(state.host_spill_cap_bytes(), 0);
        assert_eq!(state.host_spill_stats(), HostSpillStats::default());
        assert_eq!(
            state.attention_views("kv").expect("views").positions.len(),
            8
        );
    }

    #[test]
    fn budget_caps_resident_kv_and_spills_oldest() {
        // f32, 1 head, head_dim = value_dim = 2 -> 16 payload bytes per token.
        let mut state = SequenceState::new(kv_plan(4), 0)
            .expect("state")
            .with_host_spill_budget(32)
            .expect("budget");
        append(&mut state, 0..6);
        assert_eq!(
            state.attention_views("kv").expect("views").positions.len(),
            2
        );
        let spill_stats = state.host_spill_stats();
        assert!(spill_stats.bytes_resident <= 32);
        assert!(spill_stats.bytes_high_water <= 32);
        assert_eq!(spill_stats.spills, 4);
        assert_eq!(spill_stats.evictions, 2, "spill cap holds two blocks");
    }

    #[test]
    fn rewind_restores_spilled_blocks_exactly() {
        // f16: 8 payload bytes per token; budget 40 keeps 5 resident.
        let plan = kv_plan(2);
        let cancel = RequestCancel::new();
        let mut reference = SequenceState::new(plan.clone(), 0).expect("reference");
        let mut state = SequenceState::new(plan, 0)
            .expect("state")
            .with_host_spill_budget(40)
            .expect("budget");
        for step in 0..10 {
            reference.decode(update(step), &cancel).expect("reference");
            state.decode(update(step), &cancel).expect("state");
        }
        state.rewind(3).expect("rewind across spilled blocks");
        reference.rewind(3).expect("reference rewind");
        let restored = state.attention_views("kv").expect("restored");
        let wanted = reference.attention_views("kv").expect("wanted");
        assert_eq!(restored.positions, wanted.positions);
        assert_eq!(restored.keys, wanted.keys);
        assert_eq!(restored.values, wanted.values);
    }

    #[test]
    fn budget_below_one_token_block_is_refused() {
        let state = SequenceState::new(kv_plan(4), 0).expect("state");
        let failure = state
            .with_host_spill_budget(8)
            .expect_err("16-byte token block cannot fit an 8-byte cap");
        assert!(failure.to_string().contains("cannot hold one token block"));
    }
}
