//! Pre-load admission plan for LLM models (`TASK-llm-load-plan-admission`).
//!
//! The plan carries a [`MemoryDemand`] from the catalog's concrete inputs to
//! the ledger BEFORE a model file is loaded. The caller holds the returned
//! [`Lease`] across the load, so a cold load and an inference contend for the
//! same GPU slot. Estimates are deliberately conservative: on-disk bytes are
//! multiplied by 4 to bound dequantized Q4/Q8 weights, and the configured KV
//! ceiling is used as the KV reservation when the KV cache is GPU-resident.
//! When the `MoE` expert cache is configured (`moe_cache.bytes`), the plan
//! additionally books the device expert-cache bytes (see
//! [`LlmLoadPlan::moe_cache_demand_bytes`]) BEFORE the lease is granted, so
//! admission can never hand out a lease the cache then blows
//! (TASK-llm-moe-cache-exposure).

use crate::LlmOptions;
use honkbox_residency::{
    AcquireError, Demand, DemandSource, Lease, Ledger, MemoryDemand, ResourceKind,
};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// On-disk-to-dequantized byte factor: Q4 needs ~4x, Q8 ~2x; F16 is
/// over-estimated 4x, which is safe for an upper-bound budget gate.
const DEQUANT_FACTOR: u64 = 4;

fn file_bytes(path: Option<&Path>) -> u64 {
    path.and_then(|path| std::fs::metadata(path).ok())
        .map_or(0, |meta| meta.len().saturating_mul(DEQUANT_FACTOR))
}

/// Bytes per weight for a ggml tensor type id as `(values per block, bytes
/// per block)`; scalar types use `(1, bytes)`. The block sizes mirror the
/// ggml layouts the workspace reference decoders already know; an unknown id
/// falls back to the F32 upper bound, never an underestimate.
fn ggml_type_bytes(ty: u32) -> (u64, u64) {
    match ty {
        1 | 30 => (1, 2), // F16 / BF16
        2 => (32, 18),    // Q4_0
        3 => (32, 20),    // Q4_1
        6 => (32, 22),    // Q5_0
        7 => (32, 24),    // Q5_1
        8 => (32, 34),    // Q8_0
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        _ => (1, 4),      // F32 and unknown ids: scalar upper bound
    }
}

/// The header scalars the degraded expert-cache bound is derived from when
/// the tensor section cannot be walked.
#[derive(Default)]
struct GgufScalars {
    expert_count: Option<u32>,
    expert_used_count: Option<u32>,
    embedding_length: Option<u32>,
    block_count: Option<u32>,
    expert_ffn_length: Option<u32>,
}

const GGUF_STRING_CAP: u64 = 1024 * 1024;

fn read_le_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut buf = [0_u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_le_u64(r: &mut impl Read) -> std::io::Result<u64> {
    let mut buf = [0_u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

/// Skip `n` bytes forward. Seeking past EOF succeeds here; the next read
/// fails and the probe degrades to the fallback bound.
fn skip_bytes(r: &mut (impl Read + Seek), n: u64) -> std::io::Result<()> {
    let n = i64::try_from(n)
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "gguf skip overflow"))?;
    r.seek(SeekFrom::Current(n))?;
    Ok(())
}

fn skip_string(r: &mut (impl Read + Seek)) -> std::io::Result<()> {
    let len = read_le_u64(r)?;
    if len > GGUF_STRING_CAP {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "gguf string too long",
        ));
    }
    skip_bytes(r, len)
}

/// Walk the header KVs and keep the `MoE` sizing scalars (matched by key
/// suffix, so the architecture prefix does not matter here).
fn parse_kvs(r: &mut (impl Read + Seek), kv_count: u64) -> std::io::Result<GgufScalars> {
    let mut scalars = GgufScalars::default();
    let record = |scalars: &mut GgufScalars, key: &str, value: u32| match key.rsplit('.').next() {
        Some("expert_count") => scalars.expert_count = Some(value),
        Some("expert_used_count") => scalars.expert_used_count = Some(value),
        Some("embedding_length") => scalars.embedding_length = Some(value),
        Some("block_count") => scalars.block_count = Some(value),
        Some("expert_feed_forward_length") => scalars.expert_ffn_length = Some(value),
        _ => {}
    };
    for _ in 0..kv_count {
        let key_len = read_le_u64(r)?;
        if key_len > GGUF_STRING_CAP {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "gguf key too long",
            ));
        }
        let key_len = usize::try_from(key_len).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "gguf key size overflow")
        })?;
        let mut key_buf = vec![0_u8; key_len];
        r.read_exact(&mut key_buf)?;
        let key = String::from_utf8(key_buf)
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "gguf key utf8"))?;
        match read_le_u32(r)? {
            4 => record(&mut scalars, &key, read_le_u32(r)?),
            0 | 1 | 7 => skip_bytes(r, 1)?,
            2 | 3 => skip_bytes(r, 2)?,
            5 | 6 => skip_bytes(r, 4)?,
            8 => skip_string(r)?,
            9 => {
                let elem_ty = read_le_u32(r)?;
                let count = read_le_u64(r)?;
                if elem_ty == 8 {
                    for _ in 0..count {
                        skip_string(r)?;
                    }
                } else if elem_ty == 9 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "nested gguf array",
                    ));
                } else {
                    let (values, bytes) = ggml_type_bytes(elem_ty);
                    let elem = values.div_ceil(bytes).saturating_mul(bytes);
                    skip_bytes(r, count.saturating_mul(elem))?;
                }
            }
            10..=12 => skip_bytes(r, 8)?,
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "unknown gguf value type",
                ));
            }
        }
    }
    Ok(scalars)
}

/// Degraded estimate when the tensor section cannot be walked or names no
/// expert tensor while the scalars say the model IS a `MoE`:
/// `block_count * expert_count * 3 (gate/up/down) * embedding_length *
/// expert_feed_forward_length * DEQUANT_FACTOR`. `expert_feed_forward_length`
/// defaults to `4 * embedding_length` (the llama.cpp dense-FFN default) when
/// the header omits it; `expert_used_count` must be present and
/// `<= expert_count` for the bound to be trusted at all. Missing scalars
/// mean the header gives no `MoE` evidence and the estimate is `None`.
fn scalar_expert_estimate(s: &GgufScalars) -> Option<u64> {
    let experts = u64::from(s.expert_count?);
    let used = u64::from(s.expert_used_count?);
    let embedding = u64::from(s.embedding_length?);
    let blocks = u64::from(s.block_count?);
    if used == 0 || used > experts || experts == 0 || embedding == 0 || blocks == 0 {
        return None;
    }
    let ffn = s
        .expert_ffn_length
        .map_or_else(|| embedding.saturating_mul(4), u64::from);
    Some(
        blocks
            .saturating_mul(experts)
            .saturating_mul(3)
            .saturating_mul(embedding)
            .saturating_mul(ffn)
            .saturating_mul(DEQUANT_FACTOR),
    )
}

/// Sum the on-disk bytes of the expert tensors (the `ffn*_exps` gate/up/down
/// stacks, one expert row each): the payload the device cache stores
/// verbatim, so on-disk bytes — not the dequantized factor — is the bound.
fn walk_expert_tensors(r: &mut (impl Read + Seek), tensor_count: u64) -> std::io::Result<u64> {
    let mut total = 0_u64;
    for _ in 0..tensor_count {
        let name_len = read_le_u64(r)?;
        if name_len > GGUF_STRING_CAP {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "gguf tensor name too long",
            ));
        }
        let name_len = usize::try_from(name_len).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "gguf name size overflow")
        })?;
        let mut name_buf = vec![0_u8; name_len];
        r.read_exact(&mut name_buf)?;
        let name = String::from_utf8_lossy(&name_buf);
        let n_dims = read_le_u32(r)?;
        if n_dims == 0 || n_dims > 8 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "gguf tensor dims out of range",
            ));
        }
        let mut elems = 1_u64;
        for _ in 0..n_dims {
            elems = elems.saturating_mul(read_le_u64(r)?);
        }
        let ty = read_le_u32(r)?;
        skip_bytes(r, 8)?; // tensor data offset; sizes are computed, not sliced
        if name.contains("ffn") && name.contains("exps") {
            let (values, bytes) = ggml_type_bytes(ty);
            total = total.saturating_add(elems.div_ceil(values).saturating_mul(bytes));
        }
    }
    Ok(total)
}

/// The GGUF header probe: `Some(bytes)` = the total on-disk expert-tensor
/// bytes (or `Some(0)` for a fully parsed header with none — a non-`MoE`
/// model, so the cache has nothing to hold); `None` = the header could not
/// be read or parsed AND the scalars do not establish a `MoE` shape, so the
/// caller must use its documented fallback bound.
fn probe_expert_tensor_bytes(path: &Path) -> Option<u64> {
    let file = std::fs::File::open(path).ok()?;
    let mut r = std::io::BufReader::new(file);
    let mut magic = [0_u8; 4];
    r.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" {
        return None;
    }
    // GGUF v3 (u64 counts). v1/v2 use u32 counts; unsupported, fall back.
    if read_le_u32(&mut r).ok()? != 3 {
        return None;
    }
    let tensor_count = read_le_u64(&mut r).ok()?;
    let kv_count = read_le_u64(&mut r).ok()?;
    let scalars = parse_kvs(&mut r, kv_count).ok()?;
    match walk_expert_tensors(&mut r, tensor_count) {
        Ok(0) => scalar_expert_estimate(&scalars).or(Some(0)),
        Ok(total) => Some(total),
        Err(_) => scalar_expert_estimate(&scalars),
    }
}

/// Concrete, pre-load inputs for one LLM load, with its memory reservation.
#[derive(Debug, Clone)]
pub struct LlmLoadPlan {
    model_path: PathBuf,
    options: LlmOptions,
    /// Header-derived weight quant identity; `None` stays unknown, never guessed.
    quant: Option<String>,
}

impl LlmLoadPlan {
    /// Build a plan from the already-resolved catalog path and cache options.
    #[must_use]
    pub fn new(model_path: impl Into<PathBuf>, options: LlmOptions) -> Self {
        Self {
            model_path: model_path.into(),
            options,
            quant: None,
        }
    }

    /// Attach probed quant identity; absent metadata leaves it unknown.
    #[must_use]
    pub fn with_quant(mut self, quant: Option<&str>) -> Self {
        self.quant = quant.map(str::to_owned);
        self
    }

    /// The probed quant label (e.g. `Q4_K_M`), or `None` when unknown.
    #[must_use]
    pub fn quant(&self) -> Option<&str> {
        self.quant.as_deref()
    }

    /// The device `MoE` expert-cache reservation this plan books BEFORE the
    /// lease is granted (TASK-llm-moe-cache-exposure).
    ///
    /// - `moe_cache.bytes` unset = the cache is disabled (upstream default):
    ///   nothing to book, and the non-`MoE` demand is byte-identical to the
    ///   pre-`MoE` path.
    /// - Header probe succeeds: `min(configured cap, total on-disk expert
    ///   tensor bytes)` — the cache holds quantized tensors verbatim and can
    ///   never hold more than both bounds.
    /// - Header probe fails (missing/unreadable/unparsed file): the
    ///   documented fallback is the configured cap itself, which IS the hard
    ///   allocation upper bound llama.cpp enforces — conservative, never 0.
    fn moe_cache_demand_bytes(&self) -> u64 {
        let Some(cap) = self.options.moe_cache.bytes else {
            return 0;
        };
        match probe_expert_tensor_bytes(&self.model_path) {
            Some(expert_bytes) => cap.min(expert_bytes),
            // Fallback: the configured device budget is the exact cap the
            // cache can allocate, so booking it can never overstate.
            None => cap,
        }
    }

    /// The conservative memory reservation for this load.
    #[allow(
        clippy::similar_names,
        reason = "paired VRAM/RAM split of one KV budget"
    )]
    #[must_use]
    pub fn memory_demand(&self) -> MemoryDemand {
        let kv = self.options.vram_budget_bytes.unwrap_or(0);
        // ponytail: KV bytes are unknown before the GGUF header is decoded;
        // use the configured KV ceiling for whichever side owns it, and omit
        // it on the other side. Probe *.embedding_length/*.block_count when
        // byte-accurate accounting matters more than this cheap pre-load path.
        let kv_vram = if self.options.offload_kqv { kv } else { 0 };
        let kv_ram = if self.options.offload_kqv { 0 } else { kv };
        MemoryDemand {
            weights_bytes: file_bytes(Some(&self.model_path)),
            projector_bytes: file_bytes(self.options.mmproj_path.as_deref()),
            kv_bytes: kv_vram,
            // Device-resident `MoE` expert cache: a context allocation like
            // the KV cache, but not KV and not uploaded weights, so it books
            // into the VRAM-side scratch bucket (upper-bound convention).
            scratch_bytes: self.moe_cache_demand_bytes(),
            ram_bytes: kv_ram,
            headroom_bytes: 0,
            measured: false,
            source: DemandSource::Estimated,
        }
    }

    /// The ledger demand: one GPU slot, held for the whole load.
    #[must_use]
    pub fn demand(&self) -> Demand {
        self.memory_demand().to_demand()
    }

    /// Reserve capacity now; an oversized plan is refused before any load.
    pub fn admit<'a>(&self, ledger: &'a Ledger) -> Result<Lease<'a>, AcquireError> {
        self.admit_as(ledger, ResourceKind::Llm)
    }

    /// Reserve capacity for `kind` now; an oversized plan is refused before any load.
    pub fn admit_as<'a>(
        &self,
        ledger: &'a Ledger,
        kind: ResourceKind,
    ) -> Result<Lease<'a>, AcquireError> {
        ledger.try_acquire_with_demand(kind, self.demand())
    }
}

#[cfg(test)]
#[path = "load_plan/tests.rs"]
mod tests;
