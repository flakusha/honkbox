//! Routed-expert CPU offload for Qwen4 MoE layers.
//!
//! Equivalent in effect to upstream `--n-cpu-moe`: with
//! [`CpuMoePolicy::cpu_moe_layers`] = N, the routed experts of the last N MoE
//! layers stay as packed host weights and execute on CPU, while dense layers
//! and the always-on shared expert keep their device placement. N = 0 is the
//! all-device path (no behavior change).
//!
//! Host weights are read through [`SparseRows`]: after top-k routing, token
//! rows are grouped by unique selected expert and only that expert's
//! gate/up/down rows are read and dequantized into a bounded staging buffer
//! (one expert, never the whole routed set). There is no hot-expert LRU, heat
//! profile, persistent cache or dynamic migration: every call stages one
//! expert at a time and drops its staging on return, error or not.
//!
//! Accounting: packed host expert bytes move from VRAM to RAM through
//! [`MemoryDemand::with_offloaded_bytes`] (charged exactly once), device
//! tensors stay in VRAM and staging/activation scratch is charged as scratch.

use super::{
    Qwen4ExpertWeights, Qwen4Geometry, Qwen4MoeWeights, apply_expert, invalid, require_finite,
    require_len,
};
use crate::VkError;
use crate::checkpoint::{GgufMap, SparseRows, decode_gguf_row, row_block};
use crate::matmul::MatMul;
use crate::moe_route_stub::route_inkling2;
use honkbox_residency::{DemandSource, MemoryDemand};
use std::path::Path;

/// Placement policy: how many of the last MoE layers run routed experts on CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuMoePolicy {
    /// `0` = all-device; `N` = the last N MoE layers offload routed experts.
    pub cpu_moe_layers: usize,
}

impl CpuMoePolicy {
    /// Reject a policy deeper than the model's MoE layer count.
    pub fn validate(&self, moe_layers: usize) -> Result<(), VkError> {
        if self.cpu_moe_layers > moe_layers {
            return Err(invalid(
                "cpu_moe_layers",
                &format!("must be within 0..={moe_layers}"),
            ));
        }
        Ok(())
    }

    /// Whether the `ordinal`-th MoE layer (0-based, execution order) offloads.
    #[must_use]
    pub fn offloads(&self, ordinal: usize, moe_layers: usize) -> bool {
        self.cpu_moe_layers > 0 && ordinal + self.cpu_moe_layers >= moe_layers
    }
}

/// One packed expert matrix addressed row by row.
#[derive(Debug, Clone)]
struct HostMatrix {
    rows: SparseRows,
    dtype: u32,
}

impl HostMatrix {
    fn open(
        path: &Path,
        map: &GgufMap,
        tensor: &str,
        values_per_row: usize,
        rows_per_expert: usize,
        experts: usize,
    ) -> Result<Self, VkError> {
        let entry = map
            .get(tensor)
            .ok_or_else(|| invalid("moe host", &format!("tensor '{tensor}' missing")))?;
        let (values_per_block, bytes_per_block) = row_block(entry.dtype).ok_or_else(|| {
            invalid(
                "moe host",
                &format!(
                    "'{tensor}' dtype {} is unsupported; only F32, F16, BF16 and IQ4_NL rows are read",
                    entry.dtype
                ),
            )
        })?;
        if values_per_row == 0 || !values_per_row.is_multiple_of(values_per_block) {
            return Err(invalid(
                "moe host",
                &format!("'{tensor}' row of {values_per_row} values is not a quant block multiple"),
            ));
        }
        if entry.shape != [values_per_row, rows_per_expert, experts] {
            return Err(invalid(
                "moe host",
                &format!(
                    "'{tensor}' shape {:?} must be [row, rows, experts]",
                    entry.shape
                ),
            ));
        }
        let row_bytes = (values_per_row / values_per_block) * bytes_per_block;
        let rows = SparseRows::open(path, map, tensor, row_bytes as u64)
            .map_err(|error| invalid("moe host", &format!("'{tensor}' sparse rows: {error}")))?;
        Ok(Self {
            rows,
            dtype: entry.dtype,
        })
    }

    fn row_bytes(&self) -> u64 {
        self.rows.row_bytes()
    }

    fn row_bytes_usize(&self) -> Result<usize, VkError> {
        usize::try_from(self.rows.row_bytes())
            .map_err(|_| invalid("moe host", "row width exceeds usize"))
    }

    fn bytes(&self) -> u64 {
        self.rows.rows().saturating_mul(self.rows.row_bytes())
    }

    /// Read `staging.len()` bytes of consecutive rows starting at `first`.
    fn read(&self, first: u64, staging: &mut [u8]) -> Result<(), VkError> {
        let offset = first
            .checked_mul(self.rows.row_bytes())
            .ok_or_else(|| invalid("moe host", "row offset overflow"))?;
        self.rows
            .read_range(offset, staging)
            .map_err(|error| invalid("moe host", &format!("read: {error}")))
    }

    /// Decode the `row`-th staged row into `out` (`values_per_row` values).
    fn decode(&self, row: usize, staging: &[u8], out: &mut [f32]) -> Result<(), VkError> {
        let row_bytes = self.row_bytes_usize()?;
        let start = row
            .checked_mul(row_bytes)
            .ok_or_else(|| invalid("moe host", "row offset overflow"))?;
        let bytes = staging
            .get(start..start + row_bytes)
            .ok_or_else(|| invalid("moe host", "staging too short"))?;
        decode_gguf_row(self.dtype, bytes, out)
            .map_err(|error| invalid("moe host", &format!("row decode: {error}")))
    }
}

/// Host-resident packed routed experts of one MoE layer.
#[derive(Debug, Clone)]
pub struct HostExperts {
    gate: HostMatrix,
    up: HostMatrix,
    down: HostMatrix,
    experts: usize,
    hidden: usize,
    ffn: usize,
}

impl HostExperts {
    /// Open `prefix`'s `ffn_{gate,up,down}_exps.weight` as sparse host weights.
    pub fn open(
        path: &Path,
        map: &GgufMap,
        prefix: &str,
        geometry: &Qwen4Geometry,
        experts: usize,
    ) -> Result<Self, VkError> {
        if experts == 0 {
            return Err(invalid("moe host", "expert count must be non-zero"));
        }
        let hidden = geometry.hidden;
        let ffn = geometry.ffn_width;
        let gate = HostMatrix::open(
            path,
            map,
            &format!("{prefix}ffn_gate_exps.weight"),
            hidden,
            ffn,
            experts,
        )?;
        let up = HostMatrix::open(
            path,
            map,
            &format!("{prefix}ffn_up_exps.weight"),
            hidden,
            ffn,
            experts,
        )?;
        let down = HostMatrix::open(
            path,
            map,
            &format!("{prefix}ffn_down_exps.weight"),
            ffn,
            hidden,
            experts,
        )?;
        Ok(Self {
            gate,
            up,
            down,
            experts,
            hidden,
            ffn,
        })
    }

    /// Number of packed experts.
    #[must_use]
    pub fn experts(&self) -> usize {
        self.experts
    }

    /// Packed host payload bytes of the three expert tensors.
    #[must_use]
    pub fn packed_bytes(&self) -> u64 {
        self.gate
            .bytes()
            .saturating_add(self.up.bytes())
            .saturating_add(self.down.bytes())
    }

    /// Staging bytes of one expert read: its three row payloads. Independent
    /// of the expert count.
    #[must_use]
    pub fn staging_bytes(&self) -> usize {
        let rows = (self.ffn as u64)
            .saturating_mul(self.gate.row_bytes())
            .saturating_add((self.ffn as u64).saturating_mul(self.up.row_bytes()))
            .saturating_add((self.hidden as u64).saturating_mul(self.down.row_bytes()));
        usize::try_from(rows).unwrap_or(usize::MAX)
    }

    /// Read and dequantize exactly one expert into `staging` and `out`.
    ///
    /// Nothing is retained: the staging slice is caller-owned and `out` is
    /// fully overwritten, so a failed read leaves no partial lease behind.
    pub fn read_expert(
        &self,
        expert: usize,
        staging: &mut [u8],
        row: &mut [f32],
        out: &mut Qwen4ExpertWeights,
    ) -> Result<(), VkError> {
        if expert >= self.experts {
            return Err(invalid("moe host", "expert index out of range"));
        }
        require_len(staging.len(), self.staging_bytes(), "moe staging")?;
        require_len(row.len(), self.hidden.max(self.ffn), "moe row")?;
        require_len(out.gate_up.len(), self.hidden * 2 * self.ffn, "moe gate_up")?;
        require_len(out.down.len(), self.ffn * self.hidden, "moe down")?;
        let gate_row = self.gate.row_bytes_usize()?;
        let up_row = self.up.row_bytes_usize()?;
        let down_row = self.down.row_bytes_usize()?;
        let gate_bytes = self.ffn * gate_row;
        let up_bytes = self.ffn * up_row;
        let down_bytes = self.hidden * down_row;
        let (gate_staging, rest) = staging.split_at_mut(gate_bytes);
        let (up_staging, down_staging) = rest.split_at_mut(up_bytes);
        require_len(down_staging.len(), down_bytes, "moe staging")?;
        self.gate
            .read(expert as u64 * self.ffn as u64, gate_staging)?;
        self.up.read(expert as u64 * self.ffn as u64, up_staging)?;
        self.down
            .read(expert as u64 * self.hidden as u64, down_staging)?;
        for output in 0..self.ffn {
            let decoded = &mut row[..self.hidden];
            self.gate.decode(output, gate_staging, decoded)?;
            for (input, &value) in decoded.iter().enumerate() {
                out.gate_up[input * 2 * self.ffn + output] = value;
            }
            self.up.decode(output, up_staging, decoded)?;
            for (input, &value) in decoded.iter().enumerate() {
                out.gate_up[input * 2 * self.ffn + self.ffn + output] = value;
            }
        }
        for output in 0..self.hidden {
            let decoded = &mut row[..self.ffn];
            self.down.decode(output, down_staging, decoded)?;
            for (input, &value) in decoded.iter().enumerate() {
                out.down[input * self.hidden + output] = value;
            }
        }
        require_finite(&out.gate_up, "moe host gate_up")?;
        require_finite(&out.down, "moe host down")
    }
}

/// Per-call offload accounting; nothing is retained between calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeOffloadStats {
    /// Token rows processed.
    pub rows: usize,
    /// Routed selections (rows * top-k).
    pub selections: usize,
    /// Unique experts actually read from host weights.
    pub experts_read: usize,
    /// Staging bytes one expert read used.
    pub staged_bytes: usize,
}

/// Run one MoE layer's routed experts from host weights, grouped by expert.
///
/// `rows` is `[token_count, hidden]`; `out` is overwritten. Tokens selecting
/// the same expert share one staged read; the shared expert still runs from
/// device weights per row.
pub fn apply_hosted(
    moe: &Qwen4MoeWeights,
    host: &HostExperts,
    geometry: &Qwen4Geometry,
    rows: &[f32],
    out: &mut [f32],
) -> Result<MoeOffloadStats, VkError> {
    apply_hosted_on(moe, host, geometry, rows, out, None)
}

/// GPU twin of [`apply_hosted`]: the router projection dispatches on the
/// caller's device-bound [`MatMul`]; host expert staging, routing and the
/// shared expert keep their CPU path. GPU errors propagate — no CPU fallback.
///
/// # Errors
///
/// The same [`VkError`]s as [`apply_hosted`], plus any dispatch or
/// device-admission failure from [`MatMul::run`].
pub fn apply_hosted_gpu(
    moe: &Qwen4MoeWeights,
    host: &HostExperts,
    geometry: &Qwen4Geometry,
    rows: &[f32],
    out: &mut [f32],
    matmul: &MatMul,
) -> Result<MoeOffloadStats, VkError> {
    apply_hosted_on(moe, host, geometry, rows, out, Some(matmul))
}

fn apply_hosted_on(
    moe: &Qwen4MoeWeights,
    host: &HostExperts,
    geometry: &Qwen4Geometry,
    rows: &[f32],
    out: &mut [f32],
    matmul: Option<&MatMul>,
) -> Result<MoeOffloadStats, VkError> {
    let hidden = geometry.hidden;
    let ffn = geometry.ffn_width;
    let count = rows.len().checked_div(hidden).unwrap_or(0);
    if count == 0 || rows.len() != count * hidden {
        return Err(invalid(
            "moe rows",
            "must be a non-empty [rows, hidden] run",
        ));
    }
    require_len(out.len(), rows.len(), "moe out")?;
    require_finite(rows, "moe rows")?;
    let experts = host.experts();
    require_len(moe.router.len(), hidden * experts, "moe router")?;
    let logits = super::project(rows, &moe.router, count, hidden, experts, matmul, None)?;
    let mut picks: Vec<(usize, usize, f32)> = Vec::with_capacity(count * moe.top_k);
    for row in 0..count {
        let routes = route_inkling2(&logits[row * experts..(row + 1) * experts], moe.top_k, 1.0)?;
        picks.extend(routes.iter().map(|route| (route.expert, row, route.weight)));
    }
    picks.sort_by_key(|left| (left.0, left.1));

    out.fill(0.0);
    let mut staging = vec![0u8; host.staging_bytes()];
    let mut row_values = vec![0.0; hidden.max(ffn)];
    let mut weights = Qwen4ExpertWeights {
        gate_up: vec![0.0; hidden * 2 * ffn],
        down: vec![0.0; ffn * hidden],
    };
    let mut expert_out = vec![0.0; hidden];
    let mut experts_read = 0;
    let mut start = 0;
    while start < picks.len() {
        let expert = picks[start].0;
        let end = start
            + picks[start..]
                .iter()
                .take_while(|pick| pick.0 == expert)
                .count();
        host.read_expert(expert, &mut staging, &mut row_values, &mut weights)?;
        experts_read += 1;
        for &(_, row, weight) in &picks[start..end] {
            let x = &rows[row * hidden..(row + 1) * hidden];
            apply_expert(geometry, &weights, x, &mut expert_out)?;
            for (value, delta) in out[row * hidden..(row + 1) * hidden]
                .iter_mut()
                .zip(&expert_out)
            {
                *value += delta * weight;
            }
        }
        start = end;
    }
    for row in 0..count {
        let x = &rows[row * hidden..(row + 1) * hidden];
        apply_expert(geometry, &moe.shared, x, &mut expert_out)?;
        for (value, delta) in out[row * hidden..(row + 1) * hidden]
            .iter_mut()
            .zip(&expert_out)
        {
            *value += delta;
        }
    }
    require_finite(out, "moe out")?;
    Ok(MoeOffloadStats {
        rows: count,
        selections: picks.len(),
        experts_read,
        staged_bytes: staging.len(),
    })
}

/// Admission demand of one host-offloaded MoE layer.
///
/// Packed host experts are charged to RAM once (moved out of VRAM through
/// [`MemoryDemand::with_offloaded_bytes`]), device weights stay in VRAM and
/// staging plus activations are scratch.
#[must_use]
pub fn memory_demand(
    moe: &Qwen4MoeWeights,
    host: &HostExperts,
    geometry: &Qwen4Geometry,
) -> MemoryDemand {
    let float = std::mem::size_of::<f32>() as u64;
    let hidden = geometry.hidden;
    let ffn = geometry.ffn_width;
    let device = (moe.router.len() as u64)
        .saturating_add((hidden * 2 * ffn + ffn * hidden) as u64)
        .saturating_mul(float);
    let scratch = ((3 * ffn + 2 * hidden) as u64)
        .saturating_mul(float)
        .saturating_add(host.staging_bytes() as u64);
    let packed = host.packed_bytes();
    MemoryDemand {
        weights_bytes: device.saturating_add(packed),
        scratch_bytes: scratch,
        source: DemandSource::Estimated,
        ..MemoryDemand::default()
    }
    .with_offloaded_bytes(packed, 0)
}

/// Admit one host-offloaded MoE layer under explicit budgets.
///
/// Budget `0` means unmanaged. An impossible budget is a named error; the
/// backend never switches back to device weights and no lease is retained.
pub fn admit(
    moe: &Qwen4MoeWeights,
    host: &HostExperts,
    geometry: &Qwen4Geometry,
    vram_budget: u64,
    ram_budget: u64,
) -> Result<MemoryDemand, VkError> {
    let demand = memory_demand(moe, host, geometry);
    if demand.over_budget_bytes(vram_budget) > 0 {
        return Err(invalid(
            "moe admission",
            &format!(
                "VRAM budget {vram_budget} is below the {} device bytes",
                demand.vram_total_bytes()
            ),
        ));
    }
    if ram_budget > 0 && demand.ram_total_bytes() > ram_budget {
        return Err(invalid(
            "moe admission",
            &format!(
                "host RAM budget {ram_budget} is below the {} packed expert bytes",
                demand.ram_total_bytes()
            ),
        ));
    }
    Ok(demand)
}

#[cfg(test)]
#[path = "moe_offload/tests.rs"]
mod tests;
