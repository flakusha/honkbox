//! Split out of the parent module.

use super::{
    KvState, LayerPlan, LayerState, LayerUpdate, LlmError, MatrixPlan, RecurrentPlan,
    RecurrentState, RequestCancel, StatePlan, VecDeque, checked_add, checked_mul, error, nonzero,
};

impl StatePlan {
    pub(crate) fn metadata_bytes(&self) -> Result<u64, LlmError> {
        let mut bytes = allocated_bytes(
            self.layers().len(),
            size_of::<LayerPlan>(),
            "bytes",
            "sequence",
            "plan layers",
        )?;
        for layer in self.layers() {
            bytes = add_bytes(
                bytes,
                allocated_bytes(layer.name().len(), 1, "bytes", layer.name(), "name")?,
                layer.name(),
                "name",
            )?;
            match layer {
                LayerPlan::Stateless { .. } | LayerPlan::Kv(_) => {}
                LayerPlan::Recurrent(plan) => {
                    if let Some(convolution) = &plan.convolution {
                        bytes = add_bytes(
                            bytes,
                            allocated_bytes(
                                convolution.name.len(),
                                1,
                                "bytes",
                                &plan.name,
                                "convolution name",
                            )?,
                            &plan.name,
                            "convolution name",
                        )?;
                    }
                    bytes = add_bytes(
                        bytes,
                        allocated_bytes(
                            plan.matrix_slots.capacity(),
                            size_of::<MatrixPlan>(),
                            "bytes",
                            &plan.name,
                            "matrix slots",
                        )?,
                        &plan.name,
                        "matrix slots",
                    )?;
                    for slot in &plan.matrix_slots {
                        bytes = add_bytes(
                            bytes,
                            allocated_bytes(
                                slot.name.len(),
                                1,
                                "bytes",
                                &plan.name,
                                "matrix name",
                            )?,
                            &plan.name,
                            "matrix name",
                        )?;
                    }
                }
            }
        }
        Ok(bytes)
    }
}

#[allow(clippy::too_many_lines)] // flat per-layer-kind construction ladder
pub(crate) fn empty_layers(plan: &StatePlan) -> Result<Vec<LayerState>, LlmError> {
    let mut layers = Vec::new();
    layers
        .try_reserve_exact(plan.layers().len())
        .map_err(|_| error("construct", "sequence", "layers", "allocation failed"))?;
    for layer in plan.layers() {
        let state = match layer {
            LayerPlan::Stateless { .. } => LayerState::Stateless,
            LayerPlan::Kv(plan) => {
                if plan.element_bytes == 0 {
                    let mut keys = Vec::new();
                    let mut values = Vec::new();
                    keys.try_reserve_exact(plan.kv_heads).map_err(|_| {
                        error("construct", &plan.name, "key heads", "allocation failed")
                    })?;
                    values.try_reserve_exact(plan.kv_heads).map_err(|_| {
                        error("construct", &plan.name, "value heads", "allocation failed")
                    })?;
                    for _ in 0..plan.kv_heads {
                        let mut key = VecDeque::new();
                        let mut value = VecDeque::new();
                        key.try_reserve(plan.context_capacity).map_err(|_| {
                            error("construct", &plan.name, "key", "allocation failed")
                        })?;
                        value.try_reserve(plan.context_capacity).map_err(|_| {
                            error("construct", &plan.name, "value", "allocation failed")
                        })?;
                        keys.push(key);
                        values.push(value);
                    }
                    LayerState::Kv(KvState::Q8_0 { keys, values })
                } else if plan.element_bytes == 2 {
                    let mut keys = Vec::new();
                    let mut values = Vec::new();
                    keys.try_reserve_exact(plan.kv_heads).map_err(|_| {
                        error("construct", &plan.name, "key heads", "allocation failed")
                    })?;
                    values.try_reserve_exact(plan.kv_heads).map_err(|_| {
                        error("construct", &plan.name, "value heads", "allocation failed")
                    })?;
                    for _ in 0..plan.kv_heads {
                        let mut key = VecDeque::new();
                        let mut value = VecDeque::new();
                        key.try_reserve(plan.context_capacity).map_err(|_| {
                            error("construct", &plan.name, "key", "allocation failed")
                        })?;
                        value.try_reserve(plan.context_capacity).map_err(|_| {
                            error("construct", &plan.name, "value", "allocation failed")
                        })?;
                        keys.push(key);
                        values.push(value);
                    }
                    LayerState::Kv(KvState::F16 { keys, values })
                } else if plan.element_bytes == 4 {
                    let mut keys = Vec::new();
                    let mut values = Vec::new();
                    keys.try_reserve_exact(plan.kv_heads).map_err(|_| {
                        error("construct", &plan.name, "key heads", "allocation failed")
                    })?;
                    values.try_reserve_exact(plan.kv_heads).map_err(|_| {
                        error("construct", &plan.name, "value heads", "allocation failed")
                    })?;
                    for _ in 0..plan.kv_heads {
                        let mut key = VecDeque::new();
                        let mut value = VecDeque::new();
                        key.try_reserve(plan.context_capacity).map_err(|_| {
                            error("construct", &plan.name, "key", "allocation failed")
                        })?;
                        value.try_reserve(plan.context_capacity).map_err(|_| {
                            error("construct", &plan.name, "value", "allocation failed")
                        })?;
                        keys.push(key);
                        values.push(value);
                    }
                    LayerState::Kv(KvState::F32 { keys, values })
                } else {
                    return Err(error(
                        "construct",
                        &plan.name,
                        "element_bytes",
                        &format!(
                            "unsupported KV element_bytes {}; expected 0 (q8_0), 2 (f16), or 4 (f32)",
                            plan.element_bytes
                        ),
                    ));
                }
            }
            LayerPlan::Recurrent(plan) => {
                let convolution_len = plan
                    .convolution
                    .as_ref()
                    .map_or(0, |convolution| convolution.channels * convolution.history);
                let convolution = std::sync::Arc::new(zero_vec(
                    convolution_len,
                    "construct",
                    &plan.name,
                    "convolution",
                )?);
                let mut matrices = Vec::new();
                matrices
                    .try_reserve_exact(plan.matrix_slots.len())
                    .map_err(|_| error("construct", &plan.name, "matrices", "allocation failed"))?;
                for slot in &plan.matrix_slots {
                    let len = checked_mul(slot.rows, slot.cols, "construct", &plan.name, "matrix")?;
                    matrices.push(zero_vec(len, "construct", &plan.name, "matrix")?);
                }
                let matrices = std::sync::Arc::new(matrices);
                let snapshot = super::RecurrentSnapshot {
                    convolution: std::sync::Arc::clone(&convolution),
                    matrices: std::sync::Arc::clone(&matrices),
                };
                let mut window = VecDeque::new();
                window.push_back(snapshot);
                LayerState::Recurrent(RecurrentState {
                    convolution,
                    matrices,
                    checkpoints: Vec::new(),
                    window,
                    window_base: 0,
                })
            }
        };
        layers.push(state);
    }
    Ok(layers)
}

pub(crate) fn validate_recurrent_update(
    values: &LayerUpdate,
    plan: &RecurrentPlan,
    op: &str,
) -> Result<(), LlmError> {
    let name = plan.name.as_str();
    let convolution_len = match &plan.convolution {
        Some(convolution) => checked_mul(
            convolution.channels,
            convolution.history,
            op,
            name,
            "convolution",
        )?,
        None => 0,
    };
    require_values(
        &values.convolution,
        convolution_len,
        op,
        name,
        "convolution",
    )?;
    if values.matrices.len() != plan.matrix_slots.len() {
        return Err(error(
            op,
            name,
            "matrices",
            &format!(
                "slot count {} must be {}",
                values.matrices.len(),
                plan.matrix_slots.len()
            ),
        ));
    }
    for (slot, matrix) in plan.matrix_slots.iter().zip(&values.matrices) {
        let len = checked_mul(slot.rows, slot.cols, op, name, &slot.name)?;
        require_values(matrix, len, op, name, &slot.name)?;
    }
    Ok(())
}

pub(crate) fn require_empty(values: &LayerUpdate, op: &str, layer: &str) -> Result<(), LlmError> {
    if values.key.is_empty()
        && values.value.is_empty()
        && values.convolution.is_empty()
        && values.matrices.is_empty()
    {
        Ok(())
    } else {
        Err(error(
            op,
            layer,
            "update",
            "stateless layer requires empty state",
        ))
    }
}

pub(crate) fn require_empty_kv(
    values: &LayerUpdate,
    op: &str,
    layer: &str,
) -> Result<(), LlmError> {
    if values.key.is_empty() && values.value.is_empty() {
        Ok(())
    } else {
        Err(error(
            op,
            layer,
            "key/value",
            "recurrent layer requires empty KV state",
        ))
    }
}

pub(crate) fn require_empty_recurrent(
    values: &LayerUpdate,
    op: &str,
    layer: &str,
) -> Result<(), LlmError> {
    if values.convolution.is_empty() && values.matrices.is_empty() {
        Ok(())
    } else {
        Err(error(
            op,
            layer,
            "recurrent state",
            "KV layer requires empty recurrent state",
        ))
    }
}

pub(crate) fn require_values(
    values: &[f32],
    expected: usize,
    op: &str,
    layer: &str,
    field: &str,
) -> Result<(), LlmError> {
    if values.len() != expected {
        return Err(error(
            op,
            layer,
            field,
            &format!("length {} must be {expected}", values.len()),
        ));
    }
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(error(op, layer, field, "values must be finite"))
    }
}

pub(crate) fn zero_vec(
    len: usize,
    op: &str,
    layer: &str,
    field: &str,
) -> Result<Vec<f32>, LlmError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| error(op, layer, field, "allocation failed"))?;
    values.resize(len, 0.0);
    Ok(values)
}

pub(crate) fn check_cancel_boundary(
    start: usize,
    len: usize,
    committed: usize,
    op: &str,
    layer: &str,
) -> Result<(), LlmError> {
    nonzero(len, op, layer, "query rows")?;
    let end = checked_add(start, len, op, layer, "query range")?;
    if end > committed {
        return Err(error(
            op,
            layer,
            "query range",
            &format!("{start}..{end} exceeds committed {committed}"),
        ));
    }
    Ok(())
}

/// Check the shared request token at a runtime boundary.
pub fn check_cancel(cancel: &RequestCancel) -> Result<(), LlmError> {
    if cancel.is_cancelled() {
        Err(LlmError::Cancelled)
    } else {
        Ok(())
    }
}

pub(crate) fn allocated_bytes(
    count: usize,
    size: usize,
    op: &str,
    layer: &str,
    field: &str,
) -> Result<u64, LlmError> {
    let count = u64::try_from(count).map_err(|_| error(op, layer, field, "size exceeds u64"))?;
    let size =
        u64::try_from(size).map_err(|_| error(op, layer, field, "element size exceeds u64"))?;
    count
        .checked_mul(size)
        .ok_or_else(|| error(op, layer, field, "byte count overflow"))
}

pub(crate) fn add_bytes(total: u64, value: u64, layer: &str, field: &str) -> Result<u64, LlmError> {
    total
        .checked_add(value)
        .ok_or_else(|| error("bytes", layer, field, "byte count overflow"))
}
