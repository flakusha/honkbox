//! Looped versus unrolled Inkling-2-Mini core parity over synthetic f32 state.
//!
//! Weights are shared by logical layer (12 core layers reused across three
//! passes); KV/conv state is isolated by physical visit slot. No checkpoint,
//! device, tokenizer or MoE is involved.

use super::spec::{
    CODA_START, CORE_END, CORE_PASSES, CORE_START, LAYER_COUNT, PRELUDE_END, Phase, Schedule, Visit,
};
use crate::VkError;

/// Synthetic hidden width used by every fixture.
pub const WIDTH: usize = 4;
/// Q/K/V/FFN low-rank controller signals.
pub const CONTROLS: usize = 4;

/// Weights indexed by logical layer; the same core weights serve each pass.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerWeights {
    /// Row-major `[WIDTH, WIDTH]`.
    pub mat: Vec<f32>,
    /// `[WIDTH]` bias.
    pub bias: Vec<f32>,
    /// `[WIDTH]` previous-pass message query.
    pub msg_query: Vec<f32>,
}

/// Four down/gain/forget controllers over the previous pass bank/output.
#[derive(Debug, Clone, PartialEq)]
pub struct ControlWeights {
    /// `[CONTROLS, WIDTH]`.
    pub query: Vec<Vec<f32>>,
    pub gain: [f32; CONTROLS],
    pub forget: [f32; CONTROLS],
}

/// Per-visit KV and convolution state.
#[derive(Debug, Clone, PartialEq)]
pub struct VisitState {
    pub kv: Vec<f32>,
    pub conv: Vec<f32>,
}

impl VisitState {
    /// Allocate a zeroed state slot.
    pub fn zero(width: usize) -> Self {
        Self {
            kv: vec![0.0; width],
            conv: vec![0.0; width],
        }
    }

    /// Clear only this slot, as a cache reset would.
    pub fn reset(&mut self) {
        self.kv.fill(0.0);
        self.conv.fill(0.0);
    }
}

/// Output and bookkeeping from one traversal.
#[derive(Debug, Clone, PartialEq)]
pub struct Execution {
    pub output: Vec<f32>,
    /// Output after each visit, in schedule order.
    pub traces: Vec<Vec<f32>>,
    pub slots: Vec<VisitState>,
    /// Bank of the last completed core pass.
    pub bank: Vec<Vec<f32>>,
}

struct Context {
    current: Vec<f32>,
    prelude: Vec<f32>,
    bank: Vec<Vec<f32>>,
    prev_bank: Vec<Vec<f32>>,
    prev_out: Vec<f32>,
    ctl: [f32; CONTROLS],
    traces: Vec<Vec<f32>>,
}

impl Context {
    fn new(input: &[f32]) -> Self {
        Self {
            current: input.to_vec(),
            prelude: Vec::new(),
            bank: Vec::new(),
            prev_bank: Vec::new(),
            prev_out: Vec::new(),
            ctl: [0.0; CONTROLS],
            traces: Vec::new(),
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[allow(clippy::cast_precision_loss)] // WIDTH=4 is exactly representable in f32
fn controls(bank_out: &[f32], weights: &ControlWeights) -> [f32; CONTROLS] {
    let mut out = [0.0_f32; CONTROLS];
    for (index, signal) in out.iter_mut().enumerate() {
        let gate = sigmoid(dot(&weights.query[index], bank_out) / (WIDTH as f32).sqrt());
        *signal = (gate * weights.gain[index] - gate * weights.forget[index]).clamp(0.0, 0.5);
    }
    out
}

/// Softmax-weighted mix of previous-pass blocks and previous-pass output.
#[allow(clippy::cast_precision_loss)] // WIDTH=4 is exactly representable in f32
fn message(bank: &[Vec<f32>], bank_out: &[f32], query: &[f32]) -> Vec<f32> {
    let entries: Vec<&[f32]> = bank
        .iter()
        .map(Vec::as_slice)
        .chain(std::iter::once(bank_out))
        .collect();
    let scores: Vec<f32> = entries
        .iter()
        .map(|entry| (dot(query, entry) / (WIDTH as f32).sqrt()).exp())
        .collect();
    let total: f32 = scores.iter().sum();
    let mut out = vec![0.0_f32; WIDTH];
    for (entry, &score) in entries.iter().zip(&scores) {
        let weight = score / total;
        for (target, &value) in out.iter_mut().zip(*entry) {
            *target += weight * value;
        }
    }
    out
}

fn step(
    input: &[f32],
    weights: &LayerWeights,
    state: &mut VisitState,
    msg: Option<&[f32]>,
    ctl: [f32; CONTROLS],
) -> Vec<f32> {
    let mut out = vec![0.0_f32; WIDTH];
    for row in 0..WIDTH {
        let mixed = |column: usize| input[column] + msg.map_or(0.0, |value| value[column]);
        let projected: f32 = weights.mat[row * WIDTH..(row + 1) * WIDTH]
            .iter()
            .enumerate()
            .map(|(column, &coefficient)| coefficient * mixed(column))
            .sum();
        let k = state.kv[row] * (1.0 - ctl[1]) + projected * ctl[1];
        let v = state.conv[row] * (1.0 - ctl[2]) + mixed(row) * ctl[2];
        state.kv[row] = k;
        state.conv[row] = v;
        out[row] = input[row] + projected * (1.0 + ctl[0]) + k * ctl[1] - v * ctl[2]
            + weights.bias[row] * (1.0 + ctl[3]);
    }
    out
}

fn validate(
    input: &[f32],
    weights: &[LayerWeights],
    control: &ControlWeights,
    slots: &[VisitState],
) -> Result<(), VkError> {
    if input.len() != WIDTH {
        return Err(VkError::Device(format!(
            "inkling2 loop: input width {} must be {WIDTH}",
            input.len()
        )));
    }
    if weights.len() != LAYER_COUNT {
        return Err(VkError::Device(format!(
            "inkling2 loop: weights length {} must be {LAYER_COUNT}",
            weights.len()
        )));
    }
    if control.query.len() != CONTROLS {
        return Err(VkError::Device(format!(
            "inkling2 loop: control query count {} must be {CONTROLS}",
            control.query.len()
        )));
    }
    for (layer, weights) in weights.iter().enumerate() {
        if weights.mat.len() != WIDTH * WIDTH
            || weights.bias.len() != WIDTH
            || weights.msg_query.len() != WIDTH
        {
            return Err(VkError::Device(format!(
                "inkling2 loop: weights[{layer}] has invalid shape"
            )));
        }
    }
    for (index, query) in control.query.iter().enumerate() {
        if query.len() != WIDTH {
            return Err(VkError::Device(format!(
                "inkling2 loop: control query[{index}] length {} must be {WIDTH}",
                query.len()
            )));
        }
    }
    for (index, state) in slots.iter().enumerate() {
        if state.kv.len() != WIDTH || state.conv.len() != WIDTH {
            return Err(VkError::Device(format!(
                "inkling2 loop: slot[{index}] has invalid shape"
            )));
        }
    }
    Ok(())
}

fn apply(
    visit: Visit,
    ctx: &mut Context,
    slots: &mut [VisitState],
    weights: &[LayerWeights],
    control: &ControlWeights,
) -> Result<(), VkError> {
    let state = slots.get_mut(visit.slot).ok_or_else(|| {
        VkError::Device(format!("inkling2 loop: slot {} out of range", visit.slot))
    })?;
    if visit.layer == PRELUDE_END - 1 {
        ctx.prelude = ctx.current.clone();
    }
    if visit.phase == Phase::Core(0) && visit.layer == CORE_START {
        ctx.current = ctx.prelude.clone();
        ctx.bank.clear();
    } else if matches!(visit.phase, Phase::Core(pass) if pass > 0) && visit.layer == CORE_START {
        ctx.current = ctx.prelude.clone();
        ctx.bank.clear();
        ctx.ctl = controls(&ctx.prev_out, control);
    }
    if visit.pass.is_some() && visit.layer > CORE_START {
        ctx.bank.push(ctx.current.clone());
    }
    let msg = match visit.pass {
        Some(pass) if pass > 0 => Some(message(
            &ctx.prev_bank,
            &ctx.prev_out,
            &weights[visit.layer].msg_query,
        )),
        _ => None,
    };
    ctx.current = step(
        &ctx.current,
        &weights[visit.layer],
        state,
        msg.as_deref(),
        ctx.ctl,
    );
    ctx.traces.push(ctx.current.clone());
    if visit.pass.is_some() && visit.layer == CORE_END - 1 {
        ctx.prev_bank = ctx.bank.clone();
        ctx.prev_out = ctx.current.clone();
    }
    Ok(())
}

#[allow(clippy::cast_possible_truncation)] // pass < CORE_PASSES (3), fits in u8
fn execute(
    input: &[f32],
    weights: &[LayerWeights],
    control: &ControlWeights,
    schedule: &Schedule,
    initial: Option<&[VisitState]>,
    looped: bool,
) -> Result<Execution, VkError> {
    let mut slots = match initial {
        Some(seed) => {
            if seed.len() != schedule.visits.len() {
                return Err(VkError::Device(format!(
                    "inkling2 loop: slot count {} must be {}",
                    seed.len(),
                    schedule.visits.len()
                )));
            }
            seed.to_vec()
        }
        None => vec![VisitState::zero(WIDTH); schedule.visits.len()],
    };
    validate(input, weights, control, &slots)?;
    let mut ctx = Context::new(input);
    if looped {
        for &visit in &schedule.visits {
            apply(visit, &mut ctx, &mut slots, weights, control)?;
        }
    } else {
        for layer in 0..PRELUDE_END {
            apply(
                Visit {
                    layer,
                    pass: None,
                    phase: Phase::Prelude,
                    global: false,
                    slot: layer,
                },
                &mut ctx,
                &mut slots,
                weights,
                control,
            )?;
        }
        for pass in 0..CORE_PASSES {
            for layer in CORE_START..CORE_END {
                let slot = if pass == 0 {
                    layer
                } else {
                    LAYER_COUNT + (pass - 1) * (CORE_END - CORE_START) + (layer - CORE_START)
                };
                apply(
                    Visit {
                        layer,
                        pass: Some(pass as u8),
                        phase: Phase::Core(pass as u8),
                        global: false,
                        slot,
                    },
                    &mut ctx,
                    &mut slots,
                    weights,
                    control,
                )?;
            }
        }
        for layer in CODA_START..LAYER_COUNT {
            apply(
                Visit {
                    layer,
                    pass: None,
                    phase: Phase::Coda,
                    global: false,
                    slot: layer,
                },
                &mut ctx,
                &mut slots,
                weights,
                control,
            )?;
        }
    }
    Ok(Execution {
        output: ctx.current,
        traces: ctx.traces,
        slots,
        bank: ctx.prev_bank,
    })
}

/// Execute through the derived schedule with caller-seeded per-visit state.
pub fn execute_looped_with(
    input: &[f32],
    weights: &[LayerWeights],
    control: &ControlWeights,
    schedule: &Schedule,
    slots: &[VisitState],
) -> Result<Execution, VkError> {
    execute(input, weights, control, schedule, Some(slots), true)
}

/// Execute the same shared weights with fresh state.
pub fn execute_looped(
    input: &[f32],
    weights: &[LayerWeights],
    control: &ControlWeights,
    schedule: &Schedule,
) -> Result<Execution, VkError> {
    execute(input, weights, control, schedule, None, true)
}

/// Independent unrolled oracle: explicit prelude / three passes / coda loops.
pub fn execute_unrolled(
    input: &[f32],
    weights: &[LayerWeights],
    control: &ControlWeights,
    schedule: &Schedule,
) -> Result<Execution, VkError> {
    execute(input, weights, control, schedule, None, false)
}

#[cfg(test)]
#[path = "loop_core/tests.rs"]
mod tests;
