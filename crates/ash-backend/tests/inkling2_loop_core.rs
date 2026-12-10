//! Consumer-level proof of the synthetic Inkling-2-Mini loop core: the derived
//! 48-visit schedule, looped versus unrolled execution, an independent f64
//! transcription of the three-pass shared-weight algorithm, per-pass state
//! isolation, cache reset, named refusals and the text-only admission table.
//! No model file, device, tokenizer or network is touched.

#![cfg(feature = "ash-compute")]
// ponytail: the fixture generator widens 24 random bits to f32.
#![allow(clippy::cast_precision_loss)]
// A reset cache is bit-identical to a cold one; that equality is the claim.
#![allow(clippy::float_cmp)]

use honkbox_ash_backend::VkError;
use honkbox_ash_backend::inkling2::{
    CODA_START, CONTROLS, CORE_END, CORE_PASSES, CORE_START, ControlWeights, GLOBAL_LAYERS,
    LAYER_COUNT, LayerWeights, PRELUDE_END, Phase, Schedule, VisitState, WIDTH, admit,
    execute_looped, execute_looped_with, execute_unrolled, schedule,
};

/// Visits of the pinned recipe: prelude six, three passes of twelve, coda six.
const VISITS: usize = 48;
/// Layers 5 and 23 once, layers 11 and 17 in each of the three passes.
const GLOBAL_VISITS: usize = 8;
/// Scaled tolerance: `1e-4 * (1 + |reference|)`.
const TOL: f64 = 1e-4;
/// Shared core layers per pass.
const CORE: usize = CORE_END - CORE_START;
/// Index of the first coda visit.
const FIRST_CODA: usize = PRELUDE_END + CORE_PASSES * CORE;

/// Deterministic signed fixture values in `[-1, 1)` from `splitmix64`.
struct Stream(u64);

impl Stream {
    fn draw(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f32 / 8_388_608.0 - 1.0
    }

    fn vec(&mut self, len: usize) -> Vec<f32> {
        (0..len).map(|_| self.draw()).collect()
    }
}

fn scaled(stream: &mut Stream, len: usize, scale: f32) -> Vec<f32> {
    stream
        .vec(len)
        .into_iter()
        .map(|value| value * scale)
        .collect()
}

fn f64s(values: &[f32]) -> Vec<f64> {
    values.iter().map(|&value| f64::from(value)).collect()
}

/// Dense synthetic stack: one weight set per logical layer. The twelve core
/// layers are read three times; nothing is duplicated per pass.
fn fixture(seed: u64) -> (Schedule, Vec<LayerWeights>, ControlWeights, Vec<f32>) {
    let mut stream = Stream(seed);
    let weights = (0..LAYER_COUNT)
        .map(|_| LayerWeights {
            mat: scaled(&mut stream, WIDTH * WIDTH, 0.3),
            bias: scaled(&mut stream, WIDTH, 0.2),
            msg_query: scaled(&mut stream, WIDTH, 0.5),
        })
        .collect();
    let control = ControlWeights {
        query: (0..CONTROLS)
            .map(|_| scaled(&mut stream, WIDTH, 0.5))
            .collect(),
        gain: [0.4, 0.3, 0.6, 0.5],
        forget: [0.1, 0.2, 0.1, 0.3],
    };
    let input = scaled(&mut stream, WIDTH, 0.5);
    (
        schedule(LAYER_COUNT, &GLOBAL_LAYERS, CORE_PASSES).unwrap(),
        weights,
        control,
        input,
    )
}

struct Layer64 {
    mat: Vec<f64>,
    bias: Vec<f64>,
    msg_query: Vec<f64>,
}

struct Control64 {
    query: Vec<Vec<f64>>,
    gain: [f64; CONTROLS],
    forget: [f64; CONTROLS],
}

/// One `(key, convolution)` state pair in f64.
type State64 = (Vec<f64>, Vec<f64>);

fn reference_controls(bank_out: &[f64], control: &Control64) -> [f64; CONTROLS] {
    let mut out = [0.0_f64; CONTROLS];
    for index in 0..CONTROLS {
        let agreement: f64 = control.query[index]
            .iter()
            .zip(bank_out)
            .map(|(&a, &b)| a * b)
            .sum();
        let gate = 1.0 / (1.0 + (-agreement / 2.0).exp());
        out[index] = (gate * (control.gain[index] - control.forget[index])).clamp(0.0, 0.5);
    }
    out
}

/// Softmax mixture of the previous pass blocks and its output.
fn reference_message(bank: &[Vec<f64>], bank_out: &[f64], query: &[f64]) -> Vec<f64> {
    let entries: Vec<&[f64]> = bank
        .iter()
        .map(Vec::as_slice)
        .chain(std::iter::once(bank_out))
        .collect();
    let scores: Vec<f64> = entries
        .iter()
        .map(|entry| {
            let agreement: f64 = entry.iter().zip(query).map(|(&a, &b)| a * b).sum();
            (agreement / 2.0).exp()
        })
        .collect();
    let total: f64 = scores.iter().sum();
    let mut out = vec![0.0_f64; WIDTH];
    for (entry, &score) in entries.iter().zip(&scores) {
        for (target, &value) in out.iter_mut().zip(*entry) {
            *target += score / total * value;
        }
    }
    out
}

/// Independent f64 transcription of the pinned algorithm, written from the
/// recipe and not from the crate helpers: every pass restarts from the prelude
/// output, later passes gate on the previous pass and mix its block bank, the
/// first pass and the coda carry no message, and the controller signals of the
/// last pass stay latched for the coda. Returns traces, final slots and bank.
#[allow(clippy::too_many_lines)] // one traversal, kept in visit order
fn reference_run(
    input: &[f64],
    weights: &[LayerWeights],
    control: &ControlWeights,
    initial: &[State64],
    schedule: &Schedule,
) -> (Vec<Vec<f64>>, Vec<State64>, Vec<Vec<f64>>) {
    let layers: Vec<Layer64> = weights
        .iter()
        .map(|layer| Layer64 {
            mat: f64s(&layer.mat),
            bias: f64s(&layer.bias),
            msg_query: f64s(&layer.msg_query),
        })
        .collect();
    let gate = Control64 {
        query: control.query.iter().map(|query| f64s(query)).collect(),
        gain: control.gain.map(f64::from),
        forget: control.forget.map(f64::from),
    };
    let mut current = input.to_vec();
    let mut prelude = Vec::new();
    let mut bank: Vec<Vec<f64>> = Vec::new();
    let mut previous_bank: Vec<Vec<f64>> = Vec::new();
    let mut previous_output: Vec<f64> = Vec::new();
    let mut signals = [0.0_f64; CONTROLS];
    let mut traces = Vec::new();
    let mut slots = initial.to_vec();

    for visit in &schedule.visits {
        let layer = &layers[visit.layer];
        if visit.layer == PRELUDE_END - 1 {
            prelude.clone_from(&current);
        }
        if visit.pass.is_some() && visit.layer == CORE_START {
            current.clone_from(&prelude);
            bank.clear();
            if let Some(pass) = visit.pass
                && pass > 0
            {
                signals = reference_controls(&previous_output, &gate);
            }
        }
        if visit.pass.is_some() && visit.layer > CORE_START {
            bank.push(current.clone());
        }
        let message = match visit.pass {
            Some(pass) if pass > 0 => Some(reference_message(
                &previous_bank,
                &previous_output,
                &layer.msg_query,
            )),
            _ => None,
        };
        let mut out = vec![0.0_f64; WIDTH];
        let (key_state, conv_state) = &mut slots[visit.slot];
        for row in 0..WIDTH {
            let mixed = |column: usize| {
                current[column] + message.as_ref().map_or(0.0, |value| value[column])
            };
            let projected: f64 = (0..WIDTH)
                .map(|column| layer.mat[row * WIDTH + column] * mixed(column))
                .sum();
            let key = key_state[row] * (1.0 - signals[1]) + projected * signals[1];
            let value = conv_state[row] * (1.0 - signals[2]) + mixed(row) * signals[2];
            key_state[row] = key;
            conv_state[row] = value;
            out[row] = current[row] + projected * (1.0 + signals[0]) + key * signals[1]
                - value * signals[2]
                + layer.bias[row] * (1.0 + signals[3]);
        }
        current = out;
        traces.push(current.clone());
        if visit.pass.is_some() && visit.layer == CORE_END - 1 {
            previous_bank.clone_from(&bank);
            previous_output.clone_from(&current);
        }
    }
    (traces, slots, previous_bank)
}

fn zero_states() -> Vec<State64> {
    (0..VISITS)
        .map(|_| (vec![0.0; WIDTH], vec![0.0; WIDTH]))
        .collect()
}

fn states64(states: &[VisitState]) -> Vec<State64> {
    states
        .iter()
        .map(|state| (f64s(&state.kv), f64s(&state.conv)))
        .collect()
}

fn assert_close(label: &str, actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (index, (value, want)) in actual.iter().zip(expected).enumerate() {
        let error = (f64::from(*value) - want).abs();
        assert!(
            error <= TOL * (1.0 + want.abs()),
            "{label}[{index}]: {value} vs {want} (error {error})"
        );
    }
}

fn assert_traces(label: &str, traces: &[Vec<f32>], expected: &[Vec<f64>]) {
    assert_eq!(traces.len(), VISITS, "{label}: trace count");
    assert_eq!(expected.len(), VISITS, "{label}: reference count");
    for (index, (trace, want)) in traces.iter().zip(expected).enumerate() {
        assert_close(&format!("{label} trace {index}"), trace, want);
    }
}

fn assert_refused<T: std::fmt::Debug>(result: Result<T, VkError>, field: &str) {
    let error = result.unwrap_err().to_string();
    assert!(error.contains(field), "wanted {field}: {error}");
}

#[test]
fn inkling2_loop_core_schedule_is_the_pinned_three_pass_recipe() {
    let pinned = schedule(LAYER_COUNT, &GLOBAL_LAYERS, CORE_PASSES).unwrap();
    assert_eq!(pinned.visits.len(), VISITS);
    assert_eq!(pinned.global_visits, GLOBAL_VISITS);

    for (index, visit) in pinned.visits.iter().enumerate() {
        let (want_layer, want_pass) = match index {
            0..PRELUDE_END => (index, None),
            PRELUDE_END..FIRST_CODA => {
                let offset = index - PRELUDE_END;
                (CORE_START + offset % CORE, Some(offset / CORE))
            }
            _ => (CODA_START + index - FIRST_CODA, None),
        };
        assert_eq!(visit.layer, want_layer, "visit {index}");
        assert_eq!(
            visit.pass,
            want_pass.map(|pass| u8::try_from(pass).unwrap())
        );
        let want_phase = match want_pass {
            None if index < PRELUDE_END => Phase::Prelude,
            None => Phase::Coda,
            Some(pass) => Phase::Core(u8::try_from(pass).unwrap()),
        };
        assert_eq!(visit.phase, want_phase, "visit {index}");
        assert_eq!(visit.global, GLOBAL_LAYERS.contains(&visit.layer));
    }
    // Layers 5 and 23 once; layers 11 and 17 in every pass.
    let global_layers: Vec<usize> = pinned
        .visits
        .iter()
        .filter(|visit| visit.global)
        .map(|visit| visit.layer)
        .collect();
    assert_eq!(global_layers, [5, 11, 17, 11, 17, 11, 17, 23]);
    // Every visit owns one distinct state slot.
    let mut slots: Vec<usize> = pinned.visits.iter().map(|visit| visit.slot).collect();
    slots.sort_unstable();
    assert_eq!(slots, (0..VISITS).collect::<Vec<_>>());
    // Pass 0 reuses the physical layer slots; passes 1 and 2 get their own.
    assert!(
        pinned.visits[PRELUDE_END..FIRST_CODA]
            .iter()
            .all(|visit| visit.slot >= CORE_START)
    );

    assert_refused(schedule(22, &GLOBAL_LAYERS, CORE_PASSES), "layer_count 22");
    assert_refused(
        schedule(LAYER_COUNT, &[5, 11, 17], CORE_PASSES),
        "global_layers length 3 must be 4",
    );
    assert_refused(
        schedule(LAYER_COUNT, &[5, 11, 16, 23], CORE_PASSES),
        "global_layers[2] 16 must be 17",
    );
    assert_refused(
        schedule(LAYER_COUNT, &GLOBAL_LAYERS, 2),
        "passes 2 must be 3",
    );
}

#[test]
fn inkling2_loop_core_looped_equals_unrolled_and_the_independent_reference() {
    let (schedule, weights, control, input) = fixture(7);
    let looped = execute_looped(&input, &weights, &control, &schedule).unwrap();
    let unrolled = execute_unrolled(&input, &weights, &control, &schedule).unwrap();
    assert_eq!(looped, unrolled);
    assert_eq!(looped.traces.len(), VISITS);
    assert_eq!(looped.slots.len(), VISITS);
    assert_eq!(looped.bank.len(), CORE_END - CORE_START - 1);

    let (traces, slots, bank) =
        reference_run(&f64s(&input), &weights, &control, &zero_states(), &schedule);
    assert_traces("cold", &looped.traces, &traces);
    assert_close("cold output", &looped.output, &traces[VISITS - 1]);
    for (index, (state, (key, conv))) in looped.slots.iter().zip(&slots).enumerate() {
        assert_close(&format!("cold slot {index} key"), &state.kv, key);
        assert_close(&format!("cold slot {index} conv"), &state.conv, conv);
    }
    for (index, (block, want)) in looped.bank.iter().zip(&bank).enumerate() {
        assert_close(&format!("cold bank {index}"), block, want);
    }

    // Shared weights: one core layer edit moves that layer in all three passes
    // and nothing before its first visit.
    let edited_layer = CORE_START + 3;
    let first_edit = PRELUDE_END + edited_layer - CORE_START;
    let mut edited = weights.clone();
    edited[edited_layer].bias[1] += 0.75;
    let run = execute_looped(&input, &edited, &control, &schedule).unwrap();
    assert_eq!(&run.traces[..first_edit], &looped.traces[..first_edit]);
    for pass in 0..CORE_PASSES {
        let index = first_edit + pass * CORE;
        assert_ne!(run.traces[index], looped.traces[index], "pass {pass}");
    }
    assert_traces(
        "core edit",
        &run.traces,
        &reference_run(&f64s(&input), &edited, &control, &zero_states(), &schedule).0,
    );

    // A coda edit leaves the whole prelude and every core pass untouched.
    let mut coda = weights.clone();
    coda[CODA_START + 2].bias[0] += 0.5;
    let run = execute_looped(&input, &coda, &control, &schedule).unwrap();
    let coda_start = FIRST_CODA + 2;
    assert_eq!(&run.traces[..coda_start], &looped.traces[..coda_start]);
    assert_ne!(run.traces[coda_start], looped.traces[coda_start]);
}

#[test]
fn inkling2_loop_core_pass_state_is_isolated_and_reset_is_exact() {
    let (schedule, weights, control, input) = fixture(11);
    let cold = execute_looped(&input, &weights, &control, &schedule).unwrap();

    // A warm cache: the slots a finished traversal left behind change the
    // next one, and the reference follows from the same states.
    let warm = execute_looped_with(&input, &weights, &control, &schedule, &cold.slots).unwrap();
    assert_ne!(warm.output, cold.output);
    assert_traces(
        "warm",
        &warm.traces,
        &reference_run(
            &f64s(&input),
            &weights,
            &control,
            &states64(&cold.slots),
            &schedule,
        )
        .0,
    );

    // Seeding only pass-2 core slots leaves every earlier visit bit-identical.
    let first_pass_two = PRELUDE_END + 2 * CORE;
    let mut seeded = vec![VisitState::zero(WIDTH); VISITS];
    for visit in schedule.visits.iter().filter(|visit| visit.pass == Some(2)) {
        seeded[visit.slot] = VisitState {
            kv: vec![0.3, -0.2, 0.1, 0.4],
            conv: vec![-0.1, 0.25, 0.05, -0.3],
        };
    }
    let mut run = execute_looped_with(&input, &weights, &control, &schedule, &seeded).unwrap();
    assert_eq!(
        &run.traces[..first_pass_two],
        &cold.traces[..first_pass_two]
    );
    assert_ne!(run.traces[first_pass_two], cold.traces[first_pass_two]);
    assert_traces(
        "seeded",
        &run.traces,
        &reference_run(
            &f64s(&input),
            &weights,
            &control,
            &states64(&seeded),
            &schedule,
        )
        .0,
    );

    // A cache reset restores the cold traversal exactly.
    for state in &mut run.slots {
        state.reset();
    }
    assert!(
        run.slots
            .iter()
            .all(|state| state.kv.iter().all(|&value| value == 0.0))
    );
    let reset = execute_looped_with(&input, &weights, &control, &schedule, &run.slots).unwrap();
    assert_eq!(reset, cold);
}

#[test]
fn inkling2_loop_core_refusals_are_named() {
    let (schedule, weights, control, input) = fixture(13);
    assert_refused(
        execute_looped(&[0.1, 0.2, 0.3], &weights, &control, &schedule),
        "input width 3 must be 4",
    );
    assert_refused(
        execute_looped(&input, &weights[..LAYER_COUNT - 1], &control, &schedule),
        "weights length 23 must be 24",
    );
    let mut short_query = control.clone();
    short_query.query.pop();
    assert_refused(
        execute_looped(&input, &weights, &short_query, &schedule),
        "control query count 3 must be 4",
    );
    let mut clipped = weights.clone();
    clipped[4].bias.pop();
    assert_refused(
        execute_looped(&input, &clipped, &control, &schedule),
        "weights[4] has invalid shape",
    );
    let mut narrow = control.clone();
    narrow.query[2].pop();
    assert_refused(
        execute_looped(&input, &weights, &narrow, &schedule),
        "control query[2] length 3 must be 4",
    );
    assert_refused(
        execute_looped_with(
            &input,
            &weights,
            &control,
            &schedule,
            &vec![VisitState::zero(WIDTH); VISITS - 1],
        ),
        "slot count 47 must be 48",
    );
    let mut malformed = vec![VisitState::zero(WIDTH); VISITS];
    malformed[7].kv = vec![0.0; WIDTH - 1];
    assert_refused(
        execute_looped_with(&input, &weights, &control, &schedule, &malformed),
        "slot[7] has invalid shape",
    );
}

#[test]
fn inkling2_loop_core_admits_only_the_text_mini_identity() {
    admit("text", "mini").unwrap();
    admit("text", "").unwrap();
    for (modality, variant, field) in [
        ("image", "mini", "image is unsupported (text only)"),
        ("audio", "", "audio is unsupported (text only)"),
        ("text", "audio", "audio is unsupported (text only)"),
        ("text", "dspark", "DSpark"),
        ("text", "uncensored", "uncensored adapters"),
        ("text", "large", "larger variant \"large\" is unsupported"),
        ("text", "unknown", "Mini text only"),
    ] {
        assert_refused(admit(modality, variant), field);
    }
}
