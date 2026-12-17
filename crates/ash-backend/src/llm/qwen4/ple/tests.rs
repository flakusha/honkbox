use super::*;
use crate::checkpoint::fixture::{Scratch, kv_str, tensor, write_gguf};

/// `IQ4_NL` table as published in the ggml reference (`kvalues_iq4nl`).
const TABLE: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Deterministic LCG values in `[-0.5, 0.5]`.
fn values(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(17);
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32 / 16_777_215.0 - 0.5) * 0.5
        })
        .collect()
}

fn approx(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tolerance,
            "index {index}: {a} vs {e} (tolerance {tolerance})"
        );
    }
}

fn hash_geometry() -> PleGeometry {
    PleGeometry {
        ngram_size: 3,
        heads_per_ngram: 2,
        conv_kernel: 4,
        head_dim: 32,
        layer_multipliers: vec![1, 2, 4],
        head_offsets: vec![0, 100, 200, 300],
        head_vocab_sizes: vec![10, 10, 10, 10],
        eos_token: 0,
    }
}

#[test]
fn qwen4_ple_hash_matches_hand_computed_indices() {
    // mixed(gram n) = t0*m0 ^ ... ^ t(n-1)*m(n-1) (wrapping u64),
    // row = mixed % vocab[h] + offset[h]; EOS resets older positions.
    let indices = row_indices(&[1, 2, 0, 3], &hash_geometry()).expect("indices");
    // Heads 0/1 are the two gram-2 heads (offsets 0/100), heads 2/3 the
    // gram-3 heads (offsets 200/300).
    assert_eq!(
        indices,
        vec![
            // token 1: gram2 1^0 = 1; gram3 1^0^0 = 1
            1, 101, 201, 301, //
            // token 2 after [1]: gram2 2^2 = 0; gram3 2^2^0 = 0
            0, 100, 200, 300, //
            // token 0 (EOS) after [1,2]: gram2 0^4 = 4; gram3 0^4^4 = 0
            4, 104, 200, 300, //
            // token 3 after [1,2,0]: EOS cuts -> gram2 3^0 = 3; gram3 3^0^0 = 3
            3, 103, 203, 303,
        ]
    );
    // The full 16-head layout: two grams of eight heads each. All heads of a
    // gram share the mixed hash, so rows repeat shifted by each head offset.
    let mut wide = hash_geometry();
    wide.heads_per_ngram = 8;
    wide.head_offsets = (0..16).map(|head| head as u32).collect();
    wide.head_vocab_sizes = vec![10; 16];
    assert_eq!(wide.heads(), 16);
    let wide_rows = row_indices(&[1, 2, 3], &wide).expect("wide");
    assert_eq!(wide_rows.len(), 3 * 16);
    // token 3 after [1, 2]: gram2 3^4 = 7, gram3 7^4 = 3.
    assert_eq!(wide_rows[32..40], [7, 8, 9, 10, 11, 12, 13, 14]);
    assert_eq!(wide_rows[40..48], [11, 12, 13, 14, 15, 16, 17, 18]);
    // A two-gram window has one head per gram level.
    let mut short = hash_geometry();
    short.ngram_size = 2;
    short.layer_multipliers.truncate(2);
    assert_eq!(short.heads(), 2);
    assert_eq!(row_indices(&[1], &short).expect("short"), vec![1, 101]);
}

/// Fixture `IQ4_NL` row: scale 0.5 and row-dependent nibbles.
fn table_row(row: u64) -> Vec<u8> {
    let mut bytes = vec![0_u8; 18];
    bytes[..2].copy_from_slice(&0x3800_u16.to_le_bytes());
    for (index, byte) in bytes[2..].iter_mut().enumerate() {
        let low = (row as usize + index) % 16;
        let high = (row as usize + 2 * index) % 16;
        *byte = low as u8 | ((high as u8) << 4);
    }
    bytes
}

fn expected_row(row: u64) -> Vec<f32> {
    let mut values = vec![0.0; 32];
    for index in 0..16 {
        values[index] = f32::from(TABLE[(row as usize + index) % 16]) * 0.5;
        values[index + 16] = f32::from(TABLE[(row as usize + 2 * index) % 16]) * 0.5;
    }
    values
}

fn table_geometry() -> PleGeometry {
    PleGeometry {
        ngram_size: 2,
        heads_per_ngram: 2,
        conv_kernel: 4,
        head_dim: 32,
        layer_multipliers: vec![1, 2],
        head_offsets: vec![0, 10],
        head_vocab_sizes: vec![50, 50],
        eos_token: 0,
    }
}

#[test]
fn qwen4_ple_table_gathers_sparse_iq4_nl_rows() {
    let scratch = Scratch::new("qwen4-ple-table");
    let rows = 64_u64;
    let payload: Vec<u8> = (0..rows).flat_map(table_row).collect();
    write_gguf(
        &scratch.path,
        &[kv_str("general.architecture", "test")],
        &[tensor("per_layer_token_embd", &[32, rows], 20, payload)],
    );
    let map = GgufMap::read(&scratch.path).expect("map");
    let table = PleTable::open(
        &scratch.path,
        &map,
        "per_layer_token_embd",
        table_geometry(),
        64,
    )
    .expect("table");
    let mut staging = [0_u8; 2 * 18];
    let mut out = [0.0_f32; 2 * 32];
    // token 5, no predecessor: gram2 mixed = 5 -> rows 5 and 15.
    table
        .gather(&[5, 15], &mut staging, &mut out)
        .expect("gather");
    let mut expected = expected_row(5);
    expected.extend(expected_row(15));
    assert_eq!(out.as_slice(), expected.as_slice());
    // Staging must hold exactly one row per index.
    assert!(
        table
            .gather(&[5, 15], &mut staging[..18], &mut out)
            .is_err()
    );
    // Rows must cover every head range.
    let mut beyond = table_geometry();
    beyond.head_offsets[1] = 60;
    assert!(PleTable::open(&scratch.path, &map, "per_layer_token_embd", beyond, 64).is_err());
    // A row width that is not a multiple of the dtype block is refused.
    let other = Scratch::new("qwen4-ple-iq4_xs");
    write_gguf(
        &other.path,
        &[kv_str("general.architecture", "test")],
        &[tensor(
            "per_layer_token_embd",
            &[32, 64],
            23,
            vec![0_u8; 64 * 136],
        )],
    );
    let map = GgufMap::read(&other.path).expect("map");
    let error = PleTable::open(
        &other.path,
        &map,
        "per_layer_token_embd",
        table_geometry(),
        64,
    )
    .expect_err("IQ4_XS table must be refused for a 32-wide head");
    assert!(
        error
            .to_string()
            .contains("not a multiple of the dtype block"),
        "{error}"
    );
}

#[test]
fn qwen4_ple_conv_is_causal_dilated_and_stateful() {
    let channels = 2;
    let kernel = 4;
    let dilation = 3;
    let weights = values(channels * kernel, 7);
    let input: Vec<f32> = (0..14 * channels).map(|i| i as f32 * 0.25 - 1.0).collect();
    let mut history = Vec::new();
    let mut chunked = vec![0.0; 11 * channels];
    conv_silu(
        &input[..11 * channels],
        &weights,
        channels,
        kernel,
        dilation,
        &mut history,
        &mut chunked,
    )
    .expect("first chunk");
    let mut tail = vec![0.0; 3 * channels];
    conv_silu(
        &input[11 * channels..],
        &weights,
        channels,
        kernel,
        dilation,
        &mut history,
        &mut tail,
    )
    .expect("second chunk");
    chunked.extend_from_slice(&tail);
    // Independent scalar reference over the whole sequence.
    let tokens = input.len() / channels;
    let mut expected = vec![0.0; input.len()];
    for t in 0..tokens {
        for c in 0..channels {
            let mut sum = 0.0;
            for k in 0..kernel {
                let index = t.cast_signed() - ((kernel - 1 - k) * dilation).cast_signed();
                if index >= 0 {
                    sum += weights[c * kernel + k] * input[index as usize * channels + c];
                }
            }
            expected[t * channels + c] = sum / (1.0 + (-sum).exp());
        }
    }
    approx(&chunked, &expected, 1e-6);
}
