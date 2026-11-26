use super::*;

const W: usize = 4;
const HEADS: usize = 2;
const HEAD_DIM: usize = 2;
const FFN: usize = 4;
const TOKENS: usize = 2;

fn spec() -> FlowDitSpec {
    FlowDitSpec {
        width: W,
        heads: HEADS,
        head_dim: HEAD_DIM,
        ffn_width: FFN,
        patch_volume: 2,
        latent_channels: 1,
        axes: PositionAxes::Image {
            height: 1,
            width: 2,
        },
    }
}

fn modulations() -> Vec<f32> {
    vec![
        0.1, -0.1, 0.05, -0.05, // attn_shift
        0.2, 0.0, -0.1, 0.1, // attn_scale
        0.5, 0.5, 0.5, 0.5, // attn_gate
        0.0, 0.0, 0.0, 0.0, // ffn_shift
        0.0, 0.0, 0.0, 0.0, // ffn_scale
        0.5, 0.5, 0.5, 0.5, // ffn_gate
    ]
}

fn weights() -> DitBlockWeights {
    let mut ada = vec![0.0; 6 * W * W];
    ada[0..6 * W].copy_from_slice(&modulations());
    DitBlockWeights {
        ada,
        qkv: (0..W)
            .flat_map(|row| (0..3 * W).map(move |col| ((row + 1) * (col % 3 + 1)) as f32 * 0.25))
            .collect(),
        qk_gain: vec![1.0, 1.0],
        out: (0..W)
            .flat_map(|row| (0..W).map(move |col| ((row + col) % 3 + 1) as f32 * 0.1))
            .collect(),
        ffn: (0..W)
            .flat_map(|row| (0..2 * FFN).map(move |col| ((row + col) % 3 + 1) as f32 * 0.2))
            .collect(),
        ffn_down: (0..FFN)
            .flat_map(|row| (0..W).map(move |col| ((row + col) % 3 + 1) as f32 * 0.3))
            .collect(),
    }
}

fn input() -> Vec<f32> {
    vec![1.0, -2.0, 0.5, 3.0, 0.0, 1.5, -1.0, 2.0]
}

fn positions() -> Vec<[f32; 3]> {
    vec![[0.0, 0.0, 0.0], [1.0, 2.0, 0.0]]
}

fn causal_mask() -> Vec<f32> {
    vec![0.0, -1e9, 0.0, 0.0]
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (got - want).abs() <= 1e-4,
            "element {index}: {got} != {want}"
        );
    }
}

#[test]
fn flow_dit_substrate_patch_flatten_2d_and_3d() {
    let latent: Vec<f32> = (1..=16).map(|value| value as f32).collect();
    let flat = patch_flatten(&latent, 2, &[2, 4], &[1, 2]).unwrap();
    assert_eq!(
        flat,
        vec![
            1.0, 2.0, 9.0, 10.0, 3.0, 4.0, 11.0, 12.0, 5.0, 6.0, 13.0, 14.0, 7.0, 8.0, 15.0, 16.0
        ]
    );

    let video: Vec<f32> = (1..=8).map(|value| value as f32).collect();
    let flat = patch_flatten(&video, 1, &[2, 2, 2], &[2, 1, 1]).unwrap();
    assert_eq!(flat, vec![1.0, 5.0, 2.0, 6.0, 3.0, 7.0, 4.0, 8.0]);

    let short = patch_flatten(&latent[..15], 2, &[2, 4], &[1, 2])
        .unwrap_err()
        .to_string();
    assert!(short.contains("latent"), "{short}");
    let bad = patch_flatten(&latent, 2, &[3, 4], &[2, 2])
        .unwrap_err()
        .to_string();
    assert!(bad.contains("spatial"), "{bad}");
}

#[test]
fn flow_dit_substrate_patch_embed_numeric() {
    let tokens = [1.0, 2.0, 3.0, 4.0];
    let weight = [1.0, 0.0, 2.0, -1.0, 0.0, 1.0, -1.0, 3.0];
    let bias = [0.5, -0.5, 1.0, 0.0];
    let actual = patch_embed(&tokens, &weight, &bias, &spec()).unwrap();
    assert_eq!(actual, vec![1.5, 1.5, 1.0, 5.0, 3.5, 3.5, 3.0, 9.0]);
}

#[test]
fn flow_dit_substrate_dit_block_two_token_numeric() {
    let actual = dit_block(
        &input(),
        &[1.0, 0.0, 0.0, 0.0],
        &positions(),
        &spec(),
        &weights(),
        Some(&causal_mask()),
    )
    .unwrap();
    assert_close(
        &actual,
        &[
            3.235_337, 0.642_991, 3.050_372, 5.235_337, 2.686_627, 4.770_841, 2.617_105, 4.686_627,
        ],
    );
}

#[test]
fn flow_dit_substrate_dit_block_identity_controls() {
    let mut weights = weights();
    weights.ada.fill(0.0);
    weights.out.fill(0.0);
    weights.ffn_down.fill(0.0);
    let actual = dit_block(
        &input(),
        &[1.0, 2.0, 3.0, 4.0],
        &positions(),
        &spec(),
        &weights,
        None,
    )
    .unwrap();
    assert_eq!(actual, input());
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one sequential reference computation in a deterministic test"
)]
fn flow_dit_substrate_dit_block_zero_position_equals_no_rope() {
    let weights = weights();
    let cond = [1.0, 0.0, 0.0, 0.0];
    let zero = [[0.0; 3]; TOKENS];
    let actual = dit_block(&input(), &cond, &zero, &spec(), &weights, None).unwrap();

    let mut ada6 = vec![0.0; 6 * W];
    matmul_rows(&cond, &weights.ada, &mut ada6, 1, W, 6 * W).unwrap();
    let rows = TOKENS * W;
    let mut norm = vec![0.0; rows];
    rms_norm_rows(&input(), &mut norm, TOKENS, W, RMS_EPS).unwrap();
    let mut modulated = vec![0.0; rows];
    modulation(
        &norm,
        &ada6[..W],
        &ada6[W..2 * W],
        &mut modulated,
        TOKENS,
        W,
    )
    .unwrap();
    let mut qkv = vec![0.0; TOKENS * 3 * W];
    matmul_rows(&modulated, &weights.qkv, &mut qkv, TOKENS, W, 3 * W).unwrap();
    let per = TOKENS * W;
    let (q, rest) = qkv.split_at(per);
    let (k, v) = rest.split_at(per);
    let mut q_norm = vec![0.0; per];
    let mut k_norm = vec![0.0; per];
    qk_norm(
        q,
        &mut q_norm,
        TOKENS,
        HEADS,
        HEAD_DIM,
        &weights.qk_gain,
        RMS_EPS,
    )
    .unwrap();
    qk_norm(
        k,
        &mut k_norm,
        TOKENS,
        HEADS,
        HEAD_DIM,
        &weights.qk_gain,
        RMS_EPS,
    )
    .unwrap();
    let mut attended = vec![0.0; rows];
    attention_rows(
        &q_norm,
        &k_norm,
        v,
        None,
        &mut attended,
        TOKENS,
        HEADS,
        HEAD_DIM,
    )
    .unwrap();
    let mut projected = vec![0.0; rows];
    matmul_rows(&attended, &weights.out, &mut projected, TOKENS, W, W).unwrap();
    let mut after_attn = vec![0.0; rows];
    gate_residual(
        &projected,
        &input(),
        &ada6[2 * W..3 * W],
        &mut after_attn,
        TOKENS,
        W,
    )
    .unwrap();
    let mut ffn_norm = vec![0.0; rows];
    rms_norm_rows(&after_attn, &mut ffn_norm, TOKENS, W, RMS_EPS).unwrap();
    let mut ffn_in = vec![0.0; rows];
    modulation(
        &ffn_norm,
        &ada6[3 * W..4 * W],
        &ada6[4 * W..5 * W],
        &mut ffn_in,
        TOKENS,
        W,
    )
    .unwrap();
    let mut ffn_proj = vec![0.0; TOKENS * 2 * FFN];
    matmul_rows(&ffn_in, &weights.ffn, &mut ffn_proj, TOKENS, W, 2 * FFN).unwrap();
    let mut activated = vec![0.0; TOKENS * FFN];
    for token in 0..TOKENS {
        let start = token * 2 * FFN;
        let (gate, up) = ffn_proj[start..start + 2 * FFN].split_at(FFN);
        swiglu(gate, up, &mut activated[token * FFN..(token + 1) * FFN]).unwrap();
    }
    let mut down = vec![0.0; rows];
    matmul_rows(&activated, &weights.ffn_down, &mut down, TOKENS, FFN, W).unwrap();
    let mut expected = vec![0.0; rows];
    gate_residual(
        &down,
        &after_attn,
        &ada6[5 * W..6 * W],
        &mut expected,
        TOKENS,
        W,
    )
    .unwrap();

    assert_eq!(actual, expected);
}

#[test]
fn flow_dit_substrate_patch_size_one_round_trips_tokens() {
    let latent = [0.25_f32, -0.5];
    let flat = patch_flatten(&latent, 1, &[1, 2], &[1, 1]).unwrap();
    assert_eq!(flat, latent);
    let embed = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let projected = patch_embed(&flat, &embed, &[0.0; 4], &spec()).unwrap();
    let round_trip: Vec<f32> = projected
        .chunks(4)
        .flat_map(|row| [row[0], row[1]])
        .collect();
    assert_eq!(round_trip, latent);
}

#[test]
fn flow_dit_substrate_zero_qk_yields_uniform_attention() {
    let zero = vec![0.0; TOKENS * W];
    let v = input();
    let mut attended = vec![0.0; TOKENS * W];
    attention_rows(
        &zero,
        &zero,
        &v,
        None,
        &mut attended,
        TOKENS,
        HEADS,
        HEAD_DIM,
    )
    .unwrap();
    for token in 0..TOKENS {
        for head in 0..HEADS {
            for dim in 0..HEAD_DIM {
                let column = head * HEAD_DIM + dim;
                let mean = (0..TOKENS)
                    .map(|source| v[source * W + column])
                    .sum::<f32>()
                    / TOKENS as f32;
                let got = attended[token * W + column];
                assert!(
                    (got - mean).abs() <= 1e-6,
                    "token {token} head {head} dim {dim}: {got} != {mean}"
                );
            }
        }
    }
}
#[test]
fn flow_dit_substrate_dit_block_rejects_wrong_mask_length_by_name() {
    let error = dit_block(
        &input(),
        &[1.0, 0.0, 0.0, 0.0],
        &positions(),
        &spec(),
        &weights(),
        Some(&causal_mask()[..3]),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("mask"), "{error}");
}
