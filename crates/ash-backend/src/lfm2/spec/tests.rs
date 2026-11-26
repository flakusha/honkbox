use super::*;

const LAYERS: [LayerKind; LAYER_COUNT] = {
    let mut layers = [LayerKind::Conv; LAYER_COUNT];
    let mut index = 0;
    while index < CONV_LAYERS {
        layers[index] = LayerKind::Conv;
        index += 1;
    }
    while index < LAYER_COUNT {
        layers[index] = LayerKind::Gqa;
        index += 1;
    }
    layers
};

fn valid() -> Lfm2Metadata<'static> {
    Lfm2Metadata {
        architecture: ARCHITECTURE,
        layer_kinds: &LAYERS,
        width: WIDTH,
        q_width: Q_WIDTH,
        k_width: K_WIDTH,
        v_width: V_WIDTH,
        ffn_width: FFN_WIDTH,
        q_heads: Q_HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        rms_eps: RMS_EPS,
        rope_base: ROPE_BASE,
        l_cache: L_CACHE,
        vocab_size: VOCAB_SIZE,
        bos: BOS,
        eos: EOS,
        context_length: MAX_CONTEXT,
        dtype: ADMITTED_DTYPE,
        moe: false,
        decision_heads: 0,
        colbert: false,
        sliding_window: false,
        causal: true,
        token_embd_norm: true,
    }
}

fn expect_named<T>(result: Result<T, VkError>, field: &str) {
    match result {
        Err(VkError::Device(message)) => assert!(
            message.contains(field),
            "error {message:?} must name {field}"
        ),
        Err(other) => panic!("expected named refusal for {field}, got {other:?}"),
        Ok(_) => panic!("expected named refusal for {field}, got Ok"),
    }
}

#[test]
fn lfm2_synthetic_decoder_admission_accepts_verified_geometry() {
    let schedule = valid().admit().expect("verified dense lfm2");
    assert_eq!(schedule.layers.len(), LAYER_COUNT);
    assert_eq!(schedule.conv_indices.len(), CONV_LAYERS);
    assert_eq!(schedule.gqa_indices.len(), GQA_LAYERS);
    assert_eq!(schedule.conv_indices[0], 0);
    assert_eq!(schedule.gqa_indices[0], CONV_LAYERS);
    assert_eq!(CONV_STATE_TOKENS, 2);
    assert_eq!(CONV_KERNEL, L_CACHE);
    admit_tensors(&REQUIRED_GLOBAL_TENSORS).expect("required tensors");
}

#[test]
fn lfm2_synthetic_decoder_admission_names_every_refusal() {
    let mut wrong_arch = valid();
    wrong_arch.architecture = "lfm2moe";
    expect_named(wrong_arch.admit(), "general.architecture");

    let mut moe = valid();
    moe.moe = true;
    expect_named(moe.admit(), "moe");

    let mut decision = valid();
    decision.decision_heads = 3;
    expect_named(decision.admit(), "decision_head");

    let mut colbert = valid();
    colbert.colbert = true;
    expect_named(colbert.admit(), "colbert");

    let mut swa = valid();
    swa.sliding_window = true;
    expect_named(swa.admit(), "sliding_window");

    let mut non_causal = valid();
    non_causal.causal = false;
    expect_named(non_causal.admit(), "causal_attn");

    let mut quant = valid();
    quant.dtype = "q4_k_m";
    expect_named(quant.admit(), "dtype");

    let mut heads = valid();
    heads.kv_heads = 4;
    expect_named(heads.admit(), "head_count_kv");

    let mut query_heads = valid();
    query_heads.q_heads = 8;
    expect_named(query_heads.admit(), "head_count");

    let mut shape = valid();
    shape.width = 2048;
    expect_named(shape.admit(), "width");

    let mut eps = valid();
    eps.rms_eps = 1e-6;
    expect_named(eps.admit(), "layer_norm_rms_epsilon");

    let mut base = valid();
    base.rope_base = 1e4;
    expect_named(base.admit(), "rope.freq_base");

    let mut specials = valid();
    specials.eos = 2;
    expect_named(specials.admit(), "eos_token_id");

    let mut context = valid();
    context.context_length = 16_384;
    expect_named(context.admit(), "context_length");

    let mut missing_norm = valid();
    missing_norm.token_embd_norm = false;
    expect_named(missing_norm.admit(), "token_embd_norm");

    let mut short_schedule = valid();
    short_schedule.layer_kinds = &LAYERS[..15];
    expect_named(short_schedule.admit(), "block_count");

    let mut wrong_mix = LAYERS;
    wrong_mix[0] = LayerKind::Gqa;
    let mut mix = valid();
    mix.layer_kinds = &wrong_mix;
    expect_named(mix.admit(), "conv_layers");
}

#[test]
fn lfm2_synthetic_decoder_tensor_names_fail_closed() {
    expect_named(
        admit_tensors(&["token_embd", "output_norm"]),
        "token_embd_norm",
    );
    expect_named(
        admit_tensors(&[
            "token_embd",
            "output_norm",
            "token_embd_norm",
            "layers.0.ffn_up_exps",
        ]),
        "exps",
    );
    expect_named(
        admit_tensors(&["token_embd", "output_norm", "token_embd_norm", "mmproj.0"]),
        "mmproj",
    );
}
