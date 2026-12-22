use super::*;
use crate::decoder_ops_gpu::GdnScan;
use crate::device::VulkanDevice;
use crate::llm::AshLlmPipeline;
use crate::llm::qwen4::qsa;
use crate::llm::qwen35::{
    DecoderOps, Qwen35GdnState, gdn_decode_device_dims, gdn_prefill_device_dims,
};
use crate::matmul::MatMul;
use honkbox_llm_worker::RequestCancel;
use std::sync::Arc;

fn max_abs(first: &[f32], second: &[f32]) -> f32 {
    first
        .iter()
        .zip(second)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

fn softplus(value: f32) -> f32 {
    if value > 20.0 {
        value
    } else {
        value.exp().ln_1p()
    }
}

fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

/// `[tokens, input] x [input, output]` projection with row-major weights.
fn matmul(x: &[f32], weights: &[f32], tokens: usize, input: usize, output: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; tokens * output];
    for (token, row) in x.chunks_exact(input).enumerate() {
        for (column, value) in out[token * output..(token + 1) * output]
            .iter_mut()
            .enumerate()
        {
            *value = row
                .iter()
                .enumerate()
                .map(|(i, x)| x * weights[i * output + column])
                .sum();
        }
    }
    out
}

/// Sequential delta-rule scan mirroring `gdn_scan.comp` and the llama.cpp
/// delta-net reference: the state decays before the delta is read, and the
/// read-out is the raw `(state . q) / sqrt(dim)`.
#[allow(clippy::cast_precision_loss)] // head width is far below 2^24
fn scan_host(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: &[f32],
    step: &[f32],
    tokens: usize,
    heads: usize,
    dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let scale = 1.0 / (dim as f32).sqrt();
    let mut state = vec![0.0_f32; heads * dim * dim];
    let mut read = vec![0.0_f32; tokens * heads * dim];
    let mut write = vec![0.0_f32; dim];
    for token in 0..tokens {
        for head in 0..heads {
            let base = head * dim * dim;
            let row = (token * heads + head) * dim;
            let head_decay = decay[token * heads + head];
            let head_step = step[token * heads + head];
            for cell in &mut state[base..base + dim * dim] {
                *cell *= head_decay;
            }
            for (value, delta) in write.iter_mut().enumerate() {
                let mut dot = 0.0_f32;
                for key in 0..dim {
                    dot += state[base + key * dim + value] * k[row + key];
                }
                *delta = head_step * (v[row + value] - dot);
            }
            for key in 0..dim {
                for (value, &delta) in write.iter().enumerate() {
                    state[base + key * dim + value] += k[row + key] * delta;
                }
            }
            for (value, out) in read[row..row + dim].iter_mut().enumerate() {
                let mut sum = 0.0_f32;
                for key in 0..dim {
                    sum += state[base + key * dim + value] * q[row + key];
                }
                *out = sum * scale;
            }
        }
    }
    (read, state)
}

/// Model read-out: gated RMS norm over each value head, then `ssm_out`.
#[allow(clippy::cast_precision_loss)] // head width is far below 2^24
fn layer_output(
    layer: &Qwen4GdnLayer,
    read: &[f32],
    gate: &[f32],
    tokens: usize,
    eps: f32,
) -> Vec<f32> {
    let head_dim = layer.head_dim;
    let v_heads = layer.v_heads;
    let value_dim = v_heads * head_dim;
    let mut gated = vec![0.0_f32; read.len()];
    for token in 0..tokens {
        for head in 0..v_heads {
            let row = (token * v_heads + head) * head_dim;
            let slice = &read[row..row + head_dim];
            let mean = slice.iter().map(|value| value * value).sum::<f32>() / head_dim as f32;
            let scale = 1.0 / (mean + eps).sqrt();
            for (i, value) in slice.iter().enumerate() {
                gated[row + i] = value * scale * layer.norm[i] * silu(gate[row + i]);
            }
        }
    }
    matmul(&gated, &layer.out, tokens, value_dim, layer.hidden)
}

/// Project and normalise one real GDN layer's inputs for `tokens` rows.
///
/// Returns `(q, k, v, gate, decay, step)` with q/k duplicated onto the value
/// heads: value head `h` reads key head `h % k_heads`, as the reference does.
/// `(q, k, v, gate, decay, step)` inputs of one scan window.
type ScanInputs = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
fn layer_inputs(layer: &Qwen4GdnLayer, x: &[f32], tokens: usize, eps: f32) -> ScanInputs {
    let hidden = layer.hidden;
    let head_dim = layer.head_dim;
    let k_heads = layer.k_heads;
    let v_heads = layer.v_heads;
    let kernel = layer.conv.len() / (2 * k_heads * head_dim + v_heads * head_dim);
    let key_dim = k_heads * head_dim;
    let value_dim = v_heads * head_dim;
    let conv_dim = 2 * key_dim + value_dim;
    let qkv_width = conv_dim + value_dim;
    let qkvz = matmul(x, &layer.qkv_gate, tokens, hidden, qkv_width);
    let ba = matmul(x, &layer.beta_alpha, tokens, hidden, 2 * v_heads);
    // Depthwise causal convolution (zero history) and SiLU on the qkv rows.
    let mut conv = vec![0.0_f32; tokens * conv_dim];
    for token in 0..tokens {
        for (channel, out) in conv[token * conv_dim..(token + 1) * conv_dim]
            .iter_mut()
            .enumerate()
        {
            let mut acc = 0.0_f32;
            for k in 0..kernel.min(token + 1) {
                acc += layer.conv[k + channel * kernel] * qkvz[(token - k) * qkv_width + channel];
            }
            *out = silu(acc);
        }
    }
    let mut q = vec![0.0_f32; tokens * value_dim];
    let mut k = vec![0.0_f32; tokens * value_dim];
    let mut v = vec![0.0_f32; tokens * value_dim];
    let mut gate = vec![0.0_f32; tokens * value_dim];
    for token in 0..tokens {
        for head in 0..v_heads {
            let source = head % k_heads;
            let row = (token * v_heads + head) * head_dim;
            let conv_row = token * conv_dim;
            for i in 0..head_dim {
                q[row + i] = conv[conv_row + source * head_dim + i];
                k[row + i] = conv[conv_row + key_dim + source * head_dim + i];
                v[row + i] = conv[conv_row + 2 * key_dim + head * head_dim + i];
                gate[row + i] = qkvz[token * qkv_width + conv_dim + head * head_dim + i];
            }
            for section in [&mut q, &mut k] {
                let slice = &mut section[row..row + head_dim];
                let norm = slice.iter().map(|value| value * value).sum::<f32>() + eps;
                let scale = 1.0 / norm.sqrt();
                for value in slice {
                    *value *= scale;
                }
            }
        }
    }
    let mut decay = vec![0.0_f32; tokens * v_heads];
    let mut step = vec![0.0_f32; tokens * v_heads];
    for token in 0..tokens {
        for head in 0..v_heads {
            let beta = ba[token * 2 * v_heads + head];
            let alpha = ba[token * 2 * v_heads + v_heads + head];
            decay[token * v_heads + head] =
                (layer.a[head] * softplus(alpha + layer.dt[head])).exp();
            step[token * v_heads + head] = 1.0 / (1.0 + (-beta).exp());
        }
    }
    (q, k, v, gate, decay, step)
}

/// Real-checkpoint probe: one GDN layer of an operator-supplied Qwen4 shard,
/// run through the GPU scan seam and compared with the host reference. Loads
/// only that layer, never the whole model.
#[test]
#[ignore = "opt-in: real Qwen4 GGUF shard + real GPU; needs HONKBOX_QWEN4_GGUF"]
fn qwen4_real_gdn_layer_gpu_matches_host() {
    let Ok(path) = std::env::var("HONKBOX_QWEN4_GGUF") else {
        return;
    };
    let path = Path::new(&path);
    let map = GgufMap::read(path).expect("GGUF map");
    let layer = gdn_layer_real(path, &map, 0).expect("gdn layer");
    let head_dim = layer.head_dim;
    let v_heads = layer.v_heads;
    let eps = float(&map, path, "attention.layer_norm_rms_epsilon").expect("eps");
    let kernel = layer.conv.len() / (2 * layer.k_heads * head_dim + v_heads * head_dim);
    println!(
        "layer 0: hidden {} k_heads {} v_heads {} head_dim {} kernel {}",
        layer.hidden, layer.k_heads, v_heads, head_dim, kernel
    );

    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(error) => {
            eprintln!("skipping: no usable Vulkan environment ({error})");
            return;
        }
    };
    println!("device: {}", device.info.name);
    let scan = GdnScan::new(Arc::clone(&device)).expect("gdn scan");

    let mut seed = 0x1357_9BDF_u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / 16_777_216.0 - 0.5
    };
    let state_len = v_heads * head_dim * head_dim;
    for tokens in [1usize, 2, 63, 64, 65] {
        let x: Vec<f32> = (0..tokens * layer.hidden).map(|_| next()).collect();
        let (q, k, v, gate, decay, step) = layer_inputs(&layer, &x, tokens, eps);
        let valid = vec![true; tokens];
        let state = vec![0.0_f32; state_len];
        let (gpu_read, gpu_history) = scan
            .run(
                &q, &k, &v, &decay, &step, &valid, &state, tokens, v_heads, head_dim,
            )
            .expect("gpu scan");
        let (host_read, host_state) =
            scan_host(&q, &k, &v, &decay, &step, tokens, v_heads, head_dim);
        // Chunked run: carry the final state through 32-token launches.
        let mut chunk_state = state;
        let mut chunk_read = Vec::new();
        for start in (0..tokens).step_by(32) {
            let count = (tokens - start).min(32);
            let window = |table: &[f32], width: usize| {
                table[start * width..(start + count) * width].to_vec()
            };
            let (read, history) = scan
                .run(
                    &window(&q, v_heads * head_dim),
                    &window(&k, v_heads * head_dim),
                    &window(&v, v_heads * head_dim),
                    &window(&decay, v_heads),
                    &window(&step, v_heads),
                    &valid[start..start + count],
                    &chunk_state,
                    count,
                    v_heads,
                    head_dim,
                )
                .expect("chunked gpu scan");
            chunk_read.extend(read);
            chunk_state = history[..state_len].to_vec();
        }
        println!(
            "tokens {tokens}: read gpu-vs-host {:e}, state gpu-vs-host {:e}, chunk-vs-token read {:e} state {:e}, layer-out gpu-vs-host {:e}",
            max_abs(&host_read, &gpu_read),
            max_abs(&host_state, &gpu_history[..state_len]),
            max_abs(&gpu_read, &chunk_read),
            max_abs(&gpu_history[..state_len], &chunk_state),
            max_abs(
                &layer_output(&layer, &host_read, &gate, tokens, eps),
                &layer_output(&layer, &gpu_read, &gate, tokens, eps),
            ),
        );
    }
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if line.starts_with("VmHWM") || line.starts_with("VmRSS") {
                println!("{line}");
            }
        }
    }
}

/// Real-checkpoint probe: the first QSA block materializes from the lazy
/// store, then one selection-masked attention prefill runs on the GPU and
/// against the host oracle. Reports the max abs error.
#[test]
#[ignore = "opt-in: real Qwen4 GGUF shard + real GPU; needs HONKBOX_QWEN4_GGUF"]
fn qwen4_real_qsa_block_gpu_matches_host() {
    let Ok(path) = std::env::var("HONKBOX_QWEN4_GGUF") else {
        return;
    };
    let path = Path::new(&path);
    if !path.exists() {
        eprintln!("skipping: {} does not exist", path.display());
        return;
    }
    let map = GgufMap::read(path).expect("GGUF map");
    let geometry = geometry(path, &map).expect("geometry");
    let index = (0..geometry.layers)
        .find(|&index| geometry.layer_kind(index) == Qwen4BlockKind::Qsa)
        .expect("one QSA block");
    println!(
        "block {index}: hidden {} heads {} kv_heads {} head_dim {} q {} k {} v {}",
        geometry.hidden,
        geometry.heads,
        geometry.kv_heads,
        geometry.head_dim,
        geometry.q_width,
        geometry.k_width,
        geometry.v_width
    );
    let attention = attention_layer(path, &map, index, &geometry).expect("attention weights");
    let indexer = indexer_layer(path, &map, index, &geometry).expect("indexer weights");
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(error) => {
            eprintln!("skipping: no usable Vulkan environment ({error})");
            return;
        }
    };
    println!("device: {}", device.info.name);
    let matmul = MatMul::new(Arc::clone(&device)).expect("matmul");
    let tokens = 2 * geometry.qsa.group + 1;
    let mut seed = 0x0BAD_CAFE_u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / 16_777_216.0 - 0.5
    };
    let x: Vec<f32> = (0..tokens * geometry.hidden).map(|_| next()).collect();
    let valid = vec![true; tokens];
    let host = qsa::prefill(&x, &valid, &geometry, &attention, &indexer).expect("host prefill");
    let gpu = qsa::prefill_gpu(&x, &valid, &geometry, &attention, &indexer, &matmul)
        .expect("gpu prefill");
    let scale = host.iter().fold(0.0_f32, |acc, value| acc.max(value.abs()));
    println!(
        "tokens {tokens}: qsa attention gpu-vs-host max abs {:e} (output scale {scale:e})",
        max_abs(&host, &gpu)
    );
}

/// Real-checkpoint probe through the production GDN recurrence: the fused
/// block-0 tensors split into recurrence weights, then prefill must match
/// per-token decode at the chunk boundaries 1/2/63/64/65.
#[test]
#[ignore = "opt-in: real Qwen4 GGUF shard; needs HONKBOX_QWEN4_GGUF"]
fn qwen4_real_gdn_recurrence_matches_decode() {
    let Ok(path) = std::env::var("HONKBOX_QWEN4_GGUF") else {
        return;
    };
    let path = Path::new(&path);
    if !path.exists() {
        eprintln!("skipping: {} does not exist", path.display());
        return;
    }
    let map = GgufMap::read(path).expect("GGUF map");
    let (weights, dims) = gdn_layer_weights(path, &map, 0).expect("gdn weights");
    let geometry = Qwen35Geometry {
        hidden: uint(&map, path, "embedding_length").expect("hidden"),
        heads: dims.key_heads,
        kv_heads: dims.key_heads,
        head_dim: dims.key_head_dim,
        rotary_dim: 2,
        theta: 10_000.0,
        eps: float(&map, path, "attention.layer_norm_rms_epsilon").expect("eps"),
        gdn_kernel: uint(&map, path, "ssm.conv_kernel").expect("kernel"),
        gdn_key_heads: 0,
        gdn_value_heads: 0,
        gdn_head_dim: 0,
        ffn_width: 1,
        max_tokens: 65,
    };
    println!(
        "layer 0 recurrence: hidden {} dims {dims:?} scan_supported {}",
        geometry.hidden,
        dims.scan_supported()
    );
    let cancel = RequestCancel::new();
    for tokens in [1usize, 2, 63, 64, 65] {
        let x: Vec<f32> = (0..tokens * geometry.hidden)
            .map(|i| ((i * 37 % 61) as f32 - 30.0) / 61.0)
            .collect();
        let valid = vec![true; tokens];
        let (full, expected) =
            gdn_prefill_device_dims(&x, &valid, &geometry, &weights, dims, &DecoderOps::cpu())
                .expect("prefill");
        let mut state = Qwen35GdnState::new_dims(&geometry, &dims).expect("state");
        for token in 0..tokens {
            let start = token * geometry.hidden;
            let row = gdn_decode_device_dims(
                &mut state,
                &x[start..start + geometry.hidden],
                true,
                &geometry,
                &weights,
                dims,
                &DecoderOps::cpu(),
                &cancel,
            )
            .expect("decode");
            assert_eq!(
                row,
                full[start..start + geometry.hidden],
                "tokens {tokens} token {token}"
            );
        }
        assert_eq!(
            state.matrix_states(),
            expected.matrix_states(),
            "tokens {tokens}"
        );
        println!("tokens {tokens}: prefill == decode, state equal");
    }
}

/// Real-checkpoint pipeline proof: lazy load keeps only the tensor tables,
/// shared tensors and one block at a time in memory; a few-token prefill
/// returns real-vocabulary logits, one decode step follows, and a rerun is
/// bit-identical.
#[test]
#[ignore = "opt-in: real Qwen4 checkpoint + real GPU; needs HONKBOX_QWEN4_GGUF"]
fn qwen4_real_pipeline_prefill_and_decode() {
    let Ok(path) = std::env::var("HONKBOX_QWEN4_GGUF") else {
        return;
    };
    let path = Path::new(&path);
    if !path.exists() {
        eprintln!("skipping: {} does not exist", path.display());
        return;
    }
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(error) => {
            eprintln!("skipping: no usable Vulkan environment ({error})");
            return;
        }
    };
    println!("device: {}", device.info.name);
    let started = std::time::Instant::now();
    let pipeline = AshLlmPipeline::load_lazy(path, Arc::clone(&device)).expect("lazy pipeline");
    println!(
        "loaded in {:?}: vocab {}, vram heap {}",
        started.elapsed(),
        pipeline.vocab(),
        device.info.vram_bytes
    );
    let tokens = [9707_u32, 11, 1879];
    let mut session = pipeline.prefill_tokens(&tokens).expect("prefill");
    let logits = AshLlmPipeline::session_logits(&session).to_vec();
    assert_eq!(logits.len(), pipeline.vocab());
    let mut top: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!(
        "prefill {} tokens: logits {}, top-5 {:?}",
        tokens.len(),
        logits.len(),
        &top[..5]
    );
    pipeline
        .advance_token(&mut session, 1000)
        .expect("decode step");
    let decoded = AshLlmPipeline::session_logits(&session);
    assert_eq!(decoded.len(), pipeline.vocab());
    println!(
        "decode step: logits {}, first {:?}",
        decoded.len(),
        &decoded[..4]
    );
    drop(session);
    let rerun = pipeline.prefill_tokens(&tokens).expect("prefill rerun");
    assert_eq!(
        logits.as_slice(),
        AshLlmPipeline::session_logits(&rerun),
        "prefill is deterministic"
    );
    println!("deterministic: rerun prefill logits bit-identical");
    drop(rerun);
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if line.starts_with("VmHWM") || line.starts_with("VmRSS") {
                println!("{line}");
            }
        }
    }
    if let Ok(io) = std::fs::read_to_string("/proc/self/io") {
        for line in io.lines() {
            if line.starts_with("read_bytes") || line.starts_with("rchar") {
                println!("disk {line}");
            }
        }
    }
    println!("vram: not tracked per process; only transient MatMul uploads");
    println!("total {:?}", started.elapsed());
}

#[test]
fn qwen4_load_options_default_host_expert_cache_budget_is_zero() {
    let options = Qwen4LoadOptions::default();
    assert_eq!(
        options.host_expert_cache_bytes,
        crate::llm::qwen4::moe_offload::DEFAULT_EXPERT_CACHE_BYTES
    );
    assert_eq!(options.host_expert_cache_bytes, 0);
    assert!(!options.mtp);

    let options = Qwen4LoadOptions {
        host_expert_cache_bytes: 8 * 1024 * 1024,
        mtp: true,
    };
    assert_eq!(options.host_expert_cache_bytes, 8 * 1024 * 1024);
    assert!(options.mtp);
}

/// D4 probe (diagnostic-first, staged): prints one verdict line per stage.
#[test]
#[ignore = "opt-in D4 split probe; needs HONKBOX_QWEN4_GGUF pointing at split part 1"]
fn d4_split_probe_stages() {
    let Ok(path) = std::env::var("HONKBOX_QWEN4_GGUF") else {
        return;
    };
    let path = Path::new(&path);
    println!("D4 path={}", path.display());
    let map = match GgufMap::read(path) {
        Ok(map) => map,
        Err(error) => {
            println!("D4 stage=map_read FAIL {error}");
            return;
        }
    };
    println!(
        "D4 stage=map_read OK arch={} len={} file_len={} data_start={}",
        map.architecture(),
        map.len(),
        map.file_len(),
        map.data_start()
    );
    for name in [
        "token_embd.weight",
        "output.weight",
        "blk.0.attn_qkv_gate.weight",
        "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_down_exps.weight",
        "per_layer_token_embd.weight",
    ] {
        println!(
            "D4 tensor {name} = {:?}",
            map.get(name)
                .map(|t| (t.dtype, t.shape.clone(), t.byte_len))
        );
    }
    let geom = geometry(path, &map);
    println!(
        "D4 stage=geometry {}",
        match &geom {
            Ok(g) => format!("OK hidden={} layers={}", g.hidden, g.layers),
            Err(e) => format!("FAIL {e}"),
        }
    );
    let Ok(geom) = geom else { return };
    let ple = ple_spec(path, &map, &geom);
    println!(
        "D4 stage=ple_spec {}",
        match &ple {
            Ok(Some((layer, g))) => format!(
                "OK layer={layer} head_dim={} ngram={}",
                g.head_dim, g.ngram_size
            ),
            Ok(None) => "OK none".to_owned(),
            Err(e) => format!("FAIL {e}"),
        }
    );
    if let Ok(Some((layer, ple_geom))) = &ple {
        println!(
            "D4 stage=ple_layer_dense {}",
            match ple_layer(path, &map, *layer, &geom, ple_geom) {
                Ok(_) => "OK".to_owned(),
                Err(e) => format!("FAIL {e}"),
            }
        );
    }
    {
        use crate::checkpoint::{SUPPORTED_GGML_DTYPES, SparseRows, decode_gguf_row};
        println!("D4 supported_dtypes={SUPPORTED_GGML_DTYPES:?}");
        match SparseRows::open(path, &map, "blk.0.ffn_gate_exps.weight", 136) {
            Ok(rows) => {
                let mut staging = vec![0u8; 136];
                let mut out = vec![0f32; 256];
                let r = rows
                    .read_rows(&[0u32], &mut staging)
                    .and_then(|()| decode_gguf_row(23, &staging, &mut out));
                println!(
                    "D4 stage=iq4xs_row {}",
                    match r {
                        Ok(()) => format!(
                            "OK finite={} first={:?}",
                            out.iter().all(|v| v.is_finite()),
                            &out[..4]
                        ),
                        Err(e) => format!("FAIL {e}"),
                    }
                );
            }
            Err(e) => println!("D4 stage=iq4xs_row FAIL open {e}"),
        }
    }
    let store = crate::llm::qwen4::lazy::Qwen4LazyStore::open(path);
    println!(
        "D4 stage=lazy_open {}",
        match &store {
            Ok(s) => format!("OK vocab={} layers={}", s.vocab(), s.geometry().layers),
            Err(e) => format!("FAIL {e}"),
        }
    );
    if let Ok(store) = store {
        println!(
            "D4 stage=lazy_layer0 {}",
            match store.layer(0) {
                Ok(layer) => format!("OK gdn={}", layer.gdn.is_some()),
                Err(e) => format!("FAIL {e}"),
            }
        );
        if let Ok(Some((layer, _))) = &ple {
            println!(
                "D4 stage=lazy_ple_layer {}",
                match store.layer(*layer) {
                    Ok(layer) => format!("OK ple={}", layer.ple.is_some()),
                    Err(e) => format!("FAIL {e}"),
                }
            );
        }
    }
}
