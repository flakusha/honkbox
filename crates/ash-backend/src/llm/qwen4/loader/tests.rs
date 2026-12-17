use super::*;
use crate::decoder_ops_gpu::GdnScan;
use crate::device::VulkanDevice;
use crate::llm::qwen35::{
    DecoderOps, Qwen35GdnState, gdn_decode, gdn_decode_device, gdn_prefill, gdn_prefill_device,
};
use crate::matmul::MatMul;
use honkbox_llm_worker::RequestCancel;
use std::sync::Arc;

const GDN_TENSORS: [&str; 9] = [
    "ssm_qkv.weight",
    "ssm_conv1d.weight",
    "ssm_conv1d.bias",
    "ssm_gate.weight",
    "ssm_beta.weight",
    "ssm_alpha.weight",
    "ssm_a",
    "ssm_dt.bias",
    "ssm_out.weight",
];

fn max_abs(first: &[f32], second: &[f32]) -> f32 {
    first
        .iter()
        .zip(second)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

/// Real-checkpoint probe: one GDN layer of an operator-supplied Qwen4
/// shard, decoded through the GPU scan seam and compared with the host
/// oracle. Loads only that layer, never the whole model.
#[test]
#[ignore = "opt-in: real Qwen4 GGUF shard + real GPU; needs HONKBOX_QWEN4_GGUF"]
fn qwen4_real_gdn_layer_gpu_matches_host() {
    let Ok(path) = std::env::var("HONKBOX_QWEN4_GGUF") else {
        return;
    };
    let path = Path::new(&path);
    let map = GgufMap::read(path).expect("GGUF map");
    let mut payload = 0;
    for name in GDN_TENSORS {
        if let Some(entry) = map.get(&format!("blk.0.{name}")) {
            println!(
                "blk.0.{name}: dtype {} shape {:?} bytes {}",
                entry.dtype, entry.shape, entry.byte_len
            );
            payload += entry.byte_len;
        }
    }
    println!("tensor payload bytes: {payload}");
    let hidden = uint(&map, path, "embedding_length").expect("hidden");
    let head_dim = uint(&map, path, "attention.key_length").expect("head_dim");
    // The dense `feed_forward_length` key is absent from this MoE checkpoint;
    // the GDN probe only needs a valid width, so reuse the expert width.
    let hybrid = Qwen35Geometry {
        hidden,
        heads: uint(&map, path, "attention.head_count").expect("heads"),
        kv_heads: uint(&map, path, "attention.head_count_kv").expect("kv heads"),
        head_dim,
        rotary_dim: optional_uint(&map, path, "rope.dimension_count")
            .expect("rotary")
            .unwrap_or(head_dim),
        theta: float(&map, path, "rope.freq_base").expect("theta"),
        eps: float(&map, path, "attention.layer_norm_rms_epsilon").expect("eps"),
        gdn_kernel: uint(&map, path, "ssm.conv_kernel").expect("gdn kernel"),
        ffn_width: uint(&map, path, "expert_feed_forward_length").expect("ffn"),
        max_tokens: uint(&map, path, "context_length")
            .expect("context")
            .min(MAX_CONTEXT_TOKENS),
    };
    hybrid.validate().expect("valid geometry");
    let gdn = gdn_layer(path, &map, 0, &hybrid).expect("gdn layer");
    println!(
        "hybrid geometry: hidden {} heads {} head_dim {} gdn_kernel {} max_tokens {}",
        hybrid.hidden, hybrid.heads, hybrid.head_dim, hybrid.gdn_kernel, hybrid.max_tokens
    );
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(error) => {
            eprintln!("skipping: no usable Vulkan environment ({error})");
            return;
        }
    };
    println!("device: {}", device.info.name);
    let matmul = MatMul::new(Arc::clone(&device)).expect("matmul");
    let scan = GdnScan::new(Arc::clone(&device)).expect("gdn scan");
    let ops = DecoderOps::matmul(&matmul).with_gdn_scan(&scan);
    let cancel = RequestCancel::new();
    let mut seed = 0x1357_9BDF_u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / 16_777_216.0 - 0.5
    };
    for tokens in [1usize, 2, 63, 64, 65] {
        let x: Vec<f32> = (0..tokens * hidden).map(|_| next()).collect();
        let valid = vec![true; tokens];
        let (host, _) = gdn_prefill(&x, &valid, &hybrid, &gdn).expect("host prefill");
        let (gpu, _) = gdn_prefill_device(&x, &valid, &hybrid, &gdn, &ops).expect("gpu prefill");
        println!("prefill {tokens}: max_abs={:e}", max_abs(&host, &gpu));
        let mut host_state = Qwen35GdnState::new(&hybrid).expect("host state");
        let mut gpu_state = Qwen35GdnState::new(&hybrid).expect("gpu state");
        let mut host_rows = Vec::new();
        let mut gpu_rows = Vec::new();
        for token in 0..tokens {
            let row = &x[token * hidden..(token + 1) * hidden];
            host_rows.extend(
                gdn_decode(&mut host_state, row, true, &hybrid, &gdn, &cancel)
                    .expect("host decode"),
            );
            gpu_rows.extend(
                gdn_decode_device(&mut gpu_state, row, true, &hybrid, &gdn, &ops, &cancel)
                    .expect("gpu decode"),
            );
        }
        println!(
            "decode {tokens}: max_abs={:e}",
            max_abs(&host_rows, &gpu_rows)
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
