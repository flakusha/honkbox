//! Compile GLSL to SPIR-V at build time so the binary embeds no runtime
//! compiler dependency. Only the `ash-compute` feature needs the output.

use std::{env, path::PathBuf, process::Command};

fn main() {
    let mut shaders = vec![
        ("shaders/elementwise_add.comp", "elementwise_add.spv"),
        ("shaders/matmul.comp", "matmul.spv"),
        ("shaders/softmax.comp", "softmax.spv"),
        ("shaders/layer_norm.comp", "layer_norm.spv"),
        ("shaders/conv2d.comp", "conv2d.spv"),
        ("shaders/silu.comp", "silu.spv"),
        ("shaders/leaky_relu.comp", "leaky_relu.spv"),
        ("shaders/group_norm.comp", "group_norm.spv"),
        ("shaders/conv_transpose.comp", "conv_transpose.spv"),
        ("shaders/ddim_step.comp", "ddim_step.spv"),
        ("shaders/cfg_guidance.comp", "cfg_guidance.spv"),
        ("shaders/embedding_gather.comp", "embedding_gather.spv"),
        ("shaders/gelu.comp", "gelu.spv"),
        ("shaders/gelu_quick.comp", "gelu_quick.spv"),
        ("shaders/transpose.comp", "transpose.spv"),
        ("shaders/rms_norm.comp", "rms_norm.spv"),
        ("shaders/rope.comp", "rope.spv"),
        ("shaders/swiglu.comp", "swiglu.spv"),
        ("shaders/short_conv.comp", "short_conv.spv"),
        ("shaders/dequant_q8_0.comp", "dequant_q8_0.spv"),
    ];
    // Test-only extension: older glslang builds may not know coopmat GLSL.
    if env::var_os("CARGO_FEATURE_COOPMAT").is_some() {
        shaders.push(("shaders/coopmat_matmul.comp", "coopmat_matmul.spv"));
        shaders.push(("shaders/coopmat_matmul_id.comp", "coopmat_matmul_id.spv"));
        shaders.push((
            "shaders/coopmat_grouped_matmul.comp",
            "coopmat_grouped_matmul.spv",
        ));
        shaders.push((
            "shaders/coopmat_grouped_matmul_id.comp",
            "coopmat_grouped_matmul_id.spv",
        ));
    }
    for (source, _) in &shaders {
        println!("cargo:rerun-if-changed={source}");
    }
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_ASH_COMPUTE");
    if env::var_os("CARGO_FEATURE_ASH_COMPUTE").is_none() {
        return;
    }

    let out = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    for (source, output) in shaders {
        let status = Command::new("glslangValidator")
            .args([
                "-V",
                "-S",
                "comp",
                "--target-env",
                "vulkan1.3",
                source,
                "-o",
            ])
            .arg(out.join(output))
            .status()
            .expect("glslangValidator required by ash-compute; install glslang-tools");
        assert!(status.success(), "glslangValidator failed on {source}");
    }
}
