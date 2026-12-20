//! Compile GLSL to SPIR-V at build time so the binary embeds no runtime
//! compiler dependency. Only the `ash-compute` feature needs the output.
//!
//! Sources are split into build groups so one compiler gap cannot fail the
//! whole backend: the baseline group is every shader no optional group
//! claims, and an optional group compiles only while its Cargo feature is on.
//! Every grouped shader needs the same `#[cfg(feature = "...")]` on its
//! `include_bytes!` in src/compute.rs (scripts/check-ash-shaders.ts guards
//! that side).

use std::{env, path::PathBuf, process::Command};

/// Optional shader build groups: `(Cargo feature, source stem prefix)`.
/// List only shaders that exist; baseline must never depend on a group.
/// A new numeric family (F16/BF16, FP8, MXFP4/NVFP4) is one entry here, one
/// Cargo feature, and matching cfg gates on its compute.rs includes.
const OPTIONAL_GROUPS: &[(&str, &str)] = &[
    ("coopmat", "coopmat_"),
    ("shader-f16-storage", "matmul_f16_storage"),
    ("shader-q4k", "matmul_q4k"),
    ("shader-q6k", "matmul_q6k"),
    ("shader-q5k", "matmul_q5k"),
];

/// Cargo's environment variable for an enabled feature.
fn feature_env(feature: &str) -> String {
    format!("CARGO_FEATURE_{}", feature.to_uppercase().replace('-', "_"))
}

fn main() {
    // The shader list is derived from the directory, so build.rs cannot
    // drift from shaders/; scripts/check-ash-shaders.ts guards the
    // compute.rs include_bytes! side. Grouped sources stay opt-in: older
    // glslang builds may not know a family's GLSL.
    let mut stems: Vec<String> = std::fs::read_dir("shaders")
        .expect("shaders/ directory readable")
        .filter_map(Result::ok)
        .filter_map(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .strip_suffix(".comp")
                .map(ToOwned::to_owned)
        })
        .collect();
    stems.sort();
    // The directory itself too: per-file lines cannot see a newly added
    // .comp, and without this the new shader is never compiled.
    println!("cargo:rerun-if-changed=shaders");
    for stem in &stems {
        println!("cargo:rerun-if-changed=shaders/{stem}.comp");
    }
    let shaders: Vec<(String, String)> = stems
        .into_iter()
        .filter(|stem| {
            OPTIONAL_GROUPS.iter().all(|(feature, prefix)| {
                !stem.starts_with(prefix) || env::var_os(feature_env(feature)).is_some()
            })
        })
        .map(|stem| (format!("shaders/{stem}.comp"), format!("{stem}.spv")))
        .collect();
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_ASH_COMPUTE");
    for (feature, _) in OPTIONAL_GROUPS {
        println!("cargo:rerun-if-env-changed={}", feature_env(feature));
    }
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
                &source,
                "-o",
            ])
            .arg(out.join(output))
            .status()
            .expect("glslangValidator required by ash-compute; install glslang-tools");
        assert!(status.success(), "glslangValidator failed on {source}");
    }
}
