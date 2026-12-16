//! Compile GLSL to SPIR-V at build time so the binary embeds no runtime
//! compiler dependency. Only the `ash-compute` feature needs the output.

use std::{env, path::PathBuf, process::Command};

fn main() {
    // The shader list is derived from the directory, so build.rs cannot
    // drift from shaders/; scripts/check-ash-shaders.ts guards the
    // compute.rs include_bytes! side. `coopmat_*` sources stay opt-in:
    // older glslang builds may not know coopmat GLSL.
    let coopmat = env::var_os("CARGO_FEATURE_COOPMAT").is_some();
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
        .filter(|stem| !stem.starts_with("coopmat_") || coopmat)
        .map(|stem| (format!("shaders/{stem}.comp"), format!("{stem}.spv")))
        .collect();
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_ASH_COMPUTE");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_COOPMAT");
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
