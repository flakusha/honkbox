use super::*;

// Resource contract (parallel-safe by construction): every test owns
// nothing shared — fixtures under the vendored tree are READ-ONLY, each
// test builds its own `Registry`/`Model` handles (the engine tolerates
// concurrent separate handles; the binding types are `Send`, the
// default cargo harness runs these in parallel), no ports, no fixed
// write paths, no ordering dependence. `transcribes_local_asr_model`
// is `#[ignore]` + env-gated so CI and parallel runs never touch
// network or operator-supplied weights.

/// Repo-root relative default for the vendored tree (sync lands it);
/// resolved from this crate's manifest dir.
fn vendored_tree() -> std::path::PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| Path::new("../..").to_path_buf(), Path::to_path_buf);
    manifest.join("vendor/audio-cpp-sys-0.9.0/audio.cpp")
}

#[test]
fn unknown_family_is_a_named_error() {
    let tree = vendored_tree();
    let weights = tree.join("assets/framework/models/silero_vad/silero_vad_16k.safetensors");
    if !weights.is_file() {
        // Feature-on compile probe without the vendored tree (sync not
        // run on this machine): the engine itself built, nothing to
        // validate — skip instead of failing the gate.
        eprintln!(
            "skip: vendored audio.cpp tree not present at {}",
            tree.display()
        );
        return;
    }
    let err = AudioCppStt::load(&weights, "definitely_not_a_family")
        .expect_err("unknown family must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("definitely_not_a_family"),
        "names the family: {msg}"
    );
    assert!(
        msg.contains("not compiled into this build"),
        "honest absence: {msg}"
    );
    assert!(
        msg.contains("silero_vad") && msg.contains("marblenet_vad"),
        "lists the compiled core families: {msg}"
    );
}

#[test]
fn core_build_compiles_the_bundled_vad_families() {
    let registry = Registry::new().expect("registry");
    let compiled = registry.families().expect("families");
    for family in ["silero_vad", "marblenet_vad"] {
        assert!(
            compiled.iter().any(|f| f == family),
            "bundled `{family}` missing from {compiled:?}"
        );
    }
}

/// Full-ASR round trip needs a LOCAL audio.cpp ASR GGUF (weights are
/// never downloaded): set `AUDIOCPP_ASR_MODEL` (path) and optionally
/// `AUDIOCPP_ASR_FAMILY` (default `qwen3_asr`).
#[test]
#[ignore = "needs a local audio.cpp ASR GGUF (AUDIOCPP_ASR_MODEL); no CI downloads"]
fn transcribes_local_asr_model() {
    let Some(model) = std::env::var_os("AUDIOCPP_ASR_MODEL").map(std::path::PathBuf::from) else {
        eprintln!("skip: AUDIOCPP_ASR_MODEL not set");
        return;
    };
    let family = std::env::var("AUDIOCPP_ASR_FAMILY")
        .unwrap_or_else(|_| crate::AUDIOCPP_DEFAULT_FAMILY.into());
    let stt = AudioCppStt::load(&model, &family).expect("load");
    let tree = vendored_tree();
    let bytes =
        std::fs::read(tree.join("assets/resources/sample_16k.wav")).expect("bundled speech");
    let (rate, pcm) = super::super::decode_wav(&bytes).expect("decode wav");
    let transcript = stt
        .transcribe(
            &pcm,
            rate,
            &TranscribeRequest {
                model: model.display().to_string(),
                language: None,
                translate: false,
            },
        )
        .expect("transcribe");
    assert_eq!(transcript.backend_id, format!("{BACKEND_ID}:{family}"));
    assert!(!transcript.text.is_empty(), "non-empty transcript");
}
