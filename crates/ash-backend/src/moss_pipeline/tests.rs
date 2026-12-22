use super::*;
use crate::dit::DitBlockWeights;
use crate::llm::qwen35::{ProjectionWeight, Qwen35GdnWeights, Qwen35LayerWeights};
use crate::moss_image::MossTextWeights;
use crate::moss_manifest::{Component, MossFlavor, MossGeometry};
use crate::moss_vae::flux2_spec;
use crate::tokenizer::{
    SpecialTokenMeta, Tokenizer, TokenizerMetadata, UnigramAsset, UnigramToken,
};
use std::path::PathBuf;

fn values(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|index| (((index + seed * 7) % 11) as f32 - 5.0) * 0.01)
        .collect()
}

fn manifest() -> MossManifest {
    let component = || Component {
        path: PathBuf::from("component.safetensors"),
        sha256: "00".repeat(32),
        license: "MIT".to_owned(),
    };
    MossManifest {
        flavor: MossFlavor::Base,
        geometry: MossGeometry {
            width: 4,
            depth: 2,
            text_width: 4,
            latent_channels: 128,
        },
        dit: component(),
        qwen: component(),
        vae: component(),
        tokenizer: component(),
    }
}

fn tokenizer() -> Tokenizer {
    let asset = UnigramAsset {
        tokens: ["<bos>", "<eos>", "<unk>", "<user_start>", "<user_end>", "a"]
            .into_iter()
            .map(|text| UnigramToken {
                token: text.to_owned(),
                score: -1.0,
            })
            .collect(),
    };
    let metadata = TokenizerMetadata {
        specials: ["bos", "eos", "unk", "user_start", "user_end"]
            .into_iter()
            .enumerate()
            .map(|(id, name)| SpecialTokenMeta {
                name: name.to_owned(),
                id: id as u32,
            })
            .collect(),
        ..TokenizerMetadata::default()
    };
    Tokenizer::qwen35(asset, metadata).expect("qwen35 tokenizer")
}

fn qwen_geometry() -> Qwen35Geometry {
    Qwen35Geometry {
        hidden: 4,
        heads: 1,
        kv_heads: 1,
        head_dim: 4,
        rotary_dim: 4,
        theta: 10_000.0,
        eps: 1e-5,
        gdn_kernel: 3,
        gdn_key_heads: 0,
        gdn_value_heads: 0,
        gdn_head_dim: 0,
        ffn_width: 8,
        max_tokens: 16,
    }
}

fn qwen_weights() -> Qwen35DenseWeights {
    Qwen35DenseWeights {
        embedding: values(8 * 4, 1),
        layers: (0..2)
            .map(|index| Qwen35LayerWeights {
                pre_norm: vec![1.0; 4],
                ffn_norm: vec![1.0; 4],
                gdn: Some(Qwen35GdnWeights {
                    qkv: ProjectionWeight::from(values(4 * 12, 2 + index)),
                    conv: values(12 * 3, 4 + index),
                    conv_bias: values(12, 13 + index),
                    gate: ProjectionWeight::from(values(4 * 4, 6 + index)),
                    beta: ProjectionWeight::from(values(4 * 4, 8 + index)),
                    alpha: ProjectionWeight::from(values(4 * 4, 10 + index)),
                    a: vec![-1.0],
                    dt: values(1, 14 + index),
                    out: ProjectionWeight::from(values(4 * 4, 12 + index)),
                    norm: Vec::new(),
                }),
                attention: None,
                gate_up: ProjectionWeight::from(values(4 * 16, 14 + index)),
                down: ProjectionWeight::from(values(8 * 4, 16 + index)),
            })
            .collect(),
        final_norm: vec![1.0; 4],
        output_head: None,
    }
}

fn stack() -> MossStackWeights {
    let text = || MossTextWeights {
        qkv: values(4 * 12, 20),
        out: values(4 * 4, 21),
        ffn: values(4 * 16, 22),
        ffn_down: values(8 * 4, 23),
    };
    let block = || DitBlockWeights {
        ada: values(4 * 24, 24),
        qkv: values(4 * 12, 25),
        qk_gain: vec![1.0; 4],
        out: values(4 * 4, 26),
        ffn: values(4 * 16, 27),
        ffn_down: values(8 * 4, 28),
    };
    MossStackWeights {
        time0: values(4 * 4, 29),
        time2: values(4 * 4, 30),
        head: values(4 * 8, 31),
        text: [text(), text()],
        blocks: vec![block(), block()],
        latent_in: values(128 * 4, 33),
        final_linear: values(4 * 128, 32),
    }
}

fn pipeline() -> MossSdPipeline {
    let config = MossTinyConfig {
        width: 4,
        heads: 1,
        head_dim: 4,
        ffn_width: 8,
        freq_dim: 4,
        height: 1,
        width_sites: 1,
        latent_channels: 128,
    };
    let shapes = vae_geometry(1, 1, 1).expect("vae shapes");
    MossSdPipeline::from_spec(
        MossConditioningSpec {
            text_width: 4,
            max_tokens: 16,
        },
        &manifest(),
        config,
        MossFlowConfig::default(),
        qwen_geometry(),
        qwen_weights(),
        vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        stack(),
        OwnedAdapterWeights::synthetic(flux2_spec(), &shapes),
        tokenizer(),
    )
    .expect("pipeline")
}

fn request() -> Txt2ImgRequest {
    Txt2ImgRequest {
        prompt: "a".to_owned(),
        seed: 7,
        steps: 2,
        width: 32,
        height: 32,
        model_slug: "moss:base".to_owned(),
        clip: None,
        vae: None,
        sampler: None,
        scheduler: None,
        cfg_scale: Some(1.0),
        negative_prompt: Some("a".to_owned()),
        loras: None,
        init_image: None,
        mask_image: None,
        strength: None,
        hires: None,
        control_net: None,
        control_image: None,
        controlnet_strength: None,
        control_type: None,
    }
}

#[test]
fn moss_pipeline_generates_deterministic_rgba() {
    let pipeline = pipeline();
    let flag = AtomicBool::new(false);
    let first = pipeline.generate(&request(), &flag).expect("first image");
    let second = pipeline.generate(&request(), &flag).expect("second image");
    assert_eq!(first.width, 32);
    assert_eq!(first.height, 32);
    assert_eq!(first.rgba.len(), 32 * 32 * 4);
    assert_eq!(first.rgba, second.rgba);
    flag.store(true, Ordering::Release);
    assert_eq!(
        pipeline.generate(&request(), &flag).unwrap_err(),
        SdError::Cancelled
    );
}

#[test]
fn moss_pipeline_refuses_unsupported_requests() {
    let pipeline = pipeline();
    let flag = AtomicBool::new(false);
    let mut req = request();
    req.height = 48;
    assert!(pipeline.generate(&req, &flag).is_err());
    let mut req = request();
    req.cfg_scale = Some(2.0);
    req.negative_prompt = None;
    assert!(pipeline.generate(&req, &flag).is_err());
}

#[test]
fn moss_pipeline_allows_unequal_prompt_lengths() {
    let pipeline = pipeline();
    let flag = AtomicBool::new(false);
    let mut req = request();
    req.prompt = "a b".to_owned();
    req.negative_prompt = None;
    let image = pipeline
        .generate(&req, &flag)
        .expect("cfg one without negative");
    assert_eq!(image.rgba.len(), 32 * 32 * 4);

    req.cfg_scale = Some(2.0);
    req.negative_prompt = Some("b".to_owned());
    pipeline
        .generate(&req, &flag)
        .expect("unequal negative rows");
}
