//! Cheap checkpoint-family detection from tensor names.
//!
//! The experimental ash backend currently implements a single SD 1.5-level
//! topology. SDXL shares the `UNet` prefix but adds adm conditioning and a
//! second text tower, so reporting it as "missing SD 1.5 keys" is wrong.

use crate::checkpoint::CheckpointMap;

/// Family recognised from header names only; no payload is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointFamily {
    /// SD 1.x single-file layout targeted by the current backend.
    Sd15,
    /// SD 2-base single-file layout with the 1024-wide `OpenCLIP` text tower.
    Sd2,
    /// SDXL: dual text towers, adm conditioning, 2048-wide context.
    Sdxl,
    /// No recognised marker; do not guess a family.
    Unknown,
}

impl CheckpointFamily {
    /// Short name used in CLI output.
    pub fn label(self) -> &'static str {
        match self {
            Self::Sd15 => "sd15",
            Self::Sd2 => "sd2",
            Self::Sdxl => "sdxl",
            Self::Unknown => "unknown",
        }
    }
}

const SDXL_MARKERS: [&str; 4] = [
    "model.diffusion_model.label_emb.0.0.weight",
    "conditioner.embedders.1.transformer.text_model.embeddings.token_embedding.weight",
    "cond_stage_model.1.transformer.text_model.embeddings.token_embedding.weight",
    // Real single-file SDXL (comfy/fooocus) OpenCLIP bigG tower.
    "conditioner.embedders.1.model.token_embedding.weight",
];

const SD15_MARKER: &str = "model.diffusion_model.input_blocks.0.0.weight";
/// Shared CLIP position embedding key. SD 1.5 is 768-wide; SD 2-base uses the
/// 1024-wide `OpenCLIP` tower (77 positions, 1024 hidden).
const CLIP_POSITION: &str =
    "cond_stage_model.transformer.text_model.embeddings.position_embedding.weight";
const CLIP_TOKENS: usize = 77;
const SD2_CLIP_HIDDEN: usize = 1024;

fn has_sd_unet_input(map: &CheckpointMap) -> bool {
    map.get(SD15_MARKER).is_some_and(|tensor| {
        tensor.shape.len() == 4
            && tensor.shape[1] == 4
            && tensor.shape[2] == 3
            && tensor.shape[3] == 3
    })
}

fn has_sd2_text_tower(map: &CheckpointMap) -> bool {
    map.get(CLIP_POSITION)
        .is_some_and(|tensor| tensor.shape == [CLIP_TOKENS, SD2_CLIP_HIDDEN])
}

/// Detect a family from tensor names and header shapes; no payload is read.
pub fn detect(map: &CheckpointMap) -> CheckpointFamily {
    if SDXL_MARKERS.iter().any(|key| map.get(key).is_some()) {
        CheckpointFamily::Sdxl
    } else if !has_sd_unet_input(map) {
        CheckpointFamily::Unknown
    } else if has_sd2_text_tower(map) {
        CheckpointFamily::Sd2
    } else {
        CheckpointFamily::Sd15
    }
}

#[cfg(test)]
#[path = "checkpoint_family/tests.rs"]
mod tests;
