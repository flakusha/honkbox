//! Disconnected Inkling-2-Mini schedule and admission contracts.
//!
//! Host-side synthetic f32 metadata only: no GGUF payload, tokenizer, device,
//! MoE, sampler or availability claim. The pinned Mini recipe places the loop
//! core at layers 6..=17 (12 layers, three passes) — the ticket's `[6,17)`
//! shorthand omits layer 17, which is also a global-attention layer.

use crate::VkError;

/// Physical layers in one Mini pass.
pub const LAYER_COUNT: usize = 24;
/// Prelude layers 0..=5.
pub const PRELUDE_END: usize = 6;
/// First core layer (inclusive).
pub const CORE_START: usize = 6;
/// One past the last core layer (layer 17 is included).
pub const CORE_END: usize = 18;
/// Coda layers 18..=23.
pub const CODA_START: usize = 18;
/// Shared-weight core passes per token.
pub const CORE_PASSES: usize = 3;
/// Global-attention layers; all other layers use a sliding window.
pub const GLOBAL_LAYERS: [usize; 4] = [5, 11, 17, 23];
/// Local attention window.
pub const LOCAL_WINDOW: usize = 1024;
/// Mini attention geometry: four query heads per two KV heads.
pub const Q_HEADS: usize = 24;
pub const KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;

/// One layer visit in the derived schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Visit {
    /// Logical layer index in `0..LAYER_COUNT`.
    pub layer: usize,
    /// Core pass, or `None` for prelude/coda visits.
    pub pass: Option<u8>,
    /// Phase (core carries its pass number).
    pub phase: Phase,
    /// Whether this layer uses global rather than sliding attention.
    pub global: bool,
    /// Distinct per-visit KV/conv state slot.
    pub slot: usize,
}

/// Which part of the three-phase traversal a visit belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Prelude,
    Core(u8),
    Coda,
}

/// All visits plus the count derived from the global-layer array.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Schedule {
    pub visits: Vec<Visit>,
    pub global_visits: usize,
}

fn named(field: &str, detail: impl std::fmt::Display) -> VkError {
    VkError::Device(format!("inkling2 schedule: {field} {detail}"))
}

/// Derive the 48-visit schedule and its eight global visits.
///
/// Wrong layer counts, pass counts or global-layer arrays are refused by name
/// before any visit is produced.
pub fn schedule(layer_count: usize, globals: &[usize], passes: usize) -> Result<Schedule, VkError> {
    if layer_count != LAYER_COUNT {
        return Err(named(
            "layer_count",
            format!("{layer_count} must be {LAYER_COUNT}"),
        ));
    }
    if globals.len() != GLOBAL_LAYERS.len() {
        return Err(named(
            "global_layers",
            format!("length {} must be {}", globals.len(), GLOBAL_LAYERS.len()),
        ));
    }
    for (index, (&got, &want)) in globals.iter().zip(GLOBAL_LAYERS.iter()).enumerate() {
        if got != want {
            return Err(named(
                &format!("global_layers[{index}]"),
                format!("{got} must be {want}"),
            ));
        }
    }
    if passes != CORE_PASSES {
        return Err(named("passes", format!("{passes} must be {CORE_PASSES}")));
    }

    let is_global = |layer| globals.contains(&layer);
    let core_layers = CORE_END - CORE_START;
    let mut visits = Vec::with_capacity(layer_count + passes * core_layers);
    for layer in 0..PRELUDE_END {
        visits.push(Visit {
            layer,
            pass: None,
            phase: Phase::Prelude,
            global: is_global(layer),
            slot: layer,
        });
    }
    for pass in 0..passes {
        for layer in CORE_START..CORE_END {
            let slot = if pass == 0 {
                layer
            } else {
                layer_count + (pass - 1) * core_layers + (layer - CORE_START)
            };
            #[allow(clippy::cast_possible_truncation)] // passes validated to CORE_PASSES (0..3)
            visits.push(Visit {
                layer,
                pass: Some(pass as u8),
                phase: Phase::Core(pass as u8),
                global: is_global(layer),
                slot,
            });
        }
    }
    for layer in CODA_START..layer_count {
        visits.push(Visit {
            layer,
            pass: None,
            phase: Phase::Coda,
            global: is_global(layer),
            slot: layer,
        });
    }
    let global_visits = visits.iter().filter(|visit| visit.global).count();
    Ok(Schedule {
        visits,
        global_visits,
    })
}

/// Admit only the text-only Mini identity; refuse every named variant.
pub fn admit(modality: &str, variant: &str) -> Result<(), VkError> {
    if modality != "text" {
        return Err(VkError::Device(format!(
            "inkling2: {modality} is unsupported (text only)"
        )));
    }
    match variant {
        "mini" | "" => Ok(()),
        "small" | "large" | "larger" | "6144-hidden" | "66-layer" => Err(VkError::Device(format!(
            "inkling2: larger variant {variant:?} is unsupported"
        ))),
        "dspark" => Err(VkError::Device(format!(
            "inkling2: DSpark ({variant:?}) is unsupported"
        ))),
        "uncensored" => Err(VkError::Device(
            "inkling2: uncensored adapters are never a default".into(),
        )),
        "image" | "vision" | "audio" => Err(VkError::Device(format!(
            "inkling2: {variant} is unsupported (text only)"
        ))),
        other => Err(VkError::Device(format!(
            "inkling2: variant {other:?} is unsupported (Mini text only)"
        ))),
    }
}

#[cfg(test)]
#[path = "spec/tests.rs"]
mod tests;
