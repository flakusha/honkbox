//! Pure KV-cache guidance from GGUF metadata (FEAT-llm-landscape-kv-context-guidance).
//!
//! This is arithmetic over the header, not a runtime setting: honkbox never
//! clamps a caller's `max_tokens` or context request. The CLI prints the
//! suggestion so the operator can choose a context/KV pair deliberately.

use crate::{GgufMetadata, ModelFileMetadata};

/// Runtime room held back for activations, compute buffers and the server
/// itself before any KV estimate is made (1 GiB).
pub const RUNTIME_RESERVE_BYTES: u64 = 1 << 30;
/// Below this context a suggestion is not useful.
pub const MIN_CONTEXT: u64 = 4096;

/// KV element types in fidelity order, with integer bytes-per-element
/// numerator/denominator (`q4_0` packs two values per byte).
const CANDIDATES: [(&str, u128, u128); 3] = [("f16", 2, 2), ("q8_0", 1, 1), ("q4_0", 1, 2)];

/// One honest suggestion for a VRAM budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvGuidance {
    /// Suggested maximum context in tokens, never above the native context.
    pub context: u64,
    /// KV cache element type that fits that context.
    pub kv_quant: &'static str,
    /// Estimated KV bytes at the suggested context.
    pub kv_bytes: u64,
    /// The model's native (training) context from the header.
    pub native_context: u64,
}

/// Suggest a context bound and KV quant type for `weight_bytes` of weights
/// in a `budget_bytes` VRAM envelope. Prefers the highest-fidelity type
/// that fits the native context; otherwise picks the type with the longest
/// fitting context. `None` when the header lacks geometry, the weights
/// leave no KV room, or no type reaches [`MIN_CONTEXT`].
#[must_use]
pub fn kv_guidance(
    metadata: &GgufMetadata,
    weight_bytes: u64,
    budget_bytes: u64,
) -> Option<KvGuidance> {
    let layers = metadata.arch.as_ref()?.block_count?;
    let geometry = metadata.geometry.as_ref()?;
    let kv_heads = geometry.head_count_kv.or(geometry.head_count)?;
    let kv_dim = geometry
        .key_length?
        .max(geometry.value_length.unwrap_or_default());
    let native_context = metadata.context_length?;
    if layers == 0 || kv_heads == 0 || kv_dim == 0 || native_context < MIN_CONTEXT {
        return None;
    }
    let available = budget_bytes.checked_sub(weight_bytes.checked_add(RUNTIME_RESERVE_BYTES)?)?;
    // K and V, every layer, every KV head, `kv_dim` wide.
    let per_token = u128::from(layers) * u128::from(kv_heads) * u128::from(kv_dim) * 2;
    let mut best: Option<(u64, &'static str, u128)> = None;
    for (label, num, den) in CANDIDATES {
        let bytes_per_token = per_token * num / den;
        if bytes_per_token == 0 {
            continue;
        }
        let fits = u128::from(available) / bytes_per_token;
        if fits < u128::from(MIN_CONTEXT) {
            continue;
        }
        if fits >= u128::from(native_context) {
            return Some(KvGuidance {
                context: native_context,
                kv_quant: label,
                kv_bytes: u64::try_from(
                    (u128::from(native_context) * bytes_per_token).min(u128::from(u64::MAX)),
                )
                .unwrap_or(u64::MAX),
                native_context,
            });
        }
        if best.is_none_or(|(context, _, _)| fits > u128::from(context)) {
            best = Some((
                u64::try_from(fits.min(u128::from(u64::MAX))).unwrap_or(u64::MAX),
                label,
                bytes_per_token,
            ));
        }
    }
    let (context, label, bytes_per_token) = best?;
    Some(KvGuidance {
        kv_bytes: u64::try_from((u128::from(context) * bytes_per_token).min(u128::from(u64::MAX)))
            .unwrap_or(u64::MAX),
        context,
        kv_quant: label,
        native_context,
    })
}

/// Guidance for a catalog entry's probed metadata, or `None` when the file
/// has no GGUF geometry (safetensors, unreadable header, draft sidecar).
#[must_use]
pub fn kv_guidance_for(
    metadata: Option<&ModelFileMetadata>,
    weight_bytes: u64,
    budget_bytes: u64,
) -> Option<KvGuidance> {
    match metadata {
        Some(ModelFileMetadata::Gguf(meta)) => kv_guidance(meta, weight_bytes, budget_bytes),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{GgufHeader, qwen4_35b_a3b};

    fn probe(header: &GgufHeader) -> GgufMetadata {
        static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = honkbox_residency::bucket_dir("kv-guidance")
            .expect("kv guidance bucket")
            .join(format!(
                "{}-{}-{}.gguf",
                std::process::id(),
                header.kvs.len(),
                seq
            ));
        std::fs::write(&path, header.bytes()).expect("write fixture");
        let metadata = crate::probe_model_file(&path);
        std::fs::remove_file(&path).ok();
        match metadata {
            Some(ModelFileMetadata::Gguf(meta)) => meta,
            other => panic!("expected gguf metadata, got {other:?}"),
        }
    }

    fn qwen4_header() -> GgufHeader {
        qwen4_35b_a3b()
            .u32("qwen4exp.attention.head_count", 16)
            .u32("qwen4exp.attention.head_count_kv", 2)
            .u32("qwen4exp.attention.key_length", 256)
            .u32("qwen4exp.attention.value_length", 256)
    }

    #[test]
    fn large_model_gets_a_budgeted_clamp_and_never_exceeds_native_context() {
        let meta = probe(&qwen4_header());
        let guidance = kv_guidance(&meta, 20 * (1 << 30), 24 * (1 << 30)).expect("guidance");
        assert_eq!(guidance.native_context, 1_048_576);
        assert!(guidance.context >= MIN_CONTEXT);
        assert!(guidance.context <= guidance.native_context);
        assert_eq!(
            guidance.kv_quant, "q4_0",
            "no higher fidelity fits this budget"
        );
        assert!(guidance.kv_bytes <= 3 * (1 << 30));
        assert!(
            kv_guidance(&meta, 20 * (1 << 30), 12 * (1 << 30)).is_none(),
            "20 GiB of weights cannot leave KV room on a 12 GiB card"
        );
    }

    #[test]
    fn highest_fidelity_that_fits_native_context_wins() {
        let header = crate::fixtures::landscape("qwen35", 24, 131_072, 15, "small")
            .u32("qwen35.attention.head_count_kv", 2)
            .u32("qwen35.attention.key_length", 128);
        let meta = probe(&header);
        let guidance = kv_guidance(&meta, 2 * (1 << 30), 24 * (1 << 30)).expect("guidance");
        assert_eq!(guidance.context, 131_072);
        assert_eq!(guidance.kv_quant, "f16");
        assert!(guidance.kv_bytes <= 21 * (1 << 30));
    }

    #[test]
    fn missing_geometry_and_oversized_weights_get_no_suggestion() {
        let plain = probe(
            &GgufHeader::new()
                .str("general.architecture", "llama")
                .u32("llama.context_length", 4096),
        );
        assert!(kv_guidance(&plain, 1 << 30, 24 * (1 << 30)).is_none());
        let meta = probe(&qwen4_header());
        assert!(kv_guidance(&meta, 30 * (1 << 30), 24 * (1 << 30)).is_none());
    }
}
