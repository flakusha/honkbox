//! `[llm]` keys: the `MoE` expert-cache knobs (TASK-llm-moe-cache-exposure).
//!
//! `moe_cache_mib` (env `HONKBOX_LLM_MOE_CACHE_MIB`) maps to
//! `llama_context_params.moe_cache_size` (0 = disabled, absent = upstream
//! default); `moe_cache_cpu_share` (env `HONKBOX_LLM_MOE_CACHE_CPU_SHARE`)
//! maps to `llama_context_params.moe_cache_cpu_share`, a share in
//! `[0.0, 1.0]` of cache misses computed on the CPU (upstream
//! `--moe-cache-cpu-share`, #30966). Both are config-only (design decision
//! in TASK-llm-inference-feature-gating: load-time placement, no request
//! override); wiring is gated by the `llm-moe-cache` cargo feature.
//!
//! `kv_cache_quant` (env `HONKBOX_LLM_KV_CACHE_QUANT`, TASK-llm-kv-type-
//! widening) is the GLOBAL KV element-type default; a per-slug
//! `[[models.entry]] cache.kv_quant` still wins (the more specific knob),
//! and a validated request override (`features.kv_cache_quant`) wins over
//! both — but only within the types `/v1/capabilities` advertises
//! (config default < request override, never above advertised).
//!
//! `spec_decode` (env `HONKBOX_LLM_SPEC_*`, TASK-llm-speculative-model-
//! draft) is the model-based speculative-decoding block (`[llm.spec_decode]`:
//! `type` = `mtp`|`eagle3`|`dflash`, `n_draft_max`, `n_min`, `p_min`,
//! `draft_model`). Wrapper defaults (vendor/llama-cpp-4-0.12.0
//! `mtp.rs`/`eagle.rs`) are used verbatim: `n_min = 0`, `p_min = 0.0`
//! (upstream #23269+); `n_draft_max` defaults to 4. Config-only default:
//! a request enables it per call via `features.spec_decoding`, capped by
//! the configured `n_draft_max` (config default < request override, never
//! above the advertised bound).

use super::models::KvQuantConfig;

/// The spec-decode block as written (`[llm.spec_decode]`). Absent = the
/// feature stays off regardless of env fields (the env can only override
/// fields of a configured block, never silently enable one).
#[derive(Debug, Clone, serde::Deserialize)]
pub(super) struct FileSpecDecode {
    /// Draft mechanism (`mtp` | `eagle3` | `dflash`); default `mtp`.
    #[serde(default, rename = "type")]
    pub(super) spec_type: Option<String>,
    /// Maximum tokens drafted per verification step; default 4.
    #[serde(default)]
    pub(super) n_draft_max: Option<u32>,
    /// Minimum draft tokens to propose; wrapper default 0.
    #[serde(default)]
    pub(super) n_min: Option<u32>,
    /// Greedy probability floor; wrapper default 0.0.
    #[serde(default)]
    pub(super) p_min: Option<f32>,
    /// Separate draft GGUF for `eagle3`/`dflash`.
    #[serde(default)]
    pub(super) draft_model: Option<String>,
}

/// Env overrides for the spec-decode block (`HONKBOX_LLM_SPEC_*`). Owned
/// strings: the values come straight out of `std::env::var` at the call site.
#[allow(clippy::struct_field_names)]
#[derive(Debug, Default, Clone)]
pub(super) struct SpecEnv {
    /// `HONKBOX_LLM_SPEC_TYPE`.
    pub env_type: Option<String>,
    /// `HONKBOX_LLM_SPEC_N_DRAFT_MAX`.
    pub env_n_draft_max: Option<String>,
    /// `HONKBOX_LLM_SPEC_N_MIN`.
    pub env_n_min: Option<String>,
    /// `HONKBOX_LLM_SPEC_P_MIN`.
    pub env_p_min: Option<String>,
    /// `HONKBOX_LLM_SPEC_DRAFT_MODEL`.
    pub env_draft_model: Option<String>,
}

/// The resolved `[llm]` settings.
// `Copy` had to go with the spec-decode block (it owns a `PathBuf`); field
// copies at the use sites are unchanged.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LlmSettings {
    /// `[llm] moe_cache_mib`: the expert-cache budget in MiB; `0` =
    /// disabled; `None` = auto (spare ledger VRAM when measurable) / the
    /// upstream default when no figure is available.
    pub moe_cache_mib: Option<u64>,
    /// `[llm] moe_cache_cpu_share`: the CPU-compute share of cache misses
    /// in `[0.0, 1.0]`; `None` = upstream default (all uploaded).
    pub moe_cache_cpu_share: Option<f32>,
    /// `[llm] kv_cache_quant`: the global KV element-type default; `None`
    /// keeps the backend default (`f16`). A per-slug
    /// `[[models.entry]] cache.kv_quant` wins over this, and a validated
    /// request override wins over both.
    pub kv_cache_quant: Option<KvQuantConfig>,
    /// `[llm] prefix_kv_reuse`: opt-in cross-request prefix/KV reuse store
    /// (TASK-llm-prefix-kv-reuse). Default off: absent configuration means
    /// per-request fresh contexts. Bounded by `[models] vram_budget_bytes`.
    /// per-request fresh contexts. Bounded by `[models] vram_budget_bytes`.
    pub prefix_kv_reuse: bool,
    /// `[llm.spec_decode]`: the model-based speculative-decoding default
    /// (`None` = off; the generation loop is unchanged). A request enables
    /// it per call via `features.spec_decoding`, capped by the configured
    /// `n_draft_max`. Only honored by a build with the `llm-spec-decode`
    /// cargo feature; a build without it refuses a configured block loudly
    /// at load (the worker-side `LlamaCppLlm::load` refusal).
    pub spec_decode: Option<honkbox_llm_worker::SpecDecodeSettings>,
    /// `[llm] backend`: the preferred `serve` backend spelling; the
    /// explicit `--llm-backend` flag wins, and `None` keeps the CLI default
    /// (`stub`). Validated by the backend layer at startup.
    pub backend: Option<String>,
}

impl LlmSettings {
    /// The worker-side knobs for one load (see
    /// `honkbox_llm_worker::MoeCacheSettings`).
    #[must_use]
    pub fn moe_settings(&self) -> honkbox_llm_worker::MoeCacheSettings {
        honkbox_llm_worker::MoeCacheSettings {
            bytes: self
                .moe_cache_mib
                .map(|mib| mib.saturating_mul(1024 * 1024)),
            cpu_share: self.moe_cache_cpu_share,
        }
    }
}

/// The `[llm]` table as written.
// `Copy` had to go with the spec-decode block (it owns a `String`).
#[derive(Debug, Default, Clone, serde::Deserialize)]
pub(super) struct FileLlm {
    /// The expert-cache budget in MiB (0 = disabled).
    #[serde(default)]
    pub(super) moe_cache_mib: Option<u64>,
    /// The CPU-compute share of cache misses in `[0.0, 1.0]`.
    #[serde(default)]
    pub(super) moe_cache_cpu_share: Option<f32>,
    /// The global KV element-type default (`f16`/`q8_0`/`q4_0`/`bf16`/
    /// `iq4_nl`; lowercase, as configured).
    #[serde(default)]
    pub(super) kv_cache_quant: Option<KvQuantConfig>,
    /// The `[llm] prefix_kv_reuse` key (default off).
    #[serde(default)]
    pub(super) prefix_kv_reuse: Option<bool>,
    /// The speculative-decoding block (absent = off).
    #[serde(default)]
    pub(super) spec_decode: Option<FileSpecDecode>,
    /// The preferred serve backend (one of the `--llm-backend` values).
    #[serde(default)]
    pub(super) backend: Option<String>,
}

/// Resolve the `[llm]` settings: file keys → env overrides. Invalid env
/// values keep the file value as a caller-visible warning (the GC/artifact
/// pattern); an out-of-range FILE value is a fatal config error.
#[allow(clippy::needless_pass_by_value)]
pub(super) fn llm_settings(
    file: FileLlm,
    mib_env: Option<&str>,
    share_env: Option<&str>,
    quant_env: Option<&str>,
    warnings: &mut Vec<String>,
) -> Result<LlmSettings, String> {
    let mut moe_cache_mib = file.moe_cache_mib;
    if let Some(raw) = mib_env
        && !raw.is_empty()
    {
        match raw.parse::<u64>() {
            Ok(value) => moe_cache_mib = Some(value),
            Err(_) => warnings.push(format!(
                "[llm] ignoring invalid HONKBOX_LLM_MOE_CACHE_MIB {raw:?}: not a u64"
            )),
        }
    }
    let mut moe_cache_cpu_share = file.moe_cache_cpu_share;
    if let Some(raw) = share_env
        && !raw.is_empty()
    {
        match raw.parse::<f32>() {
            Ok(value) => moe_cache_cpu_share = Some(value),
            Err(_) => warnings.push(format!(
                "[llm] ignoring invalid HONKBOX_LLM_MOE_CACHE_CPU_SHARE {raw:?}: not an f32"
            )),
        }
    }
    if let Some(share) = moe_cache_cpu_share
        && !(0.0..=1.0).contains(&share)
    {
        return Err(format!(
            "[llm] moe_cache_cpu_share must be in [0.0, 1.0], got {share}"
        ));
    }
    // Env override for the KV type: an unknown spelling keeps the file
    // value as a warning (the env pattern); an unknown FILE spelling is
    // rejected by serde as a fatal config error — the operator never
    // silently runs with a type they did not spell.
    let mut kv_cache_quant = file.kv_cache_quant;
    if let Some(raw) = quant_env
        && !raw.is_empty()
    {
        match <KvQuantConfig as serde::Deserialize>::deserialize(
            serde::de::value::StrDeserializer::<serde::de::value::Error>::new(raw),
        ) {
            Ok(value) => kv_cache_quant = Some(value),
            Err(_) => warnings.push(format!(
                "[llm] ignoring invalid HONKBOX_LLM_KV_CACHE_QUANT {raw:?}: not one of f16, q8_0, q4_0, bf16, iq4_nl"
            )),
        }
    }
    Ok(LlmSettings {
        moe_cache_mib,
        moe_cache_cpu_share,
        kv_cache_quant,
        prefix_kv_reuse: file.prefix_kv_reuse.unwrap_or(false),
        spec_decode: None,
        backend: file.backend,
    })
}

/// Resolve the `[llm.spec_decode]` block into worker settings. Absent block
/// = `None` (the env can only override fields of a configured block, never
/// silently enable one). Defaults follow the vendored wrapper (`n_min = 0`,
/// `p_min = 0.0`, upstream #23269+) with `n_draft_max = 4`. An invalid ENV
/// value keeps the file value as a warning; an out-of-range FILE value is a
/// fatal config error.
#[allow(clippy::too_many_lines)]
pub(super) fn spec_settings(
    file: Option<FileSpecDecode>,
    env: SpecEnv,
    warnings: &mut Vec<String>,
) -> Result<Option<honkbox_llm_worker::SpecDecodeSettings>, String> {
    use honkbox_llm_worker::{SpecDecodeSettings, SpecType};

    let Some(file) = file else {
        return Ok(None);
    };
    // Draft mechanism: file `type` key, env override. Unknown env spelling
    // keeps the file value (the env pattern); an unknown FILE spelling is
    // rejected by the string check here as a fatal config error.
    let mut spec_type = SpecType::Mtp;
    if let Some(raw) = file.spec_type.as_deref() {
        match SpecType::parse(raw) {
            Some(parsed) => spec_type = parsed,
            None => {
                return Err(format!(
                    "[llm] spec_decode.type must be one of mtp, eagle3, dflash, got {raw:?}"
                ));
            }
        }
    }
    if let Some(raw) = env.env_type
        && !raw.is_empty()
    {
        match SpecType::parse(&raw) {
            Some(parsed) => spec_type = parsed,
            None => warnings.push(format!(
                "[llm] ignoring invalid HONKBOX_LLM_SPEC_TYPE {raw:?}: not one of mtp, eagle3, dflash"
            )),
        }
    }
    let mut n_draft_max = file.n_draft_max.unwrap_or(4);
    if let Some(raw) = env.env_n_draft_max
        && !raw.is_empty()
    {
        match raw.parse::<u32>() {
            Ok(value) => n_draft_max = value,
            Err(_) => warnings.push(format!(
                "[llm] ignoring invalid HONKBOX_LLM_SPEC_N_DRAFT_MAX {raw:?}: not a u32"
            )),
        }
    }
    let mut n_min = file.n_min.unwrap_or(0);
    if let Some(raw) = env.env_n_min
        && !raw.is_empty()
    {
        match raw.parse::<u32>() {
            Ok(value) => n_min = value,
            Err(_) => warnings.push(format!(
                "[llm] ignoring invalid HONKBOX_LLM_SPEC_N_MIN {raw:?}: not a u32"
            )),
        }
    }
    let mut p_min = file.p_min.unwrap_or(0.0);
    if let Some(raw) = env.env_p_min
        && !raw.is_empty()
    {
        match raw.parse::<f32>() {
            Ok(value) => p_min = value,
            Err(_) => warnings.push(format!(
                "[llm] ignoring invalid HONKBOX_LLM_SPEC_P_MIN {raw:?}: not an f32"
            )),
        }
    }
    let mut draft_model = file.draft_model.map(std::path::PathBuf::from);
    if let Some(raw) = env.env_draft_model
        && !raw.is_empty()
    {
        draft_model = Some(std::path::PathBuf::from(raw));
    }
    // Range checks: out-of-range FILE values are fatal, out-of-range ENV
    // values were already folded in above and range-check here too (the
    // operator set them explicitly; staying silent would run a knob they
    // did not spell).
    if n_draft_max == 0 {
        return Err("[llm] spec_decode.n_draft_max must be >= 1".to_owned());
    }
    if n_min > n_draft_max {
        return Err(format!(
            "[llm] spec_decode.n_min ({n_min}) must be <= n_draft_max ({n_draft_max})"
        ));
    }
    if !(0.0..1.0).contains(&p_min) {
        return Err(format!(
            "[llm] spec_decode.p_min must be in [0.0, 1.0), got {p_min}"
        ));
    }
    Ok(Some(SpecDecodeSettings {
        spec_type,
        n_draft_max,
        n_min,
        p_min,
        draft_model,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_keys_and_env_overrides_resolve() {
        let mut warnings = Vec::new();
        let settings = llm_settings(
            FileLlm {
                moe_cache_mib: Some(256),
                moe_cache_cpu_share: Some(0.5),
                kv_cache_quant: None,
                prefix_kv_reuse: None,
                spec_decode: None,
                backend: None,
            },
            None,
            None,
            None,
            &mut warnings,
        )
        .expect("valid settings");
        assert_eq!(settings.moe_cache_mib, Some(256));
        assert_eq!(settings.moe_cache_cpu_share, Some(0.5));
        assert_eq!(warnings.len(), 0);
        // Env wins over the file key.
        let settings = llm_settings(
            FileLlm {
                moe_cache_mib: Some(256),
                moe_cache_cpu_share: None,
                kv_cache_quant: None,
                prefix_kv_reuse: None,
                spec_decode: None,
                backend: None,
            },
            Some("1024"),
            Some("0.25"),
            None,
            &mut warnings,
        )
        .expect("valid settings");
        assert_eq!(settings.moe_cache_mib, Some(1024));
        assert_eq!(settings.moe_cache_cpu_share, Some(0.25));
    }

    #[test]
    fn invalid_env_warns_and_keeps_file_value() {
        let mut warnings = Vec::new();
        let settings = llm_settings(
            FileLlm {
                moe_cache_mib: Some(64),
                moe_cache_cpu_share: None,
                kv_cache_quant: None,
                prefix_kv_reuse: None,
                spec_decode: None,
                backend: None,
            },
            Some("not-a-number"),
            Some(""),
            None,
            &mut warnings,
        )
        .expect("valid settings");
        assert_eq!(settings.moe_cache_mib, Some(64));
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("HONKBOX_LLM_MOE_CACHE_MIB"));
    }

    #[test]
    fn out_of_range_share_is_a_fatal_config_error() {
        let mut warnings = Vec::new();
        let err = llm_settings(
            FileLlm {
                moe_cache_mib: None,
                moe_cache_cpu_share: Some(1.5),
                kv_cache_quant: None,
                prefix_kv_reuse: None,
                spec_decode: None,
                backend: None,
            },
            None,
            None,
            None,
            &mut warnings,
        )
        .expect_err("1.5 is out of range");
        assert!(err.contains("moe_cache_cpu_share"), "{err}");
    }

    #[test]
    fn moe_settings_maps_to_worker_knobs() {
        let settings = LlmSettings {
            moe_cache_mib: Some(2),
            moe_cache_cpu_share: Some(1.0),
            kv_cache_quant: None,
            prefix_kv_reuse: false,
            spec_decode: None,
            backend: None,
        };
        let moe = settings.moe_settings();
        assert_eq!(moe.bytes, Some(2 * 1024 * 1024));
        assert_eq!(moe.cpu_share, Some(1.0));
        // Unset settings map to unconfigured worker knobs.
        assert!(!LlmSettings::default().moe_settings().is_configured());
    }

    #[test]
    fn kv_cache_quant_file_key_and_env_override_resolve() {
        let mut warnings = Vec::new();
        let settings = llm_settings(
            FileLlm {
                moe_cache_mib: None,
                moe_cache_cpu_share: None,
                kv_cache_quant: Some(KvQuantConfig::Q8_0),
                prefix_kv_reuse: None,
                spec_decode: None,
                backend: None,
            },
            None,
            None,
            Some("q4_0"),
            &mut warnings,
        )
        .expect("valid settings");
        // Env wins over the file key.
        assert_eq!(settings.kv_cache_quant, Some(KvQuantConfig::Q4_0));
        assert_eq!(warnings.len(), 0);
    }

    #[test]
    fn invalid_kv_quant_env_warns_and_keeps_file_value() {
        let mut warnings = Vec::new();
        let settings = llm_settings(
            FileLlm {
                moe_cache_mib: None,
                moe_cache_cpu_share: None,
                kv_cache_quant: Some(KvQuantConfig::F16),
                prefix_kv_reuse: None,
                spec_decode: None,
                backend: None,
            },
            None,
            None,
            Some("q6_k"),
            &mut warnings,
        )
        .expect("valid settings");
        assert_eq!(settings.kv_cache_quant, Some(KvQuantConfig::F16));
        assert_eq!(warnings.len(), 1);
        assert!(
            warnings[0].contains("HONKBOX_LLM_KV_CACHE_QUANT"),
            "{warnings:?}"
        );
    }

    #[test]
    fn valid_kv_quant_env_spellings_resolve() {
        for spelling in ["f16", "q8_0", "q4_0", "bf16", "iq4_nl"] {
            let mut warnings = Vec::new();
            let settings = llm_settings(
                FileLlm::default(),
                None,
                None,
                Some(spelling),
                &mut warnings,
            )
            .expect("valid spelling");
            assert!(settings.kv_cache_quant.is_some(), "{spelling}");
            assert_eq!(warnings.len(), 0);
        }
    }

    #[test]
    fn spec_decode_absent_block_stays_off() {
        let mut warnings = Vec::new();
        let spec =
            spec_settings(None, SpecEnv::default(), &mut warnings).expect("absent block is valid");
        assert!(spec.is_none());
        assert_eq!(warnings.len(), 0);
    }

    #[test]
    fn spec_decode_file_block_resolves_with_wrapper_defaults() {
        let mut warnings = Vec::new();
        let spec = spec_settings(
            Some(FileSpecDecode {
                spec_type: Some("mtp".to_owned()),
                n_draft_max: None,
                n_min: None,
                p_min: None,
                draft_model: None,
            }),
            SpecEnv::default(),
            &mut warnings,
        )
        .expect("valid block");
        let spec = spec.expect("a present block configures spec decoding");
        assert_eq!(spec.spec_type, honkbox_llm_worker::SpecType::Mtp);
        assert_eq!(spec.n_draft_max, 4, "server default");
        assert_eq!(spec.n_min, 0, "wrapper default");
        assert_eq!(
            spec.p_min.to_bits(),
            0.0_f32.to_bits(),
            "wrapper default (upstream #23269+)"
        );
        assert!(spec.draft_model.is_none());
        assert_eq!(warnings.len(), 0);
    }

    #[test]
    fn spec_decode_env_overrides_file_fields() {
        let mut warnings = Vec::new();
        let spec = spec_settings(
            Some(FileSpecDecode {
                spec_type: Some("mtp".to_owned()),
                n_draft_max: Some(4),
                n_min: None,
                p_min: Some(0.0),
                draft_model: None,
            }),
            SpecEnv {
                env_type: Some("eagle3".to_owned()),
                env_n_draft_max: Some("8".to_owned()),
                env_n_min: Some("1".to_owned()),
                env_p_min: Some("0.5".to_owned()),
                env_draft_model: Some("/tmp/draft.gguf".to_owned()),
            },
            &mut warnings,
        )
        .expect("valid block");
        let spec = spec.expect("configured");
        assert_eq!(spec.spec_type, honkbox_llm_worker::SpecType::Eagle3);
        assert_eq!(spec.n_draft_max, 8);
        assert_eq!(spec.n_min, 1);
        assert_eq!(spec.p_min.to_bits(), 0.5_f32.to_bits());
        assert_eq!(
            spec.draft_model.as_deref(),
            Some(std::path::Path::new("/tmp/draft.gguf"))
        );
        assert_eq!(warnings.len(), 0);
    }

    #[test]
    fn spec_decode_invalid_env_warns_and_keeps_file_value() {
        let mut warnings = Vec::new();
        let spec = spec_settings(
            Some(FileSpecDecode {
                spec_type: Some("mtp".to_owned()),
                n_draft_max: Some(4),
                n_min: None,
                p_min: None,
                draft_model: None,
            }),
            SpecEnv {
                env_type: Some("gpt".to_owned()),
                env_n_draft_max: Some("many".to_owned()),
                env_n_min: None,
                env_p_min: None,
                env_draft_model: None,
            },
            &mut warnings,
        )
        .expect("invalid env is a warning, not fatal");
        let spec = spec.expect("configured");
        assert_eq!(spec.spec_type, honkbox_llm_worker::SpecType::Mtp);
        assert_eq!(spec.n_draft_max, 4);
        assert_eq!(warnings.len(), 2, "both invalid env fields warn");
    }

    #[test]
    fn spec_decode_out_of_range_file_values_are_fatal() {
        let mut warnings = Vec::new();
        let err = spec_settings(
            Some(FileSpecDecode {
                spec_type: Some("spark".to_owned()),
                n_draft_max: None,
                n_min: None,
                p_min: None,
                draft_model: None,
            }),
            SpecEnv::default(),
            &mut warnings,
        )
        .expect_err("unknown type spelling is fatal");
        assert!(err.contains("spec_decode.type"), "{err}");

        let mut warnings = Vec::new();
        let err = spec_settings(
            Some(FileSpecDecode {
                spec_type: None,
                n_draft_max: Some(2),
                n_min: Some(3),
                p_min: None,
                draft_model: None,
            }),
            SpecEnv::default(),
            &mut warnings,
        )
        .expect_err("n_min above n_draft_max is fatal");
        assert!(err.contains("n_min"), "{err}");

        let mut warnings = Vec::new();
        let err = spec_settings(
            Some(FileSpecDecode {
                spec_type: None,
                n_draft_max: None,
                n_min: None,
                p_min: Some(1.0),
                draft_model: None,
            }),
            SpecEnv::default(),
            &mut warnings,
        )
        .expect_err("p_min must stay below 1.0");
        assert!(err.contains("p_min"), "{err}");
    }

    #[test]
    fn spec_decode_file_toml_parses_nested_block() {
        let file: FileLlm = serde_json::from_str(
            r#"{"spec_decode": {"type": "eagle3", "n_draft_max": 6, "draft_model": "d.gguf"}}"#,
        )
        .expect("nested block parses");
        let spec = file.spec_decode.expect("block present");
        assert_eq!(spec.spec_type.as_deref(), Some("eagle3"));
        assert_eq!(spec.n_draft_max, Some(6));
        assert_eq!(spec.draft_model.as_deref(), Some("d.gguf"));
        assert!(spec.n_min.is_none());
    }

    #[test]
    fn prefix_kv_reuse_file_key_parses() {
        let file: FileLlm =
            serde_json::from_str(r#"{"prefix_kv_reuse": true}"#).expect("key parses");
        assert_eq!(file.prefix_kv_reuse, Some(true));
        let file: FileLlm = serde_json::from_str("{}").expect("absent key parses");
        assert_eq!(file.prefix_kv_reuse, None);
    }

    #[test]
    fn backend_file_key_parses() {
        let file: FileLlm =
            serde_json::from_str(r#"{"backend": "llama-server"}"#).expect("key parses");
        assert_eq!(file.backend.as_deref(), Some("llama-server"));
        let file: FileLlm = serde_json::from_str("{}").expect("absent key parses");
        assert_eq!(file.backend, None);
    }
}
