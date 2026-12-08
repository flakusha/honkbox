//! Model-based speculative decoding types (TASK-llm-speculative-model-draft).
//!
//! The knobs cross the worker boundary un-gated so `LlmOptions`/`ChatRequest`
//! keep one shape in every build; the session wiring in `backend.rs` is
//! compiled only under the `spec-decode` feature, and a build without it
//! refuses a configured `[llm] spec_decode` loudly (the `moe-cache` pattern).
//! The ngram hook (`speculative.rs`) stays the draftless path — this module
//! never touches it.
//!
//! Wrapper defaults (vendor/llama-cpp-4-0.12.0/src/{mtp,eagle}.rs):
//! `n_min = 0`, `p_min = 0.0` (upstream #23269+). The config layer uses them
//! verbatim; `n_draft_max` defaults to 4 server-side (upstream CLI default is
//! 3 — model/quant dependent, measured before any default-on claim).

use std::path::PathBuf;

/// Which draft mechanism a speculative session uses.
///
/// The vendored wrapper has no shared enum: the type is chosen by the
/// constructor (`MtpSession` for the built-in MTP head, `Eagle3Session::
/// new_with_config`/`new_dflash_with_config` for a separate draft GGUF).
/// This enum is the config/request vocabulary that picks the constructor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpecType {
    /// The model's built-in multi-token-prediction head (`n_layer_nextn >
    /// 0`); draft context = same GGUF with `LlamaContextType::Mtp`.
    #[default]
    Mtp,
    /// EAGLE-3: a separate draft GGUF (`draft_model`), `Default` draft
    /// context.
    Eagle3,
    /// `DFlash`: also a separate draft GGUF; same protocol as EAGLE-3, a
    /// different constructor (`new_dflash_with_config`).
    Dflash,
}

impl SpecType {
    /// Every spec type, wire-vocabulary order.
    pub const ALL: [Self; 3] = [Self::Mtp, Self::Eagle3, Self::Dflash];

    /// The lowercase wire/config vocabulary (`mtp`, `eagle3`, `dflash`).
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Mtp => "mtp",
            Self::Eagle3 => "eagle3",
            Self::Dflash => "dflash",
        }
    }

    /// Parse the lowercase wire/config vocabulary ([`Self::label`]).
    #[must_use]
    pub fn parse(label: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|spec| spec.label() == label)
    }
}

/// A draft/target pairing seen in the 2026-H2 shortlist survey. The
/// registry classifies the draft GGUF; this enum is the worker-side
/// admission key. Every pairing is either accepted or loudly refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftPairing {
    /// ggml-org Qwen4 MTP sidecar (`qwen4exp` arch + `nextn_predict_layers`).
    Qwen4MtpSidecar,
    /// Mistral-Small-4 EAGLE draft pair.
    MistralEagle,
    /// z-lab `DFlash2` sidecar (`dflash` arch, `dflash2` file-name token).
    Dflash2,
    /// NVIDIA-issued tiny draft pair (e.g. Qwen3.5-4B target).
    NvidiaDraftPair,
}

impl DraftPairing {
    /// All surveyed pairings, stable wire/documentation order.
    pub const ALL: [Self; 4] = [
        Self::Qwen4MtpSidecar,
        Self::MistralEagle,
        Self::Dflash2,
        Self::NvidiaDraftPair,
    ];

    /// Short stable label for logs and the operator matrix.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Qwen4MtpSidecar => "qwen4-mtp-sidecar",
            Self::MistralEagle => "mistral-eagle",
            Self::Dflash2 => "dflash2",
            Self::NvidiaDraftPair => "nvidia-draft-pair",
        }
    }

    /// Spec mechanism this pairing needs, if this worker wires it.
    #[must_use]
    pub fn spec_type(self) -> Option<SpecType> {
        match self {
            Self::Qwen4MtpSidecar => None,
            Self::MistralEagle | Self::NvidiaDraftPair => Some(SpecType::Eagle3),
            Self::Dflash2 => Some(SpecType::Dflash),
        }
    }
}

/// Admission result for one draft pairing: accepted with the mechanism, or
/// refused with a reason that names the missing configuration/unsupported
/// wiring. There is no third, silent-fallback state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairingDecision {
    /// The worker can wire this pairing with the configured settings.
    Accepted(SpecType),
    /// Refused; the string is the actionable reason.
    Refused(&'static str),
}

impl PairingDecision {
    /// Whether the pairing is admitted.
    #[must_use]
    pub fn is_accepted(self) -> bool {
        matches!(self, Self::Accepted(_))
    }

    /// The refusal reason, when refused.
    #[must_use]
    pub fn reason(self) -> Option<&'static str> {
        match self {
            Self::Refused(reason) => Some(reason),
            Self::Accepted(_) => None,
        }
    }
}

/// Decide whether `settings` can serve `pairing`.
///
/// Qwen4 MTP sidecars are separate draft GGUFs; this worker wires only a
/// built-in MTP head (type `mtp` on the target) or EAGLE3/DFlash draft-model
/// sessions, so a sidecar is loudly refused rather than misrouted. The other
/// pairings require their mechanism and a configured `draft_model`; a miss
/// names the setting instead of falling back to plain decoding.
#[must_use]
pub fn accept_pairing(pairing: DraftPairing, settings: &SpecDecodeSettings) -> PairingDecision {
    if pairing == DraftPairing::Qwen4MtpSidecar {
        return PairingDecision::Refused(
            "Qwen4 MTP sidecar is a separate draft GGUF; this worker wires only a built-in MTP head (type=mtp on the target) or eagle3/dflash draft_model sessions",
        );
    }
    let Some(expected) = pairing.spec_type() else {
        return PairingDecision::Refused("unsupported draft pairing");
    };
    if settings.spec_type != expected {
        return PairingDecision::Refused(match pairing {
            DraftPairing::MistralEagle | DraftPairing::NvidiaDraftPair => {
                "Mistral/NVIDIA draft pairs require [llm.spec_decode] type = eagle3"
            }
            DraftPairing::Dflash2 => "DFlash2 drafts require [llm.spec_decode] type = dflash",
            DraftPairing::Qwen4MtpSidecar => "unsupported draft pairing",
        });
    }
    if settings.draft_model.is_none() {
        return PairingDecision::Refused(
            "[llm.spec_decode] draft_model must name the separate draft GGUF; no silent fallback",
        );
    }
    PairingDecision::Accepted(expected)
}

/// The configured speculative-decoding knobs (`[llm] spec_decode`,
/// `LlmOptions::spec_decode`). `None` = off; the generation loop is then
/// byte-for-byte the plain path.
#[derive(Debug, Clone, PartialEq)]
pub struct SpecDecodeSettings {
    /// Draft mechanism (`mtp` | `eagle3` | `dflash`).
    pub spec_type: SpecType,
    /// Maximum tokens drafted per verification step (`n_draft_max`,
    /// `n_max` upstream). The adaptive controller never exceeds this, and a
    /// per-request `features.spec_decoding.max_draft` caps it further.
    pub n_draft_max: u32,
    /// Minimum draft tokens to propose (`n_min`; wrapper default `0`).
    pub n_min: u32,
    /// Greedy probability floor for draft tokens (`p_min`; wrapper default
    /// `0.0` after upstream #23269).
    pub p_min: f32,
    /// Separate draft GGUF for [`SpecType::Eagle3`]/[`SpecType::Dflash`].
    /// Absent with those types: the request is refused with a named error.
    /// There is no silent fallback to MTP or to the plain decode loop.
    pub draft_model: Option<PathBuf>,
}

/// The per-request knob (`features.spec_decoding`), after admission
/// validation. `Some` on [`crate::ChatRequest::spec_decoding`] = speculative
/// decoding requested for this request; `None` = the plain path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SpecDecodeRequest {
    /// Per-request depth cap (`features.spec_decoding.max_draft`), already
    /// validated against the advertised bound. The controller never drafts
    /// more than this.
    pub max_draft: Option<u32>,
}

/// Per-run speculative counters, mirrored from `speculative.rs`'s
/// `DraftOutcome` (`drafted`/`accepted`). Reported on the response path
/// (trace log) for every speculative run — no silent fallback to
/// unverified text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SpecStats {
    /// Tokens proposed by the draft side across the run.
    pub drafted: u32,
    /// Prefix tokens the target verifier accepted across the run.
    pub accepted: u32,
}

impl SpecStats {
    /// Acceptance ratio in `[0.0, 1.0]` (`0.0` when nothing was drafted).
    #[must_use]
    pub fn acceptance(self) -> f32 {
        if self.drafted == 0 {
            0.0
        } else {
            #[allow(clippy::cast_precision_loss)]
            let ratio = self.accepted as f32 / self.drafted as f32;
            ratio
        }
    }
}

/// Adaptive draft-depth controller: raises the depth toward
/// `n_draft_max` while acceptance is at least [`RAISE_AT`], lowers it when
/// acceptance drops below [`LOWER_AT`], never below 1 and never above the
/// configured (and per-request capped) bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftDepth {
    current: u32,
    bound: u32,
}

/// Acceptance at or above this raises the depth one step.
pub const RAISE_AT: f32 = 0.6;
/// Acceptance below this lowers the depth one step.
pub const LOWER_AT: f32 = 0.3;

impl DraftDepth {
    /// Start at depth 1 (never drafting more than one unseen token until
    /// acceptance proves otherwise), bounded by the configured maximum.
    #[must_use]
    pub fn new(bound: u32) -> Self {
        Self {
            current: 1,
            bound: bound.max(1),
        }
    }

    /// The depth to draft with on the next step: the controller's current
    /// depth, additionally capped by the per-request bound (`min(1, cap)` —
    /// a request cap of 0 is meaningless and already rejected at admission).
    #[must_use]
    pub fn depth(self, request_cap: Option<u32>) -> u32 {
        match request_cap {
            Some(cap) => self.current.min(cap.max(1)),
            None => self.current,
        }
    }

    /// Fold one verification step's acceptance ratio into the controller.
    pub fn update(&mut self, acceptance: f32) {
        if acceptance >= RAISE_AT {
            self.current = (self.current + 1).min(self.bound);
        } else if acceptance < LOWER_AT {
            self.current = (self.current.saturating_sub(1)).max(1);
        }
    }

    /// Current controller depth (diagnostics).
    #[must_use]
    pub fn current(self) -> u32 {
        self.current
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_type_round_trips() {
        for spec in SpecType::ALL {
            assert_eq!(SpecType::parse(spec.label()), Some(spec));
        }
        assert_eq!(SpecType::parse("mtp"), Some(SpecType::Mtp));
        assert_eq!(SpecType::parse("nope"), None);
    }

    #[test]
    fn depth_starts_at_one_and_respects_the_bound() {
        let depth = DraftDepth::new(4);
        assert_eq!(depth.depth(None), 1);
        assert_eq!(depth.depth(Some(2)), 1);
        let zero = DraftDepth::new(0);
        assert_eq!(zero.depth(None), 1, "bound is clamped to at least 1");
    }

    #[test]
    fn depth_rises_while_acceptance_is_high() {
        let mut depth = DraftDepth::new(4);
        depth.update(0.9);
        assert_eq!(depth.current(), 2);
        depth.update(RAISE_AT);
        assert_eq!(depth.current(), 3);
        depth.update(0.99);
        depth.update(0.99);
        assert_eq!(depth.current(), 4, "never above the bound");
    }

    #[test]
    fn depth_falls_while_acceptance_is_low() {
        let mut depth = DraftDepth::new(4);
        depth.update(0.9);
        depth.update(0.9);
        assert_eq!(depth.current(), 3);
        depth.update(0.1);
        assert_eq!(depth.current(), 2);
        depth.update(0.29);
        depth.update(0.0);
        assert_eq!(depth.current(), 1, "never below 1");
        depth.update(0.0);
        assert_eq!(depth.current(), 1);
    }

    #[test]
    fn depth_holds_in_the_dead_band() {
        let mut depth = DraftDepth::new(4);
        depth.update(0.45);
        assert_eq!(depth.current(), 1, "between LOWER_AT and RAISE_AT");
        depth.update(0.6);
        assert_eq!(depth.current(), 2, "RAISE_AT itself raises");
        depth.update(0.3);
        assert_eq!(depth.current(), 2, "LOWER_AT itself holds");
    }

    #[test]
    fn request_cap_limits_the_effective_depth() {
        let mut depth = DraftDepth::new(4);
        depth.update(0.9);
        depth.update(0.9);
        depth.update(0.9);
        assert_eq!(depth.current(), 4);
        assert_eq!(depth.depth(Some(2)), 2, "request cap binds");
        assert_eq!(depth.depth(None), 4);
        assert_eq!(depth.depth(Some(0)), 1, "0 cap degenerates to 1");
    }

    #[test]
    fn acceptance_ratio_handles_the_empty_run() {
        assert_eq!(
            SpecStats::default().acceptance().to_bits(),
            0.0_f32.to_bits()
        );
        let stats = SpecStats {
            drafted: 4,
            accepted: 3,
        };
        assert!((stats.acceptance() - 0.75).abs() < 1e-6);
    }

    fn settings(spec_type: SpecType, with_draft: bool) -> SpecDecodeSettings {
        SpecDecodeSettings {
            spec_type,
            n_draft_max: 4,
            n_min: 0,
            p_min: 0.0,
            draft_model: with_draft.then(|| PathBuf::from("draft.gguf")),
        }
    }

    #[test]
    fn every_surveyed_pairing_is_accepted_or_loud_refused() {
        assert_eq!(DraftPairing::ALL.len(), 4);
        for pairing in DraftPairing::ALL {
            let settings = settings(pairing.spec_type().unwrap_or(SpecType::Mtp), true);
            let decision = accept_pairing(pairing, &settings);
            match pairing {
                DraftPairing::Qwen4MtpSidecar => {
                    let reason = decision.reason().expect("sidecar is refused");
                    assert!(reason.contains("separate draft GGUF"), "{reason}");
                    assert!(!decision.is_accepted());
                }
                _ => {
                    assert_eq!(
                        decision,
                        PairingDecision::Accepted(pairing.spec_type().expect("has a type"))
                    );
                }
            }
        }
    }

    #[test]
    fn missing_or_mismatched_settings_refuse_without_fallback() {
        let mismatch = accept_pairing(DraftPairing::Dflash2, &settings(SpecType::Eagle3, true));
        assert_eq!(
            mismatch,
            PairingDecision::Refused("DFlash2 drafts require [llm.spec_decode] type = dflash")
        );
        let no_draft = accept_pairing(
            DraftPairing::MistralEagle,
            &settings(SpecType::Eagle3, false),
        );
        let reason = no_draft.reason().expect("missing draft_model is refused");
        assert!(reason.contains("draft_model"), "{reason}");
        assert!(reason.contains("no silent fallback"), "{reason}");
        let nvidia = accept_pairing(
            DraftPairing::NvidiaDraftPair,
            &settings(SpecType::Eagle3, true),
        );
        assert_eq!(nvidia, PairingDecision::Accepted(SpecType::Eagle3));
    }
}
