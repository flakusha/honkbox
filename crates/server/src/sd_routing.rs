//! Preflight image-backend routing policy (`TASK-ash-image-backend-routing-policy`).
//!
//! One typed decision, computed BEFORE any generation work, never a retry after
//! partial native execution. The six native priority families (operator
//! directive 2026-12-11) may prefer Ash; every other image family routes to
//! sd.cpp. `ComfyUI` is never selected implicitly: it requires an explicit mode
//! and an operator-pinned typed workflow.
//!
//! This module is pure: it decides, it does not construct a pipeline. The
//! actual backend of the decision is recorded by the existing job manifest
//! `backend_id` (plus the component identities already in the sidecar).

/// A native priority image family: the only families the Ash routing policy may
/// prefer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum ImageFamily {
    /// SDXL.
    Sdxl,
    /// MOSS-Image Base/SFT.
    MossImage,
    /// Krea 2 Turbo.
    Krea2Turbo,
    /// Qwen-Image-2.1.
    QwenImage21,
    /// Anima v1/v2.
    Anima,
    /// `MiniMax` H3 (image first).
    MinimaxH3,
    /// Any other stable-diffusion/image family: sd.cpp only, no new native work.
    #[default]
    Other,
}

impl ImageFamily {
    /// Whether this family is one of the six native priority families.
    #[must_use]
    pub fn is_priority(self) -> bool {
        !matches!(self, Self::Other)
    }

    /// Human/wire label.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Sdxl => "sdxl",
            Self::MossImage => "moss-image",
            Self::Krea2Turbo => "krea2-turbo",
            Self::QwenImage21 => "qwen-image-2.1",
            Self::Anima => "anima",
            Self::MinimaxH3 => "minimax-h3",
            Self::Other => "other",
        }
    }
}

/// The typed backend-selection mode of a config/request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutingMode {
    /// Execute only the admitted native subset; named errors, never substitute.
    #[allow(dead_code)] // selected by --sd-backend ash-sd only when the feature is compiled
    StrictAsh,
    /// Execute through sd.cpp even when a native implementation exists.
    ExplicitSdCpp,
    /// Execute only through an operator-pinned typed `ComfyUI` workflow.
    #[allow(dead_code)] // typed contract; the pinned-workflow executor is not wired yet
    ExplicitComfyUi,
    /// Prefer Ash for a priority family when admitted, else sd.cpp.
    AutomaticPriority,
    /// sd.cpp for a non-priority family; Ash is never constructed.
    AutomaticNonPriority,
}

/// What this process can actually admit for one request, decided up front.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Admission {
    /// The native Ash backend is compiled and admits this family/request.
    pub ash: bool,
    /// sd.cpp admits this model/request.
    pub sd_cpp: bool,
    /// An operator-pinned typed `ComfyUI` workflow is available.
    pub comfyui: bool,
}

impl Admission {
    /// sd.cpp only (the default for a non-priority automatic route).
    #[must_use]
    pub fn sd_cpp_only() -> Self {
        Self {
            ash: false,
            sd_cpp: true,
            comfyui: false,
        }
    }
}

/// The concrete engine a decision selects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutedBackend {
    /// The native Ash SD pipeline.
    AshSd,
    /// The vendored sd.cpp pipeline.
    SdCpp,
    /// An operator-pinned typed `ComfyUI` workflow.
    ComfyUi,
}

/// The preflight decision: the engine plus a stable reason label recorded with
/// the job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoutingDecision {
    /// The selected engine.
    pub backend: RoutedBackend,
    /// Stable reason label (never a prose message).
    pub reason: &'static str,
}

/// A named preflight refusal. Strict-Ash callers get this instead of any
/// substitution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutingError {
    /// Strict Ash cannot serve this family/request natively.
    StrictAshUnavailable {
        /// The family that was refused.
        family: &'static str,
    },
    /// sd.cpp was requested (or needed) but does not admit the request.
    SdCppUnavailable,
    /// `ComfyUI` was requested without a pinned typed workflow.
    ComfyUiNotPinned,
    /// Automatic routing found no admitted engine.
    NoAutomaticBackend,
}

impl RoutingError {
    /// Stable machine-readable error code (the response `code` field).
    #[must_use]
    pub fn code(self) -> &'static str {
        match self {
            Self::StrictAshUnavailable { .. } => "strict_ash_unavailable",
            Self::SdCppUnavailable => "sd_cpp_unavailable",
            Self::ComfyUiNotPinned => "comfyui_unavailable",
            Self::NoAutomaticBackend => "image_backend_unavailable",
        }
    }
}

impl std::fmt::Display for RoutingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::StrictAshUnavailable { family } => write!(
                f,
                "strict Ash routing cannot serve the {family} family: the native backend is not admitted in this build (no substitution is made)"
            ),
            Self::SdCppUnavailable => f.write_str(
                "sd.cpp routing was requested but this process cannot admit the model/request",
            ),
            Self::ComfyUiNotPinned => f.write_str(
                "explicit ComfyUI routing requires an operator-pinned typed workflow; none is configured",
            ),
            Self::NoAutomaticBackend => {
                f.write_str("no image backend is admitted for automatic routing")
            }
        }
    }
}

impl std::error::Error for RoutingError {}

/// Compute the one routing decision. Pure: no pipeline is constructed and no
/// generation work happens here.
///
/// # Errors
///
/// A named [`RoutingError`] when the requested mode cannot be served. The
/// strict-Ash mode never falls back, so its error is the only answer.
pub fn route(
    mode: RoutingMode,
    family: ImageFamily,
    admission: Admission,
) -> Result<RoutingDecision, RoutingError> {
    match mode {
        RoutingMode::StrictAsh => {
            if admission.ash {
                Ok(RoutingDecision {
                    backend: RoutedBackend::AshSd,
                    reason: "strict_ash",
                })
            } else {
                Err(RoutingError::StrictAshUnavailable {
                    family: family.label(),
                })
            }
        }
        RoutingMode::ExplicitSdCpp => {
            if admission.sd_cpp {
                Ok(RoutingDecision {
                    backend: RoutedBackend::SdCpp,
                    reason: "explicit_sd_cpp",
                })
            } else {
                Err(RoutingError::SdCppUnavailable)
            }
        }
        RoutingMode::ExplicitComfyUi => {
            if admission.comfyui {
                Ok(RoutingDecision {
                    backend: RoutedBackend::ComfyUi,
                    reason: "explicit_comfyui",
                })
            } else {
                Err(RoutingError::ComfyUiNotPinned)
            }
        }
        RoutingMode::AutomaticPriority => {
            if family.is_priority() && admission.ash {
                Ok(RoutingDecision {
                    backend: RoutedBackend::AshSd,
                    reason: "automatic_priority_native",
                })
            } else if admission.sd_cpp {
                Ok(RoutingDecision {
                    backend: RoutedBackend::SdCpp,
                    reason: if family.is_priority() {
                        "automatic_priority_fallback"
                    } else {
                        "automatic_non_priority"
                    },
                })
            } else {
                Err(RoutingError::NoAutomaticBackend)
            }
        }
        RoutingMode::AutomaticNonPriority => {
            if admission.sd_cpp {
                Ok(RoutingDecision {
                    backend: RoutedBackend::SdCpp,
                    reason: "automatic_non_priority",
                })
            } else {
                Err(RoutingError::NoAutomaticBackend)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Admission, ImageFamily, RoutedBackend, RoutingError, RoutingMode, route};

    fn admitted(ash: bool, sd_cpp: bool, comfyui: bool) -> Admission {
        Admission {
            ash,
            sd_cpp,
            comfyui,
        }
    }

    #[test]
    fn strict_ash_refuses_without_substitution() {
        let err = route(
            RoutingMode::StrictAsh,
            ImageFamily::Sdxl,
            admitted(false, true, true),
        )
        .expect_err("strict Ash must refuse");
        assert_eq!(err, RoutingError::StrictAshUnavailable { family: "sdxl" });
        assert_eq!(err.code(), "strict_ash_unavailable");
        assert!(err.to_string().contains("no substitution"));
    }

    #[test]
    fn strict_ash_runs_when_admitted() {
        let decision = route(
            RoutingMode::StrictAsh,
            ImageFamily::Sdxl,
            admitted(true, true, false),
        )
        .expect("native admitted");
        assert_eq!(decision.backend, RoutedBackend::AshSd);
        assert_eq!(decision.reason, "strict_ash");
    }

    #[test]
    fn explicit_sd_cpp_wins_over_native() {
        let decision = route(
            RoutingMode::ExplicitSdCpp,
            ImageFamily::Sdxl,
            admitted(true, true, false),
        )
        .expect("sd.cpp admitted");
        assert_eq!(decision.backend, RoutedBackend::SdCpp);
    }

    #[test]
    fn explicit_comfyui_only_when_pinned() {
        let decision = route(
            RoutingMode::ExplicitComfyUi,
            ImageFamily::Other,
            admitted(false, false, true),
        )
        .expect("pinned workflow");
        assert_eq!(decision.backend, RoutedBackend::ComfyUi);
        let err = route(
            RoutingMode::ExplicitComfyUi,
            ImageFamily::Other,
            admitted(true, true, false),
        )
        .expect_err("no pinned workflow");
        assert_eq!(err, RoutingError::ComfyUiNotPinned);
        assert_eq!(err.code(), "comfyui_unavailable");
    }

    #[test]
    fn comfyui_is_never_selected_implicitly() {
        for mode in [
            RoutingMode::AutomaticPriority,
            RoutingMode::AutomaticNonPriority,
        ] {
            for family in [ImageFamily::Sdxl, ImageFamily::Other] {
                let decision =
                    route(mode, family, admitted(true, true, true)).expect("an automatic engine");
                assert_ne!(decision.backend, RoutedBackend::ComfyUi, "{mode:?}");
            }
        }
    }

    #[test]
    fn automatic_priority_prefers_native_for_priority_family() {
        let decision = route(
            RoutingMode::AutomaticPriority,
            ImageFamily::Krea2Turbo,
            admitted(true, true, false),
        )
        .expect("native admitted");
        assert_eq!(decision.backend, RoutedBackend::AshSd);
        assert_eq!(decision.reason, "automatic_priority_native");
    }

    #[test]
    fn automatic_priority_falls_back_to_sd_cpp_when_native_unavailable() {
        let decision = route(
            RoutingMode::AutomaticPriority,
            ImageFamily::MossImage,
            admitted(false, true, false),
        )
        .expect("sd.cpp fallback");
        assert_eq!(decision.backend, RoutedBackend::SdCpp);
        assert_eq!(decision.reason, "automatic_priority_fallback");
    }

    #[test]
    fn automatic_non_priority_uses_sd_cpp_and_never_ash() {
        let decision = route(
            RoutingMode::AutomaticNonPriority,
            ImageFamily::Other,
            admitted(true, true, false),
        )
        .expect("sd.cpp");
        assert_eq!(decision.backend, RoutedBackend::SdCpp);
        assert_eq!(decision.reason, "automatic_non_priority");
        // Even a priority family in the non-priority mode never constructs Ash.
        let decision = route(
            RoutingMode::AutomaticNonPriority,
            ImageFamily::Sdxl,
            admitted(true, true, false),
        )
        .expect("sd.cpp");
        assert_eq!(decision.backend, RoutedBackend::SdCpp);
    }

    #[test]
    fn automatic_without_an_admitted_engine_is_a_named_error() {
        let err = route(
            RoutingMode::AutomaticPriority,
            ImageFamily::Sdxl,
            admitted(false, false, true),
        )
        .expect_err("nothing admitted");
        assert_eq!(err, RoutingError::NoAutomaticBackend);
    }
}
