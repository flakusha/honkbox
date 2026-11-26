//! Blender add-on and operator probe (`TASK-blender-addon-capability-probe`).
//!
//! The probe asks Blender which add-ons are installed and which operators can
//! run headless, and classifies the add-ons into tiers. The Blender side only
//! reports facts; the tiers and the headless verdict are decided here, so both
//! are unit-tested without a Blender install.
//!
//! Operators are never executed - only `poll()` is consulted, which has no
//! side effects. Executing an operator can write files, and a probe must not.
//!
//! Size: the payload is one JSON line, bounded by the installed add-ons; it
//! is read whole and never truncated. No cap is declared: the bytes come
//! from the local Blender install, not from user-supplied input.
//!
//! Extensibility: the capability vocabulary this feeds is OPEN
//! (`addon:<id>`, `op:<id>`), so a new kind is additive - there is no closed
//! enum to widen, and the `api_version` contract does not change.

use std::path::Path;
use std::time::Duration;

use serde::Deserialize;

use crate::{Unavailable, run_tool};

/// Marker the add-on probe prints before its JSON payload.
const ADDON_MARKER: &str = "HONKBOX_ADDONS=";

/// The probe script, executed by `blender -b -noaudio --python-expr`.
const ADDON_PROBE_SCRIPT: &str = include_str!("blender_addons.py");

/// Operators honkbox may offer as headless jobs (the verified baseline).
///
/// Blender 4.5 exposes `QuadriFlow` through `object.quadriflow_remesh`; the
/// legacy `object.quadriflow` attribute remains but its operator cannot be
/// resolved, so probing it would advertise a stage the recipe cannot run.
const BASELINE_OPERATORS: &[&str] = &[
    "object.quadriflow_remesh",
    "object.voxel_remesh",
    "object.modifier_add",
    "object.modifier_apply",
    "object.bake",
    "uv.smart_project",
    "uv.unwrap",
];

/// License tokens that mark a third-party add-on as free/open source.
///
/// A third-party add-on without a recognized token stays detect-only: honkbox
/// never runs an add-on whose license it cannot read.
const FREE_LICENSE_TOKENS: &[&str] = &[
    "apache",
    "artistic",
    "bsd",
    "cc0",
    "gpl",
    "isc",
    "lgpl",
    "mit",
    "mpl",
    "unlicense",
    "zlib",
];

/// How an installed add-on may be used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddonTier {
    /// Ships with Blender itself.
    BuiltIn,
    /// Third-party add-on with a recognized free/open-source license.
    FreeOss,
    /// Third-party add-on without a proven free license: detect only.
    PaidDetectOnly,
}

impl AddonTier {
    /// Stable lowercase identifier (never user data).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BuiltIn => "built_in",
            Self::FreeOss => "free_oss",
            Self::PaidDetectOnly => "paid_detect_only",
        }
    }

    /// Whether honkbox may offer the add-on as a callable capability.
    ///
    /// A third-party add-on whose license honkbox cannot read stays
    /// detect-only: it is recorded, never run.
    pub const fn is_callable(self) -> bool {
        !matches!(self, Self::PaidDetectOnly)
    }
}

/// One installed Blender add-on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddonInfo {
    /// Stable add-on id (the extension id, or the module name).
    pub id: String,
    /// Version the add-on declared.
    pub version: Option<String>,
    /// License the add-on declared.
    pub license: Option<String>,
    /// Tier the probe classified it as.
    pub tier: AddonTier,
    /// Whether the add-on is enabled in the probed profile.
    pub enabled: bool,
}

/// One probed Blender operator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperatorInfo {
    /// Operator id (`"uv.smart_project"`).
    pub id: String,
    /// The operator exists in this build and its poll passes headless.
    pub headless: bool,
}

/// What the add-on/operator probe learned about one Blender install.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BlenderAddons {
    /// Every installed add-on, sorted by id.
    pub addons: Vec<AddonInfo>,
    /// Every probed operator, sorted by id.
    pub operators: Vec<OperatorInfo>,
}

/// Probe the installed Blender add-ons and the baseline operators.
///
/// The probe runs with the user's Blender profile (no `--factory-startup`),
/// so the reported enabled state is the one a Blender job would get.
pub fn probe(bin: &Path, timeout: Duration) -> Result<BlenderAddons, Unavailable> {
    let script = format!(
        "HONKBOX_CANDIDATES = {}\n{ADDON_PROBE_SCRIPT}",
        serde_json::to_string(BASELINE_OPERATORS).unwrap_or_else(|_| "[]".to_string())
    );
    let output = run_tool(bin, &["-b", "-noaudio", "--python-expr", &script], timeout)?;
    parse(&output)
        .ok_or_else(|| Unavailable::ProbeFailed("unreadable add-on probe output".to_string()))
}

/// One add-on as the Blender side reports it.
#[derive(Debug, Deserialize)]
struct RawAddon {
    /// Add-on id.
    id: String,
    /// Path of the add-on module.
    #[serde(default)]
    file: String,
    /// Declared version.
    #[serde(default)]
    version: Option<String>,
    /// Declared license.
    #[serde(default)]
    license: Option<String>,
    /// Whether the add-on is enabled.
    #[serde(default)]
    enabled: bool,
}

/// One operator as the Blender side reports it.
#[derive(Debug, Deserialize)]
struct RawOperator {
    /// Operator id.
    id: String,
    /// Whether the operator exists in this build.
    #[serde(default)]
    available: bool,
    /// Whether its poll passes with an active object.
    #[serde(default)]
    object_poll: bool,
    /// Whether its poll passes in edit mode.
    #[serde(default)]
    edit_poll: bool,
}

/// The whole probe payload.
#[derive(Debug, Deserialize)]
struct RawProbe {
    /// Bundled scripts root; built-in add-ons live below it.
    scripts: String,
    /// Installed add-ons.
    addons: Vec<RawAddon>,
    /// Probed operators.
    operators: Vec<RawOperator>,
}

/// Parse the add-on probe payload out of the Blender output.
fn parse(output: &str) -> Option<BlenderAddons> {
    let line = output
        .lines()
        .find(|line| line.trim_start().starts_with(ADDON_MARKER))?;
    let (_, payload) = line.trim_start().split_once(ADDON_MARKER)?;
    let raw: RawProbe = serde_json::from_str(payload.trim()).ok()?;
    let RawProbe {
        scripts,
        addons,
        operators,
    } = raw;
    Some(BlenderAddons {
        addons: addons
            .into_iter()
            .map(|addon| classify(addon, &scripts))
            .collect(),
        operators: operators.into_iter().map(classify_operator).collect(),
    })
}

/// Classify one installed add-on into a tier.
fn classify(addon: RawAddon, scripts_root: &str) -> AddonInfo {
    let tier = if is_builtin(&addon.file, scripts_root) {
        AddonTier::BuiltIn
    } else if is_free_license(addon.license.as_deref()) {
        AddonTier::FreeOss
    } else {
        AddonTier::PaidDetectOnly
    };
    AddonInfo {
        id: addon.id,
        version: addon.version,
        license: addon.license,
        tier,
        enabled: addon.enabled,
    }
}

/// Whether the add-on ships with Blender itself.
fn is_builtin(file: &str, scripts_root: &str) -> bool {
    if file.is_empty() || scripts_root.is_empty() {
        return false;
    }
    Path::new(file).starts_with(Path::new(scripts_root))
}

/// Whether the declared license is a recognized free/open-source license.
fn is_free_license(license: Option<&str>) -> bool {
    let Some(license) = license else {
        return false;
    };
    let tokens: Vec<String> = license
        .to_lowercase()
        .split(|character: char| !character.is_alphanumeric())
        .filter(|token| !token.is_empty())
        .map(str::to_string)
        .collect();
    FREE_LICENSE_TOKENS
        .iter()
        .any(|token| tokens.iter().any(|seen| seen == token))
}

/// Whether the operator exists in this build and can run headless.
fn classify_operator(operator: RawOperator) -> OperatorInfo {
    OperatorInfo {
        id: operator.id,
        headless: operator.available && (operator.object_poll || operator.edit_poll),
    }
}

#[cfg(test)]
#[path = "blender_addons/tests.rs"]
mod tests;
