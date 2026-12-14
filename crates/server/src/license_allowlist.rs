//! Fixture licence allowlist and per-fixture licence record
//! (TASK-fixture-license-allowlist).
//!
//! The corpus does not exist yet (OD-16), so the allowlist ships
//! present-but-empty: no source is admitted and none is invented. An empty
//! admitted list admits nothing (fail closed).
//!
//! Wiring boundary: this module is not declared in `main.rs` / `routes.rs` /
//! `catalog.rs` — those are shared files this lane may not touch. It is
//! reached from `crates/server/tests/license_allowlist.rs` via
//! `#[path = "../src/license_allowlist.rs"]`. When it lands in the server
//! crate, `mod license_allowlist;` goes next to `mod licenses;` in
//! `catalog.rs`, and fixture admission reuses the existing
//! `crate::catalog::license_gate` refusal codes.

use std::fmt;
use std::path::Path;

use serde::Deserialize;

use crate::catalog::licenses::LicenseRecord;

/// One fixture's licence record: the facts a fixture must carry to ship.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub(crate) struct FixtureLicenseRecord {
    /// Where the fixture came from.
    pub source_url: String,
    /// Licence id of the asset itself (SPDX id or the source's own name).
    pub license_id: String,
    /// Attribution the asset's terms demand.
    pub attribution: String,
    /// Commercial terms: `commercial` or `non-commercial`.
    pub commercial_terms: String,
    /// Optional territory exclusion list (`excludes-eu-uk`).
    #[serde(default)]
    pub territory: Option<String>,
    /// Whether the source is gated behind an accepted token.
    #[serde(default)]
    pub gated: bool,
}

/// A use constraint (API terms, attribution rules) — deliberately NOT a
/// licence: it says how an asset may be used, not what it is.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub(crate) struct UseConstraint {
    /// The service the constraint belongs to.
    pub source: String,
    /// The obligation itself.
    pub obligation: String,
}

/// The allowlist: which licence ids are admitted for fixtures, plus the use
/// constraints that apply on top of a licence.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub(crate) struct LicenseAllowlist {
    /// Admitted licence ids. Empty until OD-16 names the corpus sources.
    #[serde(default)]
    pub admitted_license_ids: Vec<String>,
    /// Use constraints, kept separate from the asset licences.
    #[serde(default)]
    pub use_constraints: Vec<UseConstraint>,
}

/// Why an allowlist / record could not be loaded.
#[derive(Debug)]
pub(crate) enum AllowlistError {
    /// The file could not be read.
    Io(std::io::Error),
    /// The file is not valid JSON in the expected shape.
    Json(serde_json::Error),
    /// A fixture has no record next to it.
    MissingRecord {
        /// The fixture that has no record.
        fixture: String,
    },
}

impl fmt::Display for AllowlistError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "allowlist io error: {err}"),
            Self::Json(err) => write!(f, "allowlist parse error: {err}"),
            Self::MissingRecord { fixture } => {
                write!(f, "fixture {fixture:?} has no licence record")
            }
        }
    }
}

impl std::error::Error for AllowlistError {}

impl LicenseAllowlist {
    /// Load an allowlist file.
    pub(crate) fn load(path: &Path) -> Result<Self, AllowlistError> {
        let raw = std::fs::read_to_string(path).map_err(AllowlistError::Io)?;
        serde_json::from_str(&raw).map_err(AllowlistError::Json)
    }

    /// Whether a licence id is admitted. An empty list admits nothing.
    pub(crate) fn is_admitted(&self, license_id: &str) -> bool {
        self.admitted_license_ids
            .iter()
            .any(|id| id.trim().eq_ignore_ascii_case(license_id.trim()))
    }

    /// Whether a fixture's record is admitted (its licence id is on the list).
    pub(crate) fn admits(&self, record: &FixtureLicenseRecord) -> bool {
        self.is_admitted(&record.license_id)
    }
}

impl FixtureLicenseRecord {
    /// Load the record of one fixture: `<dir>/<fixture>.json`. A fixture
    /// without a record is an error, not a silent pass.
    pub(crate) fn load(dir: &Path, fixture: &str) -> Result<Self, AllowlistError> {
        let path = dir.join(format!("{fixture}.json"));
        if !path.exists() {
            return Err(AllowlistError::MissingRecord {
                fixture: fixture.to_owned(),
            });
        }
        let raw = std::fs::read_to_string(&path).map_err(AllowlistError::Io)?;
        serde_json::from_str(&raw).map_err(AllowlistError::Json)
    }

    /// Project the record onto the curated record shape the existing serving
    /// gate consumes.
    pub(crate) fn to_license_record(&self) -> LicenseRecord {
        LicenseRecord {
            license: self.license_id.clone(),
            license_url: None,
            territory: self.territory.clone(),
            commercial_terms: self.commercial_terms.clone(),
            gated: self.gated,
            source_url: Some(self.source_url.clone()),
            sha256: None,
            attribution_text: Some(self.attribution.clone()),
        }
    }
}
