//! Per-job placement record: what the grammar requested, what the
//! single-device policy admitted, and the residency lease it runs under.
//!
//! A placement is admitted BEFORE a lease exists (a refused placement takes
//! no lease and registers no job), so admission produces a
//! [`PlacementAdmission`] first and the caller completes the
//! [`PlacementRecord`] once the lease is held.

use serde_json::{Value, json};

use super::{PlacementDevice, PlacementError, PlacementPlan};

/// A placement admitted by the single-device policy, before a lease exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlacementAdmission {
    /// What the grammar asked for.
    pub requested: PlacementPlan,
    /// What the single-device policy granted: every module on one device.
    pub admitted: PlacementPlan,
}

impl PlacementAdmission {
    /// Run the single-device policy ([`PlacementPlan::admit_single_device`])
    /// for a parsed request whose process runs its SD pipeline on `home`.
    pub fn admit(requested: PlacementPlan, home: PlacementDevice) -> Result<Self, PlacementError> {
        let admitted = requested.admit_single_device(home)?;
        Ok(Self {
            requested,
            admitted,
        })
    }

    /// Complete the record with the lease the admitted job runs under.
    pub fn under(self, residency: PlacementResidency) -> PlacementRecord {
        PlacementRecord {
            requested: self.requested,
            admitted: self.admitted,
            residency,
        }
    }
}

/// The residency lease an admitted placement runs under, in the existing
/// lease kind vocabulary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementResidency {
    /// Residency kind label (the resource ledger's kind, e.g. `sd`).
    pub kind: String,
    /// Id of the job holding the lease (the ledger lease itself carries no
    /// id of its own).
    pub lease_id: String,
}

/// The per-job placement triple: requested, admitted, residency.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementRecord {
    /// What the grammar asked for.
    pub requested: PlacementPlan,
    /// What the single-device policy granted.
    pub admitted: PlacementPlan,
    /// The lease the admitted job runs under.
    pub residency: PlacementResidency,
}

impl PlacementRecord {
    /// JSON object of the triple as recorded in job bundles.
    pub fn to_json(&self) -> Value {
        json!({
            "requested": self.requested.to_json(),
            "admitted": self.admitted.to_json(),
            "residency": {
                "kind": self.residency.kind.as_str(),
                "lease_id": self.residency.lease_id.as_str(),
            },
        })
    }

    /// Decode [`Self::to_json`]; `Err` names the first bad member.
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let member = |key: &str| {
            value
                .get(key)
                .ok_or_else(|| format!("placement record is missing {key}"))
        };
        let residency = member("residency")?;
        let field = |key: &str| {
            residency
                .get(key)
                .and_then(Value::as_str)
                .ok_or_else(|| format!("placement residency is missing {key}"))
        };
        Ok(Self {
            requested: PlacementPlan::from_json(member("requested")?)?,
            admitted: PlacementPlan::from_json(member("admitted")?)?,
            residency: PlacementResidency {
                kind: field("kind")?.to_owned(),
                lease_id: field("lease_id")?.to_owned(),
            },
        })
    }
}
