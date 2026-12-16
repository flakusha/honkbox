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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::placement::PlacementModule;

    fn plan(grammar: &str) -> PlacementPlan {
        PlacementPlan::parse(grammar)
            .unwrap_or_else(|error| panic!("{grammar:?} must parse: {error}"))
    }

    fn residency() -> PlacementResidency {
        PlacementResidency {
            kind: "sd".to_owned(),
            lease_id: "job-1".to_owned(),
        }
    }

    #[test]
    fn admit_grants_every_module_on_the_home_device() {
        // A spread is recorded as requested; admission pins everything on home.
        let admission = PlacementAdmission::admit(
            plan("te=cpu,vae=vulkan0,diffusion=vulkan0"),
            PlacementDevice::Cuda0,
        )
        .expect("a spread without a foreign diffusion device is admitted");
        assert_eq!(
            admission.requested,
            plan("te=cpu,vae=vulkan0,diffusion=vulkan0")
        );
        assert!(admission.requested.is_spread());
        for module in PlacementModule::ALL {
            assert_eq!(
                admission.admitted.device(module),
                Some(PlacementDevice::Cuda0)
            );
        }
        assert!(!admission.admitted.is_spread());

        // A plan with no explicit diffusion device is admitted the same way.
        let admission = PlacementAdmission::admit(plan("vae=cpu"), PlacementDevice::Vulkan0)
            .expect("a partial plan is admitted");
        assert_eq!(admission.admitted, plan("all=vulkan0"));
    }

    #[test]
    fn admit_refuses_a_foreign_diffusion_device() {
        let error = PlacementAdmission::admit(plan("diffusion=vulkan0"), PlacementDevice::Cpu)
            .expect_err("a foreign diffusion device cannot be admitted");
        assert_eq!(error.code(), "placement_device_unavailable");
    }

    #[test]
    fn under_completes_the_record_triple() {
        let admission = PlacementAdmission::admit(plan("te=cpu"), PlacementDevice::Cpu)
            .expect("a partial plan is admitted");
        let record = admission.under(residency());
        assert_eq!(record.requested, plan("te=cpu"));
        assert_eq!(record.admitted, plan("all=cpu"));
        assert_eq!(record.residency, residency());

        // The triple round-trips through its JSON.
        let value = record.to_json();
        assert_eq!(PlacementRecord::from_json(&value), Ok(record));
    }

    #[test]
    fn json_names_the_first_missing_member() {
        let full = PlacementAdmission::admit(plan("all=cpu"), PlacementDevice::Cpu)
            .expect("an all-plan is admitted")
            .under(residency())
            .to_json();

        let mut missing_residency = full.clone();
        missing_residency
            .as_object_mut()
            .expect("the record json is an object")
            .remove("residency");
        assert_eq!(
            PlacementRecord::from_json(&missing_residency),
            Err("placement record is missing residency".to_owned())
        );

        let mut missing_lease = full;
        let residency_member = missing_lease
            .get_mut("residency")
            .and_then(Value::as_object_mut)
            .expect("residency is an object");
        residency_member.remove("lease_id");
        assert_eq!(
            PlacementRecord::from_json(&missing_lease),
            Err("placement residency is missing lease_id".to_owned())
        );
    }
}
