//! Explicit admission for the Qwen-Image/Edit 2.1 family.
//!
//! Family identity is declared by the caller, never inferred from a filename.
//! This module is a pure precondition seam: it opens no device, reads no
//! checkpoint, takes no lease and writes no bundle. It reuses the shared
//! [`crate::catalog::license_gate`] for territory/gated/non-commercial policy.

use crate::catalog::license_gate::{LicenseRefusal, check};
use crate::catalog::licenses::LicenseRecord;
use crate::config;

/// Exact family name accepted by this boundary. Qwen3.6+ LLMs are a different track.
pub(crate) const QWEN_IMAGE_21: &str = "qwen-image-2.1";

/// Auditable evidence of a separately licensed commercial deployment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CommercialEvidence {
    /// Non-empty reference to the recorded license grant.
    pub reference: String,
    /// Operator attestation that the grant was reviewed.
    pub attested: bool,
}

/// Declared family, catalog slug and requested conditioning fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Declaration {
    /// Must equal [`QWEN_IMAGE_21`] exactly after trimming.
    pub family: String,
    /// Catalog identity for the curated record lookup.
    pub slug: String,
    /// `ControlNet` conditioning is not admitted for this family.
    pub controlnet: bool,
    /// `LoRA` conditioning is not admitted for this family.
    pub lora: bool,
    /// High-resolution refinement is not admitted for this family.
    pub hires_fix: bool,
    /// Separate commercial license evidence, required in commercial mode.
    pub commercial_evidence: Option<CommercialEvidence>,
}

fn supported(decl: &Declaration) -> Result<(), LicenseRefusal> {
    for (field, used) in [
        ("controlnet", decl.controlnet),
        ("lora", decl.lora),
        ("hires_fix", decl.hires_fix),
    ] {
        if used {
            return Err(LicenseRefusal::UnsupportedConditioning {
                slug: decl.slug.clone(),
                field,
            });
        }
    }
    Ok(())
}

/// Admit one declared family against its curated record and deployment config.
///
/// A declared Qwen family with no curated record fails closed; unlike an
/// undeclared local file it never becomes local-only. A commercial deployment
/// without auditable separate-license evidence is refused before any loader,
/// lease or device work. No environment variable bypasses this decision.
pub(crate) fn admit(
    decl: &Declaration,
    record: Option<LicenseRecord>,
    config: &config::Config,
) -> Result<LicenseRecord, LicenseRefusal> {
    if decl.family.trim() != QWEN_IMAGE_21 {
        return Err(LicenseRefusal::DeclarationInvalid {
            reason: "family must be qwen-image-2.1",
        });
    }
    if decl.slug.trim().is_empty() {
        return Err(LicenseRefusal::DeclarationInvalid { reason: "slug" });
    }
    supported(decl)?;
    let Some(record) = record else {
        return Err(LicenseRefusal::MissingRecord);
    };
    let mut effective = config.clone();
    // Explicit-family admission fails closed; the global gate stays opt-in.
    effective.enforce = true;
    if config.commercial {
        let evidence_ok = decl
            .commercial_evidence
            .as_ref()
            .is_some_and(|evidence| !evidence.reference.trim().is_empty() && evidence.attested);
        if !evidence_ok {
            return Err(LicenseRefusal::NonCommercial {
                slug: decl.slug.clone(),
                terms_url: record
                    .license_url
                    .clone()
                    .or_else(|| record.source_url.clone()),
            });
        }
        effective.commercial = false;
    }
    check(&decl.slug, Some(record), &effective)
}
