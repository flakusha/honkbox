//! Explicit Qwen-Image/Edit 2.1 family admission contract (P2 hardening).
//!
//! Resource contract: pure functions, in-memory fixtures only. No temp paths,
//! ports, database, residency global, Vulkan device or shared mutable state;
//! each test owns its declaration and record and runs in any order.

#[allow(dead_code)]
#[path = "../src/catalog.rs"]
mod catalog;
#[allow(dead_code)]
#[path = "../src/qwen_image21_admission.rs"]
mod qwen_image21_admission;
// Only the two resolved license knobs are in scope; config parsing and GC
// constants have their own tests and would pull unrelated server modules here.
#[allow(dead_code)]
mod config {
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) struct Config {
        pub territory: String,
        pub commercial: bool,
        pub enforce: bool,
    }

    impl Default for Config {
        fn default() -> Self {
            Self {
                territory: "unknown".to_owned(),
                commercial: true,
                enforce: true,
            }
        }
    }
}

use catalog::license_gate::LicenseRefusal;
use catalog::licenses::LicenseRecord;
use config::Config;
use qwen_image21_admission::{CommercialEvidence, Declaration, admit};
use salvo::http::StatusCode;

const TERMS: &str = "https://raw.githubusercontent.com/QwenLM/Qwen-Image-2.1/main/LICENSE";

fn record() -> LicenseRecord {
    LicenseRecord {
        license: "qwen-research-license".to_owned(),
        license_url: Some(TERMS.to_owned()),
        territory: None,
        commercial_terms: "non-commercial".to_owned(),
        gated: false,
        source_url: Some("https://huggingface.co/Qwen/Qwen-Image-2.1".to_owned()),
        sha256: None,
        attribution_text: None,
    }
}

fn declaration() -> Declaration {
    Declaration {
        family: "qwen-image-2.1".to_owned(),
        slug: "qwen-image-21".to_owned(),
        controlnet: false,
        lora: false,
        hires_fix: false,
        commercial_evidence: None,
    }
}

// Keep `Option` so fixtures can mix evidence with `None` directly.
#[allow(clippy::unnecessary_wraps)]
fn evidence(reference: &str, attested: bool) -> Option<CommercialEvidence> {
    Some(CommercialEvidence {
        reference: reference.to_owned(),
        attested,
    })
}

fn named_412(refusal: &LicenseRefusal, code: &str) {
    assert_eq!(LicenseRefusal::status(), StatusCode::PRECONDITION_FAILED);
    assert_eq!(refusal.code(), code);
    assert!(refusal.to_string().contains(code));
}

#[test]
fn curated_manifest_row_is_noncommercial_and_source_cited() {
    let row = catalog::manifest()
        .iter()
        .find(|row| row.id == "qwen-image-21")
        .expect("curated Qwen image row");
    assert_eq!(row.license, "qwen-research-license");
    assert_eq!(row.commercial_terms, "non-commercial");
    assert_eq!(row.license_url.as_deref(), Some(TERMS));
    assert!(!row.gated);
}

#[test]
fn declared_family_without_curated_record_fails_closed() {
    let refusal = admit(&declaration(), None, &Config::default()).unwrap_err();
    assert_eq!(refusal, LicenseRefusal::MissingRecord);
    named_412(&refusal, "model_license_missing");
}

#[test]
fn commercial_default_refuses_without_auditable_evidence() {
    let refusal = admit(&declaration(), Some(record()), &Config::default()).unwrap_err();
    assert_eq!(
        refusal,
        LicenseRefusal::NonCommercial {
            slug: "qwen-image-21".to_owned(),
            terms_url: Some(TERMS.to_owned()),
        }
    );
    named_412(&refusal, "model_license_non_commercial");
    assert!(refusal.message().contains(TERMS));
}

#[test]
fn noncommercial_mode_or_audited_evidence_passes() {
    let research = Config {
        territory: "unknown".to_owned(),
        commercial: false,
        enforce: true,
    };
    assert_eq!(
        admit(&declaration(), Some(record()), &research).expect("research deployment"),
        record()
    );

    let mut declared = declaration();
    declared.commercial_evidence = evidence("contract-2026-11-qwen-image-21", true);
    assert_eq!(
        admit(&declared, Some(record()), &Config::default()).expect("audited commercial grant"),
        record()
    );
}

#[test]
fn blank_or_unattested_evidence_does_not_bypass_commercial_gate() {
    for supplied in [evidence("  ", true), evidence("grant-ref", false), None] {
        let mut declared = declaration();
        declared.commercial_evidence = supplied;
        let refusal = admit(&declared, Some(record()), &Config::default()).unwrap_err();
        assert_eq!(refusal.code(), "model_license_non_commercial");
    }
}

#[test]
fn unsupported_conditioning_is_named_before_record_lookup() {
    for field in ["controlnet", "lora", "hires_fix"] {
        let mut declared = declaration();
        match field {
            "controlnet" => declared.controlnet = true,
            "lora" => declared.lora = true,
            "hires_fix" => declared.hires_fix = true,
            _ => unreachable!("fixed field list"),
        }
        let refusal = admit(&declared, None, &Config::default()).unwrap_err();
        assert_eq!(
            refusal,
            LicenseRefusal::UnsupportedConditioning {
                slug: "qwen-image-21".to_owned(),
                field,
            }
        );
        named_412(&refusal, "model_conditioning_unsupported");
    }
}

#[test]
fn malformed_declarations_are_named_without_record_lookup() {
    let mut declared = declaration();
    declared.family = "qwen3.6".to_owned();
    let refusal = admit(&declared, None, &Config::default()).unwrap_err();
    named_412(&refusal, "model_family_declaration_invalid");

    let mut declared = declaration();
    declared.slug = "  ".to_owned();
    let refusal = admit(&declared, None, &Config::default()).unwrap_err();
    named_412(&refusal, "model_family_declaration_invalid");
}

#[test]
fn shared_territory_and_gated_policies_still_apply() {
    let mut declared = declaration();
    declared.commercial_evidence = evidence("grant-ref", true);
    let research = Config {
        territory: "us".to_owned(),
        commercial: false,
        enforce: false,
    };
    let mut restricted = record();
    restricted.territory = Some("excludes-eu-uk-kr".to_owned());
    let eu = Config {
        territory: "eu".to_owned(),
        commercial: false,
        enforce: false,
    };
    let refusal = admit(&declared, Some(restricted), &eu).unwrap_err();
    assert_eq!(refusal.code(), "model_license_territory");

    let mut gated = record();
    gated.gated = true;
    let refusal = admit(&declared, Some(gated), &research).unwrap_err();
    assert_eq!(refusal.code(), "model_license_gated");
}
