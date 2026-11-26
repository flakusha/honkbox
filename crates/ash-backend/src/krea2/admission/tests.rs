use super::*;

fn valid() -> Krea2Admission {
    Krea2Admission {
        revenue: Some(RevenueDecision::CommunityUnder1M),
        filters_configured: true,
        notice_acknowledged: true,
        digests: ComponentDigests {
            dit: "a".repeat(64),
            qwen: "b".repeat(64),
            vae: "c".repeat(64),
            tokenizer: "d".repeat(64),
        },
    }
}

#[test]
fn krea2_admission_accepts_a_complete_declaration() {
    valid().admit().unwrap();
    let enterprise = Krea2Admission {
        revenue: Some(RevenueDecision::Enterprise),
        ..valid()
    };
    enterprise.admit().unwrap();
}

#[test]
fn krea2_admission_refusals_name_missing_terms_and_hashes() {
    let mut missing_revenue = valid();
    missing_revenue.revenue = None;
    let mut missing_filters = valid();
    missing_filters.filters_configured = false;
    let mut missing_notice = valid();
    missing_notice.notice_acknowledged = false;
    let mut bad_dit = valid();
    bad_dit.digests.dit.clear();
    let mut bad_vae = valid();
    bad_vae.digests.vae = "not-a-digest".to_owned();
    let mut bad_tokenizer = valid();
    bad_tokenizer.digests.tokenizer = "Z".repeat(64);
    let cases = [
        (missing_revenue, "revenue_decision"),
        (missing_filters, "filters"),
        (missing_notice, "notice"),
        (bad_dit, "dit_hash"),
        (bad_vae, "vae_hash"),
        (bad_tokenizer, "tokenizer_hash"),
    ];
    for (declaration, field) in cases {
        let error = declaration.admit().unwrap_err().to_string();
        assert!(error.contains(field), "{error}");
    }
}

#[test]
fn krea2_admission_fails_before_any_component_work() {
    // `admit` takes only declaration data and performs no I/O; a missing
    // digest refuses without any path, device or checkpoint argument.
    let mut declaration = valid();
    declaration.digests.qwen = String::new();
    let error = declaration.admit().unwrap_err().to_string();
    assert!(error.contains("qwen_hash"), "{error}");
}
