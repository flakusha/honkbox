//! Fixture tests for the bounded remote-hash refresh planner. The fake
//! lookup records every call so "no network on missing digest" is asserted
//! as zero calls, never as absence of side effects.

use super::{
    HashLookup, IdentifiedSource, LookupOutcome, RefreshOptions, RefreshOutcome, is_sha256_digest,
    refresh_provenance,
};
use crate::provenance::{Confidence, IdentityStatus, PROBE_VERSION, ProvenanceRecord};

const DIGEST: &str = "a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0";

fn record(slug: &str, digest: Option<&str>, status: IdentityStatus) -> ProvenanceRecord {
    ProvenanceRecord {
        slug: slug.to_owned(),
        schema_version: 1,
        probe_version: PROBE_VERSION,
        probed_at: 0,
        file_size: 1,
        file_sha256: digest.map(str::to_owned),
        provider: "user_supplied".to_owned(),
        repo_id: None,
        revision: None,
        source_path: None,
        declared_name: Some("local header name".to_owned()),
        architecture: None,
        base_model: None,
        identity_status: status,
        confidence: Confidence::Unknown,
        reason_code: "no_evidence".to_owned(),
        evidence: Vec::new(),
        conversion: None,
    }
}

fn found(repo: &str) -> LookupOutcome {
    LookupOutcome::Found(IdentifiedSource {
        provider: "hf".to_owned(),
        repo_id: repo.to_owned(),
        revision: None,
        source_path: Some("model.gguf".to_owned()),
        license: None,
    })
}

/// Fake adapter that counts lookups and answers every digest alike.
#[derive(Debug)]
struct Fake {
    answer: LookupOutcome,
    calls: std::cell::RefCell<Vec<(String, Option<String>)>>,
}

impl Fake {
    fn always(answer: LookupOutcome) -> Self {
        Self {
            answer,
            calls: std::cell::RefCell::new(Vec::new()),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.borrow().len()
    }
}

impl HashLookup for Fake {
    fn lookup(&self, _sha256: &str, repo_hint: Option<&str>) -> LookupOutcome {
        let slug = format!("call-{}", self.call_count());
        self.calls
            .borrow_mut()
            .push((slug, repo_hint.map(str::to_owned)));
        match &self.answer {
            LookupOutcome::Found(source) => LookupOutcome::Found(source.clone()),
            LookupOutcome::Ambiguous(list) => LookupOutcome::Ambiguous(list.clone()),
            LookupOutcome::NotFound => LookupOutcome::NotFound,
            LookupOutcome::RateLimited => LookupOutcome::RateLimited,
            LookupOutcome::Unavailable(reason) => LookupOutcome::Unavailable(reason.clone()),
        }
    }
}

#[test]
fn sha256_digest_shape_is_enforced() {
    assert!(is_sha256_digest(DIGEST));
    assert!(!is_sha256_digest(&DIGEST[..63]));
    assert!(!is_sha256_digest(&DIGEST.to_uppercase()));
    assert!(!is_sha256_digest("no-digest"));
}

#[test]
fn found_fills_identity_without_fabricating_revision_or_license() {
    let fake = Fake::always(found("owner/model"));
    let records = [record("llm:x", Some(DIGEST), IdentityStatus::Unknown)];
    let (updated, report) = refresh_provenance(&records, &fake, &RefreshOptions::default());
    assert_eq!(report.looked_up, 1);
    assert!(!report.aborted_after_consecutive_failures);
    assert_eq!(report.slugs[0].outcome, RefreshOutcome::Updated);
    let enriched = &updated[0];
    assert_eq!(enriched.repo_id.as_deref(), Some("owner/model"));
    assert_eq!(enriched.source_path.as_deref(), Some("model.gguf"));
    // Nothing the provider did not document may be invented.
    assert_eq!(enriched.revision, None);
    assert_eq!(enriched.provider, "hf");
    // User-authored header facts and the offline verdict stay intact.
    assert_eq!(enriched.declared_name.as_deref(), Some("local header name"));
    assert_eq!(enriched.identity_status, IdentityStatus::Unknown);
    assert!(enriched.evidence.iter().any(|e| e == "remote_hash_lookup"));
}

#[test]
fn non_found_outcomes_never_touch_the_record() {
    for answer in [
        LookupOutcome::NotFound,
        LookupOutcome::RateLimited,
        LookupOutcome::Unavailable("503 upstream".to_owned()),
        LookupOutcome::Ambiguous(vec![
            IdentifiedSource {
                provider: "hf".to_owned(),
                repo_id: "owner/one".to_owned(),
                revision: None,
                source_path: None,
                license: None,
            },
            IdentifiedSource {
                provider: "hf".to_owned(),
                repo_id: "owner/two".to_owned(),
                revision: None,
                source_path: None,
                license: None,
            },
        ]),
    ] {
        let fake = Fake::always(answer);
        let records = [record("llm:x", Some(DIGEST), IdentityStatus::Unknown)];
        let before = records[0].canonical_json();
        let (updated, report) = refresh_provenance(&records, &fake, &RefreshOptions::default());
        assert_eq!(updated[0].canonical_json(), before, "{report:?}");
        assert_eq!(report.looked_up, 1);
    }
}

#[test]
fn missing_or_invalid_digest_never_reaches_the_provider() {
    let fake = Fake::always(found("owner/model"));
    let records = [
        record("llm:no-digest", None, IdentityStatus::Unknown),
        record("llm:bad-digest", Some("ABCDEF"), IdentityStatus::Unknown),
    ];
    let (updated, report) = refresh_provenance(&records, &fake, &RefreshOptions::default());
    assert_eq!(fake.call_count(), 0);
    assert_eq!(report.looked_up, 0);
    assert_eq!(report.slugs[0].outcome, RefreshOutcome::SkippedNoDigest);
    assert_eq!(
        report.slugs[1].outcome,
        RefreshOutcome::SkippedInvalidDigest
    );
    assert_eq!(updated[0].file_sha256, None);
}

#[test]
fn missing_only_scope_skips_identified_records() {
    let fake = Fake::always(found("owner/model"));
    let records = [record("llm:x", Some(DIGEST), IdentityStatus::Identified)];
    let (_, report) = refresh_provenance(&records, &fake, &RefreshOptions::default());
    assert_eq!(report.slugs[0].outcome, RefreshOutcome::SkippedIdentified);
    assert_eq!(fake.call_count(), 0);
    // The explicit-scope caller may look identified records up too.
    let opts = RefreshOptions {
        missing_only: false,
        ..RefreshOptions::default()
    };
    let (_, report) = refresh_provenance(&records, &fake, &opts);
    assert_eq!(report.looked_up, 1);
}

#[test]
fn failure_threshold_aborts_the_batch_with_a_structured_report() {
    let fake = Fake::always(LookupOutcome::RateLimited);
    let records: Vec<ProvenanceRecord> = ["a", "b", "c", "d"]
        .iter()
        .map(|slug| {
            record(
                &format!("llm:{slug}"),
                Some(DIGEST),
                IdentityStatus::Unknown,
            )
        })
        .collect();
    let (_, report) = refresh_provenance(&records, &fake, &RefreshOptions::default());
    assert!(report.aborted_after_consecutive_failures);
    assert_eq!(report.slugs.len(), 3, "abort stops before the fourth row");
    assert_eq!(fake.call_count(), 3);
}

#[test]
fn same_digest_resolves_once_across_slugs() {
    let fake = Fake::always(found("owner/model"));
    let records: Vec<ProvenanceRecord> = ["a", "b"]
        .iter()
        .map(|slug| {
            record(
                &format!("llm:{slug}"),
                Some(DIGEST),
                IdentityStatus::Unknown,
            )
        })
        .collect();
    let (_, report) = refresh_provenance(&records, &fake, &RefreshOptions::default());
    assert_eq!(report.slugs[0].outcome, RefreshOutcome::Updated);
    assert_eq!(report.slugs[1].outcome, RefreshOutcome::SkippedKnown);
    assert_eq!(fake.call_count(), 1, "identity reconciliation dedupes");
}

#[test]
fn known_digest_repeat_is_filled_without_a_rewrite_of_complete_records() {
    let fake = Fake::always(found("owner/model"));
    let mut complete = record("llm:complete", Some(DIGEST), IdentityStatus::Unknown);
    complete.repo_id = Some("owner/model".to_owned());
    let fresh = record("llm:fresh", Some(DIGEST), IdentityStatus::Unknown);
    let fresh2 = record("llm:fresh2", Some(DIGEST), IdentityStatus::Unknown);
    // Order matters: the known map seeds only on a real `Updated` lookup,
    // so a fresh record must resolve first; the second fresh repeat is
    // then filled from the batch-known answer without a second call, and
    // the locally complete record stays untouched (SameKnownArtifact).
    let (updated, report) = refresh_provenance(
        &[fresh, fresh2, complete.clone()],
        &fake,
        &RefreshOptions::default(),
    );
    assert_eq!(report.slugs[0].outcome, RefreshOutcome::Updated);
    assert_eq!(report.slugs[1].outcome, RefreshOutcome::SkippedKnown);
    assert_eq!(updated[1].repo_id.as_deref(), Some("owner/model"));
    assert_eq!(updated[1].provider, "hf");
    assert_eq!(updated[1].source_path.as_deref(), Some("model.gguf"));
    assert_eq!(
        updated[1].evidence,
        [super::REMOTE_HASH_LOOKUP.to_owned()],
        "batch-known answer fills the same evidence token"
    );
    assert_eq!(report.slugs[2].outcome, RefreshOutcome::SameKnownArtifact);
    assert_eq!(updated[2].evidence, [] as [std::string::String; 0]);
    assert_eq!(fake.call_count(), 1, "no second provider call");
    assert_eq!(updated[1].declared_name, complete.declared_name);
}

#[test]
fn digest_with_no_stored_source_stays_unfilled() {
    let fake = Fake::always(LookupOutcome::NotFound);
    let records = ["llm:a", "llm:b"]
        .iter()
        .map(|slug| record(slug, Some(DIGEST), IdentityStatus::Unknown))
        .collect::<Vec<_>>();
    let (updated, report) = refresh_provenance(&records, &fake, &RefreshOptions::default());
    assert_eq!(report.slugs[0].outcome, RefreshOutcome::NoMatch);
    assert_eq!(report.slugs[1].outcome, RefreshOutcome::NoMatch);
    for record in &updated {
        assert_eq!(record.repo_id, None);
        assert_eq!(record.evidence, [] as [std::string::String; 0]);
    }
    assert_eq!(
        fake.call_count(),
        2,
        "a NotFound answer is never stored, so both rows are looked up"
    );
}

#[test]
fn placeholder_source_is_never_merged_from_the_known_map() {
    let empty_repo = LookupOutcome::Found(IdentifiedSource {
        provider: "hf".to_owned(),
        repo_id: String::new(),
        revision: None,
        source_path: Some("model.gguf".to_owned()),
        license: None,
    });
    let fake = Fake::always(empty_repo);
    let records = ["llm:a", "llm:b"]
        .iter()
        .map(|slug| record(slug, Some(DIGEST), IdentityStatus::Unknown))
        .collect::<Vec<_>>();
    let (updated, report) = refresh_provenance(&records, &fake, &RefreshOptions::default());
    assert_eq!(report.slugs[0].outcome, RefreshOutcome::Updated);
    assert_eq!(
        report.slugs[1].outcome,
        RefreshOutcome::Updated,
        "empty source never seeds the known map; the repeat resolves directly"
    );
    assert_eq!(fake.call_count(), 2);
    assert_eq!(updated[0].repo_id.as_deref(), Some(""));
}

#[test]
fn established_local_identity_is_never_overwritten() {
    let mut agree = record("llm:agree", Some(DIGEST), IdentityStatus::Unknown);
    agree.repo_id = Some("owner/model".to_owned());
    let mut conflict = record("llm:conflict", Some(DIGEST), IdentityStatus::Unknown);
    conflict.repo_id = Some("other/elsewhere".to_owned());
    let fake = Fake::always(found("owner/model"));
    let (updated, report) =
        refresh_provenance(&[agree, conflict], &fake, &RefreshOptions::default());
    assert_eq!(report.slugs[0].outcome, RefreshOutcome::SameKnownArtifact);
    assert_eq!(report.slugs[1].outcome, RefreshOutcome::LocalConflictKept);
    assert_eq!(updated[1].repo_id.as_deref(), Some("other/elsewhere"));
    assert_eq!(updated[1].evidence, [] as [std::string::String; 0]);
}
