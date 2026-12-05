use super::*;

const DIGEST_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const DIGEST_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

fn record(sha: &str) -> ConsentRecord {
    ConsentRecord {
        subject: "speaker-7".to_owned(),
        reference_sha256: sha.to_owned(),
        purpose: Purpose::Clone,
        license: "CC-BY-4.0".to_owned(),
        recorded_by: "operator-app".to_owned(),
        consent: true,
    }
}

fn reference<'a>(source: ReferenceSource, sha: &'a str) -> VoiceReference<'a> {
    VoiceReference {
        source,
        subject: "speaker-7",
        reference_sha256: sha,
        purpose: Purpose::Clone,
    }
}

#[test]
fn stt_input_and_fetched_urls_are_refused_even_with_consent() {
    for source in [ReferenceSource::SttInput, ReferenceSource::FetchedUrl] {
        let err = admit(&reference(source, DIGEST_A), &[record(DIGEST_A)]).expect_err("source");
        assert_eq!(err.code(), "voice_reference_source_forbidden");
        assert!(err.to_string().contains(POLICY_DOC), "{err}");
    }
}

#[test]
fn no_record_is_the_named_consent_error_citing_the_policy() {
    let err =
        admit(&reference(ReferenceSource::OperatorStaged, DIGEST_A), &[]).expect_err("no record");
    assert_eq!(err.code(), "voice_reference_consent_required");
    assert!(err.to_string().contains(POLICY_DOC), "{err}");
    let text = err.to_string();
    assert!(text.contains("no recorded consent"), "{text}");
}

#[test]
fn invalid_records_are_not_consent_and_name_the_reason() {
    let refused = ConsentRecord {
        consent: false,
        ..record(DIGEST_A)
    };
    let bad_digest = ConsentRecord {
        reference_sha256: "abc".to_owned(),
        ..record(DIGEST_A)
    };
    let no_license = ConsentRecord {
        license: "  ".to_owned(),
        ..record(DIGEST_A)
    };
    for bad in [refused, bad_digest, no_license] {
        assert!(!bad.is_valid(), "{bad:?}");
    }
    let err = admit(
        &reference(ReferenceSource::OperatorStaged, DIGEST_A),
        &[ConsentRecord {
            consent: false,
            ..record(DIGEST_A)
        }],
    )
    .expect_err("refused record");
    assert_eq!(err.code(), "voice_reference_consent_required");
    let text = err.to_string();
    assert!(text.contains("consent is not recorded as true"), "{text}");
}

#[test]
fn consent_for_other_bytes_is_a_mismatch_not_an_admission() {
    let err = admit(
        &reference(ReferenceSource::OperatorStaged, DIGEST_B),
        &[record(DIGEST_A)],
    )
    .expect_err("other bytes");
    assert_eq!(err.code(), "voice_reference_consent_mismatch");
}

#[test]
fn a_valid_record_for_the_same_bytes_purpose_and_subject_admits() {
    let admitted = admit(
        &reference(ReferenceSource::OperatorStaged, DIGEST_A),
        &[record(DIGEST_A)],
    )
    .expect("valid consent");
    assert_eq!(admitted.subject, "speaker-7");
    assert_eq!(admitted.license, "CC-BY-4.0");
    assert_eq!(admitted.recorded_by, "operator-app");
    assert_eq!(admitted.reference_sha256, DIGEST_A);
}

#[test]
fn consent_is_per_purpose_and_per_subject() {
    let clone_only = record(DIGEST_A);
    let synthesize = VoiceReference {
        purpose: Purpose::Synthesize,
        ..reference(ReferenceSource::OperatorStaged, DIGEST_A)
    };
    assert_eq!(
        admit(&synthesize, std::slice::from_ref(&clone_only))
            .expect_err("clone record")
            .code(),
        "voice_reference_consent_required"
    );
    let other = VoiceReference {
        subject: "speaker-8",
        ..reference(ReferenceSource::OperatorStaged, DIGEST_A)
    };
    assert_eq!(
        admit(&other, std::slice::from_ref(&clone_only))
            .expect_err("other subject")
            .code(),
        "voice_reference_consent_required"
    );
}
