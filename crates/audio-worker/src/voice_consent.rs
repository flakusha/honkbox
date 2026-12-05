//! Voice cloning consent policy (TASK-voice-clone-policy, epic
//! voice-identity): a reference voice is admitted only with an explicit,
//! recorded consent for exactly those bytes, supplied as operator-staged
//! audio. honkbox never infers consent and a request flag is not consent.
//!
//! No cloning route exists; [`admit`] is the seam every future one calls,
//! and each rejection carries a named error code plus the policy document
//! path, so the rule is discoverable from the error itself.

use std::fmt;

/// Missing or unusable consent record for the reference voice.
pub const CONSENT_REQUIRED: &str = "voice_reference_consent_required";
/// Consent exists, but for different reference bytes.
pub const CONSENT_MISMATCH: &str = "voice_reference_consent_mismatch";
/// The reference came from STT input or a fetched URL, never a voice source.
pub const SOURCE_FORBIDDEN: &str = "voice_reference_source_forbidden";

/// Where the policy is written; every rejection message cites it.
pub const POLICY_DOC: &str = "docs/guide/voice-clone-policy.md";

/// Where a reference voice was taken from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceSource {
    /// Audio the operator staged for this purpose.
    OperatorStaged,
    /// Audio that arrived as a transcription upload.
    SttInput,
    /// Audio fetched from a URL.
    FetchedUrl,
}

impl ReferenceSource {
    fn label(self) -> &'static str {
        match self {
            Self::OperatorStaged => "operator-staged",
            Self::SttInput => "STT input",
            Self::FetchedUrl => "a fetched URL",
        }
    }
}

/// What the cloned voice may be used for; consent is per purpose.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Purpose {
    /// Creating a voice model from the reference.
    Clone,
    /// Synthesizing speech in the reference voice.
    Synthesize,
}

/// One recorded consent, as an operator application writes it into the job
/// bundle sidecar. Valid only when [`Self::invalid_reason`] is `None`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsentRecord {
    /// Who consented (operator-chosen label); non-empty.
    pub subject: String,
    /// SHA-256 (64 lowercase hex) of the exact reference audio bytes.
    pub reference_sha256: String,
    /// The use the subject consented to.
    pub purpose: Purpose,
    /// License of the reference recording; non-empty.
    pub license: String,
    /// Who recorded the consent; non-empty.
    pub recorded_by: String,
    /// The subject's explicit consent; must be `true`.
    pub consent: bool,
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

impl ConsentRecord {
    /// Why this record is not usable evidence (first failing field), or
    /// `None` when it is valid.
    pub fn invalid_reason(&self) -> Option<String> {
        if self.subject.trim().is_empty() {
            return Some("subject is empty".to_owned());
        }
        if !self.consent {
            return Some("consent is not recorded as true".to_owned());
        }
        if !is_sha256_hex(&self.reference_sha256) {
            return Some("reference_sha256 is not 64 lowercase hex digits".to_owned());
        }
        if self.license.trim().is_empty() {
            return Some("license is empty".to_owned());
        }
        if self.recorded_by.trim().is_empty() {
            return Some("recorded_by is empty".to_owned());
        }
        None
    }

    /// `true` when this record is usable consent evidence.
    pub fn is_valid(&self) -> bool {
        self.invalid_reason().is_none()
    }
}

/// The reference voice a request wants to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoiceReference<'a> {
    /// Where the audio came from.
    pub source: ReferenceSource,
    /// The subject the request claims the voice belongs to.
    pub subject: &'a str,
    /// SHA-256 of the reference audio bytes the request carries.
    pub reference_sha256: &'a str,
    /// The intended use.
    pub purpose: Purpose,
}

/// A reference voice that passed the policy, with its consent evidence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmittedVoice {
    /// The consenting subject.
    pub subject: String,
    /// Digest the consent is bound to.
    pub reference_sha256: String,
    /// The admitted use.
    pub purpose: Purpose,
    /// License of the reference recording (for the bundle sidecar).
    pub license: String,
    /// Who recorded the consent (for the bundle sidecar).
    pub recorded_by: String,
}

/// Why a reference voice was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Rejection {
    /// The audio came from a forbidden source.
    Source {
        /// Where it came from.
        source: ReferenceSource,
    },
    /// No valid consent record for this subject and purpose.
    ConsentRequired {
        /// The subject the request named.
        subject: String,
        /// Why the one record found is unusable, when one was.
        reason: Option<String>,
    },
    /// Consent exists but for other bytes.
    Mismatch {
        /// The subject the request named.
        subject: String,
        /// Digest the consent actually covers.
        consented_sha256: String,
    },
}

impl Rejection {
    /// The wire error code (stable contract).
    pub fn code(&self) -> &'static str {
        match self {
            Self::Source { .. } => SOURCE_FORBIDDEN,
            Self::ConsentRequired { .. } => CONSENT_REQUIRED,
            Self::Mismatch { .. } => CONSENT_MISMATCH,
        }
    }
}

impl fmt::Display for Rejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Source { source } => write!(
                f,
                "voice reference from {} is refused: only operator-staged audio can be a \
                 reference voice; see {POLICY_DOC}",
                source.label()
            ),
            Self::ConsentRequired { subject, reason } => match reason {
                Some(reason) => write!(
                    f,
                    "voice reference for {subject:?} needs a recorded consent for this purpose \
                     ({reason}); see {POLICY_DOC}"
                ),
                None => write!(
                    f,
                    "voice reference for {subject:?} has no recorded consent for this purpose; \
                     see {POLICY_DOC}"
                ),
            },
            Self::Mismatch {
                subject,
                consented_sha256,
            } => write!(
                f,
                "voice reference for {subject:?} does not match the bytes the consent was \
                 recorded for (consent covers {consented_sha256}); see {POLICY_DOC}"
            ),
        }
    }
}

impl std::error::Error for Rejection {}

/// Apply the policy to one reference voice against the recorded consents.
///
/// Order: source, then a valid consent record for the same subject and
/// purpose, then the digest binding.
pub fn admit(
    reference: &VoiceReference<'_>,
    records: &[ConsentRecord],
) -> Result<AdmittedVoice, Rejection> {
    if reference.source != ReferenceSource::OperatorStaged {
        return Err(Rejection::Source {
            source: reference.source,
        });
    }
    let subject = reference.subject.trim();
    let mut mismatch: Option<String> = None;
    let mut invalid: Option<String> = None;
    for record in records {
        if record.subject.trim() != subject || record.purpose != reference.purpose {
            continue;
        }
        if let Some(reason) = record.invalid_reason() {
            invalid = invalid.or(Some(reason));
            continue;
        }
        if record.reference_sha256 != reference.reference_sha256 {
            mismatch = mismatch.or(Some(record.reference_sha256.clone()));
            continue;
        }
        return Ok(AdmittedVoice {
            subject: record.subject.trim().to_owned(),
            reference_sha256: record.reference_sha256.clone(),
            purpose: record.purpose,
            license: record.license.trim().to_owned(),
            recorded_by: record.recorded_by.trim().to_owned(),
        });
    }
    if let Some(consented) = mismatch {
        return Err(Rejection::Mismatch {
            subject: subject.to_owned(),
            consented_sha256: consented,
        });
    }
    if subject.is_empty() {
        invalid = Some("subject is empty".to_owned());
    }
    Err(Rejection::ConsentRequired {
        subject: subject.to_owned(),
        reason: invalid,
    })
}

#[cfg(test)]
#[path = "voice_consent/tests.rs"]
mod tests;
