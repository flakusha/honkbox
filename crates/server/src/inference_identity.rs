//! Inference identity contract (TASK-inference-cache-correctness, turn 1).
//!
//! An [`InferenceIdentity`] is the domain-separated canonical record of
//! everything that makes a loaded pipeline replayable: the task, the
//! verified content digests of every identity-bearing artifact (weights,
//! projector), the tokenizer/template source, the output-affecting
//! load/runtime options, and the engine + honkbox code versions. Its
//! [`key`](InferenceIdentity::key) is the SHA-256 of the canonical JSON
//! record (via `crate::jobs::determinism::canonical_hash`) and replaces
//! the bare model slug as the cache key in the wiring turn. Digests
//! arrive as arguments — typically from
//! `crate::downloads::verified_artifact_sha256` — so this module has no
//! dependency on the downloads machinery and stays compilable inside
//! every `#[path]` test harness that includes `swap.rs`.

/// The inference modality an identity serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdentityTask {
    /// Chat/completions pipeline.
    Chat,
    /// Embedding pipeline.
    Embeddings,
    /// Image (diffusion) pipeline keyed by its checkpoint weights.
    Image,
}

impl IdentityTask {
    /// The record's `task` tag.
    #[must_use]
    pub fn tag(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Embeddings => "embeddings",
            Self::Image => "image",
        }
    }
}

/// The role an artifact plays in an identity; the record orders weights
/// before projector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArtifactRole {
    /// The model weights.
    Weights,
    /// A sibling `mmproj` vision projector.
    Projector,
}

impl ArtifactRole {
    /// The record's per-artifact `role` tag.
    #[must_use]
    pub fn tag(self) -> &'static str {
        match self {
            Self::Weights => "weights",
            Self::Projector => "projector",
        }
    }
}

/// Where the tokenizer/chat-template inputs come from. GGUF tokenizer and
/// chat-template metadata is embedded in the weights, so it is covered by
/// the weight digest (`Embedded`); an external tokenizer/template
/// artifact contributes its own digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenizerSource {
    /// Embedded GGUF metadata, covered by the weight digest.
    Embedded,
    /// An external tokenizer/template artifact with this digest.
    External {
        /// SHA-256 of the external tokenizer/template artifact.
        sha256: String,
    },
}

/// Identity-validation failures; every variant names the offending input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IdentityError {
    /// No artifacts were supplied.
    EmptyArtifacts,
    /// A digest is not 64 lowercase hex characters.
    BadDigest {
        /// The role whose digest is malformed.
        role: ArtifactRole,
    },
    /// The same role appears more than once.
    DuplicateRole {
        /// The repeated role.
        role: ArtifactRole,
    },
    /// The external tokenizer digest is not 64 lowercase hex.
    BadTokenizerDigest,
}

impl std::fmt::Display for IdentityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyArtifacts => write!(f, "identity requires at least one artifact"),
            Self::BadDigest { role } => {
                write!(f, "{} digest is not 64 lowercase hex", role.tag())
            }
            Self::DuplicateRole { role } => write!(f, "duplicate {} artifact", role.tag()),
            Self::BadTokenizerDigest => {
                write!(f, "external tokenizer digest is not 64 lowercase hex")
            }
        }
    }
}

impl std::error::Error for IdentityError {}

/// A verified inference identity: the canonical cache key input of the
/// wiring turn. Build once per lookup via [`InferenceIdentity::new`],
/// then key caches with [`InferenceIdentity::key`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InferenceIdentity {
    task: IdentityTask,
    artifacts: Vec<(ArtifactRole, String)>,
    tokenizer: TokenizerSource,
    options: serde_json::Value,
    engine_version: String,
    code_version: String,
}

/// True for a 64-character lowercase hex digest.
fn is_sha256_hex(digest: &str) -> bool {
    digest.len() == 64
        && digest
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

impl InferenceIdentity {
    /// Validate and assemble an identity. `artifacts` are accepted in any
    /// order and stored weights-first; `options` is the plain JSON object
    /// of output-affecting load/runtime options (canonical hashing makes
    /// key order irrelevant).
    ///
    /// # Errors
    ///
    /// [`IdentityError::EmptyArtifacts`] on an empty artifact list,
    /// [`IdentityError::BadDigest`] for a malformed artifact digest,
    /// [`IdentityError::DuplicateRole`] for a repeated role, and
    /// [`IdentityError::BadTokenizerDigest`] for a malformed external
    /// tokenizer digest.
    pub fn new(
        task: IdentityTask,
        artifacts: Vec<(ArtifactRole, String)>,
        tokenizer: TokenizerSource,
        options: serde_json::Value,
        engine_version: String,
        code_version: String,
    ) -> Result<Self, IdentityError> {
        if artifacts.is_empty() {
            return Err(IdentityError::EmptyArtifacts);
        }
        for (role, digest) in &artifacts {
            if !is_sha256_hex(digest) {
                return Err(IdentityError::BadDigest { role: *role });
            }
        }
        let mut seen = std::collections::HashSet::new();
        for (role, _) in &artifacts {
            if !seen.insert(*role) {
                return Err(IdentityError::DuplicateRole { role: *role });
            }
        }
        if let TokenizerSource::External { sha256 } = &tokenizer
            && !is_sha256_hex(sha256)
        {
            return Err(IdentityError::BadTokenizerDigest);
        }
        let mut artifacts = artifacts;
        artifacts.sort_by_key(|(role, _)| match role {
            ArtifactRole::Weights => 0,
            ArtifactRole::Projector => 1,
        });
        Ok(Self {
            task,
            artifacts,
            tokenizer,
            options,
            engine_version,
            code_version,
        })
    }

    /// The canonical, domain-separated identity record: a structured JSON
    /// document tagged with its schema — never concatenated values — so
    /// no artifact-boundary or field-boundary ambiguity can collapse two
    /// identities into one hash.
    #[must_use]
    pub fn record(&self) -> serde_json::Value {
        serde_json::json!({
            "schema": "honkbox.inference-identity/v1",
            "task": self.task.tag(),
            "artifacts": self
                .artifacts
                .iter()
                .map(|(role, sha256)| serde_json::json!({
                    "role": role.tag(),
                    "sha256": sha256,
                }))
                .collect::<Vec<_>>(),
            "tokenizer": match &self.tokenizer {
                TokenizerSource::Embedded => serde_json::json!("embedded"),
                TokenizerSource::External { sha256 } => {
                    serde_json::json!({ "external": { "sha256": sha256 } })
                }
            },
            "options": self.options,
            "engine_version": self.engine_version,
            "code_version": self.code_version,
        })
    }

    /// The identity cache key: `crate::jobs::determinism::canonical_hash`
    /// of [`record`](InferenceIdentity::record) — 64 lowercase hex.
    #[must_use]
    pub fn key(&self) -> String {
        crate::jobs::determinism::canonical_hash(&self.record())
    }
}

#[cfg(test)]
#[path = "inference_identity_tests.rs"]
mod tests;
