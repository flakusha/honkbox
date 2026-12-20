//! Shared DTOs: the only types that cross the Rust/TS boundary.
//!
//! No routes, DB, tokio, or backend logic — serde + `ts-rs` + `utoipa`
//! derives only, so codegen never pulls in the server dependency tree.

use serde::{Deserialize, Serialize};
use ts_rs::TS;
use utoipa::ToSchema;

/// Liveness probe response.
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct Health {
    /// Always `"ok"` while the server is alive.
    pub status: String,
}

/// Binary name + version response.
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct Version {
    /// Binary name, always `"honkbox"`.
    pub name: String,
    /// Crate version, from `CARGO_PKG_VERSION`.
    pub version: String,
}

#[path = "api/capabilities.rs"]
mod capabilities;

pub use capabilities::*;

#[path = "api/mesh_manifest.rs"]
mod mesh_manifest;

pub use mesh_manifest::*;

#[path = "api/commands.rs"]
mod commands;

pub use commands::*;

#[path = "api/audio.rs"]
mod audio;

pub use audio::*;

#[path = "api/runtime.rs"]
mod runtime;

pub use runtime::*;

#[path = "api/downloads.rs"]
mod downloads;

pub use downloads::*;

/// Wire-contract tests for the `/v1/downloads` DTOs: pinned snake_case
/// enum wire strings and `DownloadState` legacy-default parsing.
#[cfg(test)]
#[path = "api/downloads_tests.rs"]
mod downloads_tests;

#[path = "api/jobs.rs"]
mod jobs;

pub use jobs::*;

#[path = "api/realtime.rs"]
mod realtime;

pub use realtime::*;

#[path = "api/jobs_3d.rs"]
mod jobs_3d;

pub use jobs_3d::*;

#[path = "api/catalog.rs"]
mod catalog;

pub use catalog::*;
#[path = "api/catalog_search.rs"]
mod catalog_search;

pub use catalog_search::*;

#[path = "api/blocks.rs"]
mod blocks;

pub use blocks::*;

#[path = "api/recognition.rs"]
mod recognition;

pub use recognition::*;

#[path = "api/ledger.rs"]
mod ledger;

pub use ledger::*;

#[path = "api/inference.rs"]
mod inference;

pub use inference::*;

#[path = "api/apps.rs"]
mod apps;

pub use apps::*;

#[path = "api/panorama.rs"]
mod panorama;

pub use panorama::*;

#[path = "api/video.rs"]
mod video;

pub use video::*;

#[path = "api/voice.rs"]
mod voice;

pub use voice::*;

#[path = "api/cancel.rs"]
mod cancel;

pub use cancel::*;

#[path = "api/determinism.rs"]
mod determinism;

pub use determinism::*;

#[path = "api/replay.rs"]
mod replay;

pub use replay::*;

#[path = "api/chat.rs"]
mod chat;

pub use chat::*;

#[path = "api/systemone.rs"]
mod systemone;

pub use systemone::*;

#[path = "api/tokenize.rs"]
mod tokenize;

pub use tokenize::*;

#[path = "api/rag.rs"]
mod rag;

pub use rag::*;

#[path = "api/images.rs"]
mod images;

pub use images::*;

#[path = "api/models.rs"]
mod models;

pub use models::*;

#[path = "api/model_fit.rs"]
mod model_fit;

pub use model_fit::*;

#[path = "api/command_plan.rs"]
mod command_plan;

pub use command_plan::*;

/// Wire-contract tests for the `POST /v1/commands/plan` DTOs.
#[cfg(test)]
#[path = "command_plan_tests.rs"]
mod command_plan_tests;

/// Unit tests for the `ModelCatalogEntry::matches_name` resolution predicate.
#[cfg(test)]
#[path = "api/models_tests.rs"]
mod models_tests;

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

/// Property-style hardening of the widened `ChatMessage.content` contract
/// (REQ-8). proptest is not a dependency of this crate, so these tests use
/// exhaustive enumeration over the malformed-grammar variants plus a tiny
/// seeded LCG driving randomized strings and part sequences (deterministic,/// hence reproducible from the seed). Invariants:
/// - the string form round-trips byte-identically (serialization is exactly
///   the JSON encoding of the plain string, for EVERY input);
/// - serialization is ALWAYS `string | null` — never the parts array, and
///   image payloads never echo back;
/// - an unknown part `type` is a named rejection (never a silent accept);
/// - every malformed variant (missing/wrong-typed fields, non-object parts,
///   nested arrays, scalar content) maps to a NAMED error, never a panic;
/// - text parts flatten in order with no separator, and each `image_url`
///   part records its byte offset in the flattened text, so media markers
///   splice back at exactly the right positions.
#[cfg(test)]
#[path = "content_parts_properties.rs"]
mod content_parts_properties;

/// Trainer profile accepted by `POST /v1/train`. Closed vocabulary: an
/// unknown profile is a deserialization error, never a default profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "kebab-case")]
pub enum TrainProfile {
    /// Supervised fine-tuning.
    LlmSft,
    /// Preference tuning; declared by the contract, not an admission promise.
    LlmDpo,
}

/// Final artifact requested by one training job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "kebab-case")]
pub enum TrainExport {
    /// PEFT adapter directory only.
    Adapter,
    /// Adapter merged into the base and converted to GGUF.
    MergedGguf,
}

/// Lifecycle state of one training job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum TrainState {
    /// Admitted, not yet spawned.
    Queued,
    /// A stage child is running.
    Running,
    /// All requested stages finished.
    Completed,
    /// A stage failed.
    Failed,
    /// Cancelled by an operator.
    Cancelled,
}

/// Stage a training job has reached. `Pending` precedes the first child.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum TrainStage {
    /// No stage child started yet.
    Pending,
    /// Supervised training epochs.
    Train,
    /// PEFT merge.
    Merge,
    /// GGUF conversion.
    Convert,
    /// Fixed tool-call smoke evaluation.
    SmokeEval,
    /// Terminal stage, reached only on success.
    Done,
}

/// `POST /v1/train` request (T1 typed contract). The route confines both
/// paths to operator roots and allowlists the profile; this DTO rejects
/// malformed wire values before any job record or child process exists.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct TrainRequest {
    /// Trainer profile; must be allowlisted by the operator.
    pub trainer: TrainProfile,
    /// Base model path or registry slug, confined to `HONKBOX_TRAIN_MODELS`.
    #[serde(deserialize_with = "deserialize_train_path")]
    pub base: String,
    /// Dataset directory, confined to `HONKBOX_TRAIN_DATASETS`.
    #[serde(deserialize_with = "deserialize_train_path")]
    pub dataset_dir: String,
    /// Output basename: 1..=64 ASCII letters, digits, `_` or `-`.
    #[serde(deserialize_with = "deserialize_output_name")]
    pub output_name: String,
    /// Training epochs (1..=20).
    #[serde(deserialize_with = "deserialize_train_epochs")]
    pub epochs: u32,
    /// `LoRA` rank (1..=128).
    #[serde(deserialize_with = "deserialize_train_rank")]
    pub rank: u32,
    /// Sequence length (512..=8192).
    #[serde(deserialize_with = "deserialize_train_seq_len")]
    pub seq_len: u32,
    /// Finite learning rate in 1e-6..=1e-3.
    #[serde(deserialize_with = "deserialize_train_learning_rate")]
    pub learning_rate: f64,
    /// Deterministic seed; `0` when omitted.
    #[serde(default)]
    pub seed: u64,
    /// Artifact to export.
    pub export: TrainExport,
    /// Run the smoke eval after export; `true` when omitted.
    #[serde(default = "default_smoke_eval")]
    pub smoke_eval: bool,
}

fn default_smoke_eval() -> bool {
    true
}

/// One bounded unsigned deserializer: the wire value is rejected at the
/// boundary, so a route can never admit an out-of-range hyperparameter.
macro_rules! bounded_u32_deserializer {
    ($name:ident, $min:expr, $max:expr, $label:literal) => {
        fn $name<'de, D>(deserializer: D) -> Result<u32, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            let value = u32::deserialize(deserializer)?;
            if ($min..=$max).contains(&value) {
                Ok(value)
            } else {
                Err(serde::de::Error::custom(concat!("out of range: ", $label)))
            }
        }
    };
}

bounded_u32_deserializer!(deserialize_train_epochs, 1, 20, "epochs must be 1..=20");
bounded_u32_deserializer!(deserialize_train_rank, 1, 128, "rank must be 1..=128");
bounded_u32_deserializer!(
    deserialize_train_seq_len,
    512,
    8192,
    "seq_len must be 512..=8192"
);

fn deserialize_train_learning_rate<'de, D>(deserializer: D) -> Result<f64, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = blocks::deserialize_finite_f64(deserializer)?;
    if (1e-6..=1e-3).contains(&value) {
        Ok(value)
    } else {
        Err(serde::de::Error::custom(
            "learning_rate must be 1e-6..=1e-3",
        ))
    }
}

fn deserialize_train_path<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = String::deserialize(deserializer)?;
    if !value.is_empty() && value.len() <= 4096 && value.chars().all(|ch| !ch.is_control()) {
        Ok(value)
    } else {
        Err(serde::de::Error::custom("malformed training path"))
    }
}

fn deserialize_output_name<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = String::deserialize(deserializer)?;
    if (1..=64).contains(&value.len())
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
    {
        Ok(value)
    } else {
        Err(serde::de::Error::custom("malformed training output name"))
    }
}

/// `202` acknowledgement for an admitted training job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct TrainAccepted {
    /// Id used by the status and cancel routes.
    pub job_id: String,
    /// Lifecycle state at acknowledgement, always `queued`.
    pub state: TrainState,
}

/// Live status of one training job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct TrainStatus {
    /// The job id from [`TrainAccepted`].
    pub job_id: String,
    /// Current lifecycle state.
    pub state: TrainState,
    /// Current stage; `pending` before the first child starts.
    pub stage: TrainStage,
    /// Bundle directory relative to the data dir, once artifacts land.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle: Option<String>,
    /// Bounded failure reason, when the run failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[cfg(test)]
mod train_contract_tests {
    use super::{
        TrainAccepted, TrainExport, TrainProfile, TrainRequest, TrainStage, TrainState, TrainStatus,
    };
    use serde_json::{Value, json};

    fn request() -> Value {
        json!({
            "trainer": "llm-sft",
            "base": "/models/base.gguf",
            "dataset_dir": "/datasets/toolcalls",
            "output_name": "run_1",
            "epochs": 2,
            "rank": 16,
            "seq_len": 4096,
            "learning_rate": 0.0001,
            "export": "merged-gguf",
        })
    }

    #[test]
    fn valid_request_uses_declared_defaults() {
        let request: TrainRequest = serde_json::from_value(request()).expect("valid train request");
        assert_eq!(request.trainer, TrainProfile::LlmSft);
        assert_eq!(request.export, TrainExport::MergedGguf);
        assert_eq!(request.seed, 0);
        assert!(request.smoke_eval);
    }

    #[test]
    fn unknown_fields_and_closed_enums_are_rejected() {
        let mut value = request();
        value["argv"] = json!("--shell");
        assert!(serde_json::from_value::<TrainRequest>(value).is_err());

        let mut value = request();
        value["trainer"] = json!("other");
        assert!(serde_json::from_value::<TrainRequest>(value).is_err());

        let mut value = request();
        value["export"] = json!("anything");
        assert!(serde_json::from_value::<TrainRequest>(value).is_err());
    }

    #[test]
    fn hyperparameters_are_bounded_at_the_wire() {
        for (field, value) in [
            ("epochs", json!(0)),
            ("epochs", json!(21)),
            ("rank", json!(0)),
            ("rank", json!(129)),
            ("seq_len", json!(511)),
            ("seq_len", json!(8193)),
            ("learning_rate", json!(0.0)),
            ("learning_rate", json!(0.01)),
        ] {
            let mut request = request();
            request[field] = value;
            assert!(
                serde_json::from_value::<TrainRequest>(request).is_err(),
                "{field} bound was not enforced"
            );
        }
    }

    #[test]
    fn paths_and_output_name_are_bounded_at_the_wire() {
        for name in ["", "../escape", "with space", &"x".repeat(65)] {
            let mut request = request();
            request["output_name"] = json!(name);
            assert!(serde_json::from_value::<TrainRequest>(request).is_err());
        }
        for field in ["base", "dataset_dir"] {
            let mut request = request();
            request[field] = json!("");
            assert!(serde_json::from_value::<TrainRequest>(request).is_err());
        }
    }

    #[test]
    fn status_wire_shape_is_typed_and_omits_absent_fields() {
        let accepted = TrainAccepted {
            job_id: "job-1".to_owned(),
            state: TrainState::Queued,
        };
        assert_eq!(
            serde_json::to_value(accepted).expect("serialize acknowledgement"),
            json!({"job_id": "job-1", "state": "queued"})
        );

        let status = TrainStatus {
            job_id: "job-1".to_owned(),
            state: TrainState::Running,
            stage: TrainStage::Train,
            bundle: None,
            error: None,
        };
        assert_eq!(
            serde_json::to_value(status).expect("serialize status"),
            json!({"job_id": "job-1", "state": "running", "stage": "train"})
        );
    }
}
