//! Temporary Cargo harness for the disconnected Krea 2 proof. It includes the
//! real krea2 and shared CPU substrate sources without wiring them into lib.rs.

// Isolated numeric fixture: exact float/index assertions and shim APIs are intentional.
#![allow(dead_code)]
#![allow(missing_docs)]
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::chunks_exact_to_as_chunks,
    clippy::doc_markdown,
    clippy::float_cmp,
    clippy::manual_is_multiple_of,
    clippy::too_many_lines
)]

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VkError {
    Device(String),
}

impl std::fmt::Display for VkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Device(message) => write!(f, "{message}"),
        }
    }
}

#[path = "."]
pub mod model {
    #[path = "../src/decoder_ops.rs"]
    pub mod decoder_ops;
}

#[path = "."]
pub mod dit {
    pub(crate) fn invalid(field: &str, detail: &str) -> crate::VkError {
        crate::VkError::Device(format!("flow_dit: {field} {detail}"))
    }

    #[path = "../src/dit/block.rs"]
    pub mod block;
    #[path = "../src/dit/flow.rs"]
    pub mod flow;
    #[path = "../src/dit/positions.rs"]
    pub mod positions;
    #[path = "../src/dit/spec.rs"]
    pub mod spec;
}

#[path = "../src/krea2/mod.rs"]
pub mod krea2;
