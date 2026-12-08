//! Chat DTOs, split into sibling modules and re-exported here for a flat API.

use super::{Deserialize, Serialize, TS, ToSchema};

#[path = "chat_embeddings.rs"]
#[allow(clippy::wildcard_imports)] // `use super::*;` is the crate-wide DTO-module convention
mod chat_embeddings;
#[path = "chat_messages.rs"]
#[allow(clippy::wildcard_imports)] // `use super::*;` is the crate-wide DTO-module convention
mod chat_messages;
#[path = "chat_native.rs"]
#[allow(clippy::wildcard_imports)] // `use super::*;` is the crate-wide DTO-module convention
mod chat_native;
#[path = "chat_openai.rs"]
#[allow(clippy::wildcard_imports)] // `use super::*;` is the crate-wide DTO-module convention
mod chat_openai;

pub use chat_embeddings::*;
pub use chat_messages::*;
pub use chat_native::*;
pub use chat_openai::*;

#[cfg(test)]
#[path = "../chat_content_tests.rs"]
mod chat_content_tests;

#[cfg(test)]
#[path = "../qwen4_chat_parity_tests.rs"]
mod qwen4_chat_parity_tests;

#[cfg(test)]
#[path = "../keep_alive_tests.rs"]
mod keep_alive_tests;
