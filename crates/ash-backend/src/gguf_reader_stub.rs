//! Disconnected deterministic contract tests for the shared strict GGUF reader.
//!
//! The production parser already owns GGUF decoding. This stub deliberately
//! reuses `checkpoint::{GgufMap, GgufTensor, GgufValue}` and the Ash
//! `io::ErrorKind::InvalidData` convention instead of introducing a second
//! reader. `lib.rs` declares this module behind `ash-compute`; the promotion
//! review keeps it test-only, with `checkpoint/gguf.rs` as the single parser.

#[cfg(test)]
#[path = "gguf_reader_stub/tests.rs"]
mod tests;
