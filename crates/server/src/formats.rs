//! Binary format registry: the single per-format source of truth for what
//! this build can read and write, derived from the codecs actually compiled
//! in (workspace `image` features + the `honkbox-sd-core` encoders), not a
//! hand-maintained prose list.
//!
//! One row per canonical format name maps it to its [`FormatKind`], IANA
//! MIME type, file extensions (advisory metadata — identification is ALWAYS
//! by magic bytes), leading-byte signatures, read/write capability, and
//! byte/size budgets. Every consumer — the `/v1/capabilities` `formats`
//! section and the route validators — queries this table, so the advertised
//! format set can never drift from the accepted format set:
//!
//! - `formats.read` = rows with `sd_image_ingest` (what the SD ingest
//!   validators accept: edits `image`/`mask`, `ControlNet` `control_image`);
//! - `formats.write` = rows with `output` (the compiled encoder set,
//!   locked to the `honkbox_sd_core::OutputFormat` enum by a routes-level
//!   unit test — the enum mapping itself stays at the routes layer, see
//!   `FormatInfo::output`);
//! - ingest validators identify bytes with [`sniff`]/[`identify_png`] and
//!   reject unknown/mismatched containers with named errors;
//! - output validators accept exactly the `output` rows (the wire name →
//!   `OutputFormat` enum mapping lives at the routes call site);
//! - the model export gate accepts exactly the `model_export` rows — the
//!   [`MODEL_EXPORT_FORMATS`] allowlist shared with the structural
//!   validator ([`crate::model_formats`]); `fbx`/`usd`/`obj` are
//!   `external_only` (external conversion only, never silently accepted);
//!
//! # Compile-time codec derivation
//!
//! The `const _: Option<…>` probes below name one decoder per raster
//! format and an encoder only where an `output` row exists (EXR is
//! decode-only in the product encoder enum). Those types only exist when
//! the workspace `Cargo.toml` enables the same-named `image` feature, so
//! flipping a feature off breaks THIS file's compilation and forces the
//! capability columns to be revisited — the table cannot silently drift
//! from the build. The `output` column holds the concrete same codecs
//! sd-core's encode path wraps. The write column is pure data
//! (`output`/`output_compression` bools) and the routes layer owns the
//! wire-name → enum mapping, locked to `OutputFormat::ALL` by a unit test —
//! this module references no sd-core symbols at all, so including it in a
//! test binary never links the native backends.
//!
//! # Enforcement (where each budget is applied)
//!
//! - The image-ops pixel cap (`decoded_pixels` on the accepted rows, the
//!   same `16_777_216` line the route enforced inline before this
//!   registry) is checked after decode, so it also covers a rasterized
//!   vector or a flattened layered document.
//! - **TASK-container-safety** landed the bounded archive reader
//!   ([`crate::container`]): the `entries` / `uncompressed_bytes` /
//!   `entry_bytes` budgets are the limits its reader enforces, and the
//!   `ora` row is the one that feeds them.
//! - **TASK-svg-ora-support** landed the vector reader ([`crate::svg`],
//!   [`crate::ora`]): the `svg` row's `elements` / `uncompressed_bytes`
//!   budgets are the limits the SVG validator enforces, and the `ora`
//!   row's budgets are the limits the ORA reader enforces over the
//!   bounded container.
//! - The `image_ops_input` column IS the admission rule for
//!   `/v1/image-ops`: flipping it on for `svg`/`ora` is what makes the
//!   route accept those containers (the magic sniff still has the last
//!   word, so a mismatched declaration stays `format_mismatch`).
//!   Rows with no capability (`false`/`None` everywhere) are inert: they
//!   appear in no advertisement and no validator accepts them.
//!
//! # Rejection codes
//!
//! [`FormatReject`] carries the structured verdict; call sites attach the
//! stable error code. Canonical pairing: an unrecognized container is
//! `unsupported_format`, a signature that identifies a DIFFERENT format is
//! `format_mismatch`. Established route codes are kept for wire
//! compatibility (`invalid_image`/`invalid_mask`/`invalid_control_image`
//! on the SD ingest path, `invalid_image_op_inputs` on image-ops);
//! `format_mismatch` is used wherever a declaration can actually disagree
//! with the bytes (image-ops data URIs). Every message names the sniffed
//! format, never the claimed extension.
//!
//! # Module layout
//!
//! The registry is cut into cohesive sibling modules under `formats/`:
//! [`kind`] holds the format-kind/budget/row metadata, [`registry`] the
//! table and the compile-time codec probes, [`identify`] the magic-byte
//! sniffing and the PNG verdict, [`capabilities`] the capability queries,
//! and `tests` the registry regressions. This module stays the facade:
//! every `crate::formats::…` path keeps resolving through the re-exports
//! below.

#[path = "formats/capabilities.rs"]
mod capabilities;
#[path = "formats/identify.rs"]
mod identify;
#[path = "formats/kind.rs"]
mod kind;
#[path = "formats/registry.rs"]
mod registry;
#[cfg(test)]
#[path = "formats/tests.rs"]
mod tests;

#[allow(unused_imports)] // used by model_formats, absent from most path-include harnesses
pub(crate) use capabilities::model_row_for_extension;
pub(crate) use capabilities::{
    MODEL_EXPORT_FORMATS, image_ops_by_mime, image_ops_extensions, image_ops_inputs, output_rows,
    sd_ingest_names,
};
#[cfg(test)]
pub(crate) use capabilities::{exportable_model_names, exportable_model_rows};
pub(crate) use identify::{identify_png, sniff};
pub(crate) use kind::{FormatInfo, FormatKind, MAX_DECODED_PIXELS};
#[allow(unused_imports)] // image-ops limits only; absent from the model-format harness
pub(crate) use kind::{MAX_DECODED_ALLOC_BYTES, MAX_DECODED_EDGE};
// `FormatBudget` (the row's budget type) and `FormatReject` (the ingest
// verdict) are part of this module's surface but no in-crate caller names
// them directly — they are reachable through the rows and the verdict.
#[allow(unused_imports)]
pub(crate) use identify::FormatReject;
#[allow(unused_imports)]
pub(crate) use kind::FormatBudget;
