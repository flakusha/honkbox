//! Structural validation for the exportable 3D-model formats
//! (TASK-model-format-validation).
//!
//! The gate sits in front of every model-artifact export: bytes + the
//! claimed file extension go in, a [`ValidatedModel`] provenance record or
//! a named [`ModelReject`] comes out. Header/structure checks ONLY — no
//! in-process rendering, training, or decompression of splat payloads;
//! semantic validation stays with the external `gltf-transform`
//! inspect/validate step of the engine-bundle ticket.
//!
//! # Per-format depth (and its honest limits)
//!
//! - **glb** — the typed header gate below (magic, version 2, declared
//!   length sanity) plus the LANDED bounded container walk
//!   ([`crate::container::validate_glb`]): chunk layout, per-chunk and
//!   total budgets, and the external-buffer rule are that reader's
//!   contract, not duplicated here.
//! - **ply** — a pure-byte header parse: `format` line (ascii and
//!   `binary_little_endian` only; `binary_big_endian` is rejected with the
//!   encoding named), element/property grammar, declared-count budgets,
//!   and a declared-vs-present payload-size crosscheck. The crosscheck is
//!   EXACT only for binary files whose elements carry no list property
//!   (fixed row width); with list properties only a minimum size is
//!   derivable, and ASCII payloads have no derivable length at all — those
//!   are validated as far as the header allows and no further.
//! - **splat** — headerless by spec (the antimatter15/PlayCanvas layout is
//!   a fixed 32-byte record dump: position 3×f32, scale 3×f32, color 4×u8,
//!   quaternion 4×u8): the whole contract is a nonempty size that is a
//!   multiple of the 32-byte stride, within the registry budgets. Record
//!   CONTENT is not verifiable without a full parse; none happens here.
//! - **spz** — v4 plaintext header, verified against the reference
//!   implementation (nianticlabs/spz `load-spz.h`/`load-spz.cc`): NGSP
//!   magic, version 4, and the reference's own point-count bound
//!   (`(fileSize × 1024) / 9`, the compression-ratio ceiling the loader
//!   enforces). Legacy v1–3 files are gzip-wrapped with the header INSIDE
//!   the compressed stream: in-process validation stops at the gzip
//!   envelope (magic + minimum envelope size) and says so — the loader
//!   validates the inner header when it decompresses. `shDegree`,
//!   `flags`, `numStreams`, and `tocByteOffset` are read but only
//!   version/numPoints are enforced: they are advisory fields whose
//!   interpretation is version-negotiated by the loader.
//!
//! # Admission and naming
//!
//! The extension allowlist is [`crate::formats::MODEL_EXPORT_FORMATS`] —
//! the registry rows with `model_export`; this module never restates it.
//! `fbx`/`usd`/`obj` are `external_only` registry rows: a claim for one is
//! answered with [`ModelReject::ExternalOnly`] (code `model_external_only`)
//! and is NEVER converted or silently accepted. Identification is
//! magic-first: a claimed container whose bytes already identify as a
//! DIFFERENT registered format is rejected naming the SNIFFED format,
//! never the claimed extension (the registry's rejection convention).
//!
//! # Trust boundary (authorization is NOT this gate)
//!
//! This gate is FORMAT admission only: it makes no caller-identity or
//! permission decision, and the claimed file extension is UNTRUSTED
//! client input (the bytes decide identification; the extension merely
//! selects the expected container). Default-deny holds structurally:
//! every non-allowlisted claim — unknown extension, known non-model
//! container, external-only format, unrecognized bytes, budget excess —
//! is a named [`ModelReject`]. Caller authentication/authorization remain
//! the router's existing contract: whatever route wires this gate
//! sits behind the bearer hoop with the per-request `api_key_env`
//! check, and a
//! `ValidatedModel` verdict MUST NOT be treated as authorization.
//!
//! # Rejection codes (named, route-mappable)
//!
//! [`ModelReject::code`] yields the stable wire codes:
//! `unsupported_model_extension`, `model_external_only`,
//! `model_header_invalid`, `model_truncated`, `model_too_large`.
//!
//! # Wiring point (no route consumes the gate yet)
//!
//! The natural consumers — the model artifact ingest path and the
//! engine-bundle export (TASK-model-bundle-validation) — are not landed.
//! When that ticket wires it: call [`validate_model`] with the artifact
//! bytes and the upload's file extension, answer with
//! [`ModelReject::code`]/[`ModelReject::detail`], and write
//! [`validation_sidecar`] as `<artifact>.validation.json` beside the
//! artifact (the `downloads.rs` sidecar-suffix convention, `jobs.rs`
//! sidecar JSON shape). Until then everything here is
//! `#![allow(dead_code)]` in the server binary; the test suite exercises
//! every path via the `#[path]` include.
//!
//! # Module layout
//!
//! The gate is cut into cohesive sibling modules under `model_formats/`:
//! [`common`] holds the shared vocabulary (the provenance record, the
//! rejection vocabulary, the format constants, the digest and the
//! per-format dispatch), [`glb`] the GLB header gate and container
//! limits, [`ply`] the PLY header grammar and size crosscheck, and
//! [`splat_spz`] the splat and SPZ gates. This module stays the facade:
//! every `crate::model_formats::…` path keeps resolving through the
//! re-exports below.

// No in-binary consumer yet: the gate wires into the model-bundle export
// path (TASK-model-bundle-validation). See the wiring-point section above.
#![allow(dead_code)]

#[path = "model_formats/common.rs"]
mod common;
#[path = "model_formats/glb.rs"]
mod glb;
#[path = "model_formats/glb_accessors.rs"]
mod glb_accessors;
#[path = "model_formats/glb_doc.rs"]
mod glb_doc;
#[path = "model_formats/glb_tables.rs"]
mod glb_tables;
#[path = "model_formats/ply.rs"]
mod ply;
#[path = "model_formats/splat_spz.rs"]
mod splat_spz;

// The gate has no in-crate consumer yet; the paths stay public to the
// crate so the export wiring point can name them.
#[allow(unused_imports)]
pub(crate) use common::{
    ModelReject, SIDECAR_SUFFIX, VALIDATOR_VERSION, ValidatedModel, validate_model,
    validation_sidecar,
};
