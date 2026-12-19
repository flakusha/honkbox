//! Shared vocabulary of the model-format gate: the provenance record, the
//! named rejection vocabulary, the registry budgets, the per-format
//! dispatch, and the digest every verdict records.
//!
//! The format-specific gates live in the sibling modules (`glb`, `ply`,
//! `splat_spz`); this module owns what they all share.

#![allow(dead_code)]

use sha2::{Digest, Sha256};

use crate::formats::{self, FormatInfo};

use super::glb::validate_glb_artifact;
use super::ply::validate_ply;
use super::splat_spz::{validate_splat, validate_spz};

/// Version of THIS validator, recorded in every sidecar so a consumer can
/// tell which structural contract produced a verdict.
pub(crate) const VALIDATOR_VERSION: &str = "model-formats/1";

/// Sidecar suffix: the validation record lands as
/// `<artifact>.validation.json` next to the artifact.
pub(crate) const SIDECAR_SUFFIX: &str = ".validation.json";

/// SPZ v4 header: 32 bytes, plaintext (verified against the reference
/// implementation's `static_assert(sizeof(NgspFileHeader) == 32)`).
pub(super) const SPZ_HEADER_BYTES: usize = 32;
/// SPZ v4 header version (the reference's `LATEST_SPZ_HEADER_VERSION` ==
/// `MIN_ZSTD_SPZ_HEADER_VERSION` == 4).
pub(super) const SPZ_VERSION: u32 = 4;
/// `numPoints` is consumed as `int32_t` downstream (the reference rejects
/// anything above `INT32_MAX` for exactly this reason); spelled as a const
/// so no cast is involved.
pub(super) const SPZ_MAX_POINTS: u64 = 2_147_483_647;
/// The reference's generous compression-ratio ceiling
/// (`kMaxCompressionRatio`): a file of `len` bytes cannot honestly carry
/// more than `(len × 1024) / 9` points.
pub(super) const SPZ_MAX_RATIO: u64 = 1024;
/// Minimum honest bytes per point (the reference's `kMinBytesPerPoint`):
/// the positions stream alone is 3 components × 3 bytes.
pub(super) const SPZ_MIN_BYTES_PER_POINT: u64 = 9;
/// Minimum legacy gzip envelope, restoring the old header-only gate's
/// threshold: the fixed 10-byte gzip header plus the 8-byte deflate
/// trailer — anything shorter is cut short.
pub(super) const SPZ_GZIP_MIN_BYTES: usize = 18;
/// The Adobe coordinate-system extension type (0xADBE0003): its payload
/// names the coordinate system the data is stored in.
pub(super) const SPZ_COORD_EXT_TYPE: u32 = 0xADBE_0003;
/// The v4 header flag that announces an extension zone (the reference's
/// `FlagHasExtensions` == 0x2): without it the bytes between the header
/// and the table of contents carry no extension records.
pub(super) const SPZ_FLAG_HAS_EXTENSIONS: u8 = 0x02;
/// The splat record stride (antimatter15/PlayCanvas layout), in bytes.
pub(super) const SPLAT_RECORD_BYTES: u64 = 32;
/// PLY header bound: a legitimate PLY header is a few hundred bytes; the
/// bound keeps a crafted header from being an unbounded parse.
pub(super) const PLY_HEADER_MAX: usize = 64 * 1024;
/// PLY element-declaration bound (the 64 KiB header bound already limits
/// the parse; this names the policy in the rejection instead).
pub(super) const PLY_MAX_ELEMENTS: usize = 1024;

/// Provenance record for a validated artifact: everything the sidecar
/// records and the caller needs to label the artifact.
/// `serde_json::Value` (never `Eq`): the geometry section carries
/// measurements, so the record keeps `PartialEq` only.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ValidatedModel {
    /// Canonical registry name of the format ("glb", "ply", "splat",
    /// "spz") — the sniffed/validated truth, never the claimed extension.
    pub format: &'static str,
    /// Format version when the header carries one: GLB version (always 2
    /// here), PLY format version (1), SPZ NGSP version (4). `None` for
    /// headerless splat records and the opaque gzip-wrapped legacy SPZ
    /// envelope (its header lives inside the compressed stream).
    pub format_version: Option<u32>,
    /// Lowercase-hex SHA-256 of the validated bytes (the established
    /// per-module digest form).
    pub sha256: String,
    /// Artifact size in bytes.
    pub size: u64,
    /// What the container's header says about its splat payload. Reported
    /// as FIELDS, never as a new rejection code: the accept/reject set is
    /// unchanged by them.
    pub splat: SplatFacts,
    /// The `geometry_screening` sidecar section for a GLB with a decodable
    /// triangle mesh (decode facts, the ten metrics, the named rejection
    /// codes); `None` when nothing was decoded — also FIELDS, never a new
    /// rejection code, and never a verdict.
    pub geometry: Option<serde_json::Value>,
}

/// What a splat container's header says about its payload: the point
/// count, the spherical-harmonic degree and the coordinate system. Every
/// field is optional — a container that does not carry the information
/// reports `None` rather than a guess.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct SplatFacts {
    /// The number of points (gaussians) the container declares.
    pub point_count: Option<u32>,
    /// The spherical-harmonic degree the payload is quantized for.
    pub sh_degree: Option<u8>,
    /// The coordinate system the payload is stored in ("rub" for the
    /// reference's default, or the name the coordinate extension carries).
    pub coordinate_system: Option<&'static str>,
    /// The family that coordinate system belongs to: "standard" or
    /// "rotated" (the reference's two coordinate families).
    pub coordinate_family: Option<&'static str>,
}

/// Structured rejection with a stable named code — the gate's whole
/// admission vocabulary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ModelReject {
    /// The claimed extension is not a model export format (unknown
    /// extension, or a known NON-model container such as `png`).
    UnsupportedExtension,
    /// The claimed extension names an `external_only` interchange format:
    /// conversion happens outside this server, never in-process.
    ExternalOnly {
        /// Canonical name of the external-only format ("fbx", "usd",
        /// "obj").
        format: &'static str,
    },
    /// The bytes are present but the container is structurally invalid
    /// (bad magic, bad version, inconsistent declared sizes with extra
    /// bytes present, broken chunk table, unknown directives).
    HeaderInvalid {
        /// What is wrong with the container.
        detail: String,
    },
    /// The container declares more bytes than are present (or ends
    /// mid-structure).
    Truncated {
        /// Which declared structure is cut short.
        detail: String,
    },
    /// A registry budget is exceeded (artifact bytes, declared element or
    /// point count).
    TooLarge {
        /// The budget that was exceeded.
        limit: u64,
        /// The declared or actual size.
        found: u64,
    },
    /// The bytes are a valid instance of a supported format, but of a
    /// VARIANT this gate does not decode: the legacy gzip-wrapped SPZ,
    /// whose header lives inside the compressed stream.
    UnsupportedVariant {
        /// Canonical name of the format ("spz").
        format: &'static str,
        /// Why this variant is not handled here.
        detail: String,
    },
    /// A glTF table entry is structurally invalid (a bad component type,
    /// a zero count, an unaligned offset) even though it stays in bounds.
    AccessorInvalid {
        /// Which table entry fails which glTF 2.0 rule.
        detail: String,
    },
    /// A glTF table entry indexes or spans past the buffer/bufferView it
    /// names: the declared geometry reads bytes the container does not
    /// hold.
    AccessorOutOfBounds {
        /// Which table entry reaches past which table.
        detail: String,
    },
    /// A mesh accessor depends on a compressed-geometry extension
    /// (Draco/meshopt): this gate links no decoder, so the accessor is
    /// refused BY NAME rather than passed through unvalidated.
    CompressedAccessor {
        /// The extension name (`KHR_draco_mesh_compression` or
        /// `EXT_meshopt_compression`).
        extension: &'static str,
        /// Whether that extension is listed in `extensionsRequired`.
        required: bool,
        /// Where the extension was referenced and whether it is listed in
        /// or missing from `extensionsRequired`.
        detail: String,
    },
}

impl ModelReject {
    /// The stable error code for the route layer.
    pub(crate) fn code(&self) -> &'static str {
        match self {
            Self::UnsupportedExtension => "unsupported_model_extension",
            Self::ExternalOnly { .. } => "model_external_only",
            Self::HeaderInvalid { .. } => "model_header_invalid",
            Self::Truncated { .. } => "model_truncated",
            Self::TooLarge { .. } => "model_too_large",
            Self::UnsupportedVariant { .. } => "model_unsupported_variant",
            Self::AccessorInvalid { .. } => "model_accessor_invalid",
            Self::AccessorOutOfBounds { .. } => "model_accessor_out_of_bounds",
            Self::CompressedAccessor { .. } => "model_compressed_accessor",
        }
    }

    /// Human-readable detail for the error message — names what failed
    /// (the sniffed format, the declared structure, the budget), never the
    /// claimed extension.
    pub(crate) fn detail(&self) -> String {
        match self {
            Self::UnsupportedExtension => format!(
                "the exportable model formats are {}; fbx, usd and obj are external-only conversions",
                crate::formats::MODEL_EXPORT_FORMATS.join(", ")
            ),
            Self::ExternalOnly { format } => format!(
                "{format} is external-only: convert it to one of {} outside this server; \
                 it is never read or written in-process",
                crate::formats::MODEL_EXPORT_FORMATS.join(", ")
            ),
            Self::HeaderInvalid { detail } => {
                format!("the model container is invalid: {detail}")
            }
            Self::Truncated { detail } => {
                format!("the model container is truncated: {detail}")
            }
            Self::TooLarge { limit, found } => {
                format!("the model declares or holds {found}, exceeding the limit of {limit}")
            }
            Self::UnsupportedVariant { format, detail } => {
                format!("the {format} container is an unsupported variant: {detail}")
            }
            Self::AccessorInvalid { detail } => {
                format!("the model declares an invalid glTF table entry: {detail}")
            }
            Self::AccessorOutOfBounds { detail } => {
                format!("the model declares glTF table data outside its buffers: {detail}")
            }
            Self::CompressedAccessor {
                extension,
                required,
                detail,
            } => {
                let status = if *required {
                    "listed in"
                } else {
                    "missing from"
                };
                format!(
                    "the model uses the {extension} compressed-geometry extension ({status} \
                     extensionsRequired); no decoder is linked, so it is refused: {detail}"
                )
            }
        }
    }
}

impl std::fmt::Display for ModelReject {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code(), self.detail())
    }
}

/// Validate model-artifact bytes for export. `claimed_extension` is the
/// upload's file extension (leading dot optional, case-insensitive); the
/// BYTES decide identification (magic-first), the extension only selects
/// the expected container.
pub(crate) fn validate_model(
    bytes: &[u8],
    claimed_extension: &str,
) -> Result<ValidatedModel, ModelReject> {
    let extension = claimed_extension
        .trim_start_matches('.')
        .to_ascii_lowercase();
    let Some(row) = formats::model_row_for_extension(&extension) else {
        return Err(ModelReject::UnsupportedExtension);
    };
    if row.external_only {
        return Err(ModelReject::ExternalOnly { format: row.name });
    }
    // Magic-first: bytes that already identify as a DIFFERENT registered
    // format reject with the sniffed name (the same `.glb` filename can
    // carry jpeg bytes).
    if let Some(other) = formats::sniff(bytes)
        && other.name != row.name
    {
        return Err(ModelReject::HeaderInvalid {
            detail: format!("the bytes are {}", other.name),
        });
    }
    validate_export_format(bytes, row)
}

/// Dispatch to the per-format structural validator and assemble the
/// provenance record. Registry budgets are checked here, before any
/// structure is parsed.
fn validate_export_format(
    bytes: &[u8],
    row: &'static FormatInfo,
) -> Result<ValidatedModel, ModelReject> {
    let size = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    if let Some(limit) = row.budget.uncompressed_bytes
        && size > limit
    {
        return Err(ModelReject::TooLarge { limit, found: size });
    }
    let (format_version, splat, geometry) = match row.name {
        "glb" => {
            let (version, geometry) = validate_glb_artifact(bytes, row)?;
            (version, SplatFacts::default(), geometry)
        }
        "ply" => {
            let (version, geometry) = validate_ply(bytes, row)?;
            (version, SplatFacts::default(), geometry)
        }
        "splat" => {
            let (version, splat) = validate_splat(bytes, row)?;
            (version, splat, None)
        }
        "spz" => {
            let (version, splat) = validate_spz(bytes, row)?;
            (version, splat, None)
        }
        // Locked: `model_export` rows are exactly these four (the
        // allowlist invariant test fails first if the registry drifts).
        other => unreachable!("unhandled exportable model format {other}"),
    };
    Ok(ValidatedModel {
        format: row.name,
        format_version,
        sha256: sha256_hex(bytes),
        size,
        splat,
        geometry,
    })
}

/// The sidecar JSON for a validated artifact, written as
/// `<artifact>.validation.json` beside it (downloads.rs suffix
/// convention, jobs.rs JSON shape). Format version is `null` when the
/// header does not carry one.
pub(crate) fn validation_sidecar(validated: &ValidatedModel) -> serde_json::Value {
    let mut sidecar = serde_json::json!({
        "format": validated.format,
        "format_version": validated.format_version,
        "validator_version": VALIDATOR_VERSION,
        "sha256": validated.sha256,
        "size_bytes": validated.size,
    });
    if let Some(geometry) = &validated.geometry {
        sidecar["geometry_screening"] = geometry.clone();
    }
    sidecar
}

/// Lowercase-hex SHA-256 — the established per-module digest form
/// (svg.rs/ora.rs/determinism.rs all carry the same five lines so each
/// module stays standalone under `#[path]` includes).
fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal valid ASCII PLY (the one pure round-trip through
    /// `validate_model`: magic-first sniff, registry dispatch, digest).
    fn ascii_ply() -> Vec<u8> {
        b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n1.0\n".to_vec()
    }

    #[test]
    fn every_reject_carries_a_stable_code() {
        let rejects = [
            ModelReject::UnsupportedExtension,
            ModelReject::ExternalOnly { format: "obj" },
            ModelReject::HeaderInvalid {
                detail: "d".to_owned(),
            },
            ModelReject::Truncated {
                detail: "d".to_owned(),
            },
            ModelReject::TooLarge { limit: 8, found: 9 },
            ModelReject::UnsupportedVariant {
                format: "spz",
                detail: "d".to_owned(),
            },
            ModelReject::AccessorInvalid {
                detail: "d".to_owned(),
            },
            ModelReject::AccessorOutOfBounds {
                detail: "d".to_owned(),
            },
            ModelReject::CompressedAccessor {
                extension: "KHR_draco_mesh_compression",
                required: true,
                detail: "d".to_owned(),
            },
        ];
        let codes = [
            "unsupported_model_extension",
            "model_external_only",
            "model_header_invalid",
            "model_truncated",
            "model_too_large",
            "model_unsupported_variant",
            "model_accessor_invalid",
            "model_accessor_out_of_bounds",
            "model_compressed_accessor",
        ];
        for (reject, code) in rejects.iter().zip(codes) {
            assert_eq!(reject.code(), code, "{}", reject.detail());
        }
    }

    #[test]
    fn detail_messages_name_the_verdict() {
        assert_eq!(
            ModelReject::TooLarge { limit: 8, found: 9 }.detail(),
            "the model declares or holds 9, exceeding the limit of 8"
        );
        let obj = ModelReject::ExternalOnly { format: "obj" };
        assert!(obj.detail().starts_with("obj is external-only:"), "{obj:?}");
        let truncated = ModelReject::Truncated {
            detail: "cut".to_owned(),
        };
        assert_eq!(truncated.detail(), "the model container is truncated: cut");
        let invalid = ModelReject::HeaderInvalid {
            detail: "bad".to_owned(),
        };
        assert_eq!(invalid.detail(), "the model container is invalid: bad");
        let variant = ModelReject::UnsupportedVariant {
            format: "spz",
            detail: "gzip".to_owned(),
        };
        assert_eq!(
            variant.detail(),
            "the spz container is an unsupported variant: gzip"
        );
    }

    #[test]
    fn unknown_extension_is_unsupported() {
        assert_eq!(
            validate_model(b"whatever", "txt"),
            Err(ModelReject::UnsupportedExtension)
        );
    }

    #[test]
    fn external_only_extension_is_refused_by_name() {
        assert_eq!(
            validate_model(b"bytes", "obj"),
            Err(ModelReject::ExternalOnly { format: "obj" })
        );
    }

    #[test]
    fn bytes_of_a_different_format_reject_with_the_sniffed_name() {
        let err = validate_model(&ascii_ply(), "glb").expect_err("ply bytes claimed as glb");
        assert_eq!(err.code(), "model_header_invalid");
        assert!(err.detail().contains("the bytes are ply"), "{err}");
    }

    #[test]
    fn valid_ply_round_trips_through_the_record() {
        let bytes = ascii_ply();
        let validated = validate_model(&bytes, ".PLY").expect("ascii ply validates");
        assert_eq!(validated.format, "ply");
        assert_eq!(validated.format_version, Some(1));
        assert_eq!(
            validated.size,
            u64::try_from(bytes.len()).unwrap_or(u64::MAX)
        );
        assert_eq!(validated.sha256.len(), 64);
        assert!(
            validated
                .sha256
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        );
        assert_eq!(validated.splat, SplatFacts::default());
    }

    #[test]
    fn sidecar_records_the_provenance_fields() {
        let bytes = ascii_ply();
        let validated = validate_model(&bytes, "ply").expect("ascii ply validates");
        let sidecar = validation_sidecar(&validated);
        assert_eq!(sidecar["format"], "ply");
        assert_eq!(sidecar["format_version"], 1);
        assert_eq!(sidecar["validator_version"], VALIDATOR_VERSION);
        assert_eq!(sidecar["sha256"], validated.sha256);
        assert_eq!(sidecar["size_bytes"], validated.size);
    }
}
