//! Format metadata: the family of a container ([`FormatKind`]), the
//! byte/size budget a format is admitted under ([`FormatBudget`]), and the
//! registry row type that binds them ([`FormatInfo`]). The table itself
//! lives in [`super::registry`].

/// What family a container belongs to — the registry's grouping for the
/// capabilities advertisement, route admission, and the budget semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FormatKind {
    /// Flat raster images (the compiled `image` crate containers).
    Image,
    /// Per-frame interchange containers for the (future) video pipeline.
    VideoFrame,
    /// Vector drawing (XML).
    Svg,
    /// Layered raster document (zip-based, e.g. `OpenRaster`).
    Ora,
    /// 3D scene containers (binary glTF here; the external-only
    /// interchange rows `fbx`/`usd`/`obj` share the family).
    Glb,
    /// Gaussian-splat point cloud.
    Splat,
    /// Opaque passthrough bytes (no identification contract).
    Blob,
}

impl FormatKind {
    /// Human-readable family label for rejection messages.
    pub(crate) fn label(self) -> &'static str {
        match self {
            FormatKind::Image => "raster image",
            FormatKind::VideoFrame => "video frame",
            FormatKind::Svg => "vector drawing",
            FormatKind::Ora => "layered raster document",
            FormatKind::Glb => "3D scene",
            FormatKind::Splat => "gaussian splat",
            FormatKind::Blob => "opaque blob",
        }
    }
}

/// Byte/size budget for one format (decoded pixels, container entries,
/// uncompressed bytes, per-entry bytes, vector elements). Every budget
/// here is ENFORCED by the read path that owns the format: the raster
/// rows by the image-ops pixel cap and the decoder limits, the `svg` row
/// by [`crate::svg`], the `ora` row by [`crate::ora`] over the bounded
/// [`crate::container`] reader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FormatBudget {
    /// Ceiling on decoded pixels (`width * height`) once the container
    /// decompresses. `None` = not applicable (a format with no raster
    /// canvas).
    pub decoded_pixels: Option<u64>,
    /// Ceiling on container elements (zip entries for `ora`, scene nodes
    /// for `glb`, vertices for splats).
    pub entries: Option<u64>,
    /// Ceiling on uncompressed/decompressed bytes (the whole source for a
    /// flat container, the summed entry bytes for a zip).
    pub uncompressed_bytes: Option<u64>,
    /// Ceiling on ONE entry's uncompressed bytes (container reads). `None` = not applicable.
    pub entry_bytes: Option<u64>,
    /// Ceiling on the element count of a vector document (SVG). `None` = not applicable.
    pub elements: Option<u64>,
}

/// One leading-byte signature: a list of `(offset, bytes)` pairs that must
/// ALL match. Multiple signatures per row are alternatives (e.g. SVG with
/// and without a BOM).
pub(crate) type Signature = &'static [(usize, &'static [u8])];

/// One registry row: canonical identity + capability + budget.
// The six capability columns are independent route-surface flags — the
// registry IS a capability table, not a state machine — so the bool count
// is the domain, not a design smell.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FormatInfo {
    /// Family (grouping only — capabilities are the columns below).
    pub kind: FormatKind,
    /// Canonical wire name (`formats.read` entries, error messages).
    pub name: &'static str,
    /// IANA-ish media type (data-URI declarations, HTTP responses).
    pub mime: &'static str,
    /// File extensions (advisory only; identification is magic-first).
    pub extensions: &'static [&'static str],
    /// Leading-byte signatures; empty = no reliable magic (never matches
    /// [`sniff`](super::identify::sniff) — admission for such rows is by
    /// explicit policy, not sniffing).
    pub magic: &'static [Signature],
    /// Byte/size budget (see [`FormatBudget`]).
    pub budget: FormatBudget,
    /// `true` when the SD image ingest validators accept these bytes
    /// (edits `image`/`mask`, `ControlNet` `control_image`) — exactly what
    /// `Capabilities::formats.read` advertises.
    pub sd_image_ingest: bool,
    /// `true` when `/v1/image-ops` accepts these bytes as inputs (data URIs
    /// and bundle artifacts).
    pub image_ops_input: bool,
    /// `true` when this build can produce the container — the compiled
    /// `image` codecs behind `honkbox_sd_core`'s encode path, locked to
    /// `OutputFormat::ALL` by a routes-level unit test. The enum handle
    /// itself lives at the routes layer: a `#[path]`-included registry
    /// module must not link the native backends (test binaries include it
    /// beside the llama.cpp modules, and the two vendored ggml copies
    /// collide on duplicate symbols).
    pub output: bool,
    /// `true` when `output_compression` affects this container (JPEG
    /// quality only; PNG is deterministic and WebP is lossless-only).
    pub output_compression: bool,
    /// `true` when this 3D-model container is in the export allowlist
    /// ([`MODEL_EXPORT_FORMATS`](super::capabilities::MODEL_EXPORT_FORMATS),
    /// locked by test): the bytes are structurally validatable in-process
    /// by [`crate::model_formats`] and may be exported to engine bundles.
    pub model_export: bool,
    /// `true` when this row is an interchange format served by EXTERNAL
    /// conversion only: it is never read, never written, never silently
    /// accepted in-process — admission answers with a named rejection
    /// naming the conversion policy (`model_external_only`).
    pub external_only: bool,
}

/// Decoded-pixel ceiling for the accepted raster containers (4096²): the
/// image-ops decode path rejects every input above it (reject, never
/// downscale). Formerly `routes::IMAGE_OP_MAX_PIXELS`.
pub(crate) const MAX_DECODED_PIXELS: u64 = 16_777_216;
/// Decoder-level edge cap (`image::Limits` strict caps): no decoded edge
/// above this, so a small compressed container cannot decode to an absurd
/// canvas before the pixel budget is checked.
pub(crate) const MAX_DECODED_EDGE: u32 = 16_384;
/// Decoder-level allocation allowance (`image::Limits::max_alloc`): room
/// for the RGBA of the pixel cap plus intermediates.
pub(crate) const MAX_DECODED_ALLOC_BYTES: u64 = 128 * 1024 * 1024;

/// Raster budget shared by every accepted container (flat images and
/// frames): the enforced pixel cap + the decoder allocation allowance.
pub(super) const RASTER_BUDGET: FormatBudget = FormatBudget {
    decoded_pixels: Some(MAX_DECODED_PIXELS),
    entries: None,
    uncompressed_bytes: Some(MAX_DECODED_ALLOC_BYTES),
    entry_bytes: None,
    elements: None,
};
