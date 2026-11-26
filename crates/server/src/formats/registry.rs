//! The registry table: one row per canonical format name, its leading-byte
//! signatures, and the compile-time codec probes that keep the capability
//! columns honest about what THIS build can actually read and write.

use super::kind::{
    FormatBudget, FormatInfo, FormatKind, MAX_DECODED_PIXELS, RASTER_BUDGET, Signature,
};

/// Compile-time decoder probes (see the module docs). Each `const` names a
/// codec type gated behind the same-named `image` feature; removing the
/// feature from the workspace is a compile error here, not a silent
/// capability lie.
const _: Option<image::codecs::png::PngDecoder<std::io::Empty>> = None;
const _: Option<image::codecs::jpeg::JpegDecoder<std::io::Empty>> = None;
const _: Option<image::codecs::webp::WebPDecoder<std::io::Empty>> = None;
const _: Option<image::codecs::png::PngEncoder<std::io::Sink>> = None;
const _: Option<image::codecs::jpeg::JpegEncoder<std::io::Sink>> = None;
const _: Option<image::codecs::webp::WebPEncoder<std::io::Sink>> = None;
/// EXR decoder (scanline and tiled, half/float RGB(A)); no general encoder.
const _: Option<image::codecs::openexr::OpenExrDecoder<std::io::Cursor<&'static [u8]>>> = None;

/// PNG: every stream opens with the 8-byte signature; the IHDR chunk
/// carrying dimensions sits at a fixed offset right behind it.
const PNG_SIG: Signature = &[(0, b"\x89PNG\r\n\x1a\n")];
/// JPEG: all streams open with the SOI marker.
const JPEG_SIG: Signature = &[(0, b"\xFF\xD8\xFF")];
/// WebP: a RIFF container whose form type at offset 8 is `WEBP`.
const WEBP_SIG: Signature = &[(0, b"RIFF"), (8, b"WEBP")];
/// `OpenEXR`: all versions open with `v/1` + the 0x01 format byte (the
/// version and tiled/multipart flags follow, so they are not part of magic).
const EXR_SIG: Signature = &[(0, b"v/1\x01")];
/// Netpbm frames: `P6` (pixmap) / `P5` (graymap) followed by whitespace.
const PPM_SIG: Signature = &[(0, b"P6")];
const PGM_SIG: Signature = &[(0, b"P5")];
/// SVG: XML — with or without a UTF-8 BOM, root `<svg` or an XML prolog.
const SVG_SIGS: &[Signature] = &[
    &[(0, b"<svg")],
    &[(0, b"<?xml")],
    &[(0, "\u{FEFF}".as_bytes()), (3, b"<svg")],
    &[(0, "\u{FEFF}".as_bytes()), (3, b"<?xml")],
];
/// `OpenRaster`: a zip container (local-file header); the `mimetype` entry
/// requirement is checked by the ora ticket, not by this signature.
const ORA_SIG: Signature = &[(0, b"PK\x03\x04")];
/// Binary glTF: the 4-byte `glTF` magic (version follows at offset 4).
const GLB_SIG: Signature = &[(0, b"glTF")];
/// Stanford PLY: an ASCII header line `ply\n` (binary payloads too).
const PLY_SIG: Signature = &[(0, b"ply\n")];
/// SPZ (Niantic), v4 plaintext header: the file OPENS with the 4-byte
/// NGSP magic (`0x5053_474e` little-endian). Legacy v1–3 files are
/// gzip-wrapped (`1f 8b 08`) with the header inside the compressed
/// stream — gzip is a generic envelope, not an SPZ identity, so those
/// files never match [`sniff`](super::identify::sniff) and are admitted by
/// explicit policy (the claimed `.spz` extension) in [`crate::model_formats`].
const SPZ_SIG: Signature = &[(0, b"NGSP")];
/// Autodesk FBX binary: the Kaydara signature. ASCII FBX has no
/// reliable magic and never matches [`sniff`](super::identify::sniff).
const FBX_SIG: Signature = &[(0, b"Kaydara FBX Binary  \x00\x1a\x00")];

/// The registry. Order is the advertisement order (`formats.write` derives
/// from the `output` column in this order, locked to `OutputFormat::ALL`).
///
/// Accepted today: `png` (SD ingest + image-ops), `jpeg`/`webp`
/// (image-ops inputs + encoders), and `exr` (image-ops HDR ingest, decoded to
/// an LDR preview; never a general output). The 3D-model rows are structural
/// rows — no codec probe applies to them: `glb`/`ply`/`splat`/`spz` carry
/// `model_export` (the [`MODEL_EXPORT_FORMATS`](super::capabilities::MODEL_EXPORT_FORMATS)
/// allowlist, structurally validated by [`crate::model_formats`]), while
/// `fbx`/`usd`/`obj` are `external_only` interchange rows — never read, never
/// written, never silently accepted in-process. Every other row is a designed
/// extension point: capabilities stay `false`/`None` until its owning ticket
/// wires the codec and flips the columns — flipping is the whole integration.
pub(super) static FORMATS: [FormatInfo; 16] = [
    FormatInfo {
        kind: FormatKind::Image,
        name: "png",
        mime: "image/png",
        extensions: &["png"],
        magic: &[PNG_SIG],
        budget: RASTER_BUDGET,
        sd_image_ingest: true,
        image_ops_input: true,
        output: true,
        output_compression: false,
        model_export: false,
        external_only: false,
    },
    FormatInfo {
        kind: FormatKind::Image,
        name: "jpeg",
        mime: "image/jpeg",
        extensions: &["jpeg", "jpg"],
        magic: &[JPEG_SIG],
        budget: RASTER_BUDGET,
        sd_image_ingest: false,
        image_ops_input: true,
        output: true,
        output_compression: true,
        model_export: false,
        external_only: false,
    },
    FormatInfo {
        kind: FormatKind::Image,
        name: "webp",
        mime: "image/webp",
        extensions: &["webp"],
        magic: &[WEBP_SIG],
        budget: RASTER_BUDGET,
        sd_image_ingest: false,
        image_ops_input: true,
        output: true,
        output_compression: false,
        model_export: false,
        external_only: false,
    },
    FormatInfo {
        kind: FormatKind::Image,
        name: "exr",
        mime: "image/x-exr",
        extensions: &["exr"],
        magic: &[EXR_SIG],
        budget: RASTER_BUDGET,
        sd_image_ingest: false,
        image_ops_input: true,
        output: false,
        output_compression: false,
        model_export: false,
        external_only: false,
    },
    FormatInfo {
        kind: FormatKind::VideoFrame,
        name: "ppm",
        mime: "image/x-portable-pixmap",
        extensions: &["ppm", "pnm"],
        magic: &[PPM_SIG],
        budget: RASTER_BUDGET,
        sd_image_ingest: false,
        image_ops_input: false,
        output: false,
        output_compression: false,
        model_export: false,
        external_only: false,
    },
    FormatInfo {
        kind: FormatKind::VideoFrame,
        name: "pgm",
        mime: "image/x-portable-graymap",
        extensions: &["pgm", "pnm"],
        magic: &[PGM_SIG],
        budget: RASTER_BUDGET,
        sd_image_ingest: false,
        image_ops_input: false,
        output: false,
        output_compression: false,
        model_export: false,
        external_only: false,
    },
    FormatInfo {
        kind: FormatKind::Svg,
        name: "svg",
        mime: "image/svg+xml",
        extensions: &["svg"],
        magic: SVG_SIGS,
        budget: FormatBudget {
            // A vector document has a raster budget too: the rasterizer
            // produces pixels, so the same pixel cap binds.
            decoded_pixels: Some(MAX_DECODED_PIXELS),
            entries: None,
            // Source-text ceiling (the SVG source, not a decoded canvas).
            uncompressed_bytes: Some(16 * 1024 * 1024),
            entry_bytes: None,
            // Element-count ceiling for the XML tree.
            elements: Some(100_000),
        },
        sd_image_ingest: false,
        image_ops_input: true,
        output: false,
        output_compression: false,
        model_export: false,
        external_only: false,
    },
    FormatInfo {
        kind: FormatKind::Ora,
        name: "ora",
        mime: "image/openraster",
        extensions: &["ora"],
        magic: &[ORA_SIG],
        budget: FormatBudget {
            // Layered canvas budget: the flattened canvas is a raster.
            decoded_pixels: Some(MAX_DECODED_PIXELS),
            // The archive's entry ceiling (also the layer ceiling: the
            // stack's layers are archive entries).
            entries: Some(4096),
            // Total uncompressed bytes across the archive.
            uncompressed_bytes: Some(512 * 1024 * 1024),
            // Ceiling on ONE archive entry (a layer PNG).
            entry_bytes: Some(64 * 1024 * 1024),
            elements: None,
        },
        sd_image_ingest: false,
        image_ops_input: true,
        output: false,
        output_compression: false,
        model_export: false,
        external_only: false,
    },
    FormatInfo {
        kind: FormatKind::Glb,
        name: "glb",
        mime: "model/gltf-binary",
        extensions: &["glb"],
        magic: &[GLB_SIG],
        budget: FormatBudget {
            decoded_pixels: None,
            entries: Some(65_536),
            uncompressed_bytes: Some(512 * 1024 * 1024),
            entry_bytes: None,
            elements: None,
        },
        sd_image_ingest: false,
        image_ops_input: false,
        output: false,
        output_compression: false,
        model_export: true,
        external_only: false,
    },
    FormatInfo {
        kind: FormatKind::Splat,
        name: "ply",
        mime: "application/octet-stream",
        extensions: &["ply"],
        magic: &[PLY_SIG],
        budget: FormatBudget {
            decoded_pixels: None,
            // Vertex ceiling, reserved for the splats epic.
            entries: Some(16_777_216),
            uncompressed_bytes: Some(512 * 1024 * 1024),
            entry_bytes: None,
            elements: None,
        },
        sd_image_ingest: false,
        image_ops_input: false,
        output: false,
        output_compression: false,
        model_export: true,
        external_only: false,
    },
    FormatInfo {
        kind: FormatKind::Splat,
        name: "splat",
        mime: "application/octet-stream",
        extensions: &["splat"],
        // Headerless fixed-stride record dump: no reliable magic, so it
        // never matches `sniff` — admission is by explicit policy only.
        magic: &[],
        budget: FormatBudget {
            decoded_pixels: None,
            entries: Some(16_777_216),
            uncompressed_bytes: Some(512 * 1024 * 1024),
            entry_bytes: None,
            elements: None,
        },
        sd_image_ingest: false,
        image_ops_input: false,
        output: false,
        output_compression: false,
        model_export: true,
        external_only: false,
    },
    FormatInfo {
        kind: FormatKind::Splat,
        name: "spz",
        mime: "application/octet-stream",
        extensions: &["spz"],
        // v4 NGSP plaintext header only (see [`SPZ_SIG`]): legacy v1–3
        // files travel in a generic gzip envelope, which is deliberately
        // NOT an identity here — those are admitted by explicit policy
        // (the claimed `.spz` extension) in [`crate::model_formats`].
        magic: &[SPZ_SIG],
        budget: FormatBudget {
            decoded_pixels: None,
            // Point ceiling, shared with the ply/splat point clouds.
            entries: Some(16_777_216),
            uncompressed_bytes: Some(512 * 1024 * 1024),
            entry_bytes: None,
            elements: None,
        },
        sd_image_ingest: false,
        image_ops_input: false,
        output: false,
        output_compression: false,
        model_export: true,
        external_only: false,
    },
    FormatInfo {
        kind: FormatKind::Glb,
        name: "fbx",
        mime: "application/octet-stream",
        extensions: &["fbx"],
        magic: &[FBX_SIG],
        budget: FormatBudget {
            decoded_pixels: None,
            entries: Some(65_536),
            uncompressed_bytes: Some(512 * 1024 * 1024),
            entry_bytes: None,
            elements: None,
        },
        sd_image_ingest: false,
        image_ops_input: false,
        output: false,
        output_compression: false,
        model_export: false,
        external_only: true,
    },
    FormatInfo {
        kind: FormatKind::Glb,
        name: "usd",
        mime: "application/octet-stream",
        extensions: &["usd", "usda", "usdc", "usdz"],
        // No reliable family magic: `usdz` is a plain zip (the `PK` local
        // file header is already the `ora` row's signature), `usda` and
        // `usdc` are text/custom — admission is by explicit policy only.
        magic: &[],
        budget: FormatBudget {
            decoded_pixels: None,
            entries: Some(65_536),
            uncompressed_bytes: Some(512 * 1024 * 1024),
            entry_bytes: None,
            elements: None,
        },
        sd_image_ingest: false,
        image_ops_input: false,
        output: false,
        output_compression: false,
        model_export: false,
        external_only: true,
    },
    FormatInfo {
        kind: FormatKind::Glb,
        name: "obj",
        mime: "application/octet-stream",
        extensions: &["obj"],
        // Plain text, no reliable magic — admission is by explicit
        // policy only.
        magic: &[],
        budget: FormatBudget {
            decoded_pixels: None,
            entries: Some(65_536),
            uncompressed_bytes: Some(512 * 1024 * 1024),
            entry_bytes: None,
            elements: None,
        },
        sd_image_ingest: false,
        image_ops_input: false,
        output: false,
        output_compression: false,
        model_export: false,
        external_only: true,
    },
    FormatInfo {
        kind: FormatKind::Blob,
        name: "blob",
        mime: "application/octet-stream",
        // No extension contract, no magic: passthrough bytes (vision chat
        // payloads, future opaque uploads) bounded only by the router body
        // limit (`formats.limits.body_bytes`).
        extensions: &[],
        magic: &[],
        budget: FormatBudget {
            decoded_pixels: None,
            entries: None,
            uncompressed_bytes: None,
            entry_bytes: None,
            elements: None,
        },
        sd_image_ingest: false,
        image_ops_input: false,
        output: false,
        output_compression: false,
        model_export: false,
        external_only: false,
    },
];
