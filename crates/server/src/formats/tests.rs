//! Registry regression tests: the magic table agrees with what the compiled
//! encoders produce, the capability columns match the accepted rows, and
//! the export allowlist matches the registry.

use super::registry::FORMATS;
use super::{
    FormatInfo, FormatKind, FormatReject, MAX_DECODED_PIXELS, MODEL_EXPORT_FORMATS,
    exportable_model_names, exportable_model_rows, identify_png, image_ops_by_mime,
    image_ops_extensions, image_ops_inputs, output_rows, sd_ingest_names, sniff,
};

/// 1×1 opaque image, encoded per container by the compiled `image`
/// codecs — the same encoders sd-core's encode path wraps, so the
/// registry's magic table must identify actual encoder output. (This
/// module deliberately calls NO sd-core functions: test binaries
/// `#[path]`-include it next to the swap/llm modules, and linking
/// sd-core's native-dependent objects beside llama.cpp's vendored ggml
/// collides on duplicate symbols. The enum type/const below are
/// metadata-only and link nothing; sd-core's own suite exercises its
/// encode path.)
fn encoded(kind: image::ImageFormat) -> Vec<u8> {
    let img = image::DynamicImage::new(1, 1, image::ColorType::Rgba8);
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, kind).expect("1x1 encode");
    out.into_inner()
}

/// Linear half/float fixture: the TEST-SIDE `image` EXR encoder accepts
/// only 32-bit float channels, so it cannot share the 8-bit `encoded`
/// helper above. It proves sniffing only — no product EXR encoder.
fn encoded_exr() -> Vec<u8> {
    let buf = image::ImageBuffer::from_pixel(2, 2, image::Rgba([0.5f32, 0.25, 1.0, 1.0]));
    let img = image::DynamicImage::ImageRgba32F(buf);
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, image::ImageFormat::OpenExr)
        .expect("1x1 exr encode");
    out.into_inner()
}

#[test]
fn exr_bytes_sniff_to_the_hdr_row() {
    let bytes = encoded_exr();
    let row = sniff(&bytes).expect("encoded exr must identify");
    assert_eq!(row.name, "exr");
    assert_eq!(row.mime, "image/x-exr");
    assert!(row.image_ops_input, "exr is an image-ops input");
    assert!(!row.output, "exr is not a general output");
    assert!(!row.sd_image_ingest, "sd ingest stays PNG-only");
    assert_eq!(sniff(b"v/1\x01rest").map(|row| row.name), Some("exr"));
    assert!(sniff(b"v/1\x02rest").is_none(), "0x01 is part of the magic");
}

/// The compiled encoders' bytes sniff back to their own registry rows:
/// the magic table agrees with what the build actually produces. The
/// encoders here are the compiled `image` codecs — the exact ones the
/// sd-core encode path wraps. (This module deliberately calls NO
/// sd-core functions: test binaries `#[path]`-include it next to the
/// swap/llm modules, and a native-symbol pull from sd-core beside
/// llama.cpp's vendored ggml collides on duplicate symbols. The
/// name/mime agreement with sd-core is enforced by the capabilities
/// contract test against the live route.)
#[test]
fn compiled_encoders_sniff_to_their_rows() {
    for (name, kind) in [
        ("png", image::ImageFormat::Png),
        ("jpeg", image::ImageFormat::Jpeg),
        ("webp", image::ImageFormat::WebP),
    ] {
        let bytes = encoded(kind);
        let row = sniff(&bytes).expect("encoded output must identify");
        assert_eq!(row.name, name, "sniffed name for {name}");
        assert!(row.output, "output column for {name}");
    }
}

/// ACCEPTANCE: two formats sharing an extension (`ppm` and `pgm` both
/// carry the umbrella `pnm`) are distinguished by magic bytes alone —
/// identification never consults extensions.
#[test]
fn same_extension_different_magic_distinguished() {
    let ppm = sniff(b"P6\n8 8\n255\nrest").expect("P6 is ppm");
    let pgm = sniff(b"P5\n8 8\n255\nrest").expect("P5 is pgm");
    assert_ne!(ppm.name, pgm.name);
    assert_eq!(ppm.kind, FormatKind::VideoFrame);
    assert!(ppm.extensions.contains(&"pnm") && pgm.extensions.contains(&"pnm"));
    // A `.pnm`-named JPEG is a JPEG, not "whatever the extension says":
    // the sniff of JPEG bytes lands on the jpeg row regardless of any
    // extension the bytes might travel under.
    let jpeg = encoded(image::ImageFormat::Jpeg);
    assert_eq!(sniff(&jpeg).expect("jpeg identifies").name, "jpeg");
}

/// ACCEPTANCE: unknown formats identify as nothing and every ingest
/// path rejects them (`Unknown` verdict) — before any admission work.
#[test]
fn unknown_bytes_are_rejected_before_admission() {
    for bytes in [
        &b"definitely not a png"[..],
        b"",
        b"GIF89a\xff\xff\xff",
        b"\x00\x00\x01\x00\x01\x00", // ico-flavored header, no row
    ] {
        assert!(sniff(bytes).is_none(), "{bytes:?} must not identify");
        assert_eq!(
            identify_png(bytes),
            Err(FormatReject::Unknown),
            "{bytes:?} must reject as Unknown"
        );
    }
}

/// Mismatches name the ACTUAL format: bytes that identify as something
/// other than the required container get `Mismatch` with the sniffed
/// canonical name (the same `.png` filename can carry jpeg bytes).
#[test]
fn mismatch_names_the_sniffed_format() {
    let jpeg = encoded(image::ImageFormat::Jpeg);
    assert_eq!(
        identify_png(&jpeg),
        Err(FormatReject::Mismatch {
            actual: "jpeg",
            required: "png"
        })
    );
    let err = identify_png(&jpeg).expect_err("jpeg is not png").detail();
    assert_eq!(err, "the bytes are jpeg");
    assert_eq!(FormatReject::Unknown.detail(), "unrecognized container");
}

/// The write column is exactly the compiled encoder set, in table
/// order (the enum-level lock against `OutputFormat::ALL` lives in the
/// routes module, next to the mapping it guards; this test pins the
/// registry data itself).
#[test]
fn write_column_is_the_compiled_encoder_set() {
    let advertised: Vec<&str> = output_rows().map(|row| row.name).collect();
    assert_eq!(advertised, ["png", "jpeg", "webp"]);
    // The compression knob exists on exactly the lossy container.
    for row in output_rows() {
        assert_eq!(
            row.output_compression,
            row.name == "jpeg",
            "{} compression flag",
            row.name
        );
    }
}

/// The SD ingest column stays exactly the sniffable PNG contract the
/// capabilities section advertises; every accepted ingest row has a
/// real signature (identification must be possible) and the enforced
/// pixel budget.
#[test]
fn sd_ingest_contract_is_png_only() {
    assert_eq!(sd_ingest_names().collect::<Vec<_>>(), ["png"]);
    for row in FORMATS.iter().filter(|row| row.sd_image_ingest) {
        assert!(!row.magic.is_empty(), "{} must be snappable", row.name);
        assert_eq!(
            row.budget.decoded_pixels,
            Some(MAX_DECODED_PIXELS),
            "{} budget",
            row.name
        );
    }
}

/// Image-ops input contract: the accepted rows declare unique MIME
/// types (data-URI declarations resolve unambiguously), cover every
/// extension the artifact lookup needs, and all carry the enforced
/// pixel budget.
#[test]
fn image_ops_contract_is_the_accepted_rows() {
    let rows: Vec<&FormatInfo> = image_ops_inputs().collect();
    assert_eq!(
        rows.iter().map(|row| row.name).collect::<Vec<_>>(),
        ["png", "jpeg", "webp", "exr", "svg", "ora"]
    );
    let mut mimes: Vec<&str> = rows.iter().map(|row| row.mime).collect();
    mimes.sort_unstable();
    mimes.dedup();
    assert_eq!(mimes.len(), rows.len(), "accepted MIMEs must be unique");
    for row in &rows {
        assert_eq!(
            row.budget.decoded_pixels,
            Some(MAX_DECODED_PIXELS),
            "{} budget",
            row.name
        );
        assert!(!row.magic.is_empty(), "{} must be snappable", row.name);
        assert!(
            image_ops_by_mime(row.mime) == Some(*row),
            "{} by mime",
            row.name
        );
    }
    // `application/octet-stream` (splat/ply/blob rows) is NOT an
    // accepted data-URI declaration.
    assert_eq!(image_ops_by_mime("application/octet-stream"), None);
    let exts: Vec<&str> = image_ops_extensions().collect();
    assert_eq!(exts, ["png", "jpeg", "jpg", "webp", "exr", "svg", "ora"]);
}

/// Signature matching honors offsets and lengths: partial signatures
/// (a truncated WebP header) never identify.
#[test]
fn partial_signatures_do_not_identify() {
    assert!(sniff(b"RIFF").is_none(), "RIFF alone is not webp");
    assert!(
        sniff(b"RIFF\x00\x00\x00\x00WAVE").is_none(),
        "WAVE form type is not webp"
    );
    let webp = encoded(image::ImageFormat::WebP);
    assert_eq!(sniff(&webp).expect("real webp").name, "webp");
}

/// The kind labels keep rejection messages meaningful across families.
#[test]
fn kind_labels_describe_the_families() {
    assert_eq!(FormatKind::Image.label(), "raster image");
    assert_eq!(FormatKind::VideoFrame.label(), "video frame");
    assert_eq!(FormatKind::Svg.label(), "vector drawing");
    assert_eq!(FormatKind::Ora.label(), "layered raster document");
    assert_eq!(FormatKind::Glb.label(), "3D scene");
    assert_eq!(FormatKind::Splat.label(), "gaussian splat");
    assert_eq!(FormatKind::Blob.label(), "opaque blob");
}

/// ACCEPTANCE: the model export allowlist is exactly the `model_export`
/// rows, the external-only rows carry NO in-process capability at all,
/// and the two new magic identities sniff while the policy-admitted
/// containers (usd/obj, legacy gzip-wrapped spz) never do.
#[test]
fn model_allowlist_matches_the_registry() {
    assert_eq!(
        exportable_model_names().collect::<Vec<_>>(),
        MODEL_EXPORT_FORMATS
    );
    for row in exportable_model_rows() {
        assert!(!row.external_only, "{} must not be external-only", row.name);
    }
    for row in FORMATS.iter().filter(|row| row.external_only) {
        assert!(!row.model_export, "{} is not exportable", row.name);
        assert!(!row.sd_image_ingest, "{} ingest", row.name);
        assert!(!row.image_ops_input, "{} image-ops", row.name);
        assert!(!row.output, "{} output", row.name);
    }
    let external: Vec<&str> = FORMATS
        .iter()
        .filter(|row| row.external_only)
        .map(|row| row.name)
        .collect();
    assert_eq!(external, ["fbx", "usd", "obj"]);
    // Magic identities for the two new rows that have one.
    assert_eq!(
        sniff(b"NGSP\x04\x00\x00\x00").map(|row| row.name),
        Some("spz")
    );
    assert_eq!(
        sniff(b"Kaydara FBX Binary  \x00\x1a\x00\x00").map(|row| row.name),
        Some("fbx")
    );
    // Policy-admitted containers have no identity: a usda text file and
    // a generic gzip envelope never sniff to anything.
    assert_eq!(sniff(b"#usda 1.0\n"), None);
    assert_eq!(sniff(b"\x1f\x8b\x08not really gzip"), None);
}
