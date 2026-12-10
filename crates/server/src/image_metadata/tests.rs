use super::*;
use crate::jobs::{BundleAnnotation, BundleInputs, HiresRecord, LoraRecord};
use honkbox_sd_core::OutputFormat;
use image::{ExtendedColorType, ImageEncoder, ImageFormat, RgbaImage};
use quick_xml::Reader;
use quick_xml::events::Event;
use serde_json::Map;

fn inputs() -> BundleInputs {
    BundleInputs {
        model_slug: "test:checkpoint".to_owned(),
        prompt: "a tiny test image".to_owned(),
        seed: 42,
        steps: 4,
        width: 3,
        height: 2,
        format: OutputFormat::Png,
        backend_id: "test",
        model_sha256: None,
        engine_version: None,
        sampler: "euler".to_owned(),
        executed_kernel: None,
        scheduler: "normal".to_owned(),
        cfg_scale: 7.0,
        negative_prompt: None,
        loras: vec![LoraRecord {
            slug: "test:adapter".to_owned(),
            strength: 0.5,
            base_model: None,
        }],
        strength: None,
        mask_mode: None,
        mask_sha256: None,
        checkpoint_base_model: None,
        recipe: None,
        hires: Some(HiresRecord {
            upscaler: "latent".to_owned(),
            target: "6x4".to_owned(),
            scale: 2.0,
            denoising_strength: 0.4,
            video: None,
        }),
        annotations: vec![BundleAnnotation {
            name: "test".to_owned(),
            value: json!({"enabled": true}),
        }],
        provenance: None,
    }
}

fn pixels() -> RgbaImage {
    RgbaImage::from_raw(
        3,
        2,
        vec![
            10, 20, 30, 255, 40, 50, 60, 128, 70, 80, 90, 0, 100, 110, 120, 64, 130, 140, 150, 200,
            160, 170, 180, 255,
        ],
    )
    .expect("tiny RGBA buffer")
}

fn png_source() -> Vec<u8> {
    let image = pixels();
    let mut bytes = Vec::new();
    image::codecs::png::PngEncoder::new(&mut bytes)
        .write_image(
            image.as_raw(),
            image.width(),
            image.height(),
            ExtendedColorType::Rgba8,
        )
        .expect("encode PNG");
    bytes
}

fn png_with_text_chunks() -> Vec<u8> {
    let source = png_source();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&source[..33]);
    for (keyword, text) in [
        (PROMPT_KEYWORD, &b"a ComfyUI prompt"[..]),
        (WORKFLOW_KEYWORD, &br#"{"nodes":[]}"#[..]),
        (PARAMETERS_KEYWORD, &b"a ComfyUI prompt\nSteps: 20"[..]),
    ] {
        bytes.extend_from_slice(&png_chunk(*b"tEXt", &png_plaintext(keyword, text)));
    }
    bytes.extend_from_slice(&source[33..]);
    bytes
}

fn jpeg_source() -> Vec<u8> {
    let image = image::DynamicImage::ImageRgba8(pixels()).to_rgb8();
    let mut bytes = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bytes, 90)
        .encode(
            image.as_raw(),
            image.width(),
            image.height(),
            ExtendedColorType::Rgb8,
        )
        .expect("encode JPEG");
    bytes
}

fn webp_source() -> Vec<u8> {
    let image = pixels();
    let mut bytes = Vec::new();
    image::codecs::webp::WebPEncoder::new_lossless(&mut bytes)
        .encode(
            image.as_raw(),
            image.width(),
            image.height(),
            ExtendedColorType::Rgba8,
        )
        .expect("encode WebP");
    bytes
}

fn decode(bytes: &[u8], format: ImageFormat) -> RgbaImage {
    image::load_from_memory_with_format(bytes, format)
        .expect("decode image")
        .to_rgba8()
}

fn canonical_record() -> String {
    canonical_json(&generation_record(&inputs()))
}

fn png_text(bytes: &[u8], keyword: &[u8]) -> Option<Vec<u8>> {
    let mut offset = 8;
    while offset + 12 <= bytes.len() {
        let length = usize::try_from(read_u32_be(bytes, offset, "truncated").expect("length"))
            .expect("usize");
        let kind = &bytes[offset + 4..offset + 8];
        let data = &bytes[offset + 8..offset + 8 + length];
        if kind == b"iTXt" {
            let keyword_end = data.iter().position(|byte| *byte == 0)?;
            if &data[..keyword_end] == keyword {
                let language_start = keyword_end + 3;
                let language_end =
                    language_start + data[language_start..].iter().position(|byte| *byte == 0)?;
                let translated_start = language_end + 1;
                let translated_end = translated_start
                    + data[translated_start..]
                        .iter()
                        .position(|byte| *byte == 0)?;
                return Some(data[translated_end + 1..].to_vec());
            }
        }
        offset += length + 12;
    }
    None
}

fn png_plain_text(bytes: &[u8], keyword: &[u8]) -> Option<Vec<u8>> {
    let mut offset = 8;
    while offset + 12 <= bytes.len() {
        let length = usize::try_from(read_u32_be(bytes, offset, "truncated").expect("length"))
            .expect("usize");
        let kind = &bytes[offset + 4..offset + 8];
        let data = &bytes[offset + 8..offset + 8 + length];
        if kind == b"tEXt" {
            let keyword_end = data.iter().position(|byte| *byte == 0)?;
            if &data[..keyword_end] == keyword {
                return Some(data[keyword_end + 1..].to_vec());
            }
        }
        offset += length + 12;
    }
    None
}

fn png_kinds(bytes: &[u8]) -> Vec<[u8; 4]> {
    let mut kinds = Vec::new();
    let mut offset = 8;
    while offset + 12 <= bytes.len() {
        let length = usize::try_from(read_u32_be(bytes, offset, "truncated").expect("length"))
            .expect("usize");
        kinds.push(bytes[offset + 4..offset + 8].try_into().expect("kind"));
        offset += length + 12;
    }
    kinds
}

fn jpeg_app1_segments(bytes: &[u8]) -> Vec<Vec<u8>> {
    let mut segments = Vec::new();
    let mut offset = 2;
    while bytes.get(offset) == Some(&0xff) {
        let marker = bytes[offset + 1];
        if marker == 0xd9 || marker == 0xda {
            break;
        }
        let length = usize::from(u16::from_be_bytes([bytes[offset + 2], bytes[offset + 3]]));
        if marker == 0xe1 {
            segments.push(bytes[offset + 4..offset + 2 + length].to_vec());
        }
        offset += length + 2;
    }
    segments
}

fn webp_chunks(bytes: &[u8]) -> Vec<([u8; 4], Vec<u8>)> {
    let mut chunks = Vec::new();
    let mut offset = 12;
    while offset + 8 <= bytes.len() {
        let kind: [u8; 4] = bytes[offset..offset + 4].try_into().expect("chunk kind");
        let length = usize::try_from(u32::from_le_bytes(
            bytes[offset + 4..offset + 8]
                .try_into()
                .expect("chunk length"),
        ))
        .expect("chunk length fits usize");
        chunks.push((kind, bytes[offset + 8..offset + 8 + length].to_vec()));
        offset += 8 + length + (length & 1);
    }
    chunks
}

fn user_comment(tiff: &[u8]) -> Vec<u8> {
    assert_eq!(&tiff[..2], b"II");
    let ifd_offset = usize::try_from(u32::from_le_bytes(
        tiff[4..8].try_into().expect("IFD offset"),
    ))
    .expect("IFD offset fits usize");
    let count = usize::from(u16::from_le_bytes(
        tiff[ifd_offset..ifd_offset + 2]
            .try_into()
            .expect("IFD count"),
    ));
    for index in 0..count {
        let entry = ifd_offset + 2 + index * 12;
        let tag = u16::from_le_bytes(tiff[entry..entry + 2].try_into().expect("tag"));
        if tag == 0x9286 {
            let length = usize::try_from(u32::from_le_bytes(
                tiff[entry + 4..entry + 8]
                    .try_into()
                    .expect("comment count"),
            ))
            .expect("comment count fits usize");
            let offset = usize::try_from(u32::from_le_bytes(
                tiff[entry + 8..entry + 12]
                    .try_into()
                    .expect("comment offset"),
            ))
            .expect("comment offset fits usize");
            return tiff[offset..offset + length].to_vec();
        }
    }
    panic!("missing UserComment");
}

fn assert_exif_record(exif: &[u8], canonical: &str) {
    let tiff = exif.strip_prefix(EXIF_PREFIX).expect("EXIF prefix");
    let comment = user_comment(tiff);
    assert!(comment.starts_with(EXIF_COMMENT_PREFIX));
    assert_eq!(&comment[EXIF_COMMENT_PREFIX.len()..], canonical.as_bytes());
}

fn assert_xmp_record(xmp: &[u8], canonical: &str) {
    let packet = std::str::from_utf8(xmp).expect("UTF-8 XMP");
    let mut reader = Reader::from_str(packet);
    loop {
        match reader.read_event().expect("valid XMP") {
            Event::Start(element) | Event::Empty(element) => {
                for attribute in element.attributes() {
                    let attribute = attribute.expect("valid XMP attribute");
                    if attribute.key.local_name().as_ref() == b"generationRecord" {
                        assert_eq!(
                            attribute
                                .normalized_value(quick_xml::XmlVersion::Implicit1_0)
                                .expect("XML value")
                                .as_ref(),
                            canonical
                        );
                        return;
                    }
                }
            }
            Event::Eof => panic!("missing generation record in XMP"),
            _ => {}
        }
    }
}

#[test]
fn generation_record_preserves_unknown_hash_and_manifest_is_unsigned() {
    let record = generation_record(&inputs());
    assert_eq!(record["record_type"], "honkbox.generation/1");
    assert_eq!(record["honkbox_version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(record["inputs_sha256"], bundle_record_hash(&inputs()));
    assert!(record["model_sha256"].is_null());
    assert!(record["engine_version"].is_null());

    let mut known = inputs();
    known.model_sha256 = Some("ab".repeat(32));
    known.engine_version = Some("test-engine");
    let known_record = generation_record(&known);
    assert_eq!(known_record["model_sha256"], "ab".repeat(32));
    assert_eq!(known_record["engine_version"], "test-engine");

    let manifest = unsigned_manifest(&inputs());
    assert_eq!(manifest["manifest_version"], 1);
    assert_eq!(manifest["assertions"][1]["label"], "honkbox.generation");
    assert_eq!(manifest["assertions"][1]["data"], record);
    assert_eq!(
        manifest["assertions"][0]["data"]["actions"][0]["action"],
        "c2pa.created"
    );
    let serialized = canonical_json(&manifest);
    for forbidden in ["timestamp", "created_at", "signature", "credential"] {
        assert!(!serialized.contains(forbidden));
    }
    assert_eq!(canonical_json(&unsigned_manifest(&inputs())), serialized);
}

#[test]
fn png_round_trip_preserves_pixels_and_embeds_canonical_record() {
    let source = png_source();
    let embedded =
        embed_record(&source, OutputFormat::Png, &generation_record(&inputs())).expect("embed PNG");
    assert_eq!(
        decode(&source, ImageFormat::Png),
        decode(&embedded, ImageFormat::Png)
    );
    let canonical = canonical_record();
    assert_eq!(
        png_text(&embedded, RECORD_KEYWORD).expect("record iTXt"),
        canonical.as_bytes()
    );
    assert_xmp_record(
        &png_text(&embedded, XMP_KEYWORD).expect("XMP iTXt"),
        &canonical,
    );
    let mut offset = 8;
    let mut saw_idat = false;
    let mut metadata_chunks = 0usize;
    while offset < embedded.len() {
        let kind = &embedded[offset + 4..offset + 8];
        let length = read_u32_be(&embedded, offset, "PNG chunk").expect("PNG chunk") as usize;
        if kind == b"IDAT" {
            saw_idat = true;
        }
        if kind == b"iTXt" {
            assert!(!saw_idat, "metadata must precede IDAT");
            metadata_chunks += 1;
        }
        offset += 12 + length;
    }
    assert!(saw_idat && metadata_chunks >= 2);
}

#[test]
fn png_parameters_chunk_is_deterministic_and_ordered() {
    let source = png_source();
    let record = generation_record(&inputs());
    let first = embed_record(&source, OutputFormat::Png, &record).expect("embed PNG");
    let second = embed_record(&source, OutputFormat::Png, &record).expect("embed PNG");
    assert_eq!(first, second);
    assert_eq!(
        decode(&source, ImageFormat::Png),
        decode(&first, ImageFormat::Png)
    );
    assert_eq!(
        &png_kinds(&first)[..6],
        &[*b"IHDR", *b"iTXt", *b"tEXt", *b"tEXt", *b"tEXt", *b"iTXt"]
    );
    assert_eq!(
        png_plain_text(&first, PARAMETERS_KEYWORD).expect("parameters tEXt"),
        b"a tiny test image\nSeed: 42, Model: test:checkpoint, Size: 3x2"
    );
    assert_eq!(
        png_text(&first, RECORD_KEYWORD).expect("record iTXt"),
        canonical_record().as_bytes()
    );
}

#[test]
fn png_parameters_chunk_is_absent_without_recipe_facts() {
    let record = json!({"record_type": "honkbox.generation/1"});
    let embedded = embed_record(&png_source(), OutputFormat::Png, &record).expect("embed PNG");
    assert!(png_plain_text(&embedded, PARAMETERS_KEYWORD).is_none());
    assert!(png_plain_text(&embedded, PROMPT_KEYWORD).is_none());
    assert!(png_plain_text(&embedded, WORKFLOW_KEYWORD).is_none());
}

#[test]
fn png_prompt_and_workflow_chunks_are_deterministic_and_honest() {
    let source = png_source();
    let mut named = inputs();
    named.recipe = Some("cinematic".to_owned());
    named.negative_prompt = Some("blur".to_owned());
    let record = generation_record(&named);
    let first = embed_record(&source, OutputFormat::Png, &record).expect("embed PNG");
    let second = embed_record(&source, OutputFormat::Png, &record).expect("embed PNG");
    assert_eq!(first, second);

    let prompt = png_plain_text(&first, PROMPT_KEYWORD).expect("prompt tEXt");
    assert_eq!(prompt, b"a tiny test image\nNegative prompt: blur");
    assert!(!prompt.contains(&0));
    let workflow = png_plain_text(&first, WORKFLOW_KEYWORD).expect("workflow tEXt");
    assert!(!workflow.contains(&0));
    let workflow: Value = serde_json::from_slice(&workflow).expect("workflow JSON");
    assert_eq!(workflow["source"], "honkbox");
    assert_eq!(workflow["kind"], "honkbox.recipe/1");
    assert_eq!(workflow["recipe"], "cinematic");
    assert_eq!(workflow["prompt"], "a tiny test image");
    assert_eq!(workflow["seed"], 42);
    assert!(
        workflow.get("nodes").is_none(),
        "no fabricated ComfyUI graph"
    );

    let unnamed =
        embed_record(&source, OutputFormat::Png, &generation_record(&inputs())).expect("embed PNG");
    let unnamed_workflow = png_plain_text(&unnamed, WORKFLOW_KEYWORD).expect("workflow tEXt");
    let unnamed_workflow: Value = serde_json::from_slice(&unnamed_workflow).expect("JSON");
    assert!(unnamed_workflow["recipe"].is_null());
}

#[test]
fn png_source_annotations_parse_all_three_keywords() {
    let annotations = png_source_annotations(&png_with_text_chunks());
    assert_eq!(
        annotations,
        vec![
            BundleAnnotation {
                name: "source_prompt".to_owned(),
                value: json!("a ComfyUI prompt"),
            },
            BundleAnnotation {
                name: "source_workflow".to_owned(),
                value: json!(r#"{"nodes":[]}"#),
            },
            BundleAnnotation {
                name: "source_parameters".to_owned(),
                value: json!("a ComfyUI prompt\nSteps: 20"),
            },
        ]
    );
}

#[test]
fn png_source_annotations_absent_without_text_keywords() {
    assert_eq!(
        png_source_annotations(&png_source()),
        [] as [BundleAnnotation; 0]
    );
    assert_eq!(
        png_source_annotations(b"not a png"),
        [] as [BundleAnnotation; 0]
    );
}

#[test]
fn jpeg_round_trip_preserves_pixels_and_embeds_canonical_record() {
    let source = jpeg_source();
    let embedded = embed_record(&source, OutputFormat::Jpeg, &generation_record(&inputs()))
        .expect("embed JPEG");
    assert_eq!(
        decode(&source, ImageFormat::Jpeg),
        decode(&embedded, ImageFormat::Jpeg)
    );
    let canonical = canonical_record();
    let segments = jpeg_app1_segments(&embedded);
    assert_eq!(segments.len(), 2);
    assert_exif_record(&segments[0], &canonical);
    assert_xmp_record(
        segments[1]
            .strip_prefix(XMP_EXTENDED_NAMESPACE)
            .expect("XMP namespace"),
        &canonical,
    );
}

#[test]
fn webp_round_trip_preserves_pixels_alpha_and_canonical_record() {
    let source = webp_source();
    let embedded = embed_record(&source, OutputFormat::Webp, &generation_record(&inputs()))
        .expect("embed WebP");
    assert_eq!(
        decode(&source, ImageFormat::WebP),
        decode(&embedded, ImageFormat::WebP)
    );
    let canonical = canonical_record();
    let source_chunks = webp_chunks(&source);
    let chunks = webp_chunks(&embedded);
    assert_eq!(&chunks[0].0, b"VP8X");
    assert_eq!(chunks[0].1[0] & 0x10, 0x10);
    assert_eq!(&chunks[0].1[4..7], &[2, 0, 0]);
    assert_eq!(&chunks[0].1[7..10], &[1, 0, 0]);
    assert_eq!(&chunks[1].0, b"VP8L");
    assert_eq!(chunks[1].1, source_chunks[0].1);
    assert_eq!(&chunks[2].0, b"EXIF");
    assert_exif_record(&chunks[2].1, &canonical);
    assert_eq!(&chunks[3].0, b"XMP ");
    assert_xmp_record(&chunks[3].1, &canonical);
}

#[test]
fn repeated_embedding_is_byte_identical() {
    let record = generation_record(&inputs());
    for (source, format) in [
        (png_source(), OutputFormat::Png),
        (jpeg_source(), OutputFormat::Jpeg),
        (webp_source(), OutputFormat::Webp),
    ] {
        let first = embed_record(&source, format, &record).expect("first embed");
        let second = embed_record(&source, format, &record).expect("second embed");
        assert_eq!(first, second);
    }
}

#[test]
fn malformed_png_fails() {
    let record = generation_record(&inputs());
    let mut bad_crc = png_source();
    let last = bad_crc.len() - 5;
    bad_crc[last] ^= 1;
    let mut no_idat = png_source()[..33].to_vec();
    no_idat.extend(png_chunk(*b"IEND", &[]));
    for bytes in [
        b"not a png".to_vec(),
        png_source()[..20].to_vec(),
        bad_crc,
        no_idat,
    ] {
        let error = embed_record(&bytes, OutputFormat::Png, &record).expect_err("bad PNG");
        assert!(error.starts_with("PNG:"), "{error}");
    }
}

#[test]
fn malformed_jpeg_fails() {
    let record = generation_record(&inputs());
    let source = jpeg_source();
    for bytes in [
        b"not a jpeg".to_vec(),
        vec![0xff, 0xd8, 0xff, 0xe0, 0, 16],
        source[..source.len() - 2].to_vec(),
    ] {
        let error = embed_record(&bytes, OutputFormat::Jpeg, &record).expect_err("bad JPEG");
        assert!(error.starts_with("JPEG:"), "{error}");
    }
}

#[test]
fn malformed_webp_fails() {
    let record = generation_record(&inputs());
    let mut bad_size = webp_source();
    bad_size[4] ^= 1;
    for bytes in [
        b"not a webp".to_vec(),
        webp_source()[..20].to_vec(),
        bad_size,
    ] {
        let error = embed_record(&bytes, OutputFormat::Webp, &record).expect_err("bad WebP");
        assert!(error.starts_with("WebP:"), "{error}");
    }
}

#[test]
fn metadata_limits_are_enforced() {
    let mut oversized = Map::new();
    oversized.insert(
        "payload".to_owned(),
        Value::String("x".repeat(MAX_METADATA_BYTES + 1)),
    );
    assert_eq!(
        embed_record(&png_source(), OutputFormat::Png, &Value::Object(oversized))
            .expect_err("oversized record"),
        "record exceeds 1 MiB limit"
    );

    let expanded_xmp = json!({"payload": "<".repeat(MAX_METADATA_BYTES / 4)});
    assert_eq!(
        embed_record(&png_source(), OutputFormat::Png, &expanded_xmp).expect_err("oversized XMP"),
        "XMP packet exceeds 1 MiB limit"
    );

    let large_jpeg_record = json!({"payload": "x".repeat(100_000)});
    assert_eq!(
        embed_record(&jpeg_source(), OutputFormat::Jpeg, &large_jpeg_record)
            .expect_err("oversized APP1"),
        "JPEG: APP1 segment exceeds 65533 bytes"
    );
}

#[test]
fn crc32_matches_known_vector() {
    assert_eq!(crc32(b"123456789", &[]), 0xcbf4_3926);
}
