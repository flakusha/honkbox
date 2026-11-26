//! Binary-only generation provenance for `PNG`, `JPEG`, and `WebP` outputs.
// size-allow: 940
//!
//! The codec copies container bytes verbatim: it never decodes or re-encodes
//! pixels. The canonical generation record is the determinism bundle record
//! plus its type, server version, and canonical input hash. The accompanying
//! `C2PA`-shaped manifest is deliberately unsigned and timestamp-free.

use serde_json::{Value, json};

use crate::jobs::BundleInputs;
use crate::jobs::determinism::{bundle_record, bundle_record_hash, canonical_json};

/// Sidecar name for the unsigned `C2PA`-shaped manifest.
pub(crate) const MANIFEST_NAME: &str = "c2pa_manifest.json";

const MAX_METADATA_BYTES: usize = 1024 * 1024;
const XMP_NAMESPACE: &str = "https://honkbox.org/ns/provenance/1/";
const RECORD_KEYWORD: &[u8] = b"honkbox_generation_record";
const PARAMETERS_KEYWORD: &[u8] = b"parameters";
const PROMPT_KEYWORD: &[u8] = b"prompt";
const WORKFLOW_KEYWORD: &[u8] = b"workflow";
const XMP_KEYWORD: &[u8] = b"XML:com.adobe.xmp";
const XMP_EXTENDED_NAMESPACE: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
const EXIF_DESCRIPTION: &[u8] = b"Honkbox generation provenance\0";
const EXIF_PREFIX: &[u8] = b"Exif\0\0";
const EXIF_COMMENT_PREFIX: &[u8] = b"UNICODE\0";

type CodecResult<T> = std::result::Result<T, &'static str>;

struct RecordMetadata {
    json: Vec<u8>,
    xmp: Vec<u8>,
}

/// Build the canonical generation record embedded in image metadata.
#[must_use]
pub(crate) fn generation_record(inputs: &BundleInputs) -> Value {
    let mut record = bundle_record(inputs);
    let object = record
        .as_object_mut()
        .expect("bundle_record always returns an object");
    object.insert("record_type".to_owned(), json!("honkbox.generation/1"));
    object.insert(
        "honkbox_version".to_owned(),
        json!(env!("CARGO_PKG_VERSION")),
    );
    object.insert(
        "inputs_sha256".to_owned(),
        json!(bundle_record_hash(inputs)),
    );
    record
}

/// Build a deterministic, unsigned `C2PA`-shaped manifest without a timestamp.
#[must_use]
pub(crate) fn unsigned_manifest(inputs: &BundleInputs) -> Value {
    let record = generation_record(inputs);
    let generator = format!("honkbox/{}", env!("CARGO_PKG_VERSION"));
    json!({
        "manifest_version": 1,
        "claim_generator": generator,
        "claim": {
            "created_assertions": [],
            "gathered_assertions": [],
            "redactions": []
        },
        "assertions": [
            {
                "label": "c2pa.actions",
                "data": {
                    "actions": [{
                        "action": "c2pa.created",
                        "softwareAgent": generator
                    }]
                }
            },
            {
                "label": "honkbox.generation",
                "data": record
            }
        ]
    })
}

/// Inject canonical generation metadata without changing encoded image pixels.
pub(crate) fn embed_record(
    bytes: &[u8],
    format: honkbox_sd_core::OutputFormat,
    record: &Value,
) -> Result<Vec<u8>, String> {
    let metadata = record_metadata(record).map_err(str::to_owned)?;
    match format {
        honkbox_sd_core::OutputFormat::Png => {
            let parameters = png_parameters(record).map_err(str::to_owned)?;
            let prompt = png_prompt(record).map_err(str::to_owned)?;
            let workflow = png_workflow(record).map_err(str::to_owned)?;
            embed_png(
                bytes,
                &metadata.json,
                &parameters,
                prompt.as_deref().unwrap_or_default(),
                workflow.as_deref().unwrap_or_default(),
                &metadata.xmp,
            )
            .map_err(str::to_owned)
        }
        honkbox_sd_core::OutputFormat::Jpeg => embed_jpeg(bytes, &metadata).map_err(str::to_owned),
        honkbox_sd_core::OutputFormat::Webp => embed_webp(bytes, &metadata).map_err(str::to_owned),
    }
}

fn record_metadata(record: &Value) -> CodecResult<RecordMetadata> {
    let json = canonical_json(record);
    if json.len() > MAX_METADATA_BYTES {
        return Err("record exceeds 1 MiB limit");
    }

    let mut xmp = String::with_capacity(json.len() + 512);
    xmp.push_str("<?xpacket begin=\"\u{feff}\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n");
    xmp.push_str("<x:xmpmeta xmlns:x=\"adobe:ns:meta/\" x:xmptk=\"Honkbox\">\n");
    xmp.push_str("  <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n");
    xmp.push_str("    <rdf:Description rdf:about=\"\" xmlns:honkbox=\"");
    xmp.push_str(XMP_NAMESPACE);
    xmp.push_str("\" honkbox:generationRecord=\"");
    push_xml_escaped(&mut xmp, &json)?;
    xmp.push_str("\"/>\n  </rdf:RDF>\n</x:xmpmeta>\n<?xpacket end=\"w\"?>\n");
    if xmp.len() > MAX_METADATA_BYTES {
        return Err("XMP packet exceeds 1 MiB limit");
    }

    Ok(RecordMetadata {
        json: json.into_bytes(),
        xmp: xmp.into_bytes(),
    })
}

/// A1111-style `parameters` text: prompt, negative prompt, seed, model and
/// dimensions, built only from facts already in the canonical record.
fn png_parameters(record: &Value) -> CodecResult<Vec<u8>> {
    let mut text = String::new();
    if let Some(prompt) = record.get("prompt").and_then(Value::as_str) {
        push_plain_text(&mut text, prompt)?;
    }
    if let Some(negative) = record.get("negative_prompt").and_then(Value::as_str)
        && !negative.is_empty()
    {
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str("Negative prompt: ");
        push_plain_text(&mut text, negative)?;
    }

    let mut settings = Vec::new();
    if let Some(seed) = record.get("seed").and_then(Value::as_u64) {
        settings.push(format!("Seed: {seed}"));
    }
    if let Some(model) = record.get("model").and_then(Value::as_str) {
        let mut value = String::new();
        push_plain_text(&mut value, model)?;
        settings.push(format!("Model: {value}"));
    }
    if let (Some(width), Some(height)) = (
        record.get("width").and_then(Value::as_u64),
        record.get("height").and_then(Value::as_u64),
    ) {
        settings.push(format!("Size: {width}x{height}"));
    }
    if !settings.is_empty() {
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(&settings.join(", "));
    }
    if text.len() > MAX_METADATA_BYTES {
        return Err("parameters exceed 1 MiB limit");
    }
    Ok(text.into_bytes())
}

/// ComfyUI-readable `prompt` text, from facts already in the canonical record.
fn png_prompt(record: &Value) -> CodecResult<Option<Vec<u8>>> {
    let Some(prompt) = record
        .get("prompt")
        .and_then(Value::as_str)
        .filter(|prompt| !prompt.is_empty())
    else {
        return Ok(None);
    };
    let mut text = String::new();
    push_plain_text(&mut text, prompt)?;
    let negative = record
        .get("negative_prompt")
        .and_then(Value::as_str)
        .filter(|negative| !negative.is_empty());
    if let Some(negative) = negative {
        text.push('\n');
        text.push_str("Negative prompt: ");
        push_plain_text(&mut text, negative)?;
    }
    if text.len() > MAX_METADATA_BYTES {
        return Err("prompt exceeds 1 MiB limit");
    }
    Ok(Some(text.into_bytes()))
}

/// Honest honkbox recipe record — never a fabricated `ComfyUI` node graph.
fn png_workflow(record: &Value) -> CodecResult<Option<Vec<u8>>> {
    const WORKFLOW_FIELDS: &[&str] = &[
        "prompt",
        "negative_prompt",
        "model",
        "seed",
        "steps",
        "width",
        "height",
        "sampler",
        "scheduler",
        "cfg_scale",
        "loras",
        "strength",
        "mask_mode",
        "hires",
        "checkpoint_base_model",
    ];
    let recipe = record
        .get("recipe")
        .filter(|value| !value.is_null() && value.as_str().is_none_or(|name| !name.is_empty()));
    let mut workflow = serde_json::Map::new();
    workflow.insert("source".to_owned(), json!("honkbox"));
    workflow.insert("kind".to_owned(), json!("honkbox.recipe/1"));
    workflow.insert("recipe".to_owned(), recipe.cloned().unwrap_or(Value::Null));
    let mut facts = recipe.is_some();
    for field in WORKFLOW_FIELDS {
        if let Some(value) = record.get(*field).filter(|value| !value.is_null()) {
            workflow.insert((*field).to_owned(), value.clone());
            facts = true;
        }
    }
    if !facts {
        return Ok(None);
    }
    let text = canonical_json(&Value::Object(workflow));
    if text.len() > MAX_METADATA_BYTES {
        return Err("workflow exceeds 1 MiB limit");
    }
    Ok(Some(text.into_bytes()))
}

/// Keep tEXt payloads single-line and NUL-free without dropping user text.
fn push_plain_text(out: &mut String, text: &str) -> CodecResult<()> {
    for ch in text.chars() {
        match ch {
            '\0' => return Err("parameters contain NUL"),
            '\n' | '\r' => out.push_str("\\n"),
            ch if ch.is_control() => out.push(' '),
            ch => out.push(ch),
        }
    }
    Ok(())
}

fn push_xml_escaped(out: &mut String, text: &str) -> CodecResult<()> {
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '\t' | '\n' | '\r' => out.push(ch),
            '\u{fffe}' | '\u{ffff}' => return Err("record contains characters invalid in XML"),
            ch if ch < '\u{20}' => return Err("record contains characters invalid in XML"),
            ch => out.push(ch),
        }
    }
    Ok(())
}

fn slice<'a>(
    bytes: &'a [u8],
    offset: usize,
    length: usize,
    error: &'static str,
) -> CodecResult<&'a [u8]> {
    let end = offset.checked_add(length).ok_or(error)?;
    bytes.get(offset..end).ok_or(error)
}

fn read_u16_be(bytes: &[u8], offset: usize, error: &'static str) -> CodecResult<u16> {
    Ok(u16::from_be_bytes(
        slice(bytes, offset, 2, error)?
            .try_into()
            .map_err(|_| error)?,
    ))
}

fn read_u32_be(bytes: &[u8], offset: usize, error: &'static str) -> CodecResult<u32> {
    Ok(u32::from_be_bytes(
        slice(bytes, offset, 4, error)?
            .try_into()
            .map_err(|_| error)?,
    ))
}

fn read_u32_le(bytes: &[u8], offset: usize, error: &'static str) -> CodecResult<u32> {
    Ok(u32::from_le_bytes(
        slice(bytes, offset, 4, error)?
            .try_into()
            .map_err(|_| error)?,
    ))
}

fn embed_png(
    bytes: &[u8],
    record: &[u8],
    parameters: &[u8],
    prompt: &[u8],
    workflow: &[u8],
    xmp: &[u8],
) -> CodecResult<Vec<u8>> {
    const SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
    if bytes.get(..8) != Some(SIGNATURE) {
        return Err("PNG: invalid signature");
    }

    let mut offset = 8;
    let mut ihdr_end = None;
    let mut saw_iend = false;
    let mut saw_idat = false;
    while offset < bytes.len() {
        let length = usize::try_from(read_u32_be(bytes, offset, "PNG: truncated chunk length")?)
            .map_err(|_| "PNG: chunk too large")?;
        let kind = slice(bytes, offset + 4, 4, "PNG: truncated chunk type")?;
        if !kind.iter().all(u8::is_ascii_alphabetic) || !kind[2].is_ascii_uppercase() {
            return Err("PNG: invalid chunk type");
        }
        let data_start = offset + 8;
        let data = slice(bytes, data_start, length, "PNG: truncated chunk data")?;
        let crc_offset = data_start + length;
        let stored_crc = read_u32_be(bytes, crc_offset, "PNG: truncated chunk CRC")?;
        if crc32(kind, data) != stored_crc {
            return Err("PNG: chunk CRC mismatch");
        }
        let end = crc_offset + 4;

        if kind == b"IHDR" {
            if offset != 8 || length != 13 || ihdr_end.is_some() {
                return Err("PNG: invalid IHDR");
            }
            let width = read_u32_be(data, 0, "PNG: truncated IHDR")?;
            let height = read_u32_be(data, 4, "PNG: truncated IHDR")?;
            if width == 0 || height == 0 || width > 0x7fff_ffff || height > 0x7fff_ffff {
                return Err("PNG: invalid image dimensions");
            }
            ihdr_end = Some(end);
        } else if kind == b"IDAT" {
            saw_idat = true;
        } else if kind == b"IEND" {
            if length != 0 || end != bytes.len() {
                return Err("PNG: invalid IEND");
            }
            saw_iend = true;
            break;
        }
        offset = end;
    }

    if !saw_iend {
        return Err("PNG: missing IEND");
    }
    if !saw_idat {
        return Err("PNG: missing IDAT");
    }
    let insert_at = ihdr_end.ok_or("PNG: missing IHDR")?;
    let payload_len = record
        .len()
        .checked_add(xmp.len())
        .and_then(|len| len.checked_add(parameters.len()))
        .and_then(|len| len.checked_add(prompt.len()))
        .and_then(|len| len.checked_add(workflow.len()))
        .ok_or("PNG: metadata too large")?;
    if payload_len > MAX_METADATA_BYTES {
        return Err("PNG: metadata exceeds 1 MiB limit");
    }
    let record_chunk = png_chunk(*b"iTXt", &png_text(RECORD_KEYWORD, record));
    let parameters_chunk = (!parameters.is_empty())
        .then(|| png_chunk(*b"tEXt", &png_plaintext(PARAMETERS_KEYWORD, parameters)));
    let prompt_chunk =
        (!prompt.is_empty()).then(|| png_chunk(*b"tEXt", &png_plaintext(PROMPT_KEYWORD, prompt)));
    let workflow_chunk = (!workflow.is_empty())
        .then(|| png_chunk(*b"tEXt", &png_plaintext(WORKFLOW_KEYWORD, workflow)));
    let xmp_chunk = png_chunk(*b"iTXt", &png_text(XMP_KEYWORD, xmp));
    let added = record_chunk
        .len()
        .checked_add(parameters_chunk.as_ref().map_or(0, Vec::len))
        .and_then(|len| len.checked_add(prompt_chunk.as_ref().map_or(0, Vec::len)))
        .and_then(|len| len.checked_add(workflow_chunk.as_ref().map_or(0, Vec::len)))
        .and_then(|len| len.checked_add(xmp_chunk.len()))
        .ok_or("PNG: output too large")?;
    let capacity = bytes
        .len()
        .checked_add(added)
        .ok_or("PNG: output too large")?;
    let mut out = Vec::with_capacity(capacity);
    out.extend_from_slice(&bytes[..insert_at]);
    out.extend_from_slice(&record_chunk);
    if let Some(chunk) = parameters_chunk {
        out.extend_from_slice(&chunk);
    }
    if let Some(chunk) = prompt_chunk {
        out.extend_from_slice(&chunk);
    }
    if let Some(chunk) = workflow_chunk {
        out.extend_from_slice(&chunk);
    }
    out.extend_from_slice(&xmp_chunk);
    out.extend_from_slice(&bytes[insert_at..]);
    Ok(out)
}

fn png_text(keyword: &[u8], text: &[u8]) -> Vec<u8> {
    let mut data = Vec::with_capacity(keyword.len() + text.len() + 5);
    data.extend_from_slice(keyword);
    data.extend_from_slice(&[0, 0, 0, 0, 0]);
    data.extend_from_slice(text);
    data
}

fn png_plaintext(keyword: &[u8], text: &[u8]) -> Vec<u8> {
    let mut data = Vec::with_capacity(keyword.len() + text.len() + 1);
    data.extend_from_slice(keyword);
    data.push(0);
    data.extend_from_slice(text);
    data
}

fn png_chunk(kind: [u8; 4], data: &[u8]) -> Vec<u8> {
    let length = u32::try_from(data.len()).expect("metadata is bounded below u32::MAX");
    let mut chunk = Vec::with_capacity(data.len() + 12);
    chunk.extend_from_slice(&length.to_be_bytes());
    chunk.extend_from_slice(&kind);
    chunk.extend_from_slice(data);
    chunk.extend_from_slice(&crc32(&kind, data).to_be_bytes());
    chunk
}

/// Debug-only provenance from an uploaded `PNG`: `ComfyUI`'s `prompt` and
/// `workflow` plus A1111 `parameters`. Never execution input.
pub(crate) fn png_source_annotations(bytes: &[u8]) -> Vec<crate::jobs::BundleAnnotation> {
    let mut annotations = Vec::new();
    if bytes.get(..8) != Some(b"\x89PNG\r\n\x1a\n") {
        return annotations;
    }
    let mut offset = 8;
    while bytes.len().saturating_sub(offset) >= 12 {
        let Ok(length) = read_u32_be(bytes, offset, "PNG: truncated chunk length") else {
            break;
        };
        let Ok(length) = usize::try_from(length) else {
            break;
        };
        let Ok(kind) = slice(bytes, offset + 4, 4, "PNG: truncated chunk type") else {
            break;
        };
        let Ok(data) = slice(bytes, offset + 8, length, "PNG: truncated chunk data") else {
            break;
        };
        let Ok(stored_crc) = read_u32_be(bytes, offset + 8 + length, "PNG: truncated chunk CRC")
        else {
            break;
        };
        if crc32(kind, data) != stored_crc {
            break;
        }
        let Some(next) = offset
            .checked_add(12)
            .and_then(|end| end.checked_add(length))
        else {
            break;
        };
        if kind == b"tEXt"
            && length <= MAX_METADATA_BYTES
            && let Some(separator) = data.iter().position(|byte| *byte == 0)
        {
            let keyword = &data[..separator];
            let value = &data[separator + 1..];
            if !value.contains(&0) {
                let name = if keyword == PROMPT_KEYWORD {
                    "source_prompt"
                } else if keyword == WORKFLOW_KEYWORD {
                    "source_workflow"
                } else if keyword == PARAMETERS_KEYWORD {
                    "source_parameters"
                } else {
                    ""
                };
                if !name.is_empty() {
                    annotations.push(crate::jobs::BundleAnnotation {
                        name: name.to_owned(),
                        value: json!(String::from_utf8_lossy(value).into_owned()),
                    });
                }
            }
        }
        offset = next;
    }
    annotations
}

static CRC32_TABLE: std::sync::LazyLock<[u32; 256]> = std::sync::LazyLock::new(|| {
    let mut table = [0; 256];
    for (index, entry) in table.iter_mut().enumerate() {
        let mut crc = u32::try_from(index).expect("CRC table index fits u32");
        for _ in 0..8 {
            crc = if crc & 1 == 0 {
                crc >> 1
            } else {
                (crc >> 1) ^ 0xedb8_8320
            };
        }
        *entry = crc;
    }
    table
});

fn crc32(kind: &[u8], data: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for byte in kind.iter().chain(data) {
        let index = usize::try_from((crc ^ u32::from(*byte)) & 0xff).expect("CRC index fits usize");
        crc = (crc >> 8) ^ CRC32_TABLE[index];
    }
    !crc
}

fn embed_jpeg(bytes: &[u8], metadata: &RecordMetadata) -> CodecResult<Vec<u8>> {
    validate_jpeg(bytes)?;
    let exif = jpeg_app1(&exif_payload(&metadata.json)?)?;
    let xmp = jpeg_app1(&xmp_payload(&metadata.xmp))?;
    let added = exif
        .len()
        .checked_add(xmp.len())
        .ok_or("JPEG: output too large")?;
    let capacity = bytes
        .len()
        .checked_add(added)
        .ok_or("JPEG: output too large")?;
    let mut out = Vec::with_capacity(capacity);
    out.extend_from_slice(&bytes[..2]);
    out.extend_from_slice(&exif);
    out.extend_from_slice(&xmp);
    out.extend_from_slice(&bytes[2..]);
    Ok(out)
}

fn validate_jpeg(bytes: &[u8]) -> CodecResult<()> {
    if bytes.get(..2) != Some(b"\xff\xd8") {
        return Err("JPEG: invalid SOI");
    }
    let mut offset = 2;
    let mut saw_scan = false;
    while offset < bytes.len() {
        if bytes[offset] != 0xff {
            return Err("JPEG: expected marker");
        }
        while bytes.get(offset) == Some(&0xff) {
            offset += 1;
        }
        let marker = *bytes.get(offset).ok_or("JPEG: truncated marker")?;
        offset += 1;
        match marker {
            0x00 => return Err("JPEG: invalid marker"),
            0xd8 => return Err("JPEG: unexpected SOI"),
            0xd9 if saw_scan => return Ok(()),
            0xd9 => return Err("JPEG: missing scan"),
            0xd0..=0xd7 => return Err("JPEG: restart marker outside scan"),
            0x01 => continue,
            _ => {}
        }

        let length = usize::from(read_u16_be(bytes, offset, "JPEG: truncated segment")?);
        if length < 2 {
            return Err("JPEG: invalid segment length");
        }
        let end = offset
            .checked_add(length)
            .ok_or("JPEG: segment too large")?;
        if end > bytes.len() {
            return Err("JPEG: truncated segment");
        }
        if marker == 0xda {
            saw_scan = true;
            offset = skip_jpeg_entropy(bytes, end)?;
        } else {
            offset = end;
        }
    }
    Err("JPEG: missing EOI")
}

fn skip_jpeg_entropy(bytes: &[u8], mut offset: usize) -> CodecResult<usize> {
    while offset < bytes.len() {
        if bytes[offset] != 0xff {
            offset += 1;
            continue;
        }
        let marker_start = offset;
        while bytes.get(offset) == Some(&0xff) {
            offset += 1;
        }
        let marker = *bytes.get(offset).ok_or("JPEG: truncated scan")?;
        match marker {
            0x00 | 0xd0..=0xd7 => offset += 1,
            _ => return Ok(marker_start),
        }
    }
    Err("JPEG: missing EOI")
}

fn jpeg_app1(payload: &[u8]) -> CodecResult<Vec<u8>> {
    let length = payload
        .len()
        .checked_add(2)
        .ok_or("JPEG: APP1 segment too large")?;
    let length = u16::try_from(length).map_err(|_| "JPEG: APP1 segment exceeds 65533 bytes")?;
    let mut segment = Vec::with_capacity(usize::from(length) + 2);
    segment.extend_from_slice(&[0xff, 0xe1]);
    segment.extend_from_slice(&length.to_be_bytes());
    segment.extend_from_slice(payload);
    Ok(segment)
}

fn xmp_payload(xmp: &[u8]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(XMP_EXTENDED_NAMESPACE.len() + xmp.len());
    payload.extend_from_slice(XMP_EXTENDED_NAMESPACE);
    payload.extend_from_slice(xmp);
    payload
}

fn exif_payload(json: &[u8]) -> CodecResult<Vec<u8>> {
    let tiff = exif_tiff(json)?;
    let mut payload = Vec::with_capacity(EXIF_PREFIX.len() + tiff.len());
    payload.extend_from_slice(EXIF_PREFIX);
    payload.extend_from_slice(&tiff);
    Ok(payload)
}

fn exif_tiff(json: &[u8]) -> CodecResult<Vec<u8>> {
    let comment_length = EXIF_COMMENT_PREFIX
        .len()
        .checked_add(json.len())
        .ok_or("EXIF: metadata too large")?;
    let description_offset: usize = 38;
    let comment_offset = description_offset
        .checked_add(EXIF_DESCRIPTION.len())
        .ok_or("EXIF: metadata too large")?;
    let end = comment_offset
        .checked_add(comment_length)
        .ok_or("EXIF: metadata too large")?;
    u32::try_from(end).map_err(|_| "EXIF: metadata too large")?;
    let description_count =
        u32::try_from(EXIF_DESCRIPTION.len()).map_err(|_| "EXIF: metadata too large")?;
    let comment_count = u32::try_from(comment_length).map_err(|_| "EXIF: metadata too large")?;
    let description_offset =
        u32::try_from(description_offset).map_err(|_| "EXIF: metadata too large")?;
    let comment_offset = u32::try_from(comment_offset).map_err(|_| "EXIF: metadata too large")?;

    let mut tiff = Vec::with_capacity(end);
    tiff.extend_from_slice(b"II");
    tiff.extend_from_slice(&42_u16.to_le_bytes());
    tiff.extend_from_slice(&8_u32.to_le_bytes());
    tiff.extend_from_slice(&2_u16.to_le_bytes());
    push_ifd_entry(&mut tiff, 0x010e, 2, description_count, description_offset);
    push_ifd_entry(&mut tiff, 0x9286, 7, comment_count, comment_offset);
    tiff.extend_from_slice(&0_u32.to_le_bytes());
    tiff.extend_from_slice(EXIF_DESCRIPTION);
    tiff.extend_from_slice(EXIF_COMMENT_PREFIX);
    tiff.extend_from_slice(json);
    Ok(tiff)
}

fn push_ifd_entry(out: &mut Vec<u8>, tag: u16, field_type: u16, count: u32, value: u32) {
    out.extend_from_slice(&tag.to_le_bytes());
    out.extend_from_slice(&field_type.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&value.to_le_bytes());
}

fn embed_webp(bytes: &[u8], metadata: &RecordMetadata) -> CodecResult<Vec<u8>> {
    if bytes.len() < 12 {
        return Err("WebP: truncated RIFF header");
    }
    if bytes.get(..4) != Some(b"RIFF") || bytes.get(8..12) != Some(b"WEBP") {
        return Err("WebP: invalid RIFF/WEBP signature");
    }
    let riff_size = usize::try_from(read_u32_le(bytes, 4, "WebP: truncated RIFF header")?)
        .map_err(|_| "WebP: RIFF size mismatch")?;
    if riff_size != bytes.len() - 8 {
        return Err("WebP: RIFF size mismatch");
    }

    let mut offset = 12;
    let mut vp8l = None;
    while offset < bytes.len() {
        let kind = slice(bytes, offset, 4, "WebP: truncated chunk header")?;
        let length = usize::try_from(read_u32_le(
            bytes,
            offset + 4,
            "WebP: truncated chunk header",
        )?)
        .map_err(|_| "WebP: chunk too large")?;
        let data_start = offset + 8;
        let data = slice(bytes, data_start, length, "WebP: truncated chunk data")?;
        let padded_end = data_start
            .checked_add(length)
            .and_then(|end| end.checked_add(length & 1))
            .ok_or("WebP: chunk too large")?;
        if padded_end > bytes.len() {
            return Err("WebP: truncated chunk padding");
        }
        match kind {
            b"VP8X" | b"VP8 " | b"ANIM" | b"ANMF" => {
                return Err("WebP: expected a simple VP8L container");
            }
            b"VP8L" => {
                if vp8l.is_some() {
                    return Err("WebP: multiple VP8L chunks");
                }
                vp8l = Some(data);
            }
            _ => {}
        }
        offset = padded_end;
    }
    let vp8l = vp8l.ok_or("WebP: missing VP8L chunk")?;
    let (width, height, alpha) = parse_vp8l(vp8l)?;

    let mut vp8x_payload = Vec::with_capacity(10);
    vp8x_payload.push(0x0c | (u8::from(alpha) << 4));
    vp8x_payload.extend_from_slice(&[0, 0, 0]);
    push_u24_le(&mut vp8x_payload, width - 1);
    push_u24_le(&mut vp8x_payload, height - 1);
    let vp8x_chunk = webp_chunk(*b"VP8X", &vp8x_payload);
    let exif = webp_chunk(*b"EXIF", &exif_payload(&metadata.json)?);
    let xmp = webp_chunk(*b"XMP ", &metadata.xmp);
    let added = vp8x_chunk
        .len()
        .checked_add(exif.len())
        .and_then(|length| length.checked_add(xmp.len()))
        .ok_or("WebP: output too large")?;
    let capacity = bytes
        .len()
        .checked_add(added)
        .ok_or("WebP: output too large")?;
    let mut out = Vec::with_capacity(capacity);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(b"WEBP");
    out.extend_from_slice(&vp8x_chunk);
    out.extend_from_slice(&bytes[12..]);
    out.extend_from_slice(&exif);
    out.extend_from_slice(&xmp);
    let size = u32::try_from(out.len() - 8).map_err(|_| "WebP: output too large")?;
    out[4..8].copy_from_slice(&size.to_le_bytes());
    Ok(out)
}

fn parse_vp8l(data: &[u8]) -> CodecResult<(u32, u32, bool)> {
    if data.first() != Some(&0x2f) {
        return Err("WebP: invalid VP8L signature");
    }
    let bits = read_u32_le(data, 1, "WebP: truncated VP8L header")?;
    if (bits >> 29) & 7 != 0 {
        return Err("WebP: unsupported VP8L version");
    }
    let width = (bits & 0x3fff) + 1;
    let height = ((bits >> 14) & 0x3fff) + 1;
    let alpha = (bits >> 28) & 1 != 0;
    Ok((width, height, alpha))
}

fn push_u24_le(out: &mut Vec<u8>, value: u32) {
    let bytes = value.to_le_bytes();
    out.extend_from_slice(&bytes[..3]);
}

fn webp_chunk(kind: [u8; 4], data: &[u8]) -> Vec<u8> {
    let length = u32::try_from(data.len()).expect("metadata is bounded below u32::MAX");
    let mut chunk = Vec::with_capacity(data.len() + 8 + (data.len() & 1));
    chunk.extend_from_slice(&kind);
    chunk.extend_from_slice(&length.to_le_bytes());
    chunk.extend_from_slice(data);
    if data.len() & 1 != 0 {
        chunk.push(0);
    }
    chunk
}

#[cfg(test)]
#[path = "image_metadata/tests.rs"]
mod tests;
