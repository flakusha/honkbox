use super::*;

/// Tiny deterministic LCG (Knuth's MMIX constants): seeded, so a
/// failure reproduces from the reported seed alone.
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0xC0BB_AB1E_C0DE)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    fn index(&mut self, len: usize) -> usize {
        if len == 0 {
            0
        } else {
            usize::try_from(self.next_u64() % u64::try_from(len).unwrap_or(u64::MAX)).unwrap_or(0)
        }
    }
}

/// String atoms with distinct JSON-escaping and byte-length behavior:
/// ASCII, quotes/backslashes, control chars, multi-byte UTF-8, emoji,
/// and the media marker itself (for collision coverage).
const ATOMS: [&str; 14] = [
    "",
    "a",
    "hello world",
    "\n",
    "\t",
    "\"",
    "\\",
    "\u{0}",
    "\u{7f}",
    "é",
    "🎉",
    "語",
    "data:image/png;base64,AAAA",
    "<__media__>",
];

/// Atoms that can never contain the media marker (marker-free alphabet
/// for the exact-splice-position property).
const MARKER_FREE_ATOMS: [&str; 11] = [
    "",
    "a",
    "hello world",
    "\n",
    "\t",
    "\"",
    "\\",
    "\u{0}",
    "é",
    "🎉",
    "語",
];

/// A seeded random string over `atoms` (0..=6 atoms concatenated).
fn random_string(rng: &mut Lcg, atoms: &[&str]) -> String {
    let mut out = String::new();
    for _ in 0..rng.index(7) {
        out.push_str(atoms[rng.index(atoms.len())]);
    }
    out
}

/// The string form is byte-identical to a plain JSON string, in both
/// directions, for EVERY string — including escaping-heavy ones.
#[test]
fn string_form_round_trips_byte_identically() {
    for seed in 0..256u64 {
        let mut rng = Lcg::new(seed);
        let text = random_string(&mut rng, &ATOMS);
        let content = ChatContent::text(text.clone());

        // Serializing the content is byte-identical to serializing the
        // bare string (the wire shape is exactly a JSON string).
        let as_content = serde_json::to_string(&content).expect("serialize content");
        let as_string = serde_json::to_string(&text).expect("serialize string");
        assert_eq!(
            as_content, as_string,
            "seed {seed}: wire form must be the plain string"
        );

        // Parse(serialize) reproduces the exact text.
        let reparsed =
            ChatContent::parse(&serde_json::Value::String(text.clone())).expect("parses");
        assert_eq!(reparsed.text.as_deref(), Some(text.as_str()));
        assert!(!reparsed.has_image);
        assert_eq!(reparsed.images, [] as [ChatImageRef; 0]);

        // Via the serde entry point too (the routes' deserialization).
        let via_serde: ChatContent =
            serde_json::from_value(serde_json::Value::String(text.clone()))
                .expect("string form deserializes");
        assert_eq!(via_serde, content);

        // A ChatMessage serializes its content as that exact string.
        let message = ChatMessage {
            role: ChatRole::User,
            content: content.clone(),
            tool_calls: None,
            tool_call_id: None,
        };
        let rendered = serde_json::to_string(&message).expect("serialize message");
        let expected = format!("{{\"role\":\"user\",\"content\":{as_content}}}");
        assert_eq!(rendered, expected, "seed {seed}: message content wire form");
    }
}

/// Serialization NEVER emits the parts array and never echoes image
/// payloads: parsed parts arrays serialize as the flattened string (or
/// null), with no image URL anywhere in the output.
#[test]
fn serialization_is_never_an_array_and_images_never_echo() {
    for seed in 0..256u64 {
        let image_url = format!("data:image/png;base64,seed{seed}");
        let parts = vec![
            serde_json::json!({"type": "text", "text": "before "}),
            serde_json::json!({"type": "image_url", "image_url": {"url": image_url}}),
            serde_json::json!({"type": "text", "text": "after"}),
        ];
        let content: ChatContent =
            serde_json::from_value(serde_json::Value::Array(parts)).expect("parts parse");
        assert!(content.has_image);
        let rendered = serde_json::to_string(&content).expect("serialize");
        assert_eq!(rendered, "\"before after\"", "seed {seed}");
        assert!(
            !rendered.contains(&image_url),
            "image payloads never echo back"
        );
        assert!(!rendered.starts_with('['), "never the parts array");

        // Null content serializes as null.
        let null_content: ChatContent =
            serde_json::from_value(serde_json::Value::Null).expect("null parses");
        assert_eq!(
            serde_json::to_string(&null_content).expect("serialize null"),
            "null"
        );
    }
}

/// An unknown part `type` is rejected BY NAME — the exact documented
/// message, quoting the offending type — for arbitrary type strings.
#[test]
fn unknown_part_type_is_rejected_by_name() {
    for seed in 0..256u64 {
        let mut rng = Lcg::new(seed);
        let unknown = random_string(&mut rng, &ATOMS);
        if unknown == "text" || unknown == "image_url" {
            continue;
        }
        let body = serde_json::json!({"type": unknown, "text": "x"});
        let err = ChatContent::parse(&serde_json::Value::Array(vec![body]))
            .expect_err("unknown type must be rejected");
        assert_eq!(
            err,
            format!(
                "unsupported content part type {unknown:?}: supported types are `text` and `image_url`"
            ),
            "seed {seed}: the rejection must name the offending type"
        );
    }
}

/// Every malformed variant of the parts grammar maps to its named
/// error — never a panic, never a silent accept.
#[test]
#[allow(clippy::too_many_lines)] // the grammar's variants are enumerated flat
fn malformed_variants_map_to_named_errors() {
    let scalar_parts: Vec<serde_json::Value> = vec![
        serde_json::json!("bare string"),
        serde_json::json!(42),
        serde_json::json!(-1),
        serde_json::json!(1.5),
        serde_json::json!(true),
        serde_json::json!(null),
        serde_json::json!([{"type": "text", "text": "nested"}]),
    ];
    for part in &scalar_parts {
        let err = ChatContent::parse(&serde_json::Value::Array(vec![part.clone()]))
            .expect_err("non-object part must be rejected");
        assert!(
            err.contains("content part must be an object with a `type` field"),
            "unexpected error for {part}: {err}"
        );
    }

    // A `type` field that is missing or not a string.
    for type_field in [
        serde_json::json!({"text": "no type"}),
        serde_json::json!({"type": 42, "text": "x"}),
        serde_json::json!({"type": true, "text": "x"}),
        serde_json::json!({"type": null, "text": "x"}),
        serde_json::json!({"type": ["text"], "text": "x"}),
        serde_json::json!({"type": {"t": "text"}, "text": "x"}),
    ] {
        let err = ChatContent::parse(&serde_json::Value::Array(vec![type_field.clone()]))
            .expect_err("missing/non-string type must be rejected");
        assert_eq!(
            err, "content part requires a string `type` field",
            "unexpected error for {type_field}"
        );
    }

    // A `text` part without a string `text` field.
    for text_field in [
        serde_json::json!({"type": "text"}),
        serde_json::json!({"type": "text", "text": 42}),
        serde_json::json!({"type": "text", "text": null}),
        serde_json::json!({"type": "text", "text": ["x"]}),
        serde_json::json!({"type": "text", "text": {"t": "x"}}),
    ] {
        let err = ChatContent::parse(&serde_json::Value::Array(vec![text_field.clone()]))
            .expect_err("text part without string text must be rejected");
        assert_eq!(
            err, "text part requires a string `text` field",
            "unexpected error for {text_field}"
        );
    }

    // An `image_url` part without a string `image_url.url`.
    for image_field in [
        serde_json::json!({"type": "image_url"}),
        serde_json::json!({"type": "image_url", "image_url": null}),
        serde_json::json!({"type": "image_url", "image_url": "data:image/png;base64,x"}),
        serde_json::json!({"type": "image_url", "image_url": {}}),
        serde_json::json!({"type": "image_url", "image_url": {"url": 42}}),
        serde_json::json!({"type": "image_url", "image_url": {"url": null}}),
    ] {
        let err = ChatContent::parse(&serde_json::Value::Array(vec![image_field.clone()]))
            .expect_err("image_url part without url must be rejected");
        assert_eq!(
            err, "image_url part requires a string `image_url.url` field",
            "unexpected error for {image_field}"
        );
    }

    // Content itself is neither string, null, nor array.
    for content in [
        serde_json::json!(42),
        serde_json::json!(true),
        serde_json::json!(1.5),
        serde_json::json!({"type": "text", "text": "x"}),
    ] {
        let err = ChatContent::parse(&content).expect_err("scalar/object content must be rejected");
        assert!(
            err.contains("content must be a string, null, or an array of content parts"),
            "unexpected error for {content}: {err}"
        );
        let via_serde = serde_json::from_value::<ChatContent>(content.clone());
        assert!(via_serde.is_err(), "serde path must reject {content}");
    }

    // Deeply nested arrays are still just non-object parts.
    let nested = serde_json::json!([[{"type": "text", "text": "x"}]]);
    let err = ChatContent::parse(&nested).expect_err("nested array must be rejected");
    assert!(err.contains("content part must be an object"));
}

/// The degenerate forms parse to the documented defaults: `null` and
/// `[]` carry no text and no images (an empty flattening is `None`, not
/// the empty string); missing content (via `ChatMessage`) equals null.
#[test]
fn degenerate_forms_parse_to_defaults() {
    let null_content: ChatContent = serde_json::from_value(serde_json::Value::Null).expect("null");
    assert_eq!(null_content.text, None);
    assert!(!null_content.has_image);
    assert_eq!(null_content.images, [] as [ChatImageRef; 0]);

    let empty: ChatContent =
        serde_json::from_value(serde_json::Value::Array(Vec::new())).expect("empty array");
    assert_eq!(empty.text, None, "an empty flattening is None");
    assert!(!empty.has_image);
    assert_eq!(empty.images, [] as [ChatImageRef; 0]);

    let message: ChatMessage =
        serde_json::from_str("{\"role\":\"assistant\"}").expect("missing content");
    assert_eq!(message.content.text, None);
    assert!(!message.content.has_image);
}

/// Random text/image part sequences: text parts flatten in order with
/// no separator; `has_image` is exactly "at least one image part"; each
/// image ref keeps its URL in request order and its BYTE OFFSET in the
/// flattened text; markers spliced at those offsets land at
/// `offset + i * marker_len` (marker-free alphabet: offsets are exact).
#[test]
fn part_sequences_flatten_in_order_with_exact_offsets() {
    const MARKER: &str = "<__media__>";
    for seed in 0..256u64 {
        let mut rng = Lcg::new(seed);
        let mut parts = Vec::new();
        let mut expected_text = String::new();
        let mut expected_images: Vec<(String, usize)> = Vec::new();
        for _ in 0..=rng.index(8) {
            if rng.index(3) == 0 {
                let url = format!("data:image/png;base64,s{seed}i{}", expected_images.len());
                expected_images.push((url.clone(), expected_text.len()));
                parts.push(serde_json::json!({
                    "type": "image_url",
                    "image_url": {"url": url}
                }));
            } else {
                let text = random_string(&mut rng, &MARKER_FREE_ATOMS);
                expected_text.push_str(&text);
                parts.push(serde_json::json!({"type": "text", "text": text}));
            }
        }

        let content: ChatContent =
            serde_json::from_value(serde_json::Value::Array(parts)).expect("parts parse");
        assert_eq!(content.has_image, !expected_images.is_empty());
        let flattened = content.text.clone().unwrap_or_default();
        if expected_text.is_empty() {
            assert_eq!(content.text, None);
        } else {
            assert_eq!(flattened, expected_text, "seed {seed}: flattening order");
        }
        assert_eq!(content.images.len(), expected_images.len());
        for (image, (url, offset)) in content.images.iter().zip(expected_images.iter()) {
            assert_eq!(&image.url, url);
            assert_eq!(
                image.text_offset, *offset,
                "byte offset of part in flat text"
            );
        }

        // Markers splice exactly at the recorded offsets (inserting in
        // reverse order shifts image i's marker by i marker lengths).
        let spliced = content.text_with_media_markers(MARKER);
        let marker_len = MARKER.len();
        assert_eq!(
            spliced.len(),
            flattened.len() + expected_images.len() * marker_len,
            "seed {seed}: exactly one marker per image"
        );
        for (i, (_, offset)) in expected_images.iter().enumerate() {
            let at = offset + i * marker_len;
            assert_eq!(
                &spliced[at..at + marker_len],
                MARKER,
                "seed {seed}: marker {i} at its part offset"
            );
        }
    }
}

/// Marker-collision robustness: texts CONTAINING the media marker never
/// panic the splice and always add exactly one marker per image to the
/// byte length.
#[test]
fn media_marker_inside_text_never_panics() {
    const MARKER: &str = "<__media__>";
    for seed in 0..128u64 {
        let mut rng = Lcg::new(seed);
        let mut parts = Vec::new();
        let mut flattened_len = 0usize;
        let mut images = 0usize;
        for i in 0..=rng.index(6) {
            if i % 2 == 0 {
                parts.push(serde_json::json!({
                    "type": "image_url",
                    "image_url": {"url": format!("data:x,s{seed}i{i}")}
                }));
                images += 1;
            } else {
                let text = random_string(&mut rng, &ATOMS);
                flattened_len += text.len();
                parts.push(serde_json::json!({"type": "text", "text": text}));
            }
        }
        let content: ChatContent =
            serde_json::from_value(serde_json::Value::Array(parts)).expect("parts parse");
        let spliced = content.text_with_media_markers(MARKER);
        assert_eq!(
            spliced.len(),
            flattened_len + images * MARKER.len(),
            "seed {seed}: splice length is exact even with marker-bearing text"
        );
    }
}
