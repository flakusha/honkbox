use super::*;

#[test]
fn string_null_and_missing_round_trip_as_plain_text() {
    let message: ChatMessage =
        serde_json::from_str(r#"{"role":"user","content":"hi"}"#).expect("string form");
    assert_eq!(message.content.text.as_deref(), Some("hi"));
    assert!(!message.content.has_image);
    // Serialized form is the plain string again.
    assert_eq!(serde_json::to_string(&message.content).unwrap(), r#""hi""#);

    let message: ChatMessage =
        serde_json::from_str(r#"{"role":"assistant","content":null,"tool_calls":[]}"#)
            .expect("null form");
    assert_eq!(message.content.text, None);
    assert_eq!(serde_json::to_string(&message.content).unwrap(), "null");

    // Missing content deserializes as null (assistant tool-call shape).
    let message: ChatMessage =
        serde_json::from_str(r#"{"role":"assistant"}"#).expect("missing content");
    assert_eq!(message.content.text, None);
}

#[test]
fn parts_array_flattens_text_and_flags_images() {
    let message: ChatMessage = serde_json::from_str(
        r#"{"role":"user","content":[
            {"type":"text","text":"What is in "},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,x"}},
            {"type":"text","text":"this image?"}
        ]}"#,
    )
    .expect("parts form");
    assert_eq!(
        message.content.text.as_deref(),
        Some("What is in this image?")
    );
    assert!(message.content.has_image);
    // Serialization stays the flattened string: the response wire shape
    // is unchanged, and the image payloads never echo back.
    assert_eq!(
        serde_json::to_string(&message.content).unwrap(),
        "\"What is in this image?\""
    );
    // The image ref records the offset its part occupied in the
    // flattened text (vision chat splice point).
    assert_eq!(message.content.images.len(), 1);
    assert_eq!(message.content.images[0].url, "data:image/png;base64,x");
    assert_eq!(message.content.images[0].text_offset, "What is in ".len());
}

#[test]
fn ordered_parts_preserve_sequence_and_empty_text_boundaries() {
    let message: ChatMessage = serde_json::from_str(
        r#"{"role":"user","content":[
            {"type":"text","text":""},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,x"}},
            {"type":"text","text":"tail"},
            {"type":"text","text":""}
        ]}"#,
    )
    .expect("parts form");
    let parts = message.content.ordered_parts().expect("ordered parts");
    assert_eq!(parts.len(), 4);
    assert_eq!(
        serde_json::to_value(parts).unwrap(),
        serde_json::json!([
            {"type":"text","text":""},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,x"}},
            {"type":"text","text":"tail"},
            {"type":"text","text":""}
        ])
    );
    assert_eq!(message.content.text.as_deref(), Some("tail"));
    assert_eq!(message.content.images[0].text_offset, 0);

    let null: ChatMessage = serde_json::from_str(r#"{"role":"assistant","content":null}"#).unwrap();
    assert!(null.content.ordered_parts().is_none());
    let text = ChatContent::text("plain");
    assert_eq!(text.ordered_parts().unwrap().len(), 1);
}

#[test]
fn media_markers_splice_at_part_offsets() {
    let content = ChatContent {
        text: Some("What is in this image?".to_owned()),
        has_image: true,
        images: vec![ChatImageRef {
            url: "data:image/png;base64,x".to_owned(),
            text_offset: "What is in ".len(),
        }],
        parts: Some(vec![
            ContentPart::Text {
                text: "What is in ".to_owned(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "data:image/png;base64,x".to_owned(),
                },
            },
            ContentPart::Text {
                text: "this image?".to_owned(),
            },
        ]),
    };
    assert_eq!(
        content.text_with_media_markers("<__media__>"),
        "What is in <__media__>this image?"
    );
    // Image-only message (no text): one marker per image.
    let images_only = ChatContent {
        text: None,
        has_image: true,
        images: vec![
            ChatImageRef {
                url: "a".to_owned(),
                text_offset: 0,
            },
            ChatImageRef {
                url: "b".to_owned(),
                text_offset: 0,
            },
        ],
        parts: Some(vec![
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "a".to_owned(),
                },
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "b".to_owned(),
                },
            },
        ]),
    };
    assert_eq!(images_only.text_with_media_markers("M"), "MM");
    // Multiple images keep each marker at its own part's offset
    // (parts ["A", img, " ", img, "B"] → offsets 1 and 2).
    let two = ChatContent {
        text: Some("A B".to_owned()),
        has_image: true,
        images: vec![
            ChatImageRef {
                url: "a".to_owned(),
                text_offset: 1,
            },
            ChatImageRef {
                url: "b".to_owned(),
                text_offset: 2,
            },
        ],
        parts: Some(vec![
            ContentPart::Text {
                text: "A".to_owned(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "a".to_owned(),
                },
            },
            ContentPart::Text {
                text: " ".to_owned(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "b".to_owned(),
                },
            },
            ContentPart::Text {
                text: "B".to_owned(),
            },
        ]),
    };
    assert_eq!(two.text_with_media_markers("-"), "A- -B");
    // Text shape without images is untouched.
    assert_eq!(
        ChatContent::text("plain").text_with_media_markers("M"),
        "plain"
    );
}

#[test]
fn missing_image_url_field_is_a_named_error() {
    let error =
        serde_json::from_str::<ChatMessage>(r#"{"role":"user","content":[{"type":"image_url"}]}"#)
            .expect_err("image_url without url");
    assert!(
        error
            .to_string()
            .contains("image_url part requires a string `image_url.url` field"),
        "{error}"
    );
}

#[test]
fn unknown_part_type_names_the_type() {
    let error = serde_json::from_str::<ChatMessage>(
        r#"{"role":"user","content":[{"type":"input_audio"}]}"#,
    )
    .expect_err("unknown type");
    assert!(error.to_string().contains("input_audio"), "{error}");
    assert!(error.to_string().contains("supported types"), "{error}");
}

#[test]
fn malformed_parts_are_rejected_with_named_causes() {
    // Non-object part.
    let error = serde_json::from_str::<ChatMessage>(r#"{"role":"user","content":["plain"]}"#)
        .expect_err("non-object part");
    assert!(error.to_string().contains("`type`"), "{error}");
    // Missing type.
    let error = serde_json::from_str::<ChatMessage>(r#"{"role":"user","content":[{"text":"x"}]}"#)
        .expect_err("missing type");
    assert!(error.to_string().contains("string `type` field"), "{error}");
    // Text part without text.
    let error =
        serde_json::from_str::<ChatMessage>(r#"{"role":"user","content":[{"type":"text"}]}"#)
            .expect_err("text part without text");
    assert!(error.to_string().contains("string `text` field"), "{error}");
    // Scalar content.
    let error = serde_json::from_str::<ChatMessage>(r#"{"role":"user","content":42}"#)
        .expect_err("scalar content");
    assert!(
        error.to_string().contains("string, null, or an array"),
        "{error}"
    );
}
