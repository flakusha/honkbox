//! Ordered chat-content preservation and stable serialization contracts.

use honkbox_api_types::{ChatContent, ChatMessage, ContentPart, ImageUrl};

fn message(json: &str) -> ChatMessage {
    serde_json::from_str(json).expect("chat message")
}

#[test]
fn ordered_parts_survive_deserialization_without_changing_wire_shape() {
    let message = message(
        r#"{"role":"user","content":[
            {"type":"text","text":"before "},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,secret"}},
            {"type":"text","text":"after"},
            {"type":"text","text":" after"}
        ]}"#,
    );
    let parts = message.content.ordered_parts().expect("ordered parts");
    assert_eq!(parts.len(), 4);
    assert_eq!(message.content.text.as_deref(), Some("before after after"));
    assert_eq!(message.content.images.len(), 1);
    assert_eq!(
        message.content.images[0].url,
        "data:image/png;base64,secret"
    );
    assert_eq!(message.content.images[0].text_offset, "before ".len());
    assert_eq!(
        message.content.text_with_media_markers("<__media__>"),
        "before <__media__>after after"
    );
    assert_eq!(
        serde_json::to_string(&message.content).unwrap(),
        r#""before after after""#
    );
    assert!(
        !serde_json::to_string(&message.content)
            .unwrap()
            .contains("secret")
    );
}

#[test]
fn string_null_missing_empty_and_duplicate_forms_remain_distinct() {
    let string = message(r#"{"role":"user","content":"plain"}"#);
    assert_eq!(string.content.ordered_parts().unwrap().len(), 1);
    assert_eq!(
        serde_json::to_string(&string.content).unwrap(),
        r#""plain""#
    );

    let null = message(r#"{"role":"assistant","content":null}"#);
    assert!(null.content.ordered_parts().is_none());
    assert_eq!(serde_json::to_string(&null.content).unwrap(), "null");

    let missing = message(r#"{"role":"assistant"}"#);
    assert!(missing.content.ordered_parts().is_none());
    assert_eq!(serde_json::to_string(&missing.content).unwrap(), "null");

    let empty = message(r#"{"role":"user","content":[]}"#);
    assert_eq!(empty.content.ordered_parts().unwrap().len(), 0);
    assert_eq!(empty.content.text, None);
    assert_eq!(serde_json::to_string(&empty.content).unwrap(), "null");

    let duplicates = message(
        r#"{"role":"user","content":[
            {"type":"text","text":"same"},
            {"type":"text","text":"same"}
        ]}"#,
    );
    assert_eq!(duplicates.content.ordered_parts().unwrap().len(), 2);
    assert_eq!(duplicates.content.text.as_deref(), Some("samesame"));
}

#[test]
fn image_only_parts_keep_order_offsets_and_marker_count() {
    let message = message(
        r#"{"role":"user","content":[
            {"type":"image_url","image_url":{"url":"data:image/png;base64,a"}},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,b"}}
        ]}"#,
    );
    assert!(message.content.has_image);
    assert_eq!(message.content.text, None);
    assert_eq!(message.content.images.len(), 2);
    assert_eq!(message.content.images[0].url, "data:image/png;base64,a");
    assert_eq!(message.content.images[1].url, "data:image/png;base64,b");
    assert_eq!(message.content.images[0].text_offset, 0);
    assert_eq!(message.content.images[1].text_offset, 0);
    assert_eq!(message.content.text_with_media_markers("M"), "MM");
    assert_eq!(serde_json::to_string(&message.content).unwrap(), "null");
}

#[test]
fn rebuilding_from_parts_recomputes_flattened_text_and_offsets() {
    let parts = vec![
        ContentPart::Text {
            text: "α".to_owned(),
        },
        ContentPart::ImageUrl {
            image_url: ImageUrl {
                url: "a".to_owned(),
            },
        },
        ContentPart::Text {
            text: "β".to_owned(),
        },
        ContentPart::ImageUrl {
            image_url: ImageUrl {
                url: "b".to_owned(),
            },
        },
    ];
    let content = ChatContent::from_parts(parts.clone());
    assert_eq!(content.text.as_deref(), Some("αβ"));
    assert_eq!(content.images[0].text_offset, "α".len());
    assert_eq!(content.images[1].text_offset, "αβ".len());
    assert_eq!(content.ordered_parts().unwrap(), parts.as_slice());
    assert_eq!(content.text_with_media_markers("|"), "α|β|");
}
