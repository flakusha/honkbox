//! Pure prompt-layout shadow transform and validation contracts.

#[path = "../src/prompt_layout.rs"]
mod prompt_layout;

use std::collections::HashSet;

use honkbox_api_types::{
    ChatMessage, ChatRole, ContentPart, FunctionCall, ImageUrl, ToolCall, ToolCallType,
};
use prompt_layout::{GroupOrder, LayoutBlock, LayoutGroup, LayoutPlan, ShadowError, Trust};
use sha2::{Digest, Sha256};

fn user(text: &str) -> ChatMessage {
    ChatMessage {
        role: ChatRole::User,
        content: honkbox_api_types::ChatContent::text(text),
        tool_calls: None,
        tool_call_id: None,
    }
}

fn group(id: &str, order: GroupOrder, blocks: Vec<(usize, Trust)>) -> LayoutGroup {
    LayoutGroup {
        id: id.to_owned(),
        order,
        blocks: blocks
            .into_iter()
            .map(|(index, trust)| LayoutBlock { index, trust })
            .collect(),
    }
}

fn plan(groups: Vec<LayoutGroup>) -> LayoutPlan {
    LayoutPlan { groups }
}

fn neutral(indices: &[usize]) -> Vec<(usize, Trust)> {
    indices
        .iter()
        .copied()
        .map(|index| (index, Trust::Neutral))
        .collect()
}

fn canonical_hash(message: &ChatMessage) -> String {
    let value = serde_json::json!({
        "role": &message.role,
        "parts": message.content.ordered_parts(),
        "text": &message.content.text,
        "images": message.content.images.iter().map(|image| &image.url).collect::<Vec<_>>(),
        "tool_calls": &message.tool_calls,
        "tool_call_id": &message.tool_call_id,
    });
    let bytes = serde_json::to_vec(&value).unwrap();
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

#[test]
fn unordered_blocks_sort_by_canonical_hash_with_deterministic_ties() {
    let messages = vec![user("z"), user("a"), user("m"), user("a")];
    let layout = plan(vec![group(
        "retrieval",
        GroupOrder::Unordered,
        neutral(&[0, 1, 2, 3]),
    )]);
    let first = prompt_layout::shadow_transform(&messages, &layout).unwrap();
    let second = prompt_layout::shadow_transform(&messages, &layout).unwrap();

    let mut expected: Vec<_> = messages.iter().enumerate().collect();
    expected.sort_by(|(left_index, left), (right_index, right)| {
        canonical_hash(left)
            .cmp(&canonical_hash(right))
            .then_with(|| left_index.cmp(right_index))
    });
    let expected_text: Vec<_> = expected
        .iter()
        .map(|(_, message)| message.content.text.clone())
        .collect();
    let actual_text: Vec<_> = first
        .messages
        .iter()
        .map(|message| message.content.text.clone())
        .collect();
    assert_eq!(actual_text, expected_text);
    assert_eq!(first.original_hash, second.original_hash);
    assert_eq!(first.rendered_hash, second.rendered_hash);
    assert_eq!(first.transform_version, 1);
    assert_ne!(first.original_hash, first.rendered_hash);

    let duplicates = vec![user("same"), user("same")];
    let duplicate_layout = plan(vec![group(
        "duplicates",
        GroupOrder::Unordered,
        neutral(&[0, 1]),
    )]);
    let output = prompt_layout::shadow_transform(&duplicates, &duplicate_layout).unwrap();
    assert_eq!(output.original_hash, output.rendered_hash);
}

#[test]
fn invalid_partitions_return_named_errors_without_mutating_input() {
    let messages = vec![user("a"), user("b"), user("c")];
    let before = serde_json::to_value(&messages).unwrap();
    let cases = vec![
        (
            plan(vec![group(
                "unknown",
                GroupOrder::Fixed,
                vec![(3, Trust::Neutral)],
            )]),
            ShadowError::UnknownBlock,
        ),
        (
            plan(vec![
                group("first", GroupOrder::Fixed, vec![(0, Trust::Neutral)]),
                group("overlap", GroupOrder::Fixed, vec![(0, Trust::Neutral)]),
            ]),
            ShadowError::OverlappingBlock,
        ),
        (
            plan(vec![
                group("first", GroupOrder::Fixed, vec![(0, Trust::Neutral)]),
                group("gap", GroupOrder::Fixed, vec![(2, Trust::Neutral)]),
            ]),
            ShadowError::PartitionMismatch,
        ),
        (
            plan(vec![group(
                "split",
                GroupOrder::Fixed,
                vec![(0, Trust::Neutral), (2, Trust::Neutral)],
            )]),
            ShadowError::GroupNotContiguous,
        ),
        (
            plan(vec![
                group("same", GroupOrder::Fixed, vec![(0, Trust::Neutral)]),
                group("same", GroupOrder::Fixed, vec![(1, Trust::Neutral)]),
            ]),
            ShadowError::DuplicateGroupId,
        ),
        (
            plan(vec![group("empty", GroupOrder::Fixed, vec![])]),
            ShadowError::EmptyGroup,
        ),
    ];
    for (layout, expected) in cases {
        let error = prompt_layout::shadow_transform(&messages, &layout).unwrap_err();
        assert_eq!(error, expected);
        assert!(!error.code().is_empty());
        assert_eq!(serde_json::to_value(&messages).unwrap(), before);
    }
}

#[test]
fn policy_untrusted_tool_and_turn_boundaries_are_rejected() {
    let mut assistant = user("assistant");
    assistant.role = ChatRole::Assistant;
    let mut system = user("system");
    system.role = ChatRole::System;
    let mut tool_result = user("tool");
    tool_result.role = ChatRole::Tool;
    tool_result.tool_call_id = Some("call-1".to_owned());
    let mut tool_call = user("call");
    tool_call.tool_calls = Some(vec![ToolCall {
        id: "call-1".to_owned(),
        call_type: ToolCallType::Function,
        function: FunctionCall {
            name: "lookup".to_owned(),
            arguments: "{}".to_owned(),
        },
    }]);

    let cases = vec![
        (
            vec![user("policy")],
            vec![(0, Trust::Policy)],
            ShadowError::PolicyGroup,
        ),
        (
            vec![user("untrusted")],
            vec![(0, Trust::Untrusted)],
            ShadowError::UntrustedGroup,
        ),
        (
            vec![system],
            vec![(0, Trust::Neutral)],
            ShadowError::FixedRole,
        ),
        (
            vec![tool_result],
            vec![(0, Trust::Neutral)],
            ShadowError::ToolDependency,
        ),
        (
            vec![tool_call],
            vec![(0, Trust::Neutral)],
            ShadowError::ToolDependency,
        ),
        (
            vec![user("one"), assistant],
            neutral(&[0, 1]),
            ShadowError::TurnBoundary,
        ),
    ];
    for (messages, blocks, expected) in cases {
        let layout = plan(vec![group("guarded", GroupOrder::Unordered, blocks)]);
        assert_eq!(
            prompt_layout::shadow_transform(&messages, &layout).unwrap_err(),
            expected
        );
    }
}

#[test]
fn images_move_with_whole_blocks_and_keep_rebuilt_offsets() {
    let with_image = |prefix: &str, url: &str, suffix: &str| ChatMessage {
        role: ChatRole::User,
        content: honkbox_api_types::ChatContent::from_parts(vec![
            ContentPart::Text {
                text: prefix.to_owned(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: url.to_owned(),
                },
            },
            ContentPart::Text {
                text: suffix.to_owned(),
            },
        ]),
        tool_calls: None,
        tool_call_id: None,
    };
    let messages = vec![
        with_image("lead", "data:image/png;base64,a", "tail"),
        with_image("", "data:image/png;base64,b", ""),
    ];
    let layout = plan(vec![group(
        "images",
        GroupOrder::Unordered,
        neutral(&[0, 1]),
    )]);
    let output = prompt_layout::shadow_transform(&messages, &layout).unwrap();
    let urls: HashSet<_> = output
        .messages
        .iter()
        .map(|message| message.content.images[0].url.as_str())
        .collect();
    assert_eq!(
        urls,
        HashSet::from(["data:image/png;base64,a", "data:image/png;base64,b"])
    );
    for message in &output.messages {
        let original = messages
            .iter()
            .find(|candidate| candidate.content.images[0].url == message.content.images[0].url)
            .unwrap();
        assert_eq!(
            message.content.images[0].text_offset,
            original.content.images[0].text_offset
        );
        assert_eq!(message.content.text, original.content.text);
    }
}

#[test]
fn canonical_identity_includes_full_image_urls() {
    let image_message = |url: &str| ChatMessage {
        role: ChatRole::User,
        content: honkbox_api_types::ChatContent::from_parts(vec![ContentPart::ImageUrl {
            image_url: ImageUrl {
                url: url.to_owned(),
            },
        }]),
        tool_calls: None,
        tool_call_id: None,
    };
    let layout = plan(vec![
        group("first", GroupOrder::Fixed, vec![(0, Trust::Neutral)]),
        group("second", GroupOrder::Fixed, vec![(1, Trust::Neutral)]),
    ]);
    let first = prompt_layout::shadow_transform(&[image_message("a"), image_message("b")], &layout)
        .unwrap();
    let second =
        prompt_layout::shadow_transform(&[image_message("a"), image_message("c")], &layout)
            .unwrap();
    assert_ne!(first.original_hash, second.original_hash);
    assert_ne!(first.rendered_hash, second.rendered_hash);
}
