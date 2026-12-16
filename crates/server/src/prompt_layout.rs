// Dead-code is expected: this shadow harness has no production caller; the allow lives on the module declaration in routes.rs.

//! Pure, caller-declared prompt-layout shadow transform. It never writes a
//! cache, acquires admission, or changes the messages served by a route.

use std::collections::HashSet;
use std::fmt;

use honkbox_api_types::{ChatMessage, ChatRole, ContentPart, ToolCall};
use serde::Serialize;
use sha2::{Digest, Sha256};

pub const TRANSFORM_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trust {
    Policy,
    Untrusted,
    Neutral,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupOrder {
    Fixed,
    Unordered,
}

#[derive(Debug, Clone)]
pub struct LayoutBlock {
    pub index: usize,
    pub trust: Trust,
}

#[derive(Debug, Clone)]
pub struct LayoutGroup {
    pub id: String,
    pub order: GroupOrder,
    pub blocks: Vec<LayoutBlock>,
}

#[derive(Debug, Clone)]
pub struct LayoutPlan {
    pub groups: Vec<LayoutGroup>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShadowError {
    EmptyGroupId,
    DuplicateGroupId,
    EmptyGroup,
    UnknownBlock,
    OverlappingBlock,
    PartitionMismatch,
    GroupNotContiguous,
    TurnBoundary,
    FixedRole,
    ToolDependency,
    PolicyGroup,
    UntrustedGroup,
    Serialization,
}

impl ShadowError {
    pub const fn code(&self) -> &'static str {
        match self {
            Self::EmptyGroupId => "empty_group_id",
            Self::DuplicateGroupId => "duplicate_group_id",
            Self::EmptyGroup => "empty_group",
            Self::UnknownBlock => "unknown_block",
            Self::OverlappingBlock => "overlapping_block",
            Self::PartitionMismatch => "partition_mismatch",
            Self::GroupNotContiguous => "group_not_contiguous",
            Self::TurnBoundary => "turn_boundary",
            Self::FixedRole => "fixed_role",
            Self::ToolDependency => "tool_dependency",
            Self::PolicyGroup => "policy_group",
            Self::UntrustedGroup => "untrusted_group",
            Self::Serialization => "serialization",
        }
    }
}

impl fmt::Display for ShadowError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.code())
    }
}

impl std::error::Error for ShadowError {}

#[derive(Debug, Clone)]
pub struct ShadowOutput {
    pub messages: Vec<ChatMessage>,
    pub original_hash: String,
    pub rendered_hash: String,
    pub transform_version: u32,
}

#[derive(Serialize)]
struct CanonicalBlock<'a> {
    role: &'a ChatRole,
    parts: Option<&'a [ContentPart]>,
    text: Option<&'a str>,
    images: Vec<&'a str>,
    tool_calls: Option<&'a [ToolCall]>,
    tool_call_id: Option<&'a str>,
}

pub(crate) fn canonical_block(message: &ChatMessage) -> Result<Vec<u8>, ShadowError> {
    let block = CanonicalBlock {
        role: &message.role,
        parts: message.content.ordered_parts(),
        text: message.content.text.as_deref(),
        images: message
            .content
            .images
            .iter()
            .map(|image| image.url.as_str())
            .collect(),
        tool_calls: message.tool_calls.as_deref(),
        tool_call_id: message.tool_call_id.as_deref(),
    };
    serde_json::to_vec(&block).map_err(|_| ShadowError::Serialization)
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

fn hash_messages(messages: &[ChatMessage]) -> Result<String, ShadowError> {
    let mut bytes = format!("honkbox-prompt-layout-v{TRANSFORM_VERSION}\0").into_bytes();
    for message in messages {
        let block = canonical_block(message)?;
        bytes.extend_from_slice(&(block.len() as u64).to_be_bytes());
        bytes.extend_from_slice(&block);
    }
    Ok(sha256_hex(&bytes))
}

fn validate(messages: &[ChatMessage], plan: &LayoutPlan) -> Result<(), ShadowError> {
    let mut group_ids = HashSet::new();
    let mut seen = vec![false; messages.len()];
    let mut next = 0;

    for group in &plan.groups {
        if group.id.trim().is_empty() {
            return Err(ShadowError::EmptyGroupId);
        }
        if !group_ids.insert(group.id.as_str()) {
            return Err(ShadowError::DuplicateGroupId);
        }
        if group.blocks.is_empty() {
            return Err(ShadowError::EmptyGroup);
        }

        let mut previous = None;
        for block in &group.blocks {
            if block.index >= messages.len() {
                return Err(ShadowError::UnknownBlock);
            }
            if seen[block.index] {
                return Err(ShadowError::OverlappingBlock);
            }
            if previous.is_some_and(|index| block.index != index + 1) {
                return Err(ShadowError::GroupNotContiguous);
            }
            if block.index != next {
                return Err(ShadowError::PartitionMismatch);
            }
            seen[block.index] = true;
            next += 1;
            previous = Some(block.index);
        }

        if group.order == GroupOrder::Unordered {
            let first_role = &messages[group.blocks[0].index].role;
            if group
                .blocks
                .iter()
                .any(|block| &messages[block.index].role != first_role)
            {
                return Err(ShadowError::TurnBoundary);
            }
            for block in &group.blocks {
                let message = &messages[block.index];
                if message
                    .tool_calls
                    .as_ref()
                    .is_some_and(|calls| !calls.is_empty())
                    || message.tool_call_id.is_some()
                {
                    return Err(ShadowError::ToolDependency);
                }
                if message.role != ChatRole::User {
                    return Err(ShadowError::FixedRole);
                }
                match block.trust {
                    Trust::Policy => return Err(ShadowError::PolicyGroup),
                    Trust::Untrusted => return Err(ShadowError::UntrustedGroup),
                    Trust::Neutral => {}
                }
            }
        }
    }

    if next != messages.len() {
        return Err(ShadowError::PartitionMismatch);
    }
    Ok(())
}

fn rebuild_message(message: &ChatMessage) -> ChatMessage {
    let mut rebuilt = message.clone();
    if let Some(parts) = message.content.ordered_parts() {
        rebuilt.content = honkbox_api_types::ChatContent::from_parts(parts.to_vec());
    }
    rebuilt
}

pub fn shadow_transform(
    messages: &[ChatMessage],
    plan: &LayoutPlan,
) -> Result<ShadowOutput, ShadowError> {
    validate(messages, plan)?;
    let original_hash = hash_messages(messages)?;
    let block_hashes: Vec<_> = messages
        .iter()
        .map(|message| canonical_block(message).map(|bytes| sha256_hex(&bytes)))
        .collect::<Result<_, _>>()?;

    let mut order = Vec::with_capacity(messages.len());
    for group in &plan.groups {
        let mut indices: Vec<_> = group.blocks.iter().map(|block| block.index).collect();
        if group.order == GroupOrder::Unordered {
            indices.sort_by(|left, right| {
                block_hashes[*left]
                    .cmp(&block_hashes[*right])
                    .then_with(|| left.cmp(right))
            });
        }
        order.extend(indices);
    }

    let rendered: Vec<_> = order
        .iter()
        .map(|&index| rebuild_message(&messages[index]))
        .collect();
    let rendered_hash = hash_messages(&rendered)?;
    Ok(ShadowOutput {
        messages: rendered,
        original_hash,
        rendered_hash,
        transform_version: TRANSFORM_VERSION,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::fmt::Write as _;

    use honkbox_api_types::{ChatContent, FunctionCall, ImageUrl, ToolCall, ToolCallType};

    const NEUTRAL: Trust = Trust::Neutral;

    fn user(text: &str) -> ChatMessage {
        ChatMessage {
            role: ChatRole::User,
            content: ChatContent::text(text),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    /// A user turn carrying an image between two text parts.
    fn pictured() -> ChatMessage {
        ChatMessage {
            role: ChatRole::User,
            content: ChatContent::from_parts(vec![
                ContentPart::Text {
                    text: "look".to_owned(),
                },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "data:image/png;base64,a".to_owned(),
                    },
                },
            ]),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    fn group(id: &str, order: GroupOrder, blocks: &[(usize, Trust)]) -> LayoutGroup {
        LayoutGroup {
            id: id.to_owned(),
            order,
            blocks: blocks
                .iter()
                .map(|&(index, trust)| LayoutBlock { index, trust })
                .collect(),
        }
    }

    fn plan(groups: Vec<LayoutGroup>) -> LayoutPlan {
        LayoutPlan { groups }
    }

    /// `ChatMessage` has no `PartialEq`: compare every field, tool calls by
    /// their wire form.
    fn same_messages(left: &[ChatMessage], right: &[ChatMessage]) -> bool {
        left.len() == right.len()
            && left.iter().zip(right).all(|(first, second)| {
                first.role == second.role
                    && first.content == second.content
                    && first.tool_call_id == second.tool_call_id
                    && serde_json::to_value(&first.tool_calls).expect("wire form")
                        == serde_json::to_value(&second.tool_calls).expect("wire form")
            })
    }

    fn block_hash(text: &str) -> String {
        sha256_hex(&canonical_block(&user(text)).expect("canonical block"))
    }

    /// The canonical block as documented — role, ordered parts, flattened
    /// text, image URLs, tool calls, tool-call id — in that field order.
    #[derive(serde::Serialize)]
    struct Canonical<'a> {
        role: &'a ChatRole,
        parts: Option<&'a [ContentPart]>,
        text: Option<&'a str>,
        images: Vec<&'a str>,
        tool_calls: Option<&'a [ToolCall]>,
        tool_call_id: Option<&'a str>,
    }

    /// The documented hash frame, rebuilt here without the module's own
    /// hashing helpers: `honkbox-prompt-layout-v<version>\0`, then per
    /// message the big-endian `u64` length of its canonical JSON block
    /// followed by the block itself.
    fn framed_hash(messages: &[ChatMessage]) -> String {
        let mut frame = format!("honkbox-prompt-layout-v{TRANSFORM_VERSION}\0").into_bytes();
        for message in messages {
            let block = serde_json::to_vec(&Canonical {
                role: &message.role,
                parts: message.content.ordered_parts(),
                text: message.content.text.as_deref(),
                images: message
                    .content
                    .images
                    .iter()
                    .map(|image| image.url.as_str())
                    .collect(),
                tool_calls: message.tool_calls.as_deref(),
                tool_call_id: message.tool_call_id.as_deref(),
            })
            .expect("canonical block");
            frame.extend_from_slice(
                &u64::try_from(block.len())
                    .expect("length fits")
                    .to_be_bytes(),
            );
            frame.extend_from_slice(&block);
        }
        let digest = Sha256::digest(&frame);
        let mut hex = String::with_capacity(2 * digest.len());
        for byte in digest {
            let _ = write!(hex, "{byte:02x}");
        }
        hex
    }

    /// The diagnostic codes are the wire contract of the shadow route: every
    /// variant has a stable `snake_case` name, and `Display` is exactly that
    /// name — as a boxed error too.
    #[test]
    fn every_shadow_error_displays_its_stable_code() {
        let cases = [
            (ShadowError::EmptyGroupId, "empty_group_id"),
            (ShadowError::DuplicateGroupId, "duplicate_group_id"),
            (ShadowError::EmptyGroup, "empty_group"),
            (ShadowError::UnknownBlock, "unknown_block"),
            (ShadowError::OverlappingBlock, "overlapping_block"),
            (ShadowError::PartitionMismatch, "partition_mismatch"),
            (ShadowError::GroupNotContiguous, "group_not_contiguous"),
            (ShadowError::TurnBoundary, "turn_boundary"),
            (ShadowError::FixedRole, "fixed_role"),
            (ShadowError::ToolDependency, "tool_dependency"),
            (ShadowError::PolicyGroup, "policy_group"),
            (ShadowError::UntrustedGroup, "untrusted_group"),
            (ShadowError::Serialization, "serialization"),
        ];
        for (error, code) in cases {
            assert_eq!(error.code(), code);
            assert_eq!(error.to_string(), code);
        }
        let boxed: Box<dyn std::error::Error> = Box::new(ShadowError::TurnBoundary);
        assert_eq!(boxed.to_string(), "turn_boundary");
    }

    /// Plan faults are each named: an id that is blank once trimmed, blocks
    /// named past the end of the conversation, a plan that starts past
    /// message 0, and messages no group covers.
    #[test]
    fn plan_faults_are_named_before_any_message_is_read() {
        let one = plan(vec![group("g", GroupOrder::Fixed, &[(0, NEUTRAL)])]);
        let cases = [
            (
                vec![user("a")],
                plan(vec![group("  ", GroupOrder::Fixed, &[(0, NEUTRAL)])]),
                ShadowError::EmptyGroupId,
            ),
            (vec![], one.clone(), ShadowError::UnknownBlock),
            (
                vec![user("a"), user("b")],
                plan(vec![group("g", GroupOrder::Fixed, &[(1, NEUTRAL)])]),
                ShadowError::PartitionMismatch,
            ),
            (
                vec![user("a"), user("b")],
                one,
                ShadowError::PartitionMismatch,
            ),
        ];
        for (messages, layout, expected) in cases {
            let actual = shadow_transform(&messages, &layout).unwrap_err();
            assert_eq!(actual, expected);
        }
        // Only a blank id is refused; an id with inner spaces is a name.
        let named = plan(vec![group(
            "policy block",
            GroupOrder::Fixed,
            &[(0, NEUTRAL)],
        )]);
        let messages = [user("a")];
        assert!(shadow_transform(&messages, &named).is_ok());
    }

    /// Fixed groups are passthrough: trust labels are not constrained there
    /// (only unordered groups carry the trust rules) and every role is
    /// allowed; a plan that mirrors the input renders it unchanged, under
    /// one hash, and stamps the current transform version.
    #[test]
    fn fixed_groups_keep_order_and_roles_and_ignore_trust() {
        let mut system = user("sys");
        system.role = ChatRole::System;
        let mut assistant = user("reply");
        assistant.role = ChatRole::Assistant;
        assistant.tool_calls = Some(vec![ToolCall {
            id: "call-1".to_owned(),
            call_type: ToolCallType::Function,
            function: FunctionCall {
                name: "lookup".to_owned(),
                arguments: "{}".to_owned(),
            },
        }]);
        let messages = [system, user("ask"), assistant];
        let layout = plan(vec![
            group("system", GroupOrder::Fixed, &[(0, Trust::Policy)]),
            group(
                "turn",
                GroupOrder::Fixed,
                &[(1, Trust::Untrusted), (2, Trust::Policy)],
            ),
        ]);
        let output = shadow_transform(&messages, &layout).expect("fixed plan accepted");
        assert!(same_messages(&output.messages, &messages));
        assert_eq!(output.original_hash, output.rendered_hash);
        assert_eq!(output.transform_version, TRANSFORM_VERSION);
    }

    /// Groups render in plan order and fixed groups keep their declared
    /// block order, while an unordered group sorts its blocks by canonical
    /// hash: swapping two retrieval messages changes the original hash but
    /// renders the very same prompt.
    #[test]
    fn unordered_groups_render_the_same_whatever_the_input_order() {
        let layout = plan(vec![
            group("lead", GroupOrder::Fixed, &[(0, NEUTRAL)]),
            group(
                "retrieval",
                GroupOrder::Unordered,
                &[(1, NEUTRAL), (2, NEUTRAL)],
            ),
            group("tail", GroupOrder::Fixed, &[(3, NEUTRAL)]),
        ]);
        let forward_input = [user("z"), user("a"), user("m"), user("k")];
        let swapped_input = [user("z"), user("m"), user("a"), user("k")];
        let forward = shadow_transform(&forward_input, &layout).expect("plan accepted");
        let swapped = shadow_transform(&swapped_input, &layout).expect("plan accepted");
        assert_ne!(forward.original_hash, swapped.original_hash);
        assert_eq!(forward.rendered_hash, swapped.rendered_hash);
        assert!(same_messages(&forward.messages, &swapped.messages));

        let (low, high) = if block_hash("a") < block_hash("m") {
            ("a", "m")
        } else {
            ("m", "a")
        };
        let texts: Vec<&str> = forward
            .messages
            .iter()
            .map(|message| message.content.text.as_deref().expect("text"))
            .collect();
        assert_eq!(texts, ["z", low, high, "k"]);
    }

    /// Both hashes are SHA-256 over the documented frame of canonical
    /// blocks — re-derived here independently of the module's hashing
    /// helpers — for the input as for the rendered output.
    #[test]
    fn hashes_frame_tagged_length_prefixed_canonical_blocks() {
        let messages = [user("hello"), pictured()];
        let layout = plan(vec![
            group("one", GroupOrder::Fixed, &[(0, NEUTRAL)]),
            group("two", GroupOrder::Unordered, &[(1, NEUTRAL)]),
        ]);
        let output = shadow_transform(&messages, &layout).expect("plan accepted");
        assert_eq!(output.original_hash, framed_hash(&messages));
        assert_eq!(output.rendered_hash, framed_hash(&output.messages));
        assert_eq!(output.original_hash.len(), 64);
    }

    /// The digest helper is plain lowercase SHA-256 (FIPS 180-2 vectors).
    #[test]
    fn sha256_hex_matches_the_known_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    /// The transform only reorders: every rendered message is its original
    /// rebuilt losslessly — text, image references with their offsets, and
    /// absent (`null`) content all survive.
    #[test]
    fn rendered_messages_are_lossless_rebuilds_of_the_originals() {
        let null_content = ChatMessage {
            role: ChatRole::User,
            content: ChatContent::default(),
            tool_calls: None,
            tool_call_id: None,
        };
        let originals = [pictured(), null_content, user("plain")];
        let layout = plan(vec![group(
            "all",
            GroupOrder::Unordered,
            &[(0, NEUTRAL), (1, NEUTRAL), (2, NEUTRAL)],
        )]);
        let output = shadow_transform(&originals, &layout).expect("plan accepted");
        assert_eq!(output.messages.len(), originals.len());
        for rendered in &output.messages {
            let mut found = originals.iter().filter(|original| {
                same_messages(
                    std::slice::from_ref(*original),
                    std::slice::from_ref(rendered),
                )
            });
            assert!(found.next().is_some(), "no original for {rendered:?}");
            assert!(
                found.next().is_none(),
                "ambiguous original for {rendered:?}"
            );
        }
        assert!(
            output
                .messages
                .iter()
                .any(|message| message.content.has_image)
        );
        assert!(
            output
                .messages
                .iter()
                .any(|message| message.content.ordered_parts().is_none())
        );
    }
}
