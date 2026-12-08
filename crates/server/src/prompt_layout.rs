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
