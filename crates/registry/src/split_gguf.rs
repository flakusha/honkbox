//! Split-GGUF grouping (`*-00001-of-000NN.gguf`) and `gguf-merge` delegation
//! (`TASK-split-gguf-group-merge`).
//!
//! Follows the llama.cpp `gguf-split` naming convention (`<stem>-NNNNN-of-MMMMM.gguf`).
//! Complete sets (`1..=total`, `total >= 2`) group into one [`GroupedModelEntry`] with
//! ordered per-part [`SplitGgufComponent`] entries. Incomplete sets or lone parts stay
//! normal ungrouped single entries without data loss.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::FoundModel;

/// Errors from split-GGUF parsing or `gguf-merge` delegation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SplitGgufError {
    /// Non-llama.cpp split naming convention (e.g. `.part1of3`).
    UnsupportedConvention(String),
    /// Merge was invoked on a path that is not part 1 (`-00001-of-NNNNN.gguf`).
    NotFirstPart(String),
    /// Delegated `llama-gguf-split --merge` process failed to spawn or exited non-zero.
    MergeFailed(String),
}

impl fmt::Display for SplitGgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedConvention(name) => write!(
                f,
                "unsupported split-GGUF convention `{name}`; expected llama.cpp `-00001-of-000NN.gguf`"
            ),
            Self::NotFirstPart(name) => write!(
                f,
                "gguf-merge requires the first split part (`-00001-of-000NN.gguf`), got `{name}`"
            ),
            Self::MergeFailed(msg) => write!(f, "gguf-merge failed: {msg}"),
        }
    }
}

impl std::error::Error for SplitGgufError {}

/// Parsed llama.cpp split-GGUF filename components.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitGgufPart {
    pub stem: String,
    pub index: u32,
    pub total: u32,
}

/// One part component belonging to a grouped split-GGUF entry.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct SplitGgufComponent {
    pub path: PathBuf,
    pub slug: String,
    pub bytes: u64,
    pub part_index: u32,
    pub part_total: u32,
}

/// A catalog entry after split-GGUF grouping.
///
/// Ungrouped entries have `components.is_empty()`. Grouped entries have
/// `primary` pointing to part 1 (with `primary.bytes` equal to the sum of all
/// part sizes) and `components` listing every part in `1..=total` order.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GroupedModelEntry {
    pub primary: FoundModel,
    pub components: Vec<SplitGgufComponent>,
}

/// Parse a filename for the llama.cpp split-GGUF convention `<stem>-NNNNN-of-MMMMM.gguf`.
///
/// # Errors
/// Returns [`SplitGgufError::UnsupportedConvention`] if the filename uses an
/// unsupported `.partNofM` split convention.
pub fn parse_split_gguf_filename(file_name: &str) -> Result<Option<SplitGgufPart>, SplitGgufError> {
    let Some(base) = file_name.strip_suffix(".gguf") else {
        return Ok(None);
    };
    if let Some(pos) = base.rfind(".part") {
        let tail = &base[pos + 5..];
        if let Some((left, right)) = tail.split_once("of")
            && !left.is_empty()
            && !right.is_empty()
            && left.chars().all(|c| c.is_ascii_digit())
            && right.chars().all(|c| c.is_ascii_digit())
        {
            return Err(SplitGgufError::UnsupportedConvention(file_name.to_owned()));
        }
    }
    // Expect `-NNNNN-of-MMMMM` (15 ASCII bytes at end of `base`).
    if base.len() <= 15 {
        return Ok(None);
    }
    let suffix_start = base.len() - 15;
    if !base.is_char_boundary(suffix_start) {
        return Ok(None);
    }
    let suffix = &base[suffix_start..];
    let bytes = suffix.as_bytes();
    if bytes[0] != b'-' || &bytes[6..10] != b"-of-" {
        return Ok(None);
    }
    let idx_str = &suffix[1..6];
    let tot_str = &suffix[10..15];
    if !idx_str.chars().all(|c| c.is_ascii_digit()) || !tot_str.chars().all(|c| c.is_ascii_digit())
    {
        return Ok(None);
    }
    let Ok(index) = idx_str.parse::<u32>() else {
        return Ok(None);
    };
    let Ok(total) = tot_str.parse::<u32>() else {
        return Ok(None);
    };
    if total < 2 || index == 0 || index > total {
        return Ok(None);
    }
    Ok(Some(SplitGgufPart {
        stem: base[..suffix_start].to_owned(),
        index,
        total,
    }))
}

/// Group complete llama.cpp split-GGUF sets into one entry with per-part components.
///
/// Incomplete sets or lone parts stay ungrouped single entries without data loss.
#[must_use]
pub fn group_split_gguf(models: Vec<FoundModel>) -> Vec<GroupedModelEntry> {
    type GroupKey = (PathBuf, String, u32);

    let mut out = Vec::new();
    let mut buckets: BTreeMap<GroupKey, Vec<(u32, FoundModel)>> = BTreeMap::new();

    for model in models {
        let file_name = model
            .path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        if let Ok(Some(part)) = parse_split_gguf_filename(file_name) {
            let parent = model
                .path
                .parent()
                .map_or_else(PathBuf::new, Path::to_path_buf);
            buckets
                .entry((parent, part.stem, part.total))
                .or_default()
                .push((part.index, model));
        } else {
            out.push(GroupedModelEntry {
                primary: model,
                components: Vec::new(),
            });
        }
    }

    for ((_parent, _stem, total), mut parts) in buckets {
        parts.sort_by_key(|(idx, _)| *idx);
        let complete = parts.len() == usize::try_from(total).unwrap_or(usize::MAX)
            && parts
                .iter()
                .enumerate()
                .all(|(pos, (idx, _))| usize::try_from(*idx).ok() == Some(pos + 1));
        if complete {
            let total_bytes: u64 = parts.iter().map(|(_, m)| m.bytes).sum();
            let components: Vec<SplitGgufComponent> = parts
                .iter()
                .map(|(idx, m)| SplitGgufComponent {
                    path: m.path.clone(),
                    slug: m.slug.clone(),
                    bytes: m.bytes,
                    part_index: *idx,
                    part_total: total,
                })
                .collect();
            let mut primary = parts
                .into_iter()
                .next()
                .expect("complete group is non-empty")
                .1;
            primary.bytes = total_bytes;
            out.push(GroupedModelEntry {
                primary,
                components,
            });
        } else {
            for (_, model) in parts {
                out.push(GroupedModelEntry {
                    primary: model,
                    components: Vec::new(),
                });
            }
        }
    }

    out
}

/// Compute the merged `<stem>.gguf` output path beside `first_part`.
///
/// # Errors
/// Returns [`SplitGgufError::NotFirstPart`] if `first_part` is not part `00001`.
pub fn merge_output_path(first_part: &Path) -> Result<PathBuf, SplitGgufError> {
    let file_name = first_part
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    let part = parse_split_gguf_filename(file_name)?;
    match part {
        Some(p) if p.index == 1 => {
            let parent = first_part.parent().unwrap_or_else(|| Path::new("."));
            Ok(parent.join(format!("{}.gguf", p.stem)))
        }
        _ => Err(SplitGgufError::NotFirstPart(file_name.to_owned())),
    }
}

/// Delegate `gguf-merge` to the vendored `llama-gguf-split --merge` binary,
/// passing stdout/stderr through and writing the merged file beside `first_part`.
///
/// # Errors
/// Returns [`SplitGgufError`] if `first_part` is invalid or the merge process fails.
pub fn run_gguf_merge(binary: &Path, first_part: &Path) -> Result<PathBuf, SplitGgufError> {
    let output = merge_output_path(first_part)?;
    let status = Command::new(binary)
        .arg("--merge")
        .arg(first_part)
        .arg(&output)
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .map_err(|e| SplitGgufError::MergeFailed(format!("spawn {}: {e}", binary.display())))?;
    if !status.success() {
        return Err(SplitGgufError::MergeFailed(format!(
            "{} exited with {status}",
            binary.display()
        )));
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RootKind;

    fn fake_model(dir: &Path, name: &str, bytes: u64) -> FoundModel {
        FoundModel {
            root: RootKind::Llm,
            category: "test".to_owned(),
            path: dir.join(name),
            slug: format!("llm:{name}"),
            bytes,
        }
    }

    #[test]
    fn three_parts_group_and_removing_one_reverts_to_ungrouped() {
        let dir = Path::new("/tmp/models");
        let parts = vec![
            fake_model(dir, "family-7b-q4-00001-of-00003.gguf", 100),
            fake_model(dir, "family-7b-q4-00002-of-00003.gguf", 200),
            fake_model(dir, "family-7b-q4-00003-of-00003.gguf", 300),
        ];
        let grouped = group_split_gguf(parts.clone());
        assert_eq!(grouped.len(), 1);
        assert_eq!(grouped[0].primary.bytes, 600);
        assert_eq!(grouped[0].components.len(), 3);
        assert_eq!(grouped[0].components[0].part_index, 1);
        assert_eq!(grouped[0].components[2].part_index, 3);

        // Removing one part reverts the remainder to ungrouped without data loss.
        let incomplete = group_split_gguf(vec![parts[0].clone(), parts[2].clone()]);
        assert_eq!(incomplete.len(), 2);
        assert!(incomplete.iter().all(|e| e.components.is_empty()));
    }

    #[test]
    fn lone_part_stays_ungrouped_and_unsupported_convention_is_refused() {
        let dir = Path::new("/tmp/models");
        let lone = group_split_gguf(vec![fake_model(
            dir,
            "family-7b-q4-00001-of-00002.gguf",
            50,
        )]);
        assert_eq!(lone.len(), 1);
        assert!(lone[0].components.is_empty());

        let err = parse_split_gguf_filename("family-7b.part1of3.gguf")
            .expect_err("non-llama.cpp convention must fail");
        assert!(matches!(err, SplitGgufError::UnsupportedConvention(_)));
    }

    #[test]
    fn merge_output_path_requires_first_part() {
        let out = merge_output_path(Path::new("/tmp/models/family-7b-q4-00001-of-00003.gguf"))
            .expect("part 1 valid");
        assert_eq!(out, PathBuf::from("/tmp/models/family-7b-q4.gguf"));

        let err = merge_output_path(Path::new("/tmp/models/family-7b-q4-00002-of-00003.gguf"))
            .expect_err("part 2 must fail");
        assert!(matches!(err, SplitGgufError::NotFirstPart(_)));
    }
}
