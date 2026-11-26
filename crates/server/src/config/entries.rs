use std::collections::BTreeMap;

use super::models::{CacheConfig, KvQuantConfig, ModelCapabilitiesOverride, ModelEntryConfig};
use super::util::clean_slugs;

/// The parsed `[[models.entry]]` bindings plus the per-slug cache knobs
/// (keyed by the entry's slug). A cache block rides a slug-targeting entry:
/// the slug is the key the policy looks up.
pub(super) fn parse_entries(
    files: &[FileModelEntry],
) -> Result<(Vec<ModelEntryConfig>, BTreeMap<String, CacheConfig>), String> {
    let mut entries = Vec::new();
    let mut cache = BTreeMap::new();
    for file_entry in files {
        let entry = file_entry.parse()?;
        if let Some(knobs) = file_entry.cache.config()? {
            let Some(slug) = entry.slug.clone() else {
                return Err(
                    "[[models.entry]] cache needs a slug-targeting entry (the slug is the key)"
                        .to_owned(),
                );
            };
            cache.insert(slug, knobs);
        }
        entries.push(entry);
    }
    Ok((entries, cache))
}

/// One `[[models.entry]]` table as written (`match` is a Rust keyword, so
/// the field is renamed); validated + cleaned by [`FileModelEntry::parse`].
#[derive(Debug, Default, serde::Deserialize)]
pub(super) struct FileModelEntry {
    /// Exact registry slug (`llm:…` / `comfy:…`).
    #[serde(default)]
    slug: Option<String>,
    /// Weight file name to match.
    #[serde(rename = "match", default)]
    file_match: Option<String>,
    /// Request aliases (operator-declared; never filename-derived).
    #[serde(default)]
    aliases: Option<Vec<String>>,
    /// Capability overrides (the `[models.entry.capabilities]` sub-table
    /// or an inline `capabilities = { … }` value).
    #[serde(default)]
    capabilities: ModelCapabilitiesOverride,
    /// The LLM cache controls (the `[models.entry.cache]` sub-table).
    #[serde(default)]
    cache: FileCacheConfig,
}

/// The `[models.entry.cache]` sub-table as written.
#[derive(Debug, Default, serde::Deserialize)]
struct FileCacheConfig {
    /// The KV cache's context size in tokens.
    #[serde(default)]
    n_ctx: Option<u32>,
    /// The KV cache's element type (`f16` | `q8_0`).
    #[serde(default)]
    kv_quant: Option<KvQuantConfig>,
    /// Whether the KV cache is offloaded to the GPU.
    #[serde(default)]
    offload: Option<bool>,
}

impl FileCacheConfig {
    /// The knobs, or `None` when the entry declares no cache block (the
    /// backend defaults then apply).
    fn config(&self) -> Result<Option<CacheConfig>, String> {
        if self.n_ctx.is_none() && self.kv_quant.is_none() && self.offload.is_none() {
            return Ok(None);
        }
        if self.n_ctx == Some(0) {
            return Err("[[models.entry]] cache.n_ctx must be greater than 0".to_owned());
        }
        Ok(Some(CacheConfig {
            n_ctx: self.n_ctx,
            kv_quant: self.kv_quant,
            offload: self.offload,
        }))
    }
}

impl FileModelEntry {
    /// Clean + validate: exactly one of `slug` / `match` must be present,
    /// aliases are trimmed/de-duplicated (empty and repeated aliases are
    /// config errors — a silently dropped alias would resolve differently
    /// than the operator wrote), and the capabilities flatten verbatim.
    fn parse(&self) -> Result<ModelEntryConfig, String> {
        let target = match (&self.slug, &self.file_match) {
            (Some(slug), None) => Some(clean_slug_key(slug, "slug")?),
            (None, Some(_)) => None,
            (Some(_), Some(_)) => {
                return Err(
                    "[[models.entry]] declares both slug and match; declare exactly one".to_owned(),
                );
            }
            (None, None) => {
                return Err(
                    "[[models.entry]] declares neither slug nor match; declare exactly one"
                        .to_owned(),
                );
            }
        };
        let file_match = match &self.file_match {
            Some(m) => Some(clean_slug_key(m, "match")?),
            None => None,
        };
        let mut aliases = Vec::new();
        for alias in clean_slugs(self.aliases.iter().flatten()) {
            if aliases.contains(&alias) {
                return Err(format!("[[models.entry]] declares alias {alias:?} twice"));
            }
            aliases.push(alias);
        }
        Ok(ModelEntryConfig {
            slug: target,
            file_match,
            aliases,
            capabilities: self.capabilities,
        })
    }
}

/// Trim one `slug`/`match` key; empty after trimming is a config error.
fn clean_slug_key(value: &str, key: &str) -> Result<String, String> {
    let trimmed = value.trim().to_owned();
    if trimmed.is_empty() {
        return Err(format!("[[models.entry]] {key} is empty"));
    }
    Ok(trimmed)
}
