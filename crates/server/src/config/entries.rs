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
    validate_name_collisions(&entries)?;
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
    /// Explicit default name served as `id` (must be one of `aliases` or
    /// this entry's `slug`).
    #[serde(default)]
    advertise_as: Option<String>,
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
    /// GPU layers to offload at load.
    #[serde(default)]
    n_gpu_layers: Option<u32>,
}

impl FileCacheConfig {
    /// The knobs, or `None` when the entry declares no cache block (the
    /// backend defaults then apply).
    fn config(&self) -> Result<Option<CacheConfig>, String> {
        if self.n_ctx.is_none()
            && self.kv_quant.is_none()
            && self.offload.is_none()
            && self.n_gpu_layers.is_none()
        {
            return Ok(None);
        }
        if self.n_ctx == Some(0) {
            return Err("[[models.entry]] cache.n_ctx must be greater than 0".to_owned());
        }
        Ok(Some(CacheConfig {
            n_ctx: self.n_ctx,
            kv_quant: self.kv_quant,
            offload: self.offload,
            n_gpu_layers: self.n_gpu_layers,
        }))
    }
}

impl FileModelEntry {
    /// Clean + validate: exactly one of `slug` / `match` must be present,
    /// aliases are trimmed/de-duplicated (empty and repeated aliases are
    /// config errors — a silently dropped alias would resolve differently
    /// than the operator wrote), `advertise_as` must name one of this
    /// entry's own names, and the capabilities flatten verbatim.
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
        // An empty/whitespace-only name would resolve differently than the
        // operator wrote — a config error, never a silently dropped name.
        if self
            .aliases
            .iter()
            .flatten()
            .any(|alias| alias.trim().is_empty())
        {
            return Err("[[models.entry]] declares an empty alias".to_owned());
        }
        let mut aliases = Vec::new();
        for alias in clean_slugs(self.aliases.iter().flatten()) {
            if aliases.contains(&alias) {
                return Err(format!("[[models.entry]] declares alias {alias:?} twice"));
            }
            aliases.push(alias);
        }
        let advertise_as = match self.advertise_as.as_deref().map(str::trim) {
            Some("") => return Err("[[models.entry]] advertise_as is empty".to_owned()),
            Some(name) => Some(name.to_owned()),
            None => None,
        };
        let entry = ModelEntryConfig {
            slug: target,
            file_match,
            aliases,
            advertise_as,
            capabilities: self.capabilities,
        };
        if let Some(name) = &entry.advertise_as {
            let declared = entry
                .aliases
                .iter()
                .map(String::as_str)
                .chain(entry.slug.as_deref());
            if !declared.clone().any(|declared| declared == name) {
                return Err(format!(
                    "[[models.entry]] {}: advertise_as {name:?} is not one of this entry's names ({:?})",
                    entry.descriptor(),
                    declared.collect::<Vec<_>>()
                ));
            }
        }
        Ok(entry)
    }
}

/// Advertised-name collisions across the **merged** config (never per
/// file): one name belongs to exactly one entry, and no entry may claim
/// another entry's canonical slug. Errors name both sides; the scan-dependent
/// conflicts are re-checked against live hits in `routes::bind_entries`.
fn validate_name_collisions(entries: &[ModelEntryConfig]) -> Result<(), String> {
    let mut owner: BTreeMap<&str, (usize, String)> = BTreeMap::new();
    for (index, entry) in entries.iter().enumerate() {
        let descriptor = entry.descriptor();
        for name in entry.declared_names() {
            match owner.get(name) {
                // The same entry naming itself twice (`advertise_as` repeating
                // one of its aliases) is one name, not a conflict.
                Some((owner_index, _)) if *owner_index == index => {}
                Some((_, previous)) => {
                    return Err(format!(
                        "name {name:?} is declared twice: {previous} and {descriptor}"
                    ));
                }
                None => {
                    owner.insert(name, (index, descriptor.clone()));
                }
            }
        }
    }
    for (index, entry) in entries.iter().enumerate() {
        let Some(slug) = entry.slug.as_deref() else {
            continue;
        };
        let clash = owner
            .get(slug)
            .filter(|(owner_index, _)| *owner_index != index);
        if let Some((_, previous)) = clash {
            return Err(format!(
                "name {slug:?} is the canonical slug of {} and a declared name of {previous}",
                entry.descriptor()
            ));
        }
    }
    Ok(())
}

/// Trim one `slug`/`match` key; empty after trimming is a config error.
fn clean_slug_key(value: &str, key: &str) -> Result<String, String> {
    let trimmed = value.trim().to_owned();
    if trimmed.is_empty() {
        return Err(format!("[[models.entry]] {key} is empty"));
    }
    Ok(trimmed)
}
