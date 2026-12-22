//! Layer-at-a-time weight residency for real Qwen4 checkpoints.
//!
//! The operator checkpoint is 35.9B elements: 143 GB once decoded to f32, far
//! past this machine's RAM. [`Qwen4LazyStore`] therefore keeps only the GGUF
//! tensor tables resident and dequantizes one block when the forward pass
//! reaches it; inside a MoE block the routed experts stay packed on the host
//! and only the experts a token selects are read (`moe_offload`). Shards split
//! across files are read through one lookup, with metadata inherited from the
//! shard that carries it and payloads read read-only from the file that holds
//! them (no mmap: see `SparseRows` for the ownership rules).

use super::Qwen4BlockKind;
use super::Qwen4DenseWeights;
use super::Qwen4Geometry;
use super::Qwen4LayerWeights;
use super::invalid;
use super::loader::{
    attention_layer, ffn_layer, gdn_dims, gdn_layer, geometry, hc_mixer, indexer_layer, matrix,
    ple_spec, tensor, values,
};
use super::ple::{PleGeometry, PleTable, PleWeights};
use crate::VkError;
use crate::checkpoint::GgufMap;
use crate::llm::qwen35::GdnDims;
use honkbox_llm_worker::LlmError;
use std::ops::{Deref, Index, IndexMut};
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn load_error(path: &Path, detail: impl std::fmt::Display) -> LlmError {
    LlmError::Load(format!("ash-llm {}: {detail}", path.display()))
}

/// `(prefix, shard count)` of a `…-00001-of-00002.gguf` file name.
fn shard_pattern(path: &Path) -> Option<(PathBuf, usize)> {
    let stem = path.file_name()?.to_str()?.strip_suffix(".gguf")?;
    let of = stem.rfind("-of-")?;
    let (before, total) = (&stem[..of], &stem[of + 4..]);
    let last = before.rfind('-')?;
    Some((path.with_file_name(&before[..last]), total.parse().ok()?))
}

fn shard_path(prefix: &Path, index: usize, count: usize) -> PathBuf {
    let name = format!(
        "{}-{index:05}-of-{count:05}.gguf",
        prefix.file_name().unwrap_or_default().to_string_lossy()
    );
    prefix.with_file_name(name)
}

/// One checkpoint's GGUF shards: metadata from the primary file, tensor
/// payloads from whichever file holds them.
#[derive(Debug)]
pub struct Shards {
    files: Vec<(PathBuf, GgufMap)>,
    primary: usize,
}

impl Shards {
    /// Open `path` plus every sibling shard of the same checkpoint.
    fn open(path: &Path) -> Result<Self, LlmError> {
        let mut paths = vec![path.to_path_buf()];
        let generated = shard_pattern(path).is_some();
        if let Some((prefix, count)) = shard_pattern(path) {
            paths = (1..=count)
                .map(|index| shard_path(&prefix, index, count))
                .collect();
        }
        let mut files = Vec::with_capacity(paths.len());
        let mut pending = Vec::new();
        for path in paths {
            if !path.exists() {
                if generated {
                    return Err(load_error(
                        &path,
                        format!("split shard missing: '{}'", path.display()),
                    ));
                }
                continue;
            }
            match GgufMap::read(&path) {
                Ok(map) => files.push((path, map)),
                // A metadata-less split shard is retried once the shard
                // carrying the model metadata is known.
                Err(_) => pending.push(path),
            }
        }
        let primary = files
            .iter()
            .position(|(_, map)| !map.architecture().is_empty())
            .ok_or_else(|| load_error(path, "no shard carries model metadata"))?;
        for path in pending {
            let map = GgufMap::read_inheriting(&path, Some(&files[primary].1))
                .map_err(|error| load_error(&path, error))?;
            files.push((path, map));
        }
        Ok(Self { files, primary })
    }

    fn primary(&self) -> (&Path, &GgufMap) {
        let (path, map) = &self.files[self.primary];
        (path, map)
    }

    fn find(&self, name: &str) -> Option<(&Path, &GgufMap)> {
        self.files
            .iter()
            .find(|(_, map)| map.get(name).is_some())
            .map(|(path, map)| (path.as_path(), map))
    }
}

/// On-demand Qwen4 checkpoint: metadata, tensor tables and geometry only.
#[derive(Debug)]
pub struct Qwen4LazyStore {
    shards: Shards,
    geometry: Qwen4Geometry,
    ple: Option<(usize, PleGeometry)>,
    gdn_dims: Option<GdnDims>,
    vocab: usize,
    host_expert_cache_bytes: usize,
}

impl Qwen4LazyStore {
    /// Read the checkpoint's metadata and tensor tables; no tensor payload is
    /// decoded or copied.
    ///
    /// # Errors
    ///
    /// [`LlmError::Load`] for an unreadable file, a foreign architecture, or
    /// missing/mistyped metadata.
    pub fn open(path: &Path) -> Result<Self, LlmError> {
        Self::open_with_host_expert_cache_bytes(
            path,
            super::moe_offload::DEFAULT_EXPERT_CACHE_BYTES,
        )
    }

    /// Open with an explicit host-expert dequant cache budget (bytes). `0`
    /// preserves the original no-cache, one-expert-at-a-time behavior.
    ///
    /// # Errors
    ///
    /// [`LlmError::Load`] for an unreadable file, a foreign architecture, or
    /// missing/mistyped metadata.
    pub fn open_with_host_expert_cache_bytes(
        path: &Path,
        host_expert_cache_bytes: usize,
    ) -> Result<Self, LlmError> {
        let shards = Shards::open(path)?;
        let (primary, map) = shards.primary();
        if map.architecture() != super::ARCHITECTURE {
            return Err(load_error(
                primary,
                format!(
                    "architecture '{}' is not '{}'",
                    map.architecture(),
                    super::ARCHITECTURE
                ),
            ));
        }
        let geometry = geometry(primary, map)?;
        geometry
            .validate()
            .map_err(|error| load_error(primary, error))?;
        let vocab = tensor(primary, map, "token_embd.weight")?.shape[1];
        let ple = ple_spec(primary, map, &geometry)?;
        let gdn_dims = gdn_dims(primary, map)?;
        Ok(Self {
            shards,
            geometry,
            ple,
            gdn_dims,
            vocab,
            host_expert_cache_bytes,
        })
    }

    /// Validated metadata-derived geometry.
    #[must_use]
    pub fn geometry(&self) -> &Qwen4Geometry {
        &self.geometry
    }

    /// Vocabulary size from the embedding table shape.
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// Materialize the always-resident tensors (embedding, head, final mixer)
    /// and keep every block lazy. `mtp` also materializes the optional draft
    /// sidecar from the primary shard so MTP drafting can be enabled.
    ///
    /// # Errors
    ///
    /// [`LlmError::Load`] for a missing, mistyped or misshapen shared tensor.
    pub fn shared(self: Arc<Self>, mtp: bool) -> Result<Qwen4DenseWeights, LlmError> {
        let (path, map) = self.shards.primary();
        let hidden = self.geometry.hidden;
        let output_head = match map.get("output.weight") {
            Some(_) => Some(matrix(path, map, "output.weight", hidden, self.vocab)?),
            None => None,
        };
        Ok(Qwen4DenseWeights {
            embedding: matrix(path, map, "token_embd.weight", hidden, self.vocab)?,
            layers: Layers::Lazy(Arc::clone(&self)),
            hc_head: hc_mixer(path, map, "output_hc", &self.geometry, false)?,
            output_head,
            // Draft-only sidecar: only read when MTP drafting is requested.
            mtp: if mtp {
                super::loader::mtp_layer(path, map, &self.geometry)?
            } else {
                None
            },
        })
    }

    /// Materialize exactly one block; the caller drops it after the layer runs.
    ///
    /// # Errors
    ///
    /// [`LlmError::Load`] for an out-of-range index, a tensor missing from
    /// every shard, or any decode/shape failure.
    pub fn layer(&self, index: usize) -> Result<Qwen4LayerWeights, LlmError> {
        let (primary, _) = self.shards.primary();
        if index >= self.geometry.layers {
            return Err(load_error(primary, format!("layer {index} out of range")));
        }
        let qsa = self.geometry.layer_kind(index) == Qwen4BlockKind::Qsa;
        let prefix = format!("blk.{index}.");
        let (path, map) = self
            .shards
            .find(&format!("{prefix}hc_attn_norm.weight"))
            .ok_or_else(|| load_error(primary, format!("no shard holds block {index}")))?;
        let (gdn, gdn_dims) = if qsa {
            (None, None)
        } else {
            let (gdn, dims) = gdn_layer(path, map, index, &self.geometry.hybrid_geometry())?;
            (Some(gdn), Some(dims))
        };
        Ok(Qwen4LayerWeights {
            hc_attn: hc_mixer(path, map, &format!("{prefix}hc_attn"), &self.geometry, true)?,
            hc_ffn: hc_mixer(path, map, &format!("{prefix}hc_ffn"), &self.geometry, true)?,
            gdn,
            gdn_dims,
            attention: qsa
                .then(|| attention_layer(path, map, index, &self.geometry))
                .transpose()?,
            indexer: qsa
                .then(|| indexer_layer(path, map, index, &self.geometry))
                .transpose()?,
            ffn: ffn_layer(
                path,
                map,
                index,
                &self.geometry,
                true,
                self.host_expert_cache_bytes,
            )?,
            ple: match &self.ple {
                Some((layer, ple)) if *layer == index => Some(self.ple_layer(index, ple)?),
                _ => None,
            },
        })
    }

    /// The one PLE block: table rows stay file-backed, only the conv is decoded.
    fn ple_layer(&self, index: usize, ple: &PleGeometry) -> Result<PleWeights, LlmError> {
        let (primary, _) = self.shards.primary();
        let table_name = "per_layer_token_embd.weight";
        let (table_path, table_map) = self
            .shards
            .find(table_name)
            .ok_or_else(|| load_error(primary, format!("no shard holds '{table_name}'")))?;
        let table = PleTable::open(
            table_path,
            table_map,
            table_name,
            ple.clone(),
            self.geometry.hidden,
        )
        .map_err(|error| load_error(table_path, error))?;
        let conv_name = format!("blk.{index}.ple_conv1d.weight");
        let (path, map) = self
            .shards
            .find(&conv_name)
            .ok_or_else(|| load_error(primary, format!("no shard holds '{conv_name}'")))?;
        Ok(PleWeights {
            geometry: ple.clone(),
            table,
            conv: values(
                path,
                map,
                &conv_name,
                // GGUF writers store this depthwise kernel with or without
                // the unit dimension: [kernel, hc_dim] or [kernel, 1, hc_dim].
                &if tensor(path, map, &conv_name)?.shape.len() == 2 {
                    vec![ple.conv_kernel, self.geometry.hc_dim()]
                } else {
                    vec![ple.conv_kernel, 1, self.geometry.hc_dim()]
                },
            )?,
        })
    }
}

/// Block weights in execution order: resident in memory, or materialized one
/// at a time from a [`Qwen4LazyStore`].
#[derive(Debug, Clone)]
pub enum Layers {
    /// Every block already in memory.
    Resident(Vec<Qwen4LayerWeights>),
    /// One block at a time, read from the checkpoint on demand.
    Lazy(Arc<Qwen4LazyStore>),
}

impl From<Vec<Qwen4LayerWeights>> for Layers {
    fn from(layers: Vec<Qwen4LayerWeights>) -> Self {
        Self::Resident(layers)
    }
}

impl Layers {
    /// Whether the checkpoint has no blocks.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Block count.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Resident(layers) => layers.len(),
            Self::Lazy(store) => store.geometry.layers,
        }
    }

    /// Whether every block is already in memory.
    #[must_use]
    pub fn is_resident(&self) -> bool {
        matches!(self, Self::Resident(_))
    }

    /// Layer kind without materializing a lazy block.
    ///
    /// # Errors
    ///
    /// A resident block with neither hybrid branch, or an out-of-range index.
    pub fn kind(&self, index: usize) -> Result<Qwen4BlockKind, VkError> {
        match self {
            Self::Resident(layers) => match layers.get(index) {
                Some(layer) if layer.gdn.is_some() => Ok(Qwen4BlockKind::GatedDeltaNet),
                Some(layer) if layer.attention.is_some() => Ok(Qwen4BlockKind::Qsa),
                _ => Err(invalid("layer", "missing hybrid branch")),
            },
            Self::Lazy(store) if index < store.geometry.layers => {
                Ok(store.geometry.layer_kind(index))
            }
            Self::Lazy(_) => Err(invalid("layers", "index out of range")),
        }
    }

    /// GDN head layout of one block, without materializing a lazy block.
    ///
    /// # Errors
    ///
    /// A resident block that lost its head layout.
    pub fn gdn_dims(&self, index: usize) -> Result<Option<GdnDims>, VkError> {
        match self {
            Self::Resident(layers) => Ok(layers.get(index).and_then(|layer| layer.gdn_dims)),
            Self::Lazy(store) => Ok(store.gdn_dims),
        }
    }

    /// One block: borrowed when resident, materialized and validated when lazy.
    ///
    /// # Errors
    ///
    /// An out-of-range index, a lazy read/decode failure, or a block whose
    /// shapes or hybrid branch contradict the geometry.
    pub fn get(&self, index: usize) -> Result<LayerRef<'_>, VkError> {
        match self {
            Self::Resident(layers) => layers
                .get(index)
                .map(LayerRef::Borrowed)
                .ok_or_else(|| invalid("layers", "index out of range")),
            Self::Lazy(store) => {
                let layer = store
                    .layer(index)
                    .map_err(|error| invalid("layers", &error.to_string()))?;
                super::validate_layer(store.geometry(), index, &layer)?;
                Ok(LayerRef::Owned(Box::new(layer)))
            }
        }
    }

    /// Blocks in execution order, one at a time.
    pub fn iter(&self) -> LayersIter<'_> {
        LayersIter {
            layers: self,
            next: 0,
        }
    }

    /// Index of the one PLE block, when the checkpoint has one.
    #[must_use]
    pub fn ple_layer(&self) -> Option<usize> {
        match self {
            Self::Resident(layers) => layers.iter().position(|layer| layer.ple.is_some()),
            Self::Lazy(store) => store.ple.as_ref().map(|(index, _)| *index),
        }
    }
}

/// One materialized block, borrowed from a resident set or owned by the call.
#[derive(Debug)]
pub enum LayerRef<'a> {
    /// Block already in memory.
    Borrowed(&'a Qwen4LayerWeights),
    /// Block read for this iteration and dropped after it.
    Owned(Box<Qwen4LayerWeights>),
}

impl Deref for LayerRef<'_> {
    type Target = Qwen4LayerWeights;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(layer) => layer,
            Self::Owned(layer) => layer,
        }
    }
}

/// Iterator over [`Layers`] yielding at most one materialized block at a time.
pub struct LayersIter<'a> {
    layers: &'a Layers,
    next: usize,
}

impl<'a> Iterator for LayersIter<'a> {
    type Item = Result<LayerRef<'a>, VkError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next >= self.layers.len() {
            return None;
        }
        let index = self.next;
        self.next += 1;
        Some(self.layers.get(index))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.layers.len() - self.next;
        (remaining, Some(remaining))
    }
}

impl FromIterator<Qwen4LayerWeights> for Layers {
    fn from_iter<T: IntoIterator<Item = Qwen4LayerWeights>>(iter: T) -> Self {
        Self::Resident(iter.into_iter().collect())
    }
}

impl<'a> IntoIterator for &'a Layers {
    type Item = &'a Qwen4LayerWeights;
    type IntoIter = std::slice::Iter<'a, Qwen4LayerWeights>;

    fn into_iter(self) -> Self::IntoIter {
        match self {
            Layers::Resident(layers) => layers.iter(),
            Layers::Lazy(_) => panic!("lazy layers have no resident references"),
        }
    }
}

impl Index<usize> for Layers {
    type Output = Qwen4LayerWeights;

    fn index(&self, index: usize) -> &Self::Output {
        match self {
            Self::Resident(layers) => &layers[index],
            Self::Lazy(_) => panic!("lazy layers cannot be indexed in place"),
        }
    }
}

impl IndexMut<usize> for Layers {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        match self {
            Self::Resident(layers) => &mut layers[index],
            Self::Lazy(_) => panic!("lazy layers cannot be indexed in place"),
        }
    }
}
