//! Over-budget prompt policy (TASK-llm-kv-spill-policy).
//!
//! [`KvSpill::Refuse`] (the default) is byte-identical to the historical
//! behavior: the context size is clamped at load ([`clamp_n_ctx`]) and an
//! over-budget prompt fails with the named "prompt fills `n_ctx`" error.
//! [`KvSpill::DropOldest`] is the operator opt-in LOSSY mode: the oldest
//! prompt tokens are permanently dropped, never restored. They are decoded
//! into a diagnostic KV snapshot and then discarded; only the newest
//! resident window is in the live KV cache, so generation attends to that
//! window only. This is NOT full-prompt attention: the wrapper exposes only
//! whole-sequence state restore, which cannot merge a prefix larger than
//! `n_ctx` into the budgeted context. The loss is named on the response
//! path, logged and counted (bytes, pages, tokens). Never silent.
//!
//! [`KvSpill::PagedRestore`] is the opt-in full-attention policy
//! (FEAT-llm-paged-kv-restore): it plans host-held prefix pages and a
//! resident window in [`super::paged_kv`] and refuses by name when the
//! backend cannot stream attention over the prefix. The in-process
//! `llama.cpp` wrapper cannot, so over-budget prompts under this policy fail
//! by name instead of being silently truncated or downgraded to
//! `DropOldest`.
//!
//! Spill-ladder idea from `ValerioDolci/capy-flash` (Apache-2.0); the
//! policy enum, accounting, and tests here are honkbox-original against
//! the existing [`clamp_n_ctx`] seam.

use std::fmt;
use std::path::PathBuf;

/// The over-budget KV policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvSpill {
    /// Default: clamp at load, fail the request by name. Byte-identical to
    /// the historical behavior.
    #[default]
    Refuse,
    /// Operator opt-in LOSSY mode: permanently drop the oldest prompt
    /// tokens. A diagnostic KV snapshot is written, but decode never reads
    /// it back — generation attends only to the newest resident window.
    /// The loss is reported on the response path.
    DropOldest,
    /// Operator opt-in paged-restore mode
    /// (FEAT-llm-paged-kv-restore): every prompt token must stay in
    /// attention via chunked-prefix attention, or the request fails by
    /// name. The in-process `llama.cpp` wrapper cannot page attention
    /// (see [`super::paged_kv`]), so an over-budget prompt under this policy
    /// is refused by name — never silently truncated or downgraded to
    /// [`Self::DropOldest`].
    PagedRestore,
}

impl KvSpill {
    /// The lowercase wire/config vocabulary (`refuse`, `drop_oldest`,
    /// `paged_restore`).
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Refuse => "refuse",
            Self::DropOldest => "drop_oldest",
            Self::PagedRestore => "paged_restore",
        }
    }

    /// Parse the lowercase wire/config vocabulary ([`Self::label`]).
    #[must_use]
    pub fn parse(label: &str) -> Option<Self> {
        match label {
            "refuse" => Some(Self::Refuse),
            "drop_oldest" => Some(Self::DropOldest),
            "paged_restore" => Some(Self::PagedRestore),
            _ => None,
        }
    }
}

impl fmt::Display for KvSpill {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// One drop-oldest event's accounting (logged and counted, never silent).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SpillStats {
    /// Spill events over the run.
    pub events: u32,
    /// KV bytes written to the spill file across events.
    pub bytes: u64,
    /// Prompt pages (token groups) spilled across events.
    pub pages: u32,
    /// Prompt tokens permanently dropped from attention (the oldest
    /// prefix); they are NOT restored — decode attends to the newest
    /// resident window only.
    pub tokens_spilled: u32,
}

impl SpillStats {
    /// The response-path warning: names the permanent token loss rather
    /// than implying the spilled prefix was restored.
    pub fn loss_warning(&self) -> String {
        format!(
            "WARNING: drop-oldest mode permanently dropped {} oldest prompt token(s) \
             (not restored); generation uses the newest resident window only; \
             {} bytes of diagnostic KV snapshot written",
            self.tokens_spilled, self.bytes
        )
    }
}

/// The plan for one over-budget prompt under a [`KvSpill`] policy.
///
/// `Refuse` with an over-budget prompt is the historical named failure;
/// `DropOldest` drops the oldest `tokens_spilled` tokens permanently
/// (their snapshot is diagnostic only), leaving the newest
/// `n_ctx - generation_reserve` tokens in the resident window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpillPlan {
    /// Tokens to spill (the oldest prompt prefix).
    pub tokens_spilled: u32,
    /// Pages the spilled prefix splits into (`n_ctx`-sized processing
    /// pages, at least one).
    pub pages: u32,
    /// Estimated KV bytes the spilled prefix occupies (the conservative
    /// [`super::kv_cache_bytes_per_token`] estimate).
    pub spill_bytes: u64,
}

impl SpillPlan {
    /// The response-path accounting for one drop-oldest event: the
    /// permanently dropped token count, the processing pages and the
    /// diagnostic KV bytes written. Counts only - never a KV payload and
    /// never a restore handle (the dropped prefix is not restorable).
    #[must_use]
    pub fn stats(&self) -> SpillStats {
        SpillStats {
            events: 1,
            bytes: self.spill_bytes,
            pages: self.pages,
            tokens_spilled: self.tokens_spilled,
        }
    }
}

/// Decide the over-budget prompt handling at the [`super::clamp_n_ctx`]
/// seam.
///
/// - Under budget (or no ceiling): `Ok(None)` - byte-identical behavior on
///   every policy.
/// - Over budget under [`KvSpill::Refuse`]: `Err` carries the historical
///   "prompt fills `n_ctx`" message (byte-identical failure).
/// - Over budget under [`KvSpill::DropOldest`]: `Ok(Some(plan))` - the
///   oldest tokens are permanently dropped; generation keeps only the
///   resident window.
/// - Over budget under [`KvSpill::PagedRestore`]: `Err` carries the named
///   paged-restore refusal (prefix tokens / `n_ctx`; vendor chunked-prefix
///   attention is unavailable in the in-process `llama.cpp` wrapper, see
///   [`super::paged_kv`]) - never a silent truncation.
///
/// `per_token_bytes` is the conservative per-token KV estimate
/// ([`super::kv_cache_bytes_per_token`]). `generation_reserve` leaves slots
/// for decode in the resident window: a window that fills `n_ctx` stops the
/// generation loop before the first token. `Refuse` ignores it so the
/// historical seam stays byte-identical.
pub fn plan_prompt_kv(
    spill: KvSpill,
    prompt_len: usize,
    n_ctx: u32,
    per_token_bytes: u64,
    generation_reserve: u32,
) -> Result<Option<SpillPlan>, String> {
    let prompt_len = u32::try_from(prompt_len).unwrap_or(u32::MAX);
    let resident = match spill {
        KvSpill::Refuse | KvSpill::PagedRestore => n_ctx,
        // Leave at least one prompt token; the rest is generation headroom.
        KvSpill::DropOldest => {
            n_ctx.saturating_sub(generation_reserve.min(n_ctx.saturating_sub(1)))
        }
    };
    if prompt_len <= resident {
        return Ok(None);
    }
    match spill {
        KvSpill::Refuse => Err(format!(
            "prompt ({prompt_len} tokens) fills n_ctx ({n_ctx})"
        )),
        KvSpill::DropOldest => {
            let tokens_spilled = prompt_len - resident;
            let pages = tokens_spilled.div_ceil(resident.max(1)).max(1);
            let spill_bytes = u64::from(tokens_spilled) * per_token_bytes;
            Ok(Some(SpillPlan {
                tokens_spilled,
                pages,
                spill_bytes,
            }))
        }
        KvSpill::PagedRestore => Err(super::paged_kv::llama_cpp_refusal(
            usize::try_from(prompt_len).unwrap_or(usize::MAX),
            n_ctx,
        )
        .to_string()),
    }
}

/// A diagnostic spill file: a temp-dir file holding a KV snapshot of the
/// dropped prefix. Decode never reads it back — no restore, no paging; it
/// exists only to account for the dropped bytes. Deleted on drop unless
/// [`Self::keep`] is called (diagnostic snapshots reported to the operator
/// must outlive this handle).
#[derive(Debug)]
pub struct SpillFile {
    path: PathBuf,
    kept: bool,
}

impl SpillFile {
    /// Create the spill file for one run (`label` names the pipeline in the
    /// temp entry so parallel runs never collide).
    ///
    /// # Errors
    /// [`super::LlmError::Load`] when the temp file cannot be created - a
    /// spill the host cannot back is a named failure, never a silent
    /// truncate.
    pub fn create(label: &str) -> Result<Self, super::LlmError> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = honkbox_residency::bucket_dir("kv-spill")
            .map_err(|e| super::LlmError::Load(format!("KV spill bucket cannot be created: {e}")))?
            .join(format!(
                "kv-spill-{}-{label}-{nanos}.bin",
                std::process::id()
            ));
        std::fs::File::create(&path).map_err(|e| {
            super::LlmError::Load(format!(
                "KV spill file {} cannot be created: {e}",
                path.display()
            ))
        })?;
        Ok(Self { path, kept: false })
    }

    /// The spill file's path (opened by the caller when it writes bytes).
    #[must_use]
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    /// Keep the spill file on disk after drop (diagnostic snapshots reported
    /// to the operator must outlive this handle).
    pub fn keep(&mut self) {
        self.kept = true;
    }

    /// Append one snapshot's bytes to the spill file.
    ///
    /// # Errors
    /// [`super::LlmError::Load`] when the write fails.
    pub fn write(&self, bytes: &[u8]) -> Result<(), super::LlmError> {
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&self.path)
            .map_err(|e| {
                super::LlmError::Load(format!(
                    "KV spill file {} cannot be opened: {e}",
                    self.path.display()
                ))
            })?;
        file.write_all(bytes).map_err(|e| {
            super::LlmError::Load(format!(
                "KV spill file {} write failed: {e}",
                self.path.display()
            ))
        })
    }
}

/// One step of the lossy drop-oldest paging: decode a page of the dropped
/// prefix, clear the resident KV cache, or take the diagnostic snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpillOp {
    /// Decode the prompt tokens in `start..end` into the KV cache.
    Decode {
        /// First token index (inclusive).
        start: usize,
        /// Last token index (exclusive).
        end: usize,
    },
    /// Clear the resident KV cache (between pages only).
    Clear,
    /// Capture the diagnostic KV snapshot of the dropped prefix.
    Snapshot,
}

/// The paging schedule for a spilled prefix of `spilled` tokens in
/// `n_ctx`-sized pages.
///
/// The resident KV cache is cleared *between* pages (each page reuses the
/// same `n_ctx` cells) but never after the last one: the snapshot is taken
/// while the last page KV state is still resident, so the diagnostic file
/// holds real KV bytes instead of an already-cleared cache.
#[must_use]
pub fn spill_ops(spilled: usize, n_ctx: usize) -> Vec<SpillOp> {
    let mut ops = Vec::new();
    let mut processed = 0_usize;
    while processed < spilled {
        let end = (processed + n_ctx).min(spilled);
        ops.push(SpillOp::Decode {
            start: processed,
            end,
        });
        processed = end;
        if processed < spilled {
            ops.push(SpillOp::Clear);
        }
    }

    ops.push(SpillOp::Snapshot);
    ops
}

impl Drop for SpillFile {
    fn drop(&mut self) {
        if self.kept {
            return;
        }
        // Best-effort deletion: a leftover temp file is not an error the
        // caller can act on, and panicking in drop would be worse.
        let _ = std::fs::remove_file(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn under_budget_is_a_no_op_on_both_policies() {
        for spill in [KvSpill::Refuse, KvSpill::DropOldest] {
            let plan = plan_prompt_kv(spill, 100, 512, 64, 0).expect("under budget");
            assert_eq!(plan, None, "{spill}");
        }
    }

    #[test]
    fn refuse_fails_by_name_over_budget() {
        let err = plan_prompt_kv(KvSpill::Refuse, 600, 512, 64, 0).expect_err("over budget");
        assert!(err.contains("fills n_ctx"), "{err}");
        assert!(err.contains("600"), "{err}");
    }

    #[test]
    fn drop_oldest_drops_the_oldest_prefix_permanently() {
        let plan = plan_prompt_kv(KvSpill::DropOldest, 600, 512, 64, 0)
            .expect("drop_oldest accepts over budget")
            .expect("plan present");
        assert_eq!(plan.tokens_spilled, 88);
        assert_eq!(plan.pages, 1);
        assert_eq!(plan.spill_bytes, 88 * 64);
        // A much larger prompt splits into multiple processing pages.
        let plan = plan_prompt_kv(KvSpill::DropOldest, 512 * 5 + 10, 512, 64, 0)
            .expect("drop_oldest accepts over budget")
            .expect("plan present");
        assert_eq!(plan.tokens_spilled, 512 * 4 + 10);
        assert_eq!(plan.pages, 5);
        assert_eq!(plan.spill_bytes, (512 * 4 + 10) as u64 * 64);
    }

    #[test]
    fn drop_oldest_reserves_context_for_generation() {
        // 600-token prompt, 512 context, 64 generation slots: the resident
        // window must be 448, not a full 512 (which stops generation before
        // the first token at the `pos >= n_ctx` check in the run loop).
        let plan = plan_prompt_kv(KvSpill::DropOldest, 600, 512, 64, 64)
            .expect("drop_oldest accepts over budget")
            .expect("plan present");
        assert_eq!(plan.tokens_spilled, 152);
        assert_eq!(600 - plan.tokens_spilled, 512 - 64);
        // Refuse keeps the old seam even when a reserve is supplied.
        let err = plan_prompt_kv(KvSpill::Refuse, 600, 512, 64, 64)
            .expect_err("refuse still rejects over budget");
        assert!(err.contains("fills n_ctx"), "{err}");
    }

    #[test]
    fn spill_policy_round_trips_lossy_config_label() {
        for spill in [KvSpill::Refuse, KvSpill::DropOldest] {
            assert_eq!(KvSpill::parse(spill.label()), Some(spill));
        }
        assert_eq!(KvSpill::DropOldest.label(), "drop_oldest");
        assert_eq!(KvSpill::parse("drop_oldest"), Some(KvSpill::DropOldest));
        assert_eq!(
            KvSpill::parse("spill_ram"),
            None,
            "old name implied restore"
        );
        assert_eq!(KvSpill::parse("nope"), None);
        assert_eq!(KvSpill::default(), KvSpill::Refuse);
    }

    #[test]
    fn loss_warning_names_permanent_token_loss() {
        let stats = SpillStats {
            events: 1,
            bytes: 4096,
            pages: 2,
            tokens_spilled: 88,
        };
        let warning = stats.loss_warning();
        assert!(warning.contains("drop-oldest"), "{warning}");
        assert!(
            warning.contains("permanently dropped 88 oldest prompt token(s)"),
            "{warning}"
        );
        assert!(warning.contains("not restored"), "{warning}");
        assert!(warning.contains("4096 bytes"), "{warning}");
    }

    #[test]
    fn spill_ops_snapshot_holds_the_last_page_kv_state() {
        // Two pages: the cache is cleared between them, and the snapshot is
        // taken after the last decode, while its KV state is resident.
        let ops = spill_ops(600, 512);
        assert_eq!(
            ops,
            vec![
                SpillOp::Decode { start: 0, end: 512 },
                SpillOp::Clear,
                SpillOp::Decode {
                    start: 512,
                    end: 600
                },
                SpillOp::Snapshot,
            ]
        );
        // A single page is decoded and snapshotted without any clear.
        assert_eq!(
            spill_ops(88, 512),
            vec![SpillOp::Decode { start: 0, end: 88 }, SpillOp::Snapshot,]
        );
    }

    #[test]
    fn spill_ops_snapshot_is_not_empty() {
        // A fake KV cache: a decode fills it, a clear empties it, the
        // snapshot captures what is resident. The diagnostic file must not
        // be empty - the cleared-cache order produced an empty file.
        let mut resident: Vec<u8> = Vec::new();
        let mut snapshot: Vec<u8> = Vec::new();
        for op in spill_ops(600, 512) {
            match op {
                SpillOp::Decode { start, end } => {
                    resident = vec![1_u8; end - start];
                }
                SpillOp::Clear => resident.clear(),
                SpillOp::Snapshot => snapshot = resident.clone(),
            }
        }

        assert!(!snapshot.is_empty(), "the diagnostic snapshot is empty");
        assert_eq!(snapshot.len(), 88);
    }
}
