//! Paged KV restore for over-budget prompt prefixes
//! (FEAT-llm-paged-kv-restore).
//!
//! # Design record: vendor constraints and the vendor-layer change required
//!
//! No production backend in this wrapper restores a real KV cache across an
//! over-budget prompt. `llama-cpp-4 0.12.0` cannot stream attention over
//! host-held prefix pages, so the opt-in [`super::kv_spill::KvSpill::PagedRestore`]
//! policy refuses by name when a prompt exceeds `n_ctx`; it never falls back
//! to the lossy [`super::kv_spill::KvSpill::DropOldest`] truncation and never
//! reads a diagnostic [`super::kv_spill::SpillFile`] as restored KV.
//!
//! 1. **Whole-sequence-only `state_seq_*` restore.** The wrapper exposes only
//!    whole-sequence `state_seq_get_data_ext`/`state_seq_set_data_ext`
//!    (`vendor/llama-cpp-4-0.12.0/src/context.rs:1481-1520`). Restore
//!    replaces one sequence state and does not merge a prefix
//!    (`llama-context.cpp:3940-3972`; `llama-kv-cache.cpp:2676-2683` clears
//!    the destination sequence with `seq_rm` before loading cells).
//!    *Required vendor change:* add a per-layer paged KV cache API in
//!    llama.cpp (block/page get/set addressed by a page table) and expose it
//!    through `llama-cpp-4`, so one prefix window can be paged in while the
//!    rest of the prefix stays on the host instead of replacing a whole
//!    sequence blob.
//! 2. **`cell_count <= n_ctx` limit.** Upstream rejects a saved state whose
//!    `cell_count` exceeds the target cache size
//!    (`llama-kv-cache.cpp:2678-2681,2794-2797,2886-2889`) and replays
//!    absolute token positions from the snapshot (`:2697-2733,2806-2813`), so
//!    a prefix larger than `n_ctx` cannot be restored into the same budgeted
//!    context.
//!    *Required vendor change:* the paged cache above must map absolute
//!    prompt positions across host pages while every resident page keeps at
//!    most `n_ctx` cells; restore must not require a contiguous snapshot
//!    sized to the full prompt.
//! 3. **SWA/recurrent-only `PARTIAL_ONLY`.** `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`
//!    covers SWA/recurrent caches only (`llama.h:932-933`;
//!    `llama-kv-cache.cpp:2394-2396,2475-2477`); the only state-seq flags
//!    defined are `NONE`/`SWA_ONLY`/`PARTIAL_ONLY`/`ON_DEVICE` (`llama.h:927-939`),
//!    so there is no generic KV-spill paging flag.
//!    *Required vendor change:* a KV-spill/paged-attention path that applies
//!    to full-attention layers (a new state/paging flag in `llama.h` with
//!    matching `llama-kv-cache.cpp` handling), not a reuse of the
//!    SWA/recurrent-only flag.
//! 4. **Head-dim / flash-attention divisibility.** The wrapper exposes no
//!    per-layer head dims or cache block size (the model wrapper binds only
//!    `n_embd`/`n_layer`/`n_head`/`n_head_kv`/`n_embd_inp`/`n_embd_out`/`n_swa`,
//!    `vendor/llama-cpp-4-0.12.0/src/model.rs:1717-1728,1861-1901`; no
//!    per-layer `n_embd_head_k/v` or `ggml_blck_size` accessor exists).
//!    Flash attention defaults to upstream `AUTO` (`llama-context.cpp:4479-4494`)
//!    and quantized V upgrades it to `ENABLED` (`:4605-4614`), where context
//!    creation enforces `n_embd_head_k/v % ggml_blck_size(type_k/v)`
//!    (`:4616-4636`), and forcing `ENABLED` changes Grok/tensor-split behavior
//!    (`:4542-4559`).
//!    *Required vendor change:* expose per-layer head dims and the cache
//!    block size through `llama-cpp-4` and validate paged layout geometry
//!    against the divisibility rule without changing the default `AUTO`
//!    behavior; refuse when it cannot be verified rather than forcing
//!    `ENABLED`.
//!
//! `state_seq_save_file`/`state_seq_load_file` (`llama.h:911-925`,
//! `llama-context.cpp:4040-4112`) carry token arrays, but loading a full
//! prompt needs a second context sized to the whole prompt, which the
//! ticket's non-goals exclude.
//!
//! The abstraction below is the capability boundary a vendor change must
//! satisfy. `vendor/llama-cpp-4-0.12.0` corresponds to
//! [`VendorPagingCaps::LLAMA_CPP_0_12`], but no production type reports it:
//! the in-process `LlamaCppLlm` wrapper refuses over-budget `PagedRestore`
//! prompts by name through [`super::kv_spill::plan_prompt_kv`] /
//! [`llama_cpp_refusal`], and the trait is exercised only by a deterministic
//! stub in tests (no GPU, model or download).

use std::fmt;

/// Flash-attention head-dim/cache-block divisibility verdict for a paged
/// layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlashAttnHeadDimCheck {
    /// Flash attention is disabled, so upstream does not enforce
    /// `n_embd_head_k/v % ggml_blck_size(type_k/v)` at context creation.
    Disabled,
    /// Verified divisible for every layer and the cache block type.
    Divisible,
    /// At least one layer is not divisible by the cache block size.
    Indivisible,
    /// The wrapper exposes neither per-layer head dims nor the cache block
    /// size (`vendor/llama-cpp-4-0.12.0/src/model.rs:1717-1728,1861-1901`),
    /// so divisibility cannot be verified.
    NotExposed,
}

/// The paging capability a backend behind the wrapper exposes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VendorPagingCaps {
    /// The backend can stream attention over host-held prefix pages.
    pub chunked_attention: bool,
    /// Sequence state is whole-sequence only (cannot merge/paginate a
    /// prefix).
    pub whole_sequence_state_only: bool,
    /// `PARTIAL_ONLY` covers SWA/recurrent caches only.
    pub partial_only_swa_recurrent_only: bool,
    /// Head-dim / flash-attention divisibility verdict for paged geometry.
    pub flash_attn_head_dim: FlashAttnHeadDimCheck,
}

impl VendorPagingCaps {
    /// What `llama-cpp-4 0.12.0` exposes today: no chunked attention, and
    /// head-dim divisibility cannot be verified.
    pub const LLAMA_CPP_0_12: Self = Self {
        chunked_attention: false,
        whole_sequence_state_only: true,
        partial_only_swa_recurrent_only: true,
        flash_attn_head_dim: FlashAttnHeadDimCheck::NotExposed,
    };
}

/// Named refusal for a paged-restore request that cannot keep every prompt
/// token in attention.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PagedKvRefusal {
    /// The backend has no chunked-prefix attention: whole-sequence restore,
    /// the `cell_count <= n_ctx` limit and SWA/recurrent-only `PARTIAL_ONLY`
    /// block paging.
    VendorUnavailable {
        /// Prompt token count (the unsupported prefix).
        prompt_tokens: usize,
        /// Context budget (`n_ctx`).
        n_ctx: u32,
        /// Tokens over `n_ctx`.
        over_tokens: usize,
    },
    /// A page holds more than `n_ctx` cells; restoring it would be rejected
    /// by upstream (`cell_count > n_ctx`).
    CellCountExceedsContext {
        /// Cells the page needs.
        cell_count: usize,
        /// Context budget (`n_ctx`).
        n_ctx: u32,
    },
    /// The host-held prefix KV exceeds the operator's host KV ceiling.
    HostKvBudgetExceeded {
        /// Host KV bytes the prefix needs.
        host_prefix_kv_bytes: u64,
        /// Declared host ceiling.
        host_kv_budget_bytes: u64,
    },
    /// Flash-attention head-dim divisibility is not satisfied or cannot be
    /// verified.
    FlashAttnHeadDim {
        /// Why the divisibility constraint is not met.
        detail: &'static str,
    },
}

impl fmt::Display for PagedKvRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VendorUnavailable {
                prompt_tokens,
                n_ctx,
                over_tokens,
            } => write!(
                f,
                "paged KV restore unavailable: prompt prefix of {prompt_tokens} token(s) \
                 exceeds n_ctx {n_ctx} by {over_tokens} token(s); llama-cpp-4 0.12.0 exposes \
                 whole-sequence state_seq_* restore only (cannot merge or page a prefix), \
                 rejects cell_count > n_ctx, and PARTIAL_ONLY covers SWA/recurrent caches only; \
                 requires vendor chunked-prefix attention work (FEAT-llm-paged-kv-restore); \
                 refusing rather than truncating"
            ),
            Self::CellCountExceedsContext { cell_count, n_ctx } => write!(
                f,
                "paged KV restore refused: a prefix page holds {cell_count} cell(s), \
                 exceeding n_ctx {n_ctx}; upstream rejects cell_count > n_ctx"
            ),
            Self::HostKvBudgetExceeded {
                host_prefix_kv_bytes,
                host_kv_budget_bytes,
            } => write!(
                f,
                "paged KV restore exceeds the host KV budget: the prefix needs \
                 {host_prefix_kv_bytes} bytes but the host ceiling is {host_kv_budget_bytes}"
            ),
            Self::FlashAttnHeadDim { detail } => write!(
                f,
                "paged KV restore refused: flash-attention head-dim divisibility cannot be \
                 satisfied ({detail}); n_embd_head_k/v % ggml_blck_size(type_k/v) is enforced \
                 unless flash attention is disabled and the wrapper does not expose per-layer \
                 head dims or cache block size; vendor change required \
                 (FEAT-llm-paged-kv-restore)"
            ),
        }
    }
}

impl std::error::Error for PagedKvRefusal {}

/// One paged span of prompt token positions. Every page holds at most
/// `n_ctx` cells so a page can be restored into the budgeted context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixPage {
    /// First prompt token position (inclusive).
    pub start: usize,
    /// Last prompt token position (exclusive).
    pub end: usize,
}

impl PrefixPage {
    /// Token cells in this page.
    #[must_use]
    pub fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// True when the page covers no tokens.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The paged restore plan for one over-budget prompt: host-held prefix
/// pages plus the resident window, all within `n_ctx` cells per page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedPrefixPlan {
    /// Full prompt token count.
    pub prompt_tokens: usize,
    /// Context budget (`n_ctx`) each page must respect.
    pub n_ctx: u32,
    /// Resident window size in tokens (`<= n_ctx`).
    pub window_tokens: u64,
    /// KV bytes resident in the window.
    pub resident_kv_bytes: u64,
    /// Prompt tokens whose KV is held on the host in prefix pages.
    pub host_prefix_tokens: u64,
    /// Host KV bytes for the prefix.
    pub host_prefix_kv_bytes: u64,
    /// Prefix pages followed by the resident window page; together they
    /// cover every prompt token exactly once.
    pub pages: Vec<PrefixPage>,
}

/// The named refusal for the in-process `llama.cpp` wrapper, which exposes
/// no chunked-prefix attention (see the module design record).
#[must_use]
pub fn llama_cpp_refusal(prompt_tokens: usize, n_ctx: u32) -> PagedKvRefusal {
    let n_ctx_usize = usize::try_from(n_ctx).unwrap_or(usize::MAX);
    PagedKvRefusal::VendorUnavailable {
        prompt_tokens,
        n_ctx,
        over_tokens: prompt_tokens.saturating_sub(n_ctx_usize),
    }
}

/// Plan a paged restore for an over-budget prompt given the backend's
/// vendor capabilities.
///
/// Under budget (`prompt_len <= n_ctx`): `Ok(None)` - no restore needed.
/// Over budget: refuses by name unless the backend can page attention and
/// the flash-attention head-dim divisibility check is satisfied (or flash
/// attention is disabled); also refuses when the host prefix exceeds
/// `host_kv_budget_bytes`. Never returns a truncating plan.
///
/// `vram_budget_bytes` sizes the resident window when non-zero (with
/// `per_token_bytes`); `0` means the resident window is `n_ctx`.
pub fn plan_paged_restore(
    prompt_len: usize,
    n_ctx: u32,
    vram_budget_bytes: u64,
    per_token_bytes: u64,
    host_kv_budget_bytes: u64,
    caps: VendorPagingCaps,
) -> Result<Option<PagedPrefixPlan>, PagedKvRefusal> {
    let n_ctx_usize = usize::try_from(n_ctx).unwrap_or(usize::MAX);
    if prompt_len <= n_ctx_usize {
        return Ok(None);
    }
    if !caps.chunked_attention {
        return Err(llama_cpp_refusal(prompt_len, n_ctx));
    }
    match caps.flash_attn_head_dim {
        FlashAttnHeadDimCheck::Divisible | FlashAttnHeadDimCheck::Disabled => {}
        FlashAttnHeadDimCheck::Indivisible => {
            return Err(PagedKvRefusal::FlashAttnHeadDim {
                detail: "n_embd_head_k/v is not divisible by ggml_blck_size(type_k/v) on at \
                         least one layer",
            });
        }
        FlashAttnHeadDimCheck::NotExposed => {
            return Err(PagedKvRefusal::FlashAttnHeadDim {
                detail: "the wrapper exposes no per-layer head dims or cache block size",
            });
        }
    }
    let page_cap = u64::from(n_ctx).max(1);
    let budget_window = if vram_budget_bytes > 0 && per_token_bytes > 0 {
        (vram_budget_bytes / per_token_bytes).max(1)
    } else {
        page_cap
    };
    let window_tokens = budget_window.min(page_cap);
    let resident_tokens = usize::try_from(window_tokens)
        .unwrap_or(usize::MAX)
        .min(prompt_len);
    let host_prefix_tokens = prompt_len.saturating_sub(resident_tokens);
    let host_prefix_u64 = u64::try_from(host_prefix_tokens).unwrap_or(u64::MAX);
    let resident_u64 = u64::try_from(resident_tokens).unwrap_or(u64::MAX);
    let host_prefix_kv_bytes = host_prefix_u64.saturating_mul(per_token_bytes);
    if host_kv_budget_bytes > 0 && host_prefix_kv_bytes > host_kv_budget_bytes {
        return Err(PagedKvRefusal::HostKvBudgetExceeded {
            host_prefix_kv_bytes,
            host_kv_budget_bytes,
        });
    }
    let page_len = usize::try_from(window_tokens.min(page_cap).max(1)).unwrap_or(usize::MAX);
    let mut pages = Vec::new();
    let mut start = 0_usize;
    while start < host_prefix_tokens {
        let end = start.saturating_add(page_len).min(host_prefix_tokens);
        pages.push(PrefixPage { start, end });
        start = end;
    }
    pages.push(PrefixPage {
        start: host_prefix_tokens,
        end: prompt_len,
    });
    Ok(Some(PagedPrefixPlan {
        prompt_tokens: prompt_len,
        n_ctx,
        window_tokens,
        resident_kv_bytes: resident_u64.saturating_mul(per_token_bytes),
        host_prefix_tokens: host_prefix_u64,
        host_prefix_kv_bytes,
        pages,
    }))
}

/// Attention-coverage evidence for one restored over-budget prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttendedPrefix {
    /// Prompt token positions attended during the request, in prompt order.
    pub positions: Vec<usize>,
}

impl AttendedPrefix {
    /// True when every prompt token in `plan` stayed in attention (and no
    /// position was attended twice).
    #[must_use]
    pub fn covers_every_token(&self, plan: &PagedPrefixPlan) -> bool {
        self.positions.len() == plan.prompt_tokens
            && self.positions.iter().copied().eq(0..plan.prompt_tokens)
    }
}

/// Backend capability for paged prefix attention. No production backend
/// implements this today: `llama-cpp-4 0.12.0` is whole-sequence-only (see
/// the module design record). A deterministic stub implements it in tests
/// to prove token coverage and the per-page `n_ctx` bound.
pub trait PagedPrefixAttention {
    /// Restore the host-held prefix pages for `plan` and attend to every
    /// prompt token in the resident context.
    fn restore_and_attend(
        &mut self,
        plan: &PagedPrefixPlan,
    ) -> Result<AttendedPrefix, PagedKvRefusal>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_spill::{KvSpill, plan_prompt_kv};

    const CAPABLE: VendorPagingCaps = VendorPagingCaps {
        chunked_attention: true,
        whole_sequence_state_only: false,
        partial_only_swa_recurrent_only: false,
        flash_attn_head_dim: FlashAttnHeadDimCheck::Divisible,
    };

    /// Deterministic paged-attention stub: restores each page into an
    /// `n_ctx`-cell resident buffer one at a time (refusing any page that
    /// exceeds `n_ctx`), accumulating attention over every restored token.
    struct StubPagedBackend {
        n_ctx: u32,
        resident: Vec<usize>,
    }

    impl StubPagedBackend {
        fn new(n_ctx: u32) -> Self {
            Self {
                n_ctx,
                resident: Vec::new(),
            }
        }
    }

    impl PagedPrefixAttention for StubPagedBackend {
        fn restore_and_attend(
            &mut self,
            plan: &PagedPrefixPlan,
        ) -> Result<AttendedPrefix, PagedKvRefusal> {
            let n_ctx = usize::try_from(self.n_ctx).unwrap_or(usize::MAX);
            let mut positions = Vec::with_capacity(plan.prompt_tokens);
            for page in &plan.pages {
                if page.len() > n_ctx {
                    return Err(PagedKvRefusal::CellCountExceedsContext {
                        cell_count: page.len(),
                        n_ctx: self.n_ctx,
                    });
                }
                // Restore one page into the resident buffer (bounded by
                // n_ctx cells), then attend over its KV.
                self.resident.clear();
                self.resident.extend(page.start..page.end);
                positions.extend(self.resident.iter().copied());
            }
            Ok(AttendedPrefix { positions })
        }
    }

    #[test]
    fn stub_paged_restore_attends_every_over_budget_prefix_token() {
        // 1024-token prompt against a 512-cell context and a 128-token
        // resident window: the 896-token prefix is paged on the host while
        // the last 128 tokens stay resident.
        let per_token = 64;
        let vram_budget = 128 * per_token;
        let plan = plan_paged_restore(1024, 512, vram_budget, per_token, 0, CAPABLE)
            .expect("capable backend plans a paged restore")
            .expect("over-budget prompt plans pages");
        assert_eq!(plan.prompt_tokens, 1024);
        assert_eq!(plan.window_tokens, 128);
        assert_eq!(plan.host_prefix_tokens, 896);
        assert_eq!(plan.host_prefix_kv_bytes, 896 * per_token);
        assert_eq!(plan.resident_kv_bytes, 128 * per_token);
        assert!(plan.pages.len() > 1, "prefix must be paged");
        let n_ctx = usize::try_from(plan.n_ctx).unwrap_or(usize::MAX);
        assert!(plan.pages.iter().all(|page| page.len() <= n_ctx));
        // Pages partition the prompt: no gaps, no overlap.
        let mut next = 0_usize;
        for page in &plan.pages {
            assert_eq!(page.start, next, "pages must be contiguous");
            assert!(!page.is_empty());
            next = page.end;
        }
        assert_eq!(next, 1024);

        let mut stub = StubPagedBackend::new(plan.n_ctx);
        let attended = stub
            .restore_and_attend(&plan)
            .expect("stub restores and attends the prefix");
        assert_eq!(attended.positions.len(), 1024);
        assert!(attended.covers_every_token(&plan));
        // The resident buffer never exceeds n_ctx during paging.
        assert!(stub.resident.len() <= n_ctx);
    }

    #[test]
    fn stub_refuses_a_page_over_the_n_ctx_cell_limit() {
        let mut plan = plan_paged_restore(1024, 512, 128 * 64, 64, 0, CAPABLE)
            .expect("plan")
            .expect("over-budget");
        // Simulate a broken plan with one page larger than n_ctx.
        plan.pages = vec![PrefixPage {
            start: 0,
            end: 1024,
        }];
        let mut stub = StubPagedBackend::new(plan.n_ctx);
        let refusal = stub
            .restore_and_attend(&plan)
            .expect_err("cell_count > n_ctx must be refused");
        assert_eq!(
            refusal,
            PagedKvRefusal::CellCountExceedsContext {
                cell_count: 1024,
                n_ctx: 512,
            }
        );
        assert!(refusal.to_string().contains("cell_count > n_ctx"));
    }

    #[test]
    fn vendor_without_chunked_attention_refuses_by_name_with_prefix_and_budget() {
        let refusal = plan_paged_restore(600, 512, 0, 64, 0, VendorPagingCaps::LLAMA_CPP_0_12)
            .expect_err("llama.cpp wrapper cannot page a prefix");
        assert_eq!(
            refusal,
            PagedKvRefusal::VendorUnavailable {
                prompt_tokens: 600,
                n_ctx: 512,
                over_tokens: 88,
            }
        );
        let message = refusal.to_string();
        assert!(
            message.contains("prompt prefix of 600 token(s)"),
            "{message}"
        );
        assert!(message.contains("exceeds n_ctx 512"), "{message}");
        assert!(message.contains("88 token(s)"), "{message}");
        assert!(message.contains("whole-sequence state_seq_*"), "{message}");
        assert!(message.contains("cell_count > n_ctx"), "{message}");
        assert!(message.contains("PARTIAL_ONLY"), "{message}");
        assert!(message.contains("FEAT-llm-paged-kv-restore"), "{message}");
        assert!(
            message.contains("refusing rather than truncating"),
            "{message}"
        );
    }

    #[test]
    fn flash_attn_head_dim_refuses_when_not_divisible_or_unverifiable() {
        for check in [
            FlashAttnHeadDimCheck::Indivisible,
            FlashAttnHeadDimCheck::NotExposed,
        ] {
            let caps = VendorPagingCaps {
                flash_attn_head_dim: check,
                ..CAPABLE
            };
            let refusal = plan_paged_restore(600, 512, 0, 64, 0, caps)
                .expect_err("unverified head-dim divisibility must refuse");
            assert!(matches!(refusal, PagedKvRefusal::FlashAttnHeadDim { .. }));
            let message = refusal.to_string();
            assert!(message.contains("ggml_blck_size"), "{message}");
            assert!(message.contains("FEAT-llm-paged-kv-restore"), "{message}");
        }
        // Flash attention explicitly disabled skips the divisibility rule.
        let caps = VendorPagingCaps {
            flash_attn_head_dim: FlashAttnHeadDimCheck::Disabled,
            ..CAPABLE
        };
        assert!(
            plan_paged_restore(600, 512, 0, 64, 0, caps)
                .expect("disabled flash attention plans")
                .is_some()
        );
    }

    #[test]
    fn host_kv_ceiling_refuses_an_oversized_prefix() {
        let refusal = plan_paged_restore(1024, 512, 0, 64, 1000, CAPABLE)
            .expect_err("host prefix over ceiling must refuse");
        assert!(matches!(
            refusal,
            PagedKvRefusal::HostKvBudgetExceeded { .. }
        ));
        assert!(refusal.to_string().contains("host KV budget"));
    }

    #[test]
    fn under_budget_needs_no_paged_restore() {
        assert_eq!(
            plan_paged_restore(512, 512, 0, 64, 0, VendorPagingCaps::LLAMA_CPP_0_12),
            Ok(None)
        );
    }

    #[test]
    fn paged_restore_policy_refuses_by_name_in_llama_wrapper_and_keeps_default() {
        // The default policy is untouched.
        assert_eq!(KvSpill::default(), KvSpill::Refuse);
        let err = plan_prompt_kv(KvSpill::Refuse, 600, 512, 64, 0)
            .expect_err("default refuses over budget");
        assert_eq!(err, "prompt (600 tokens) fills n_ctx (512)");
        // Paged-restore opt-in refuses by name with prefix/budget, never
        // silently falls back to lossy DropOldest or truncation.
        let err = plan_prompt_kv(KvSpill::PagedRestore, 600, 512, 64, 0)
            .expect_err("paged restore is unavailable in the llama.cpp wrapper");
        assert!(err.contains("paged KV restore unavailable"), "{err}");
        assert!(err.contains("prompt prefix of 600 token(s)"), "{err}");
        assert!(err.contains("n_ctx 512"), "{err}");
        assert!(err.contains("refusing rather than truncating"), "{err}");
        // Under budget it is a no-op like the other policies.
        assert_eq!(
            plan_prompt_kv(KvSpill::PagedRestore, 100, 512, 64, 0),
            Ok(None)
        );
        assert_eq!(
            KvSpill::parse(KvSpill::PagedRestore.label()),
            Some(KvSpill::PagedRestore)
        );
        assert_eq!(KvSpill::PagedRestore.label(), "paged_restore");
    }
}
