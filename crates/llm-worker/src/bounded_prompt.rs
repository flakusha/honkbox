//! Decision gate for the bounded full-prompt fallback
//! (FEAT-llm-bounded-full-prompt-fallback).
//!
//! The landed `DropOldest` contract ([`super::kv_spill`]) is lossy: tokens
//! dropped from the resident window are permanently out of attention. This
//! module is the gate that records, with arithmetic bounds instead of perf
//! claims, which fallback technique could restore full-prompt semantics
//! inside `[models] vram_budget_bytes`:
//!
//! - **Bounded CPU full-context replay** is provably unsound for over-budget
//!   prompts: the replay context must hold the whole prompt KV on the host,
//!   and the transfer into the budgeted request context is that same KV byte
//!   count ([`cpu_replay_bound`]). If the full prompt KV exceeded the VRAM
//!   budget — which is the definition of over-budget — the transfer exceeds
//!   it too, so replay cannot respect the budget exactly when a fallback is
//!   needed. The bound is checked in [`cpu_replay_bound_is_sound`].
//! - **Chunked-prefix attention** keeps a bounded resident KV window and
//!   streams attention over host-held prefix KV. It can preserve full-prompt
//!   semantics inside the budget ([`chunked_prefix_plan`]), but requires
//!   vendor attention/paging work that does not exist today
//!   (FEAT-llm-paged-kv-restore). Until it lands,
//!   [`bounded_prompt_decision`] refuses by name and the default
//!   [`super::kv_spill::KvSpill::Refuse`] contract stays unchanged.
//!
//! No prompt token is silently dropped by any decision returned here, and no
//! fallback is implemented in this module: it only records the decision and
//! its bounds. The paged-restore capability boundary, named refusals and
//! vendor-change design record live in [`super::paged_kv`].

/// The KV bytes a full-context CPU replay must hold on the host and transfer
/// into the budgeted request context.
///
/// Both are the full prompt KV: the replay context sizes to the whole
/// prompt, and the wrapper whole-sequence state restore
/// (`state_seq_set_data_ext`) replaces a sequence state, so the transfer
/// carries every prompt token KV.
#[must_use]
pub struct CpuReplayBound {
    /// Host memory held by the whole-prompt replay context.
    pub host_kv_bytes: u64,
    /// Bytes transferred into the budgeted request context; sound only when
    /// this fits `[models] vram_budget_bytes`.
    pub transfer_bytes: u64,
}

/// The replay bound for a `prompt_len`-token prompt at `per_token_bytes` of
/// KV per token (the conservative [`super::kv_cache_bytes_per_token`]
/// estimate).
pub fn cpu_replay_bound(prompt_len: usize, per_token_bytes: u64) -> CpuReplayBound {
    let kv = u64::try_from(prompt_len)
        .unwrap_or(u64::MAX)
        .saturating_mul(per_token_bytes);
    CpuReplayBound {
        host_kv_bytes: kv,
        transfer_bytes: kv,
    }
}

/// Whether CPU full-context replay can serve a prompt inside
/// `vram_budget_bytes`: only when the full prompt KV already fits the
/// budget, i.e. exactly when no fallback is needed. This is the proof that
/// replay is unsound as an over-budget fallback.
#[must_use]
pub fn cpu_replay_bound_is_sound(transfer_bytes: u64, vram_budget_bytes: u64) -> bool {
    transfer_bytes <= vram_budget_bytes
}

/// The bounded chunked-prefix plan: a resident window sized by the VRAM
/// budget, the rest of the prompt KV held on the host and streamed through
/// attention window by window.
#[derive(Debug, Clone, PartialEq, Eq)]
#[must_use]
pub struct ChunkedPrefixPlan {
    /// Tokens in the resident window (`vram_budget_bytes / per_token_bytes`,
    /// at least 1).
    pub window_tokens: u64,
    /// KV bytes resident in the window (never above the budget).
    pub resident_kv_bytes: u64,
    /// Prompt tokens whose KV is held on the host, streamed one window at a
    /// time.
    pub host_prefix_tokens: u64,
    /// KV bytes held on the host; must fit the operator host KV budget.
    pub host_prefix_kv_bytes: u64,
}

/// The chunked-prefix plan for an over-budget prompt, or `None` when the
/// per-token KV estimate is zero and no window can be sized.
#[must_use]
pub fn chunked_prefix_plan(
    prompt_len: usize,
    vram_budget_bytes: u64,
    per_token_bytes: u64,
) -> Option<ChunkedPrefixPlan> {
    if per_token_bytes == 0 {
        return None;
    }
    let prompt_len = u64::try_from(prompt_len).unwrap_or(u64::MAX);
    let window_tokens = (vram_budget_bytes / per_token_bytes).max(1);
    let resident_tokens = window_tokens.min(prompt_len);
    let host_prefix_tokens = prompt_len.saturating_sub(resident_tokens);
    Some(ChunkedPrefixPlan {
        window_tokens,
        resident_kv_bytes: resident_tokens.saturating_mul(per_token_bytes),
        host_prefix_tokens,
        host_prefix_kv_bytes: host_prefix_tokens.saturating_mul(per_token_bytes),
    })
}

/// The recorded decision for one prompt inside `[models] vram_budget_bytes`.
///
/// - [`PromptFallbackDecision::FitsBudget`]: no fallback is needed; the
///   landed contracts apply unchanged.
/// - [`PromptFallbackDecision::ChunkedPrefix`]: full-prompt semantics are
///   preservable inside the budget, but only once the vendor attention work
///   lands — callers must refuse until then.
/// - [`PromptFallbackDecision::Refuse`]: names why no bounded technique can
///   serve this prompt; never a silent truncation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptFallbackDecision {
    /// The full prompt KV fits the VRAM budget.
    FitsBudget,
    /// Chunked-prefix attention is the only bounded technique for this
    /// prompt; gated on vendor attention work.
    ChunkedPrefix(ChunkedPrefixPlan),
    /// Named refusal; the reason names the exceeded bound.
    Refuse {
        /// Names the exceeded bound and the unavailable technique.
        reason: String,
    },
}

/// Decide the bounded full-prompt fallback for one prompt.
///
/// `per_token_bytes` is the conservative [`super::kv_cache_bytes_per_token`]
/// estimate; `host_kv_budget_bytes` caps the host-held prefix KV (0 = no
/// declared host ceiling); `vendor_chunked_attention` is false today — it
/// becomes true only when the FEAT-llm-paged-kv-restore vendor work lands.
#[must_use]
pub fn bounded_prompt_decision(
    prompt_len: usize,
    vram_budget_bytes: u64,
    per_token_bytes: u64,
    host_kv_budget_bytes: u64,
    vendor_chunked_attention: bool,
) -> PromptFallbackDecision {
    let full_prompt_kv = u64::try_from(prompt_len)
        .unwrap_or(u64::MAX)
        .saturating_mul(per_token_bytes);
    // No declared ceiling, or nothing to estimate: no fallback decision.
    if vram_budget_bytes == 0 || per_token_bytes == 0 || full_prompt_kv <= vram_budget_bytes {
        return PromptFallbackDecision::FitsBudget;
    }
    if !vendor_chunked_attention {
        let over = full_prompt_kv - vram_budget_bytes;
        return PromptFallbackDecision::Refuse {
            reason: format!(
                "no bounded full-prompt fallback is available: bounded CPU full-context replay \
                 transfers {full_prompt_kv} bytes of full-prompt KV into the budgeted context, \
                 {over} bytes over the {vram_budget_bytes}-byte vram_budget_bytes, so replay \
                 cannot preserve full-prompt semantics inside the budget; chunked-prefix \
                 attention requires vendor attention/paging work that has not landed \
                 (FEAT-llm-paged-kv-restore); the default Refuse contract stands"
            ),
        };
    }
    let Some(plan) = chunked_prefix_plan(prompt_len, vram_budget_bytes, per_token_bytes) else {
        return PromptFallbackDecision::Refuse {
            reason: "no bounded full-prompt fallback is available: the per-token KV estimate \
                     is zero, so no window can be sized"
                .to_string(),
        };
    };
    if host_kv_budget_bytes > 0 && plan.host_prefix_kv_bytes > host_kv_budget_bytes {
        return PromptFallbackDecision::Refuse {
            reason: format!(
                "chunked-prefix attention exceeds the host KV budget: the prefix needs {} \
                 bytes but the host ceiling is {host_kv_budget_bytes}",
                plan.host_prefix_kv_bytes
            ),
        };
    }
    PromptFallbackDecision::ChunkedPrefix(plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BUDGET: u64 = 4_096;
    const PER_TOKEN: u64 = 32;

    #[test]
    fn replay_bound_is_unsound_exactly_when_the_prompt_is_over_budget() {
        // Under budget: replay would be sound, but no fallback is needed.
        let under = cpu_replay_bound(100, PER_TOKEN);
        assert_eq!(under.transfer_bytes, 3_200);
        assert!(cpu_replay_bound_is_sound(under.transfer_bytes, BUDGET));
        // Over budget: the transfer carries the whole prompt KV and
        // exceeds the budget by construction — replay is unsound exactly
        // when a fallback is needed.
        let over = cpu_replay_bound(1_000, PER_TOKEN);
        assert_eq!(over.transfer_bytes, 32_000);
        assert!(!cpu_replay_bound_is_sound(over.transfer_bytes, BUDGET));
    }

    #[test]
    fn fits_budget_needs_no_fallback() {
        assert_eq!(
            bounded_prompt_decision(100, BUDGET, PER_TOKEN, 0, false),
            PromptFallbackDecision::FitsBudget
        );
        // No declared ceiling: no decision to make.
        assert_eq!(
            bounded_prompt_decision(1_000, 0, PER_TOKEN, 0, false),
            PromptFallbackDecision::FitsBudget
        );
    }

    #[test]
    fn over_budget_refuses_by_name_until_vendor_attention_lands() {
        let decision = bounded_prompt_decision(1_000, BUDGET, PER_TOKEN, 0, false);
        let PromptFallbackDecision::Refuse { reason } = decision else {
            panic!("over-budget prompt must refuse while vendor attention is absent");
        };
        assert!(reason.contains("replay"));
        assert!(reason.contains("FEAT-llm-paged-kv-restore"));
        assert!(reason.contains("27904 bytes over"));
    }

    #[test]
    fn vendor_available_yields_a_bounded_chunked_plan() {
        let decision = bounded_prompt_decision(1_000, BUDGET, PER_TOKEN, 0, true);
        let PromptFallbackDecision::ChunkedPrefix(plan) = decision else {
            panic!("vendor-available gate must plan chunked-prefix attention");
        };
        assert_eq!(plan.window_tokens, BUDGET / PER_TOKEN); // 128
        assert_eq!(plan.resident_kv_bytes, 128 * PER_TOKEN);
        assert!(plan.resident_kv_bytes <= BUDGET);
        assert_eq!(plan.host_prefix_tokens, 1_000 - 128);
        assert_eq!(plan.host_prefix_kv_bytes, 872 * PER_TOKEN);
    }

    #[test]
    fn host_ceiling_refuses_an_oversized_prefix_by_name() {
        let decision = bounded_prompt_decision(1_000, BUDGET, PER_TOKEN, 1_000, true);
        let PromptFallbackDecision::Refuse { reason } = decision else {
            panic!("prefix over the host ceiling must refuse");
        };
        assert!(reason.contains("host KV budget"));
    }
}
