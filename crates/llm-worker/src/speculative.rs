//! Opt-in CPU ngram-mod speculative decoding hook.
//!
//! The caller feeds emitted token ids into a bounded ngram table; the draft
//! loop then proposes continuation tokens from the most recent suffix and
//! compares them, in order, against a supplied verifier token stream. Tokens
//! are the worker's unsigned token ids (`u32`, as surfaced by
//! `ChatResponse::tokens` counts), and bad input uses the worker's
//! `LlmError::InvalidRequest` convention.
//!
//! Production enables it through [`crate::LlmOptions::speculative`]; the
//! default is off. The hook only proposes tokens: the generation loop emits
//! verifier tokens unchanged and reports the accepted draft prefix plus the
//! first [`Rejection`] through a caller-supplied reporter.
//!
//! Candidates per suffix are kept in **first-seen (insertion) order**, with
//! duplicates ignored and at most [`MAX_CANDIDATES`] entries; the table itself
//! is FIFO-bounded at [`MAX_ENTRIES`]. Acceptance is greedy exact equality
//! against the verifier token at the same index: no RNG, no randomness seed,
//! and no probability inputs (so there is no non-finite-probability surface).
//! A mismatch stops drafting; [`DraftOutcome::accepted`] is the exact accepted
//! prefix of [`DraftOutcome::drafted`].

use crate::LlmError;

/// Worker token id representation (unsigned, matching generation counts).
pub type Token = u32;

/// Largest supported ngram order.
pub const MAX_N: usize = 8;
/// Largest supported recent-token history.
pub const MAX_HISTORY: usize = 512;
/// Largest supported draft length per call.
pub const MAX_K: usize = 16;
/// Per-suffix candidate cap.
pub const MAX_CANDIDATES: usize = 8;
/// Total suffix entries retained before FIFO eviction.
pub const MAX_ENTRIES: usize = 4096;

fn invalid(message: impl std::fmt::Display) -> LlmError {
    LlmError::InvalidRequest(format!("speculative decoding: {message}"))
}

/// ponytail: linear shift on history overflow; swap for a ring buffer only if
/// the history bound grows past a few hundred tokens.
fn push_bounded(tokens: &mut Vec<Token>, token: Token, max: usize) {
    tokens.push(token);
    if tokens.len() > max {
        tokens.remove(0);
    }
}

/// Shape of the ngram table: suffix order and recent-history bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NgramConfig {
    /// Number of trailing tokens forming a lookup suffix (`1..=MAX_N`).
    pub n: usize,
    /// Number of recent tokens retained (`n..=MAX_HISTORY`).
    pub max_history: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Entry {
    suffix: Vec<Token>,
    candidates: Vec<Token>,
}

/// Insertion-ordered suffix → continuation-token table with bounded history.
#[derive(Debug, Clone)]
pub struct NgramTable {
    config: NgramConfig,
    history: Vec<Token>,
    entries: Vec<Entry>,
}

impl NgramTable {
    /// Validate the shape and create an empty table.
    pub fn new(config: NgramConfig) -> Result<Self, LlmError> {
        if config.n == 0 {
            return Err(invalid("ngram order n must be non-zero"));
        }
        if config.n > MAX_N {
            return Err(invalid(format!(
                "ngram order n {} exceeds {MAX_N}",
                config.n
            )));
        }
        if config.max_history < config.n {
            return Err(invalid(format!(
                "history bound {} must be at least ngram order {}",
                config.max_history, config.n
            )));
        }
        if config.max_history > MAX_HISTORY {
            return Err(invalid(format!(
                "history bound {} exceeds {MAX_HISTORY}",
                config.max_history
            )));
        }
        Ok(Self {
            config,
            history: Vec::new(),
            entries: Vec::new(),
        })
    }

    /// The retained recent tokens, oldest first.
    #[must_use]
    pub fn history(&self) -> &[Token] {
        &self.history
    }

    /// Learn one continuation: the previous `n` tokens map to `token`.
    pub fn observe(&mut self, token: Token) {
        if self.history.len() >= self.config.n {
            let start = self.history.len() - self.config.n;
            let suffix = self.history[start..].to_vec();
            self.learn(&suffix, token);
        }
        push_bounded(&mut self.history, token, self.config.max_history);
    }

    fn learn(&mut self, suffix: &[Token], next: Token) {
        if let Some(index) = self
            .entries
            .iter()
            .position(|entry| entry.suffix.as_slice() == suffix)
        {
            let candidates = &mut self.entries[index].candidates;
            if !candidates.contains(&next) && candidates.len() < MAX_CANDIDATES {
                candidates.push(next);
            }
            return;
        }
        if self.entries.len() == MAX_ENTRIES {
            self.entries.remove(0);
        }
        self.entries.push(Entry {
            suffix: suffix.to_vec(),
            candidates: vec![next],
        });
    }

    /// Continuation tokens for an exact suffix, in first-seen order.
    /// A suffix of the wrong length is an error; an unseen suffix is empty.
    pub fn candidates(&self, suffix: &[Token]) -> Result<&[Token], LlmError> {
        if suffix.len() != self.config.n {
            return Err(invalid(format!(
                "suffix length {} must equal ngram order {}",
                suffix.len(),
                self.config.n
            )));
        }
        Ok(self
            .entries
            .iter()
            .find(|entry| entry.suffix.as_slice() == suffix)
            .map_or(&[], |entry| entry.candidates.as_slice()))
    }

    /// Draft up to `k` tokens from `history` and greedily verify them.
    ///
    /// The verifier token at index `i` is compared to the `i`-th draft token.
    /// Matching tokens are appended to the draft context (so the next suffix
    /// slides forward); the first mismatch ends drafting. If the verifier
    /// stream is shorter than `k`, drafting stops at its end with no rejection.
    pub fn draft(
        &self,
        history: &[Token],
        verifier: &[Token],
        k: usize,
    ) -> Result<DraftOutcome, LlmError> {
        if k == 0 {
            return Err(invalid("draft length k must be non-zero"));
        }
        if k > MAX_K {
            return Err(invalid(format!("draft length k {k} exceeds {MAX_K}")));
        }
        if history.is_empty() {
            return Err(invalid("history is empty"));
        }
        if history.len() < self.config.n {
            return Err(invalid(format!(
                "history length {} is shorter than ngram order {}",
                history.len(),
                self.config.n
            )));
        }
        if history.len() > self.config.max_history {
            return Err(invalid(format!(
                "history length {} exceeds bound {}",
                history.len(),
                self.config.max_history
            )));
        }

        let mut context = history.to_vec();
        let mut drafted = Vec::new();
        let mut accepted_len = 0;
        let mut rejection = None;
        for (index, verified) in verifier.iter().take(k).enumerate() {
            let start = context.len() - self.config.n;
            let Some(&candidate) = self.candidates(&context[start..])?.first() else {
                break;
            };
            drafted.push(candidate);
            if candidate == *verified {
                accepted_len += 1;
                push_bounded(&mut context, candidate, self.config.max_history);
            } else {
                rejection = Some(Rejection {
                    index,
                    drafted: candidate,
                    verified: *verified,
                });
                break;
            }
        }
        let accepted = drafted[..accepted_len].to_vec();
        Ok(DraftOutcome {
            drafted,
            accepted,
            rejection,
        })
    }
}

/// First verifier disagreement with a drafted token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rejection {
    /// Zero-based draft index where the verifier disagreed.
    pub index: usize,
    /// Token the ngram draft proposed.
    pub drafted: Token,
    /// Token the verifier produced at that index.
    pub verified: Token,
}

/// Result of one draft loop: proposals plus the exact accepted prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftOutcome {
    /// Tokens proposed, in order (at most `k`).
    pub drafted: Vec<Token>,
    /// Prefix of `drafted` the verifier accepted.
    pub accepted: Vec<Token>,
    /// First mismatch, if any; `None` means all drafted tokens were accepted.
    pub rejection: Option<Rejection>,
}

/// Opt-in shape for the production hook: table geometry plus draft length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeculativeConfig {
    /// Ngram table geometry (order and retained-history bound).
    pub table: NgramConfig,
    /// Maximum tokens drafted per verification window (`1..=MAX_K`).
    pub k: usize,
}

/// Production hook: owns the ngram table and reports every verification.
#[derive(Debug, Clone)]
pub struct SpeculativeHook {
    config: SpeculativeConfig,
    table: NgramTable,
    report: fn(&DraftOutcome),
}

impl SpeculativeHook {
    /// Validate `config` and bind the outcome reporter.
    pub fn new(config: SpeculativeConfig, report: fn(&DraftOutcome)) -> Result<Self, LlmError> {
        if !(1..=MAX_K).contains(&config.k) {
            return Err(invalid(format!(
                "draft length k {} must be in 1..={MAX_K}",
                config.k
            )));
        }
        Ok(Self {
            table: NgramTable::new(config.table)?,
            config,
            report,
        })
    }

    /// Maximum tokens drafted per verification window.
    #[must_use]
    pub fn k(&self) -> usize {
        self.config.k
    }

    /// Retained recent token ids, oldest first.
    #[must_use]
    pub fn history(&self) -> &[Token] {
        self.table.history()
    }

    /// Learn one emitted token id.
    pub fn observe(&mut self, token: Token) {
        self.table.observe(token);
    }

    /// Verify one window of verifier token ids and report its outcome.
    ///
    /// The window is checked against the table as it stands before those
    /// tokens are observed; the caller observes emitted ids separately.
    /// During warm-up (history shorter than the configured order) the
    /// outcome is empty. Drafted tokens are proposals only — the caller
    /// emits the verifier tokens unchanged.
    pub fn verify(&self, verifier: &[Token]) -> Result<DraftOutcome, LlmError> {
        if verifier.is_empty() {
            return Err(invalid("verifier window is empty"));
        }
        if verifier.len() > self.config.k {
            return Err(invalid(format!(
                "verifier window {} exceeds k {}",
                verifier.len(),
                self.config.k
            )));
        }
        let outcome = if self.table.history().len() >= self.config.table.n {
            self.table
                .draft(self.table.history(), verifier, self.config.k)?
        } else {
            DraftOutcome {
                drafted: Vec::new(),
                accepted: Vec::new(),
                rejection: None,
            }
        };
        (self.report)(&outcome);
        Ok(outcome)
    }
}

#[cfg(test)]
#[path = "speculative/tests.rs"]
mod tests;
