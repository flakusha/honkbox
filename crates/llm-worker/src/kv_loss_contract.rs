//! The observable KV-loss contract (TASK-llm-kv-loss-contract-e2e).
//!
//! These assertions pin what a caller can observe about the lossy
//! `DropOldest` mode:
//!
//! - the response-path report NAMES the permanently dropped tokens (never
//!   a restored prefix), and its counts match the plan,
//! - the retired `spill_ram` label is rejected,
//! - the default `Refuse` still fails by name, byte-identical to the
//!   historical `prompt (N tokens) fills n_ctx (M)` message,
//! - the diagnostic snapshot is diagnostic only: it is deleted with the
//!   run, so nothing can restore a prefix from it.
//!
//! When `FEAT-llm-paged-kv-restore.md` lands, FLIP this contract (warn
//! only on genuinely lost tokens, fail when restore is unavailable)
//! rather than keeping silent truncation under the old name.

use super::LlmOptions;
use super::kv_spill::{KvSpill, SpillFile, plan_prompt_kv};

/// The default `Refuse` policy still fails by name, byte-identical to the
/// historical message (`prompt (600 tokens) fills n_ctx (512)`).
#[test]
fn default_refuse_fails_by_name_unchanged() {
    assert_eq!(LlmOptions::default().kv_spill, KvSpill::Refuse);
    let err = plan_prompt_kv(KvSpill::Refuse, 600, 512, 64, 0).expect_err("over budget");
    assert_eq!(err, "prompt (600 tokens) fills n_ctx (512)");
}

/// The retired `spill_ram` label is rejected: it implied a restore that
/// never happened.
#[test]
fn old_spill_ram_label_is_rejected() {
    assert_eq!(KvSpill::parse("spill_ram"), None);
    assert_eq!(KvSpill::parse("drop_oldest"), Some(KvSpill::DropOldest));
    assert_eq!(KvSpill::parse("refuse"), Some(KvSpill::Refuse));
}

/// The `DropOldest` response-path report names the permanently dropped
/// tokens (and their bytes) instead of implying a restored prefix; the
/// counts match the plan.
#[test]
fn drop_oldest_report_names_the_permanently_dropped_tokens() {
    let plan = plan_prompt_kv(KvSpill::DropOldest, 600, 512, 64, 0)
        .expect("drop_oldest accepts over budget")
        .expect("plan present");
    let stats = plan.stats();
    assert_eq!(stats.events, 1);
    assert_eq!(stats.tokens_spilled, plan.tokens_spilled);
    assert_eq!(stats.pages, plan.pages);
    assert_eq!(stats.bytes, plan.spill_bytes);
    let warning = stats.loss_warning();
    assert!(
        warning.contains("permanently dropped 88 oldest prompt token(s)"),
        "{warning}"
    );
    assert!(warning.contains("not restored"), "{warning}");
    assert!(warning.contains("5632 bytes"), "{warning}");
}

/// The diagnostic snapshot is diagnostic only: it is deleted with the
/// run, so no later step can restore a prefix from it.
#[test]
fn diagnostic_snapshot_is_never_a_restored_prefix() {
    let spill = SpillFile::create("kv-loss-contract").expect("spill file created");
    let path = spill.path().to_path_buf();
    spill.write(b"kv snapshot bytes").expect("snapshot written");
    assert!(
        path.exists(),
        "the diagnostic snapshot exists during the run"
    );
    drop(spill);
    assert!(
        !path.exists(),
        "the diagnostic snapshot is gone with the run"
    );
}
