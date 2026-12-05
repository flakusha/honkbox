//! Ledger contract (`TASK-image-ops-idempotency-isolation`): the
//! `(consumer, grant, attempt)` triple is the whole key, a changed command
//! reports both digests, and eviction (idle age, then least-recently-used
//! under the entry budget) makes a reused key execute honestly again.

use std::sync::Arc;
use std::time::{Duration, Instant};

use salvo::http::StatusCode;

use super::{
    IMAGE_OP_DEDUP_MAX_ENTRIES, IMAGE_OP_DEDUP_TTL, ImageOpDedup, ImageOpDedupEntry, ImageOpKey,
    ImageOpReservation, ImageOpSettled,
};

fn key(consumer: &str, grant: &str, attempt: &str) -> ImageOpKey {
    ImageOpKey {
        consumer: consumer.to_owned(),
        grant: grant.to_owned(),
        attempt: attempt.to_owned(),
    }
}

/// A canonical command digest with a recognizable byte pattern.
fn digest(byte: u8) -> [u8; 32] {
    [byte; 32]
}

/// Settle `entry` so the ledger may age it out.
fn settle(entry: &ImageOpDedupEntry) {
    entry
        .outcome
        .set(ImageOpSettled {
            response: Err((
                StatusCode::CONFLICT,
                "cancelled".to_owned(),
                Some("job_cancelled".to_owned()),
            )),
            job_id: None,
        })
        .expect("an unsettled cell");
}

/// `reserve_at` must answer `Execute` for a fresh key.
fn execute(ledger: &mut ImageOpDedup, key: ImageOpKey, digest: [u8; 32], now: Instant) {
    let ImageOpReservation::Execute(_) = ledger.reserve_at(key, digest, now) else {
        panic!("a fresh key executes");
    };
}

#[test]
fn the_triple_is_the_whole_key() {
    let now = Instant::now();
    let mut ledger = ImageOpDedup::default();
    let alpha = key("alpha", "write", "attempt-1");
    execute(&mut ledger, alpha.clone(), digest(1), now);
    assert!(matches!(
        ledger.reserve_at(alpha.clone(), digest(1), now),
        ImageOpReservation::Replay(_)
    ));
    // Another consumer, another grant, another attempt: each is a fresh key
    // that never replays or conflicts with the first one.
    for other in [
        key("beta", "write", "attempt-1"),
        key("alpha", "read", "attempt-1"),
        key("alpha", "write", "attempt-2"),
    ] {
        execute(&mut ledger, other, digest(9), now);
    }
    assert!(matches!(
        ledger.reserve_at(alpha, digest(1), now),
        ImageOpReservation::Replay(_)
    ));
}

#[test]
fn a_changed_command_reports_both_digests() {
    let now = Instant::now();
    let mut ledger = ImageOpDedup::default();
    execute(
        &mut ledger,
        key("alpha", "write", "attempt-1"),
        digest(1),
        now,
    );
    match ledger.reserve_at(key("alpha", "write", "attempt-1"), digest(2), now) {
        ImageOpReservation::Conflict { expected, got } => {
            assert_eq!(expected, digest(1), "the digest the key answered");
            assert_eq!(got, digest(2), "the digest this request carried");
        }
        _ => panic!("a changed command under the same key conflicts"),
    }
}

#[test]
fn idle_settled_entries_expire_and_a_reused_key_executes_again() {
    let start = Instant::now();
    let mut ledger = ImageOpDedup::default();
    let key = key("alpha", "write", "attempt-1");
    let ImageOpReservation::Execute(entry) = ledger.reserve_at(key.clone(), digest(1), start)
    else {
        panic!("a fresh key executes");
    };
    settle(&entry);

    // Just inside the window the key still replays ...
    let last_moment = (start + IMAGE_OP_DEDUP_TTL)
        .checked_sub(Duration::from_millis(1))
        .expect("TTL is longer than one millisecond");
    assert!(matches!(
        ledger.reserve_at(key.clone(), digest(1), last_moment),
        ImageOpReservation::Replay(_)
    ));
    // ... and once it is evicted, reuse re-executes honestly: a new
    // execution, and a different command is no longer a conflict.
    let expired = last_moment + IMAGE_OP_DEDUP_TTL;
    execute(&mut ledger, key.clone(), digest(2), expired);
}

#[test]
fn an_unsettled_entry_is_never_expired_by_age() {
    let start = Instant::now();
    let mut ledger = ImageOpDedup::default();
    let key = key("alpha", "write", "attempt-1");
    let ImageOpReservation::Execute(entry) = ledger.reserve_at(key.clone(), digest(1), start)
    else {
        panic!("a fresh key executes");
    };
    // Past the TTL but still running: a concurrent retry joins the same
    // cell instead of starting a second execution.
    let late = start + IMAGE_OP_DEDUP_TTL + Duration::from_secs(1);
    assert!(matches!(
        ledger.reserve_at(key, digest(1), late),
        ImageOpReservation::Replay(joined) if Arc::ptr_eq(&joined, &entry)
    ));
}

#[test]
fn the_entry_budget_evicts_the_least_recently_used_first() {
    let now = Instant::now();
    let mut ledger = ImageOpDedup::default();
    for attempt in 0..IMAGE_OP_DEDUP_MAX_ENTRIES {
        let key = key("alpha", "write", &format!("attempt-{attempt}"));
        let ImageOpReservation::Execute(entry) = ledger.reserve_at(key, digest(1), now) else {
            panic!("a fresh key executes");
        };
        settle(&entry);
    }
    // Using the OLDEST key makes the second-oldest the least recently used.
    let oldest = key("alpha", "write", "attempt-0");
    assert!(matches!(
        ledger.reserve_at(oldest.clone(), digest(1), now),
        ImageOpReservation::Replay(_)
    ));
    execute(&mut ledger, key("alpha", "write", "fresh"), digest(1), now);
    execute(
        &mut ledger,
        key("alpha", "write", "attempt-1"),
        digest(1),
        now,
    );
    assert!(matches!(
        ledger.reserve_at(oldest, digest(1), now),
        ImageOpReservation::Replay(_)
    ));
}

#[test]
fn a_forgotten_key_leaves_no_stale_slot_behind() {
    let now = Instant::now();
    let mut ledger = ImageOpDedup::default();
    let forgotten = key("alpha", "write", "attempt-1");
    let ImageOpReservation::Execute(first) = ledger.reserve_at(forgotten.clone(), digest(1), now)
    else {
        panic!("a fresh key executes");
    };
    drop(first);
    // A failed attempt is forgotten; the genuine retry reserves the key again.
    ledger.forget(&forgotten);
    let ImageOpReservation::Execute(retry) = ledger.reserve_at(forgotten.clone(), digest(1), now)
    else {
        panic!("a forgotten key executes again");
    };
    for attempt in 1..IMAGE_OP_DEDUP_MAX_ENTRIES {
        execute(
            &mut ledger,
            key("beta", "write", &format!("attempt-{attempt}")),
            digest(1),
            now,
        );
    }
    assert!(matches!(
        ledger.reserve_at(forgotten.clone(), digest(1), now),
        ImageOpReservation::Replay(_)
    ));
    // One key over the budget evicts the OLDEST entry, never the re-reserved
    // key that was just used: no slot of the forgotten attempt survives to
    // evict it.
    execute(&mut ledger, key("gamma", "write", "fresh"), digest(1), now);
    assert!(matches!(
        ledger.reserve_at(forgotten, digest(1), now),
        ImageOpReservation::Replay(joined) if Arc::ptr_eq(&joined, &retry)
    ));
}
