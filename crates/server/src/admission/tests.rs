use super::*;

#[test]
fn oversized_maps_to_503_naming_the_dimension() {
    let (status, message) = hard_rejection(
        AdmissionOutcome::RejectedOversized,
        ResourceKind::Sd,
        "gpu slots",
    );
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(message.contains("sd"));
    assert!(message.contains("gpu slots"));
    let (status, message) = hard_rejection(
        AdmissionOutcome::RejectedOversized,
        ResourceKind::Llm,
        "vram budget",
    );
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(message.contains("llm"));
    assert!(message.contains("vram budget"));
}

#[test]
fn busy_rejection_keeps_the_legacy_wording() {
    let (status, message) = busy_rejection(AdmissionOutcome::RejectedNoWait);
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(message, honkbox_residency::Busy.to_string());
    let (status, message) = busy_rejection(AdmissionOutcome::RejectedQueueFull);
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert!(message.contains("admission queue is full"), "{message}");
    let (status, message) = busy_rejection(AdmissionOutcome::RejectedTimeout);
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert!(message.contains("gave up waiting"), "{message}");
    let (status, message) = busy_rejection(AdmissionOutcome::CancelledQueued);
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert!(message.contains("gave up waiting"), "{message}");
}

/// The deadline clamp keeps even an absurd bound representable.
#[test]
fn deadline_clamp_is_instant_safe() {
    let wait = Duration::from_secs(u64::MAX).min(MAX_QUEUE_WAIT);
    assert!(Instant::now().checked_add(wait).is_some());
    assert!(NOTIFY_BACKSTOP < wait);
}

/// I7: `notify_waiters` reaches a `Notified` created before the call,
/// even before it is first polled — the property the wait loop relies
/// on when it creates the future ahead of `ticket.poll()`.
#[tokio::test]
async fn notified_created_before_release_is_not_lost() {
    let notified = LEDGER_NOTIFY.notified();
    tokio::pin!(notified);
    LEDGER_NOTIFY.notify_waiters();
    tokio::time::timeout(Duration::from_secs(1), &mut notified)
        .await
        .expect("release woke the pre-created Notified");
}
