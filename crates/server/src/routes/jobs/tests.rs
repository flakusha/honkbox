use honkbox_api_types::JobEventType;

/// The SSE `event:` line comes from `label()`; every event type,
/// progress and result included, must have a wire label.
#[test]
fn frame_labels_cover_every_event_type() {
    for (kind, label) in [
        (JobEventType::Registered, "job_registered"),
        (JobEventType::Cancelled, "job_cancelled"),
        (JobEventType::Finished, "job_finished"),
        (JobEventType::Progress, "job_progress"),
        (JobEventType::Result, "job_result"),
    ] {
        assert_eq!(kind.label(), label);
    }
}

/// The gap marker wire shape is part of the replay contract.
#[test]
fn dropped_frame_wire_format() {
    assert_eq!(
        super::events_dropped_frame(7),
        bytes::Bytes::from_static(
            b"event: events_dropped\ndata: {\"event\":\"events_dropped\",\"skipped\":7}\n\n"
        )
    );
}
