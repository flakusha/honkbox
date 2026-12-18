use super::*;

#[test]
fn split_bounded_caps_window_length() {
    let spans = [VadSpan {
        start_ms: 100,
        end_ms: 950,
    }];
    let windows = split_bounded(&spans, 300);
    assert_eq!(windows.len(), 3);
    assert_eq!(
        windows[0],
        VadSpan {
            start_ms: 100,
            end_ms: 400
        }
    );
    assert_eq!(
        windows[1],
        VadSpan {
            start_ms: 400,
            end_ms: 700
        }
    );
    assert_eq!(
        windows[2],
        VadSpan {
            start_ms: 700,
            end_ms: 950
        }
    );
}

#[test]
fn split_bounded_drops_empty_and_preserves_short() {
    let spans = [
        VadSpan {
            start_ms: 5,
            end_ms: 5,
        },
        VadSpan {
            start_ms: 9,
            end_ms: 4,
        },
        VadSpan {
            start_ms: 20,
            end_ms: 40,
        },
    ];
    assert_eq!(
        split_bounded(&spans, 100),
        vec![VadSpan {
            start_ms: 20,
            end_ms: 40
        }]
    );
}

#[test]
fn push_span_drops_degenerate_and_inverted_timestamps() {
    // Speech first seen in the zero-padded tail clamps both timestamps to
    // `total_duration_ms`: start == end must never surface as a span.
    let mut spans = Vec::new();
    push_span(&mut spans, 62, 62);
    assert!(spans.is_empty());
    // Inverted input is dropped the same way.
    push_span(&mut spans, 40, 20);
    assert!(spans.is_empty());
    // A real span passes through untouched.
    push_span(&mut spans, 0, 32);
    assert_eq!(
        spans,
        vec![VadSpan {
            start_ms: 0,
            end_ms: 32
        }]
    );
}

#[test]
fn frame_start_ms_exact_multiple_of_window_is_unclamped() {
    // 1024 samples = exactly two 512-sample frames = 64 ms at 16 kHz.
    assert_eq!(total_duration_ms(1024), 64);
    assert_eq!(frame_start_ms(0, 1024), 0);
    assert_eq!(frame_start_ms(1, 1024), 32);
    assert_eq!(frame_start_ms(2, 1024), 64);
}

#[test]
fn frame_start_ms_clamps_tail_frame_to_duration() {
    // 1000 samples = 62 ms (truncated); the zero-padded tail frame cannot
    // start past the exact duration.
    assert_eq!(total_duration_ms(1000), 62);
    assert_eq!(frame_start_ms(1, 1000), 32);
    assert_eq!(frame_start_ms(2, 1000), 62);
}

#[test]
fn total_duration_ms_zero_length_input_is_zero() {
    assert_eq!(total_duration_ms(0), 0);
    assert_eq!(frame_start_ms(0, 0), 0);
}

#[test]
fn frame_start_ms_clamps_index_far_past_end() {
    assert_eq!(frame_start_ms(1_000_000, 512), 32);
    assert_eq!(frame_start_ms(u32::MAX as usize, 512), 32);
}
