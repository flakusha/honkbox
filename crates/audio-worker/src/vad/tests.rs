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
