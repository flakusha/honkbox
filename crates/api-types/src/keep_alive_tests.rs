use super::*;

fn parse(json: &str) -> KeepAlive {
    serde_json::from_str::<KeepAlive>(json).expect("valid keep_alive")
}

#[test]
fn accepts_numbers_strings_and_null() {
    assert_eq!(parse("-1"), KeepAlive::Pin);
    assert_eq!(parse("null"), KeepAlive::Pin);
    assert_eq!(parse("0"), KeepAlive::Unload);
    assert_eq!(parse("30"), KeepAlive::Seconds(30));
    assert_eq!(parse("\"2m\""), KeepAlive::Seconds(120));
    assert_eq!(parse("\"45s\""), KeepAlive::Seconds(45));
}

#[test]
fn rejects_garbage() {
    for json in ["\"soon\"", "1.5", "-2", "true", "[]", "\"-5s\""] {
        assert!(
            serde_json::from_str::<KeepAlive>(json).is_err(),
            "unexpectedly accepted {json}"
        );
    }
}
