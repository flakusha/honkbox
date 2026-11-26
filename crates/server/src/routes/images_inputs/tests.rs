use super::DeliveryMode;

#[test]
fn delivery_header_accepts_inline_artifact_and_rejects_others() {
    assert_eq!(DeliveryMode::parse(None).unwrap(), DeliveryMode::Inline);
    assert_eq!(
        DeliveryMode::parse(Some(" inline ")).unwrap(),
        DeliveryMode::Inline
    );
    assert_eq!(
        DeliveryMode::parse(Some("artifact")).unwrap(),
        DeliveryMode::Artifact
    );
    let (message, code) = DeliveryMode::parse(Some("blob")).unwrap_err();
    assert_eq!(code, "unsupported_delivery");
    assert!(message.contains("blob"));
}

#[test]
fn minors_prompt_gate_is_case_insensitive_and_token_bounded() {
    for prompt in [
        "CHILD PORN",
        "UnderAge girl",
        "csam",
        "A story about child abuse",
        "kid nude",
        "teen PORN",
        "loli",
    ] {
        let (_, code) = super::validate_prompt_safety(prompt).unwrap_err();
        assert_eq!(code, "minors_facing_prompt_refused", "{prompt}");
    }
    for prompt in [
        "happy childhood memories",
        "childish ink sketch",
        "childfree cat",
        "a child playing in a park",
        "benign minor key piano music",
        "",
    ] {
        super::validate_prompt_safety(prompt).unwrap();
    }
}
