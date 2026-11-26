use honkbox_registry::PRESET_SCHEMA_VERSION as SCHEMA;

use super::*;

fn request(prompt: &str, negative: Option<&str>) -> ImagesGenerationRequest {
    let mut body = serde_json::json!({ "prompt": prompt });
    if let Some(negative) = negative {
        body["negative_prompt"] = serde_json::Value::String(negative.to_owned());
    }
    serde_json::from_value(body).expect("request fixture")
}

#[test]
fn compose_appends_without_dropping_caller_text() {
    let preset = Preset {
        id: "clean".to_owned(),
        version: SCHEMA,
        title: None,
        negative_prompt: Some(" blur ".to_owned()),
        style_prompt: Some("cinematic ".to_owned()),
        tags: Vec::new(),
    };
    let mut req = request("a fox", Some("jpeg artifacts"));
    compose(&mut req, &preset);
    assert_eq!(req.prompt, "a fox, cinematic");
    assert_eq!(req.negative_prompt.as_deref(), Some("jpeg artifacts, blur"));
    assert_eq!(req.size, None);
}

#[test]
fn compose_fills_empty_fields_without_duplication() {
    let preset = Preset {
        id: "only-negative".to_owned(),
        version: 1,
        title: None,
        negative_prompt: Some("blurry".to_owned()),
        style_prompt: Some("  ".to_owned()),
        tags: Vec::new(),
    };
    let mut req = request(" a fox ", Some("  "));
    compose(&mut req, &preset);
    assert_eq!(req.prompt, "a fox");
    assert_eq!(req.negative_prompt.as_deref(), Some("blurry"));
}
