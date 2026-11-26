use super::*;

#[test]
fn external_tool_dto_keeps_probe_truth() {
    let status = ToolStatus {
        id: ToolId::Blender,
        version: Some("4.5.15".to_owned()),
        capabilities: vec![
            honkbox_external_tools::Capability::Render,
            honkbox_external_tools::Capability::Cycles,
        ],
        devices: vec!["CPU".to_owned()],
        unavailable: None,
    };
    let dto = external_tool_dto(&status);
    assert_eq!(dto.id, "blender");
    assert_eq!(dto.version.as_deref(), Some("4.5.15"));
    assert_eq!(dto.capabilities, ["render", "cycles"]);
    assert_eq!(dto.devices, ["CPU"]);
    assert!(dto.available);
    assert!(dto.unavailable.is_none());

    let broken = ToolStatus {
        id: ToolId::ComfyUi,
        unavailable: Some(Unavailable::ProbeFailed("http 500".to_owned())),
        ..status
    };
    let dto = external_tool_dto(&broken);
    assert_eq!(dto.unavailable.as_deref(), Some("probe failed: http 500"));
    assert!(!dto.available);
    let response = external_tool_501("comfyui", "capability workflow");
    assert_eq!(response.status_code, Some(StatusCode::NOT_IMPLEMENTED));
}
