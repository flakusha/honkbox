use super::*;
use serde_json::json;

#[test]
fn history_outputs_are_view_ready_artifacts() {
    let entry = json!({
        "outputs": {
            "9": { "images": [
                { "filename": "ComfyUI_00001_.png", "subfolder": "tiles", "type": "output" }
            ] },
            "7": { "images": [
                { "filename": "../evil.png", "subfolder": "", "type": "output" }
            ] }
        }
    });
    let artifacts = history_artifacts(&entry);
    assert_eq!(artifacts.len(), 1, "traversal filenames must be dropped");
    assert_eq!(artifacts[0].node, "9");
    assert_eq!(artifacts[0].filename, "ComfyUI_00001_.png");
    assert_eq!(artifacts[0].subfolder, "tiles");
    assert_eq!(artifacts[0].kind, "output");
}

#[test]
fn history_status_and_progress_follow_upstream_messages() {
    let entry = json!({
        "status": {
            "status_str": "success",
            "completed": true,
            "messages": [["progress", { "node": "3", "value": 4, "max": 10 }]]
        }
    });
    assert_eq!(history_status(&entry), "success");
    let progress = history_progress(&entry);
    assert_eq!(progress.node.as_deref(), Some("3"));
    assert_eq!(progress.completed, Some(4));
    assert_eq!(progress.total, Some(10));

    let queued = json!({ "status": { "completed": false, "messages": [] } });
    assert_eq!(history_status(&queued), "queued");
    let running = json!({
        "status": { "completed": false, "messages": [["executing", { "node": "3" }]] }
    });
    assert_eq!(history_status(&running), "running");
    assert_eq!(history_progress(&queued).node, None);
}

#[test]
fn prompt_ids_and_view_names_are_allowlisted() {
    assert!(safe_component("ComfyUI_00001_.png"));
    assert!(safe_component("prompt-1234"));
    assert!(!safe_component("../etc/passwd"));
    assert!(!safe_component(".."));
    assert!(!safe_component("a/b"));
    assert!(!safe_component(""));
}

#[test]
fn legacy_single_key_skips_admin_requirement() {
    // Pure check: never reads the process-global snapshot, so a scoped config
    // published by another harness in the same binary cannot flip this.
    let headers = HeaderMap::new();
    assert!(require_admin_with_scopes(&headers, false, &[]).is_none());
    assert!(require_admin_with_scopes(&headers, true, &[]).is_none());
    // Scoped mode still enforces admin on empty headers.
    let scopes = vec![(
        "HONKBOX_TEST_ADMIN_KEY".to_owned(),
        vec!["admin".to_owned()],
    )];
    assert!(require_admin_with_scopes(&headers, true, &scopes).is_some());
}
