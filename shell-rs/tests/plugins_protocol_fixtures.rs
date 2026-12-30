//! Cross-language fixture and validation tests for the Plugins v3 protocol surface (TASK-51262).

use std::fs;
use std::path::PathBuf;

use serde_json::{json, Value};

use tldw_shell::plugins_protocol::{
    PluginsChangedEvent, PluginsCommandRequest, PluginsCommandResponse, PluginsSnapshotRequest,
    PluginsSnapshotResponse, MAX_PLUGINS_ID_CHARS, MAX_PLUGINS_PAGE, MAX_PLUGINS_QUERY_CHARS,
    PLUGINS_PROTOCOL_SCHEMA_VERSION,
};
use tldw_shell::protocol::{decode_control_frame, encode_control_frame, ControlMessage};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("Tests")
        .join("fixtures")
        .join("protocol")
        .join("plugins")
}

fn load_fixture_message(name: &str) -> ControlMessage {
    let path = fixtures_dir().join(name);
    let raw = fs::read(&path).unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
    let mut framed = Vec::with_capacity(4 + raw.len());
    framed.extend_from_slice(&(raw.len() as u32).to_be_bytes());
    framed.extend_from_slice(&raw);
    decode_control_frame(&framed).unwrap_or_else(|e| panic!("failed decoding {name}: {e:?}"))
}

#[test]
fn plugins_snapshot_fixtures_decode_and_roundtrip() {
    let req_msg = load_fixture_message("plugins_snapshot_request.json");
    let req = PluginsSnapshotRequest::from_control_message(&req_msg).expect("snap req");
    assert_eq!(req.refresh, Some(true));
    assert_eq!(
        req.to_control_message(&req_msg.request_id, req_msg.deadline_ms)
            .expect("rebuild"),
        req_msg
    );

    let resp_msg = load_fixture_message("plugins_snapshot_response.json");
    let snap = PluginsSnapshotResponse::from_control_message(&resp_msg).expect("snap resp");
    assert_eq!(snap.schema_version, PLUGINS_PROTOCOL_SCHEMA_VERSION);
    assert_eq!(snap.revision, 1);
    assert_eq!(snap.view, "installed");
    assert_eq!(snap.workspace_id.as_deref(), Some("workspace-a"));
    assert_eq!(snap.workspace_label, "Workspace Alpha");
    assert_eq!(snap.authority_status, "ready");
    assert_eq!(snap.plugin_rows.len(), 1);
    assert_eq!(snap.plugin_rows[0].item_id, "inst-review-001");
    assert_eq!(snap.selected_item_id, None);
    assert!(!snap.stale_cache);

    let wire = encode_control_frame(&resp_msg).expect("encode");
    assert_eq!(decode_control_frame(&wire).expect("decode"), resp_msg);
}

#[test]
fn plugins_command_request_response_and_readme_fixtures_decode() {
    let req_msg = load_fixture_message("plugins_command_request.json");
    let req = PluginsCommandRequest::from_control_message(&req_msg).expect("cmd req");
    assert_eq!(req.action, "select_item");
    assert_eq!(req.item_id.as_deref(), Some("inst-review-001"));
    assert_eq!(
        req.to_control_message(&req_msg.request_id, req_msg.deadline_ms)
            .expect("rebuild"),
        req_msg
    );

    let resp_msg = load_fixture_message("plugins_command_response.json");
    let resp = PluginsCommandResponse::from_control_message(&resp_msg).expect("cmd resp");
    assert_eq!(resp.action, "select_item");
    assert!(resp.accepted);
    assert_eq!(resp.status, "ok");
    assert_eq!(resp.severity, "information");
    let snap = resp.snapshot.expect("snapshot attached");
    assert_eq!(snap.selected_item_id.as_deref(), Some("inst-review-001"));
    assert!(snap.detail_text.contains("Code Review Helper"));

    let readme_msg = load_fixture_message("plugins_command_readme_response.json");
    let readme_resp =
        PluginsCommandResponse::from_control_message(&readme_msg).expect("readme resp");
    assert_eq!(readme_resp.action, "read_readme");
    assert!(readme_resp.accepted);
    let readme_snap = readme_resp.snapshot.expect("readme snapshot");
    assert!(readme_snap
        .readme_text
        .contains("README · untrusted literal text"));
    assert!(readme_snap
        .readme_text
        .contains("Checks diffs for common regressions."));
}

#[test]
fn plugins_changed_fixture_decodes_and_validates() {
    let evt_msg = load_fixture_message("plugins_changed.json");
    let evt = PluginsChangedEvent::from_control_message(&evt_msg).expect("plugins.changed");
    assert_eq!(evt.revision, 3);
    assert_eq!(evt.view, "installed");
    assert_eq!(evt.workspace_id.as_deref(), Some("workspace-a"));
    assert_eq!(evt.authority_status, "ready");
    assert_eq!(evt.row_count, 1);
    assert!(!evt.stale_cache);

    let bad_view = ControlMessage::new(
        "plugins.changed",
        "evt-bad-view",
        None,
        json!({
            "revision": 3,
            "view": "bogus",
            "workspace_id": null,
            "authority_status": "ready",
            "row_count": 0,
            "stale_cache": false
        }),
    )
    .expect("envelope");
    assert_eq!(
        PluginsChangedEvent::from_control_message(&bad_view)
            .unwrap_err()
            .code,
        "invalid_plugins_view"
    );

    let bad_ws = ControlMessage::new(
        "plugins.changed",
        "evt-bad-ws",
        None,
        json!({
            "revision": 3,
            "view": "installed",
            "workspace_id": "ws\u{009b}csi",
            "authority_status": "ready",
            "row_count": 0,
            "stale_cache": false
        }),
    )
    .expect("envelope");
    assert_eq!(
        PluginsChangedEvent::from_control_message(&bad_ws)
            .unwrap_err()
            .code,
        "invalid_plugins_workspace_id"
    );
}

#[test]
fn plugins_protocol_rejects_invalid_requests_snapshots_and_responses() {
    // Valid multi-byte query up to MAX_PLUGINS_QUERY_CHARS passes; +1 fails.
    let ok_query = "é".repeat(MAX_PLUGINS_QUERY_CHARS);
    assert!(PluginsCommandRequest {
        action: "set_query".into(),
        view: None,
        query: Some(ok_query),
        page: None,
        item_id: None,
        source_id: None,
        installation_id: None,
    }
    .validate()
    .is_ok());

    let too_long_query = "é".repeat(MAX_PLUGINS_QUERY_CHARS + 1);
    assert_eq!(
        PluginsCommandRequest {
            action: "set_query".into(),
            view: None,
            query: Some(too_long_query),
            page: None,
            item_id: None,
            source_id: None,
            installation_id: None,
        }
        .validate()
        .unwrap_err()
        .code,
        "invalid_plugins_query"
    );

    // Cross-action extraneous field rejected with unknown_payload_field.
    assert_eq!(
        PluginsCommandRequest {
            action: "refresh".into(),
            view: Some("installed".into()),
            query: None,
            page: None,
            item_id: None,
            source_id: None,
            installation_id: None,
        }
        .validate()
        .unwrap_err()
        .code,
        "unknown_payload_field"
    );

    // Page over ceiling rejected.
    assert_eq!(
        PluginsCommandRequest {
            action: "set_page".into(),
            view: None,
            query: None,
            page: Some(MAX_PLUGINS_PAGE + 1),
            item_id: None,
            source_id: None,
            installation_id: None,
        }
        .validate()
        .unwrap_err()
        .code,
        "invalid_payload_field"
    );

    // Over-long item_id rejected.
    assert_eq!(
        PluginsCommandRequest {
            action: "select_item".into(),
            view: None,
            query: None,
            page: None,
            item_id: Some("a".repeat(MAX_PLUGINS_ID_CHARS + 1)),
            source_id: None,
            installation_id: None,
        }
        .validate()
        .unwrap_err()
        .code,
        "invalid_plugins_item_id"
    );

    // Snapshot with unsupported schema_version and dangling selected_item_id rejected.
    let mut bad_snap = load_fixture_message("plugins_snapshot_response.json");
    bad_snap.payload["schema_version"] = Value::from(99);
    assert_eq!(
        PluginsSnapshotResponse::from_control_message(&bad_snap)
            .unwrap_err()
            .code,
        "unsupported_plugins_schema_version"
    );

    let mut dangling = load_fixture_message("plugins_snapshot_response.json");
    dangling.payload["selected_item_id"] = Value::from("does-not-exist");
    assert_eq!(
        PluginsSnapshotResponse::from_control_message(&dangling)
            .unwrap_err()
            .code,
        "invalid_plugins_item_id"
    );

    // Command response with mismatched snapshot.revision or accepted+reason rejected.
    let mut bad_resp = load_fixture_message("plugins_command_response.json");
    bad_resp.payload["revision"] = Value::from(999);
    assert_eq!(
        PluginsCommandResponse::from_control_message(&bad_resp)
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );

    let mut accepted_reason = load_fixture_message("plugins_command_response.json");
    accepted_reason.payload["reason"] = Value::from("should_not_exist");
    assert_eq!(
        PluginsCommandResponse::from_control_message(&accepted_reason)
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );

    // Duplicate item_id in plugin_rows rejected with invalid_plugins_item_id.
    let mut dup_rows = load_fixture_message("plugins_snapshot_response.json");
    let first_row = dup_rows.payload["plugin_rows"][0].clone();
    dup_rows.payload["plugin_rows"]
        .as_array_mut()
        .unwrap()
        .push(first_row);
    assert_eq!(
        PluginsSnapshotResponse::from_control_message(&dup_rows)
            .unwrap_err()
            .code,
        "invalid_plugins_item_id"
    );

    // Explicit null on optional keys rejected with invalid_payload_field.
    let null_refresh = ControlMessage::new(
        "plugins.snapshot.request",
        "req-null-refresh",
        Some(1_900_000_006_000),
        json!({ "refresh": null }),
    )
    .expect("envelope");
    assert_eq!(
        PluginsSnapshotRequest::from_control_message(&null_refresh)
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );

    let null_view = ControlMessage::new(
        "plugins.command.request",
        "req-null-view",
        Some(1_900_000_006_000),
        json!({ "action": "set_view", "view": null }),
    )
    .expect("envelope");
    assert_eq!(
        PluginsCommandRequest::from_control_message(&null_view)
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );

    let mut null_snapshot = load_fixture_message("plugins_command_response.json");
    null_snapshot.payload["snapshot"] = Value::Null;
    assert_eq!(
        PluginsCommandResponse::from_control_message(&null_snapshot)
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );

    let mut null_reason = load_fixture_message("plugins_command_response.json");
    null_reason.payload["reason"] = Value::Null;
    assert_eq!(
        PluginsCommandResponse::from_control_message(&null_reason)
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );
}
