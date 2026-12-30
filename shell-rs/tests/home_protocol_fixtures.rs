//! Cross-language fixture and validation tests for the Home v3 protocol surface (TASK-51255).

use std::fs;
use std::path::PathBuf;

use serde_json::{json, Value};

use tldw_shell::home_protocol::{
    HomeChangedEvent, HomeCommandRequest, HomeCommandResponse, HomeSnapshotRequest,
    HomeSnapshotResponse, HOME_PROTOCOL_SCHEMA_VERSION, MAX_HOME_ID_CHARS,
};
use tldw_shell::protocol::{decode_control_frame, encode_control_frame, ControlMessage};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("Tests")
        .join("fixtures")
        .join("protocol")
        .join("home")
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
fn home_snapshot_response_fixture_decodes_and_roundtrips() {
    let msg = load_fixture_message("home_snapshot_response.json");
    let snap = HomeSnapshotResponse::from_control_message(&msg).expect("valid snapshot response");
    assert_eq!(snap.schema_version, HOME_PROTOCOL_SCHEMA_VERSION);
    assert_eq!(snap.revision, 1);
    assert_eq!(snap.selected_row_id, "run-approval-1");
    assert_eq!(snap.pending_approvals, 1);
    assert_eq!(snap.active_work_count, 2);
    assert_eq!(snap.rail_sections.len(), 3);
    assert_eq!(snap.rail_sections[0].section_id, "attention");
    assert_eq!(snap.rail_sections[0].count, 1);
    assert_eq!(snap.rail_sections[1].section_id, "running");
    assert_eq!(snap.rail_sections[1].count, 1);
    // Verify controls with both target_id: Some(...) and target_id: None decode cleanly.
    assert!(snap.canvas.actions.iter().any(|c| c.target_id.is_some()));

    let wire = encode_control_frame(&msg).expect("encode");
    let reparsed = decode_control_frame(&wire).expect("decode");
    assert_eq!(reparsed, msg);
}

#[test]
fn home_command_request_response_and_navigation_fixtures_decode() {
    let snap_req = HomeSnapshotRequest {
        refresh: Some(true),
    };
    let snap_req_msg = snap_req
        .to_control_message("snap-req-1", Some(1_900_000_005_000))
        .expect("build snap req");
    assert_eq!(
        HomeSnapshotRequest::from_control_message(&snap_req_msg).expect("parse snap req"),
        snap_req
    );

    let req_msg = load_fixture_message("home_command_request.json");
    let req = HomeCommandRequest::from_control_message(&req_msg).expect("valid command request");
    assert_eq!(req.action, "select_row");
    assert_eq!(req.row_id.as_deref(), Some("run-active-2"));
    let rebuilt = req
        .to_control_message(&req_msg.request_id, req_msg.deadline_ms)
        .expect("rebuild");
    assert_eq!(rebuilt, req_msg);

    let resp_msg = load_fixture_message("home_command_response.json");
    let resp =
        HomeCommandResponse::from_control_message(&resp_msg).expect("valid command response");
    assert_eq!(resp.action, "select_row");
    assert!(resp.accepted);
    assert_eq!(resp.revision, 2);
    let snap = resp.snapshot.expect("snapshot attached");
    assert_eq!(snap.selected_row_id, "run-active-2");

    let nav_msg = load_fixture_message("home_command_activate_primary_response.json");
    let nav_resp =
        HomeCommandResponse::from_control_message(&nav_msg).expect("valid navigation response");
    assert_eq!(nav_resp.action, "activate_primary");
    assert!(nav_resp.accepted);
    assert!(nav_resp.snapshot.is_none());
    let nav = nav_resp.navigation.expect("navigation attached");
    assert!(!nav.target_route.is_empty());
}

#[test]
fn home_changed_fixture_decodes_and_validates() {
    let evt_msg = load_fixture_message("home_changed.json");
    let evt = HomeChangedEvent::from_control_message(&evt_msg).expect("valid home.changed");
    assert_eq!(evt.revision, 2);
    assert_eq!(evt.pending_approvals, 1);
    assert_eq!(evt.active_work_count, 2);
    assert_eq!(evt.selected_row_id, "run-active-2");

    // Reject C1 control character in selected_row_id on home.changed.
    let bad_evt = ControlMessage::new(
        "home.changed",
        "evt-bad",
        None,
        json!({
            "revision": 2,
            "pending_approvals": 0,
            "active_work_count": 0,
            "selected_row_id": "bad\u{009b}csi"
        }),
    )
    .expect("envelope");
    assert_eq!(
        HomeChangedEvent::from_control_message(&bad_evt)
            .unwrap_err()
            .code,
        "invalid_home_row_id"
    );
}

#[test]
fn home_protocol_rejects_invalid_requests_snapshots_and_responses() {
    // Multi-byte 128-char identifier passes; 129-char and C1/DEL fail.
    let ok_128 = "é".repeat(MAX_HOME_ID_CHARS);
    let ok_req = HomeCommandRequest {
        action: "select_row".into(),
        row_id: Some(ok_128),
        section_id: None,
        open: None,
        control_id: None,
        persist: None,
    };
    ok_req.validate().expect("128 unicode scalar values valid");

    // Reject null optional refresh on snapshot request.
    let null_refresh = ControlMessage::new(
        "home.snapshot.request",
        "req-null",
        Some(1_900_000_005_000),
        json!({"refresh": Value::Null}),
    )
    .expect("envelope");
    assert_eq!(
        HomeSnapshotRequest::from_control_message(&null_refresh)
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );

    let bad_commands: Vec<(Value, &str)> = vec![
        (json!({"action": "bogus"}), "invalid_home_action"),
        (json!({"action": "select_row"}), "invalid_home_row_id"),
        (
            json!({"action": "select_row", "row_id": ""}),
            "invalid_home_row_id",
        ),
        (
            json!({"action": "select_row", "row_id": "é".repeat(MAX_HOME_ID_CHARS + 1)}),
            "invalid_home_row_id",
        ),
        (
            json!({"action": "select_row", "row_id": "bad\nrow"}),
            "invalid_home_row_id",
        ),
        (
            json!({"action": "select_row", "row_id": "bad\x7fdel"}),
            "invalid_home_row_id",
        ),
        (
            json!({"action": "select_row", "row_id": "bad\u{009b}csi"}),
            "invalid_home_row_id",
        ),
        (
            json!({"action": "select_row", "row_id": "ok", "section_id": "running"}),
            "invalid_payload_field",
        ),
        (
            json!({"action": "select_row", "row_id": Value::Null}),
            "invalid_payload_field",
        ),
        (
            json!({"action": "set_rail_section", "section_id": "bogus", "open": true}),
            "invalid_home_section_id",
        ),
        (
            json!({"action": "set_rail_section", "section_id": "running"}),
            "invalid_payload_field",
        ),
        (
            json!({"action": "toggle_rail_section", "section_id": "running", "open": true}),
            "invalid_payload_field",
        ),
        (
            json!({"action": "activate_control", "control_id": "bad\x00id"}),
            "invalid_home_control_id",
        ),
        (
            json!({"action": "refresh", "row_id": "run-1"}),
            "invalid_payload_field",
        ),
    ];
    for (payload, expected_code) in bad_commands {
        let msg = ControlMessage::new(
            "home.command.request",
            "req-bad",
            Some(1_900_000_005_000),
            payload.clone(),
        )
        .expect("envelope");
        let err = HomeCommandRequest::from_control_message(&msg)
            .expect_err(&format!("expected failure for {payload}"));
        assert_eq!(err.code, expected_code, "payload={payload}");
    }

    // Schema version > u32::MAX still reports unsupported_home_schema_version.
    let mut huge_schema = load_fixture_message("home_snapshot_response.json");
    huge_schema.payload["schema_version"] = json!(5_000_000_000u64);
    assert_eq!(
        HomeSnapshotResponse::from_control_message(&huge_schema)
            .unwrap_err()
            .code,
        "unsupported_home_schema_version"
    );

    // Reject "details" inside rail_sections, duplicate section_id, duplicate row_id,
    // mismatched count, mismatched row.section_id, and non-member selected_row_id.
    let mut details_in_rail = load_fixture_message("home_snapshot_response.json");
    details_in_rail.payload["rail_sections"][2]["section_id"] = json!("details");
    assert_eq!(
        HomeSnapshotResponse::from_control_message(&details_in_rail)
            .unwrap_err()
            .code,
        "invalid_home_section_id"
    );

    let mut dup_section = load_fixture_message("home_snapshot_response.json");
    let first_sec = dup_section.payload["rail_sections"][0].clone();
    dup_section.payload["rail_sections"][2] = first_sec;
    assert_eq!(
        HomeSnapshotResponse::from_control_message(&dup_section)
            .unwrap_err()
            .code,
        "invalid_home_section_id"
    );

    let mut dup_row = load_fixture_message("home_snapshot_response.json");
    dup_row.payload["rail_sections"][1]["rows"][0]["row_id"] = json!("run-approval-1");
    assert_eq!(
        HomeSnapshotResponse::from_control_message(&dup_row)
            .unwrap_err()
            .code,
        "invalid_home_row_id"
    );

    let mut bad_selected = load_fixture_message("home_snapshot_response.json");
    bad_selected.payload["selected_row_id"] = json!("non-existent-row");
    assert_eq!(
        HomeSnapshotResponse::from_control_message(&bad_selected)
            .unwrap_err()
            .code,
        "invalid_home_row_id"
    );

    let mut bad_count = load_fixture_message("home_snapshot_response.json");
    bad_count.payload["rail_sections"][0]["count"] = json!(42);
    assert_eq!(
        HomeSnapshotResponse::from_control_message(&bad_count)
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );

    let mut bad_row_section = load_fixture_message("home_snapshot_response.json");
    bad_row_section.payload["rail_sections"][0]["rows"][0]["section_id"] = json!("running");
    assert_eq!(
        HomeSnapshotResponse::from_control_message(&bad_row_section)
            .unwrap_err()
            .code,
        "invalid_home_section_id"
    );

    // Command response invariants: null optional field, revision mismatch, disallowed persisted/snapshot, bad reason.
    let null_resp = ControlMessage::new(
        "home.command.response",
        "req-null-resp",
        None,
        json!({"action": "refresh", "accepted": true, "revision": 2, "reason": Value::Null}),
    )
    .expect("envelope");
    assert_eq!(
        HomeCommandResponse::from_control_message(&null_resp)
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );

    let mut rev_mismatch = load_fixture_message("home_command_response.json");
    rev_mismatch.payload["revision"] = json!(99);
    assert_eq!(
        HomeCommandResponse::from_control_message(&rev_mismatch)
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );

    let bad_rail_resp = ControlMessage::new(
        "home.command.response",
        "req-bad-rail",
        None,
        json!({"action": "set_rail_section", "accepted": false, "revision": 2, "reason": "denied"}),
    )
    .expect("envelope");
    assert_eq!(
        HomeCommandResponse::from_control_message(&bad_rail_resp)
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );

    let bad_reason = ControlMessage::new(
        "home.command.response",
        "req-bad-reason",
        None,
        json!({"action": "activate_control", "accepted": false, "revision": 2, "reason": "bad\x1bansi"}),
    )
    .expect("envelope");
    assert_eq!(
        HomeCommandResponse::from_control_message(&bad_reason)
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );
}
