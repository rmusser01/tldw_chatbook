//! Cross-language fixture and validation tests for the ACP v3 protocol surface (TASK-51260).

use std::fs;
use std::path::PathBuf;

use serde_json::{json, Value};

use tldw_shell::acp_protocol::{
    AcpChangedEvent, AcpCommandRequest, AcpCommandResponse, AcpSnapshotRequest,
    AcpSnapshotResponse, ACP_PROTOCOL_SCHEMA_VERSION, MAX_ACP_ID_CHARS, MAX_ACP_TITLE_CHARS,
};
use tldw_shell::protocol::{decode_control_frame, encode_control_frame, ControlMessage};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("Tests")
        .join("fixtures")
        .join("protocol")
        .join("acp")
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
fn acp_snapshot_response_fixture_decodes_and_roundtrips() {
    let msg = load_fixture_message("acp_snapshot_response.json");
    let snap = AcpSnapshotResponse::from_control_message(&msg).expect("valid snapshot response");
    assert_eq!(snap.schema_version, ACP_PROTOCOL_SCHEMA_VERSION);
    assert_eq!(snap.revision, 1);
    assert!(snap.runtime_configured);
    assert!(!snap.has_session_payload);
    assert_eq!(snap.process_status, "configured");
    assert_eq!(snap.runtime_id, "local-acp-runtime");
    assert_eq!(snap.runtime_version, "1.2.0");
    assert!(snap.launch_available);
    assert!(!snap.stop_available);
    assert_eq!(snap.process_id, None);
    assert_eq!(snap.started_at, None);

    let wire = encode_control_frame(&msg).expect("encode");
    let reparsed = decode_control_frame(&wire).expect("decode");
    assert_eq!(reparsed, msg);
}

#[test]
fn acp_command_request_response_and_follow_fixtures_decode() {
    let snap_req = AcpSnapshotRequest {
        refresh: Some(true),
    };
    let snap_req_msg = snap_req
        .to_control_message("acp-snap-req-1", Some(1_900_000_005_000))
        .expect("build snap req");
    assert_eq!(
        AcpSnapshotRequest::from_control_message(&snap_req_msg).expect("parse snap req"),
        snap_req
    );

    let req_msg = load_fixture_message("acp_command_request.json");
    let req = AcpCommandRequest::from_control_message(&req_msg).expect("valid command request");
    assert_eq!(req.action, "launch");
    assert_eq!(req.title.as_deref(), Some("ACP Coding Agent"));
    let rebuilt = req
        .to_control_message(&req_msg.request_id, req_msg.deadline_ms)
        .expect("rebuild");
    assert_eq!(rebuilt, req_msg);

    let resp_msg = load_fixture_message("acp_command_response.json");
    let resp = AcpCommandResponse::from_control_message(&resp_msg).expect("valid command response");
    assert_eq!(resp.action, "launch");
    assert!(resp.accepted);
    assert_eq!(resp.revision, 2);
    assert_eq!(resp.status, "running");
    assert_eq!(resp.severity, "information");
    assert!(resp.follow_intent.is_none());
    let snap = resp.snapshot.expect("snapshot attached");
    assert!(snap.has_session_payload);
    assert_eq!(snap.process_id, Some(4242));
    assert_eq!(snap.session_id, "acp-session-001");

    let follow_msg = load_fixture_message("acp_command_follow_response.json");
    let follow_resp =
        AcpCommandResponse::from_control_message(&follow_msg).expect("valid follow response");
    assert_eq!(follow_resp.action, "follow_in_console");
    assert!(follow_resp.accepted);
    let intent = follow_resp.follow_intent.expect("follow_intent attached");
    assert_eq!(intent.destination, "chat");
    assert_eq!(intent.target_id, "local:acp_session:acp-session-001");
    assert_eq!(intent.session_id, "acp-session-001");
    assert_eq!(intent.runtime_id, "local-acp-runtime");
}

#[test]
fn acp_changed_fixture_decodes_and_validates() {
    let evt_msg = load_fixture_message("acp_changed.json");
    let evt = AcpChangedEvent::from_control_message(&evt_msg).expect("valid acp.changed");
    assert_eq!(evt.revision, 2);
    assert_eq!(evt.process_status, "running");
    assert!(evt.runtime_configured);
    assert!(evt.has_session_payload);
    assert_eq!(evt.session_id, "acp-session-001");

    // Reject C1 control character in session_id on acp.changed.
    let bad_evt = ControlMessage::new(
        "acp.changed",
        "evt-bad",
        None,
        json!({
            "revision": 2,
            "process_status": "running",
            "runtime_configured": true,
            "has_session_payload": true,
            "session_id": "bad\u{009b}csi"
        }),
    )
    .expect("envelope");
    assert_eq!(
        AcpChangedEvent::from_control_message(&bad_evt)
            .unwrap_err()
            .code,
        "invalid_acp_session_id"
    );

    // Reject bogus process_status on acp.changed.
    let bad_status = ControlMessage::new(
        "acp.changed",
        "evt-bad-status",
        None,
        json!({
            "revision": 2,
            "process_status": "bogus",
            "runtime_configured": false,
            "has_session_payload": false,
            "session_id": ""
        }),
    )
    .expect("envelope");
    assert_eq!(
        AcpChangedEvent::from_control_message(&bad_status)
            .unwrap_err()
            .code,
        "invalid_acp_status"
    );
}

#[test]
fn acp_protocol_rejects_invalid_requests_snapshots_and_responses() {
    // Multi-byte 128-char title passes; 129-char, blank, and control chars fail.
    let ok_128 = "é".repeat(MAX_ACP_TITLE_CHARS);
    let ok_req = AcpCommandRequest {
        action: "launch".into(),
        title: Some(ok_128),
    };
    ok_req.validate().expect("128 unicode scalar values valid");

    // Reject null optional refresh on snapshot request.
    let null_refresh = ControlMessage::new(
        "acp.snapshot.request",
        "req-null",
        Some(1_900_000_005_000),
        json!({"refresh": Value::Null}),
    )
    .expect("envelope");
    assert_eq!(
        AcpSnapshotRequest::from_control_message(&null_refresh)
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );

    let bad_commands: Vec<(Value, &str)> = vec![
        (json!({"action": "bogus"}), "invalid_acp_action"),
        (
            json!({"action": "launch", "title": ""}),
            "invalid_acp_title",
        ),
        (
            json!({"action": "launch", "title": "   "}),
            "invalid_acp_title",
        ),
        (
            json!({"action": "launch", "title": "é".repeat(MAX_ACP_TITLE_CHARS + 1)}),
            "invalid_acp_title",
        ),
        (
            json!({"action": "restart", "title": "bad\ntitle"}),
            "invalid_acp_title",
        ),
        (
            json!({"action": "launch", "title": "bad\x7fdel"}),
            "invalid_acp_title",
        ),
        (
            json!({"action": "launch", "title": "bad\u{009b}csi"}),
            "invalid_acp_title",
        ),
        (
            json!({"action": "launch", "title": Value::Null}),
            "invalid_payload_field",
        ),
        (
            json!({"action": "stop", "title": "nope"}),
            "invalid_payload_field",
        ),
        (
            json!({"action": "follow_in_console", "title": "nope"}),
            "invalid_payload_field",
        ),
        (
            json!({"action": "refresh", "title": "nope"}),
            "invalid_payload_field",
        ),
        (
            json!({"action": "refresh", "extra": 1}),
            "unknown_payload_field",
        ),
    ];
    for (payload, expected_code) in bad_commands {
        let msg = ControlMessage::new(
            "acp.command.request",
            "req-bad",
            Some(1_900_000_005_000),
            payload.clone(),
        )
        .expect("envelope");
        let err = AcpCommandRequest::from_control_message(&msg)
            .expect_err(&format!("expected failure for {payload}"));
        assert_eq!(err.code, expected_code, "payload={payload}");
    }

    // Schema version > u32::MAX still reports unsupported_acp_schema_version.
    let mut huge_schema = load_fixture_message("acp_snapshot_response.json");
    huge_schema.payload["schema_version"] = json!(5_000_000_000u64);
    assert_eq!(
        AcpSnapshotResponse::from_control_message(&huge_schema)
            .unwrap_err()
            .code,
        "unsupported_acp_schema_version"
    );

    // Invalid process_status, oversized session_id, control char in runtime_id, u32 overflow pid.
    let mut bad_snap_status = load_fixture_message("acp_snapshot_response.json");
    bad_snap_status.payload["process_status"] = json!("bogus");
    assert_eq!(
        AcpSnapshotResponse::from_control_message(&bad_snap_status)
            .unwrap_err()
            .code,
        "invalid_acp_status"
    );

    let mut bad_sid = load_fixture_message("acp_snapshot_response.json");
    bad_sid.payload["session_id"] = json!("s".repeat(MAX_ACP_ID_CHARS + 1));
    assert_eq!(
        AcpSnapshotResponse::from_control_message(&bad_sid)
            .unwrap_err()
            .code,
        "invalid_acp_session_id"
    );

    let mut bad_rid = load_fixture_message("acp_snapshot_response.json");
    bad_rid.payload["runtime_id"] = json!("bad\x1bansi");
    assert_eq!(
        AcpSnapshotResponse::from_control_message(&bad_rid)
            .unwrap_err()
            .code,
        "invalid_acp_runtime_id"
    );

    let mut huge_pid = load_fixture_message("acp_snapshot_response.json");
    huge_pid.payload["process_id"] = json!(5_000_000_000u64);
    assert_eq!(
        AcpSnapshotResponse::from_control_message(&huge_pid)
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );

    // Command response invariants: revision mismatch, wrong destination, follow_intent on launch,
    // missing follow_intent on accepted follow_in_console, bad severity, bad reason, null optional.
    let mut rev_mismatch = load_fixture_message("acp_command_response.json");
    rev_mismatch.payload["revision"] = json!(99);
    assert_eq!(
        AcpCommandResponse::from_control_message(&rev_mismatch)
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );

    let mut bad_dest = load_fixture_message("acp_command_follow_response.json");
    bad_dest.payload["follow_intent"]["destination"] = json!("settings");
    assert_eq!(
        AcpCommandResponse::from_control_message(&bad_dest)
            .unwrap_err()
            .code,
        "invalid_acp_destination"
    );

    let mut wrong_action_intent = load_fixture_message("acp_command_follow_response.json");
    wrong_action_intent.payload["action"] = json!("launch");
    wrong_action_intent.payload["follow_intent"]["destination"] = json!("settings");
    assert_eq!(
        AcpCommandResponse::from_control_message(&wrong_action_intent)
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );

    // Rejected follow_in_console must not carry follow_intent.
    let mut rejected_with_intent = load_fixture_message("acp_command_follow_response.json");
    rejected_with_intent.payload["accepted"] = json!(false);
    assert_eq!(
        AcpCommandResponse::from_control_message(&rejected_with_intent)
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );

    // Nested snapshot missing key / unknown key and nested follow_intent unknown key preserve exact codes.
    let mut nested_missing_snap = load_fixture_message("acp_command_follow_response.json");
    nested_missing_snap.payload["snapshot"]
        .as_object_mut()
        .unwrap()
        .remove("title_state");
    assert_eq!(
        AcpCommandResponse::from_control_message(&nested_missing_snap)
            .unwrap_err()
            .code,
        "missing_payload_field"
    );

    let mut nested_extra_intent = load_fixture_message("acp_command_follow_response.json");
    nested_extra_intent.payload["follow_intent"]["extra_key"] = json!("nope");
    assert_eq!(
        AcpCommandResponse::from_control_message(&nested_extra_intent)
            .unwrap_err()
            .code,
        "unknown_payload_field"
    );

    // 128-char session_id with 146-char local:acp_session:<session_id> target_id stays valid.
    let long_sid = "s".repeat(MAX_ACP_ID_CHARS);
    let mut long_follow = load_fixture_message("acp_command_follow_response.json");
    long_follow.payload["snapshot"]["session_id"] = json!(long_sid);
    long_follow.payload["follow_intent"]["session_id"] = json!(long_sid);
    long_follow.payload["follow_intent"]["target_id"] =
        json!(format!("local:acp_session:{long_sid}"));
    let parsed_long =
        AcpCommandResponse::from_control_message(&long_follow).expect("128-char sid valid");
    assert_eq!(
        parsed_long.follow_intent.unwrap().target_id,
        format!("local:acp_session:{long_sid}")
    );

    let missing_intent = ControlMessage::new(
        "acp.command.response",
        "req-missing-intent",
        None,
        json!({
            "action": "follow_in_console",
            "accepted": true,
            "revision": 2,
            "status": "running",
            "message": "ok",
            "severity": "information"
        }),
    )
    .expect("envelope");
    assert_eq!(
        AcpCommandResponse::from_control_message(&missing_intent)
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );

    let bad_severity = ControlMessage::new(
        "acp.command.response",
        "req-bad-sev",
        None,
        json!({
            "action": "stop",
            "accepted": false,
            "revision": 2,
            "status": "configured",
            "message": "nope",
            "severity": "critical"
        }),
    )
    .expect("envelope");
    assert_eq!(
        AcpCommandResponse::from_control_message(&bad_severity)
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );

    let bad_reason = ControlMessage::new(
        "acp.command.response",
        "req-bad-reason",
        None,
        json!({
            "action": "stop",
            "accepted": false,
            "revision": 2,
            "status": "configured",
            "message": "nope",
            "severity": "warning",
            "reason": "bad\x1bansi"
        }),
    )
    .expect("envelope");
    assert_eq!(
        AcpCommandResponse::from_control_message(&bad_reason)
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );
}
