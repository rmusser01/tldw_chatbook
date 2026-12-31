use serde_json::Value;

use tldw_shell::protocol::ControlMessage;
use tldw_shell::writing_protocol::{
    WritingChangedEvent, WritingCommandRequest, WritingCommandResponse, WritingSnapshotRequest,
    WritingSnapshotResponse, MAX_WRITING_BODY_BYTES, MAX_WRITING_QUERY_BYTES,
    WRITING_PROTOCOL_SCHEMA_VERSION,
};

const SNAP_REQ_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/writing/writing_snapshot_request.json");
const SNAP_RESP_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/writing/writing_snapshot_response.json");
const CMD_REQ_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/writing/writing_command_request.json");
const CMD_RESP_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/writing/writing_command_response.json");
const CHANGED_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/writing/writing_changed_event.json");
const INVALID_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/writing/writing_invalid_messages.json");

#[test]
fn writing_snapshot_fixtures_decode_and_roundtrip() {
    let req_msg: ControlMessage = serde_json::from_str(SNAP_REQ_JSON).expect("parse snap req");
    let req = WritingSnapshotRequest::from_control_message(&req_msg).expect("validate snap req");
    assert_eq!(req.refresh, Some(true));
    let round_req = req
        .to_control_message(req_msg.request_id.clone(), req_msg.deadline_ms)
        .expect("encode snap req");
    assert_eq!(round_req, req_msg);

    let resp_msg: ControlMessage = serde_json::from_str(SNAP_RESP_JSON).expect("parse snap resp");
    let resp =
        WritingSnapshotResponse::from_control_message(&resp_msg).expect("validate snap resp");
    assert_eq!(resp.schema_version, WRITING_PROTOCOL_SCHEMA_VERSION);
    assert_eq!(resp.backend, "local");
    assert_eq!(resp.mode, "workbench");
    assert_eq!(resp.section, "outline");
    assert_eq!(resp.projects.len(), 1);
    assert_eq!(resp.outline.len(), 3);
    assert!(resp.active_scene.is_some());
    assert_eq!(resp.versions.len(), 2);
    assert_eq!(resp.trash.len(), 1);
    assert_eq!(resp.bible_entries.len(), 1);
    let round_resp = resp
        .to_control_message(resp_msg.request_id.clone())
        .expect("encode snap resp");
    assert_eq!(round_resp, resp_msg);
}

#[test]
fn writing_command_fixtures_decode_and_roundtrip() {
    let req_msg: ControlMessage = serde_json::from_str(CMD_REQ_JSON).expect("parse cmd req");
    let req = WritingCommandRequest::from_control_message(&req_msg).expect("validate cmd req");
    assert_eq!(req.action, "save_scene");
    assert_eq!(req.expected_version, Some(2));
    let round_req = req
        .to_control_message(req_msg.request_id.clone(), req_msg.deadline_ms)
        .expect("encode cmd req");
    assert_eq!(round_req, req_msg);

    let resp_msg: ControlMessage = serde_json::from_str(CMD_RESP_JSON).expect("parse cmd resp");
    let resp = WritingCommandResponse::from_control_message(&resp_msg).expect("validate cmd resp");
    assert_eq!(resp.action, "save_scene");
    assert!(resp.accepted);
    assert_eq!(resp.revision, 5);
    assert!(resp.snapshot.is_some());
    let round_resp = resp
        .to_control_message(resp_msg.request_id.clone())
        .expect("encode cmd resp");
    assert_eq!(round_resp, resp_msg);
}

#[test]
fn writing_changed_fixture_decodes_and_validates() {
    let evt_msg: ControlMessage = serde_json::from_str(CHANGED_JSON).expect("parse changed");
    let evt = WritingChangedEvent::from_control_message(&evt_msg).expect("validate changed");
    assert_eq!(evt.revision, 5);
    assert_eq!(evt.backend, "local");
    assert_eq!(evt.mode, "workbench");
    assert_eq!(evt.section, "outline");
    assert_eq!(evt.scene_count, 1);
    assert_eq!(evt.total_words, 15);
    let round_evt = evt
        .to_control_message(evt_msg.request_id.clone())
        .expect("encode changed");
    assert_eq!(round_evt, evt_msg);
}

#[test]
fn writing_protocol_rejects_invalid_fixtures_and_invariants() {
    let cases: Vec<Value> = serde_json::from_str(INVALID_JSON).expect("parse invalid list");
    assert!(cases.len() >= 27);

    for case in &cases {
        let name = case["name"].as_str().unwrap_or("unnamed");
        let msg_val = &case["message"];
        let msg_type = msg_val["type"].as_str().unwrap_or("");
        let parsed: Result<ControlMessage, _> = serde_json::from_value(msg_val.clone());
        let outcome = parsed
            .map_err(|e| e.to_string())
            .and_then(|msg| match msg_type {
                "writing.snapshot.request" => WritingSnapshotRequest::from_control_message(&msg)
                    .map(|_| ())
                    .map_err(|e| e.detail),
                "writing.snapshot.response" => WritingSnapshotResponse::from_control_message(&msg)
                    .map(|_| ())
                    .map_err(|e| e.detail),
                "writing.command.request" => WritingCommandRequest::from_control_message(&msg)
                    .map(|_| ())
                    .map_err(|e| e.detail),
                "writing.command.response" => WritingCommandResponse::from_control_message(&msg)
                    .map(|_| ())
                    .map_err(|e| e.detail),
                "writing.changed" => WritingChangedEvent::from_control_message(&msg)
                    .map(|_| ())
                    .map_err(|e| e.detail),
                other => Err(format!("unknown type {other}")),
            });
        assert!(
            outcome.is_err(),
            "negative fixture '{name}' unexpectedly succeeded"
        );
    }

    // UTF-8 byte bounds & snapshot backend mismatch
    let long_query = "é".repeat(MAX_WRITING_QUERY_BYTES / 2 + 1);
    assert!(WritingCommandRequest {
        action: "set_filter".into(),
        query: Some(long_query),
        ..WritingCommandRequest::default()
    }
    .validate()
    .is_err());

    let long_body = "a".repeat(MAX_WRITING_BODY_BYTES + 1);
    assert!(WritingCommandRequest {
        action: "save_scene".into(),
        body_markdown: Some(long_body),
        ..WritingCommandRequest::default()
    }
    .validate()
    .is_err());

    let resp_msg: ControlMessage = serde_json::from_str(SNAP_RESP_JSON).expect("parse snap resp");
    let mut bad_snap =
        WritingSnapshotResponse::from_control_message(&resp_msg).expect("validate snap resp");
    bad_snap.capabilities.backend = "server".into();
    assert!(bad_snap.validate().is_err());

    let mut bad_schema =
        WritingSnapshotResponse::from_control_message(&resp_msg).expect("validate snap resp");
    bad_schema.schema_version = 2;
    assert!(bad_schema.validate().is_err());
}
