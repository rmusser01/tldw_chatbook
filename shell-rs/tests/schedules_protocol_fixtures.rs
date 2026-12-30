use std::fs;
use std::path::PathBuf;

use serde_json::{json, Value};
use tldw_shell::protocol::ControlMessage;
use tldw_shell::schedules_protocol::{
    SchedulesChangedEvent, SchedulesCommandRequest, SchedulesCommandResponse,
    SchedulesSnapshotRequest, SchedulesSnapshotResponse,
};

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("Tests/fixtures/protocol/schedules")
        .join(name)
}

fn load_fixture_msg(name: &str) -> ControlMessage {
    let raw = fs::read_to_string(fixture_path(name)).expect("read schedules fixture");
    serde_json::from_str(&raw).expect("parse ControlMessage")
}

#[test]
fn schedules_snapshot_fixtures_decode_and_roundtrip() {
    let req_msg = load_fixture_msg("schedules_snapshot_request.json");
    let req = SchedulesSnapshotRequest::from_control_message(&req_msg).expect("snapshot request");
    assert_eq!(req.refresh, Some(true));
    let rt_req = req
        .to_control_message(req_msg.request_id.clone(), req_msg.deadline_ms)
        .expect("roundtrip req");
    assert_eq!(
        SchedulesSnapshotRequest::from_control_message(&rt_req).expect("re-parse"),
        req
    );

    let resp_msg = load_fixture_msg("schedules_snapshot_response.json");
    let resp =
        SchedulesSnapshotResponse::from_control_message(&resp_msg).expect("snapshot response");
    assert_eq!(resp.revision, 4);
    assert_eq!(resp.view, "queue");
    assert_eq!(resp.chip, "all");
    assert_eq!(resp.liveness_state, "live");
    assert_eq!(resp.queue_rows.len(), 3);
    assert_eq!(resp.result_rows.len(), 1);
    assert!(resp.selected_queue_detail.is_some());
    assert!(resp.selected_result_detail.is_none());
    let rt_resp = resp
        .to_control_message(resp_msg.request_id.clone())
        .expect("roundtrip resp");
    assert_eq!(
        SchedulesSnapshotResponse::from_control_message(&rt_resp).expect("re-parse"),
        resp
    );
}

#[test]
fn schedules_command_fixtures_decode_and_roundtrip() {
    let req_msg = load_fixture_msg("schedules_command_request.json");
    let req = SchedulesCommandRequest::from_control_message(&req_msg).expect("command request");
    assert_eq!(req.action, "toggle_enabled");
    assert_eq!(req.row_id.as_deref(), Some("reminder:rem-001"));
    let rt_req = req
        .to_control_message(req_msg.request_id.clone(), req_msg.deadline_ms)
        .expect("roundtrip cmd req");
    assert_eq!(
        SchedulesCommandRequest::from_control_message(&rt_req).expect("re-parse"),
        req
    );

    let resp_msg = load_fixture_msg("schedules_command_response.json");
    let resp = SchedulesCommandResponse::from_control_message(&resp_msg).expect("command response");
    assert!(resp.accepted);
    assert_eq!(resp.status, "ok");
    assert_eq!(resp.revision, 5);
    assert!(resp.snapshot.is_some());
    let rt_resp = resp
        .to_control_message(resp_msg.request_id.clone())
        .expect("roundtrip cmd resp");
    assert_eq!(
        SchedulesCommandResponse::from_control_message(&rt_resp).expect("re-parse"),
        resp
    );
}

#[test]
fn schedules_changed_fixture_decodes_and_validates() {
    let msg = load_fixture_msg("schedules_changed.json");
    let evt = SchedulesChangedEvent::from_control_message(&msg).expect("changed event");
    assert_eq!(evt.revision, 6);
    assert_eq!(evt.view, "queue");
    assert_eq!(evt.active_count, 2);
    assert_eq!(evt.unread_results_count, 2);
    assert_eq!(evt.liveness_state, "live");
    let rt = evt
        .to_control_message(msg.request_id.clone())
        .expect("roundtrip changed");
    assert_eq!(
        SchedulesChangedEvent::from_control_message(&rt).expect("re-parse"),
        evt
    );
}

#[test]
fn schedules_protocol_rejects_invalid_fixtures_and_invariants() {
    let raw = fs::read_to_string(fixture_path("schedules_invalid_messages.json"))
        .expect("read invalid fixtures");
    let cases: Vec<Value> = serde_json::from_str(&raw).expect("parse cases");
    assert!(cases.len() >= 8);

    for case in cases {
        let label = case["case"].as_str().expect("case");
        let expected = case["expected_code"].as_str().expect("expected_code");
        let msg: ControlMessage =
            serde_json::from_value(case["message"].clone()).expect("parse case msg");
        let err = match msg.message_type.as_str() {
            "schedules.snapshot.request" => {
                SchedulesSnapshotRequest::from_control_message(&msg).unwrap_err()
            }
            "schedules.snapshot.response" => {
                SchedulesSnapshotResponse::from_control_message(&msg).unwrap_err()
            }
            "schedules.command.request" => {
                SchedulesCommandRequest::from_control_message(&msg).unwrap_err()
            }
            "schedules.command.response" => {
                SchedulesCommandResponse::from_control_message(&msg).unwrap_err()
            }
            "schedules.changed" => SchedulesChangedEvent::from_control_message(&msg).unwrap_err(),
            other => panic!("unexpected message_type {other}"),
        };
        assert_eq!(err.code, expected, "mismatch on invalid case {label}");
    }

    // Cross-field invariant: total_queue_count < queue_rows.len() rejected.
    let mut bad_snap = SchedulesSnapshotResponse::from_control_message(&load_fixture_msg(
        "schedules_snapshot_response.json",
    ))
    .expect("valid snap");
    bad_snap.total_queue_count = 1;
    assert_eq!(
        bad_snap.validate().unwrap_err().code,
        "invalid_payload_field"
    );

    // Cross-field invariant: selected_queue_detail.row_id != selected_row_id rejected.
    let mut bad_detail = SchedulesSnapshotResponse::from_control_message(&load_fixture_msg(
        "schedules_snapshot_response.json",
    ))
    .expect("valid snap");
    bad_detail.selected_row_id = "reminder:other".into();
    assert_eq!(
        bad_detail.validate().unwrap_err().code,
        "invalid_payload_field"
    );

    // Disallowed vertical-tab/escape control chars in multiline body rejected.
    let bad_body_msg = ControlMessage::new(
        "schedules.command.request",
        "bad-body-1",
        Some(1767096005000),
        json!({
            "action": "create_reminder",
            "title": "Test",
            "body": "ok\n\x1b[31mred"
        }),
    )
    .expect("msg");
    assert_eq!(
        SchedulesCommandRequest::from_control_message(&bad_body_msg)
            .unwrap_err()
            .code,
        "invalid_payload_field"
    );
}
