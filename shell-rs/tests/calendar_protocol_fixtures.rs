use serde_json::Value;

use tldw_shell::calendar_protocol::{
    CalendarChangedEvent, CalendarCommandRequest, CalendarCommandResponse, CalendarSnapshotRequest,
    CalendarSnapshotResponse,
};
use tldw_shell::protocol::ControlMessage;

const SNAP_REQ_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/calendar/calendar_snapshot_request.json");
const SNAP_RESP_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/calendar/calendar_snapshot_response.json");
const CMD_REQ_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/calendar/calendar_command_request.json");
const CMD_RESP_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/calendar/calendar_command_response.json");
const CHANGED_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/calendar/calendar_changed.json");
const INVALID_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/calendar/calendar_invalid_messages.json");

#[test]
fn calendar_snapshot_fixtures_decode_and_roundtrip() {
    let req_msg: ControlMessage = serde_json::from_str(SNAP_REQ_JSON).expect("parse req");
    let req = CalendarSnapshotRequest::from_control_message(&req_msg).expect("validate req");
    assert_eq!(req.refresh, Some(true));
    let rt_req = CalendarSnapshotRequest::from_control_message(
        &req.to_control_message("r1".to_string(), Some(5000))
            .expect("encode"),
    )
    .expect("roundtrip");
    assert_eq!(rt_req, req);

    let resp_msg: ControlMessage = serde_json::from_str(SNAP_RESP_JSON).expect("parse resp");
    let resp = CalendarSnapshotResponse::from_control_message(&resp_msg).expect("validate resp");
    assert_eq!(resp.view_mode, "agenda");
    assert_eq!(resp.source_mode, "local");
    assert_eq!(resp.calendars.len(), 1);
    assert_eq!(resp.items.len(), 1);
    assert!(resp.selected_item.is_some());
    assert_eq!(resp.day_buckets.len(), 1);
    assert_eq!(resp.visible_item_count, 1);
    let rt_resp = CalendarSnapshotResponse::from_control_message(
        &resp.to_control_message("r2".to_string()).expect("encode"),
    )
    .expect("roundtrip");
    assert_eq!(rt_resp, resp);
}

#[test]
fn calendar_command_fixtures_decode_and_roundtrip() {
    let req_msg: ControlMessage = serde_json::from_str(CMD_REQ_JSON).expect("parse cmd req");
    let req = CalendarCommandRequest::from_control_message(&req_msg).expect("validate cmd req");
    assert_eq!(req.action, "update_item");
    assert_eq!(req.calendar_item_id, Some(101));
    assert_eq!(req.scope.as_deref(), Some("single"));
    let rt_req = CalendarCommandRequest::from_control_message(
        &req.to_control_message("c1".to_string(), Some(5000))
            .expect("encode"),
    )
    .expect("roundtrip");
    assert_eq!(rt_req, req);

    let resp_msg: ControlMessage = serde_json::from_str(CMD_RESP_JSON).expect("parse cmd resp");
    let resp = CalendarCommandResponse::from_control_message(&resp_msg).expect("validate cmd resp");
    assert!(resp.accepted);
    let nav = resp.navigation.as_ref().expect("navigation present");
    assert_eq!(nav.target_route, "library");
    assert_eq!(
        nav.screen_context.get("note_id").map(String::as_str),
        Some("note-42")
    );
    let rt_resp = CalendarCommandResponse::from_control_message(
        &resp.to_control_message("c1".to_string()).expect("encode"),
    )
    .expect("roundtrip");
    assert_eq!(rt_resp, resp);
}

#[test]
fn calendar_changed_fixture_decodes_and_validates() {
    let msg: ControlMessage = serde_json::from_str(CHANGED_JSON).expect("parse changed");
    let evt = CalendarChangedEvent::from_control_message(&msg).expect("validate changed");
    assert_eq!(evt.revision, 6);
    assert_eq!(evt.view_mode, "week");
    assert_eq!(evt.source_mode, "local");
    assert_eq!(evt.visible_item_count, 3);
    let rt = CalendarChangedEvent::from_control_message(
        &evt.to_control_message("e1".to_string()).expect("encode"),
    )
    .expect("roundtrip");
    assert_eq!(rt, evt);
}

#[test]
fn calendar_protocol_rejects_invalid_fixtures_and_invariants() {
    let cases: Vec<Value> = serde_json::from_str(INVALID_JSON).expect("parse invalid array");
    assert!(cases.len() >= 25);
    for case in cases {
        let name = case["case"].as_str().expect("case name");
        let expected_code = case["expected_code"].as_str().expect("expected code");
        let msg: ControlMessage =
            serde_json::from_value(case["message"].clone()).expect("control message envelope");
        let err = match msg.message_type.as_str() {
            "calendar.snapshot.request" => {
                CalendarSnapshotRequest::from_control_message(&msg).unwrap_err()
            }
            "calendar.snapshot.response" => {
                CalendarSnapshotResponse::from_control_message(&msg).unwrap_err()
            }
            "calendar.command.request" => {
                CalendarCommandRequest::from_control_message(&msg).unwrap_err()
            }
            "calendar.command.response" => {
                CalendarCommandResponse::from_control_message(&msg).unwrap_err()
            }
            "calendar.changed" => CalendarChangedEvent::from_control_message(&msg).unwrap_err(),
            other => panic!("unexpected fixture type {other}"),
        };
        assert_eq!(err.code, expected_code, "case '{name}' mismatch: {err}");
    }
}
