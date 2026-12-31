use serde_json::Value;

use tldw_shell::protocol::ControlMessage;
use tldw_shell::watchlists_protocol::{
    WatchlistsChangedEvent, WatchlistsCommandRequest, WatchlistsCommandResponse,
    WatchlistsSnapshotRequest, WatchlistsSnapshotResponse,
};

const SNAP_REQ_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/watchlists/watchlists_snapshot_request.json");
const SNAP_RESP_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/watchlists/watchlists_snapshot_response.json");
const CMD_REQ_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/watchlists/watchlists_command_request.json");
const CMD_RESP_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/watchlists/watchlists_command_response.json");
const CHANGED_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/watchlists/watchlists_changed.json");
const INVALID_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/watchlists/watchlists_invalid_messages.json");

#[test]
fn watchlists_snapshot_fixtures_decode_and_roundtrip() {
    let req_msg: ControlMessage = serde_json::from_str(SNAP_REQ_JSON).expect("parse req");
    let req = WatchlistsSnapshotRequest::from_control_message(&req_msg).expect("validate req");
    assert_eq!(req.refresh, Some(true));
    let rt_req = WatchlistsSnapshotRequest::from_control_message(
        &req.to_control_message("r1".into(), Some(5000))
            .expect("encode"),
    )
    .expect("roundtrip");
    assert_eq!(rt_req, req);

    let resp_msg: ControlMessage = serde_json::from_str(SNAP_RESP_JSON).expect("parse resp");
    let resp = WatchlistsSnapshotResponse::from_control_message(&resp_msg).expect("validate resp");
    assert_eq!(resp.backend, "local");
    assert_eq!(resp.section, "items");
    assert_eq!(resp.watchlists.len(), 1);
    assert_eq!(resp.items.len(), 1);
    assert!(resp.selected_item.is_some());
    assert_eq!(resp.sources.len(), 1);
    assert_eq!(resp.runs.len(), 1);
    assert!(resp.selected_run_detail.is_some());
    assert_eq!(resp.rules.len(), 1);
    assert_eq!(resp.notifications.len(), 1);
    assert_eq!(resp.briefings.len(), 1);
    assert_eq!(resp.overview.unread_items, 1);
}

#[test]
fn watchlists_command_fixtures_decode_and_roundtrip() {
    let req_msg: ControlMessage = serde_json::from_str(CMD_REQ_JSON).expect("parse cmd req");
    let req = WatchlistsCommandRequest::from_control_message(&req_msg).expect("validate cmd req");
    assert_eq!(req.action, "set_item_status");
    assert_eq!(req.status.as_deref(), Some("reviewed"));
    assert!(req.validate().is_ok());
    let rt = WatchlistsCommandRequest::from_control_message(
        &req.to_control_message("c1".into(), Some(5000))
            .expect("encode"),
    )
    .expect("roundtrip");
    assert_eq!(rt, req);

    let resp_msg: ControlMessage = serde_json::from_str(CMD_RESP_JSON).expect("parse cmd resp");
    let resp =
        WatchlistsCommandResponse::from_control_message(&resp_msg).expect("validate cmd resp");
    assert!(resp.accepted);
    assert_eq!(resp.status, "ok");
    assert_eq!(resp.revision, 6);
}

#[test]
fn watchlists_changed_fixture_decodes_and_validates() {
    let msg: ControlMessage = serde_json::from_str(CHANGED_JSON).expect("parse changed");
    let evt = WatchlistsChangedEvent::from_control_message(&msg).expect("validate changed");
    assert_eq!(evt.revision, 7);
    assert_eq!(evt.backend, "local");
    assert_eq!(evt.section, "items");
    assert_eq!(evt.unread_items, 3);
    assert_eq!(evt.unread_notifications, 2);
}

#[test]
fn watchlists_protocol_rejects_invalid_fixtures_and_invariants() {
    let doc: Value = serde_json::from_str(INVALID_JSON).expect("parse invalid fixtures");
    let cases = doc["cases"].as_array().expect("cases array");
    assert!(cases.len() >= 20, "expected >=20 negative cases");

    for case in cases {
        let name = case["name"].as_str().expect("case name");
        let kind = case["kind"].as_str().expect("case kind");
        let expected = case["expected_error"].as_str().expect("expected_error");
        let msg: ControlMessage =
            serde_json::from_value(case["message"].clone()).expect("parse case msg");

        let err = match kind {
            "snapshot_request" => WatchlistsSnapshotRequest::from_control_message(&msg)
                .expect_err(&format!("case '{name}' must fail")),
            "snapshot_response" => WatchlistsSnapshotResponse::from_control_message(&msg)
                .expect_err(&format!("case '{name}' must fail")),
            "command_request" => WatchlistsCommandRequest::from_control_message(&msg)
                .expect_err(&format!("case '{name}' must fail")),
            "command_response" => WatchlistsCommandResponse::from_control_message(&msg)
                .expect_err(&format!("case '{name}' must fail")),
            "changed" => WatchlistsChangedEvent::from_control_message(&msg)
                .expect_err(&format!("case '{name}' must fail")),
            other => panic!("unexpected kind '{other}'"),
        };
        assert_eq!(
            err.code, expected,
            "case '{name}' error code mismatch: got {} (detail={}), expected {expected}",
            err.code, err.detail
        );
    }
}
