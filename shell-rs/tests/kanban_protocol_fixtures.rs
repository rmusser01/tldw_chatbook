use std::fs;
use std::path::PathBuf;

use serde_json::{json, Value};
use tldw_shell::kanban_protocol::{
    KanbanChangedEvent, KanbanCommandRequest, KanbanCommandResponse, KanbanSnapshotRequest,
    KanbanSnapshotResponse, KANBAN_PROTOCOL_SCHEMA_VERSION,
};
use tldw_shell::protocol::{decode_control_frame, encode_control_frame, ControlMessage};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("Tests")
        .join("fixtures")
        .join("protocol")
        .join("kanban")
}

fn load_fixture(name: &str) -> ControlMessage {
    let path = fixtures_dir().join(name);
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("failed to read fixture {}: {err}", path.display()));
    let msg: ControlMessage = serde_json::from_str(&raw)
        .unwrap_or_else(|err| panic!("failed to parse fixture {}: {err}", path.display()));
    msg.validate_envelope()
        .unwrap_or_else(|err| panic!("fixture {} failed envelope validation: {err}", name));
    let framed = encode_control_frame(&msg).expect("fixture must encode");
    decode_control_frame(&framed).expect("fixture frame must decode")
}

#[test]
fn kanban_snapshot_fixtures_decode_and_roundtrip() {
    let req_msg = load_fixture("kanban_snapshot_request.json");
    let req = KanbanSnapshotRequest::from_control_message(&req_msg).expect("valid snapshot req");
    assert_eq!(req.refresh, Some(true));
    let re_req = req
        .to_control_message(req_msg.request_id.clone(), req_msg.deadline_ms)
        .expect("re-encode req");
    assert_eq!(re_req, req_msg);

    let resp_msg = load_fixture("kanban_snapshot_response.json");
    let resp =
        KanbanSnapshotResponse::from_control_message(&resp_msg).expect("valid snapshot resp");
    assert_eq!(resp.schema_version, KANBAN_PROTOCOL_SCHEMA_VERSION);
    assert!(resp.has_board);
    assert_eq!(resp.board_name, "Personal");
    assert_eq!(resp.columns.len(), 3);
    assert_eq!(resp.selected_card_id, "101");
    let detail = resp.selected_card.as_ref().expect("selected card detail");
    assert_eq!(detail.checklists.len(), 2);
    assert!(detail.description.contains('\n'));
    let re_resp = resp
        .to_control_message(resp_msg.request_id.clone(), resp_msg.deadline_ms)
        .expect("re-encode resp");
    assert_eq!(re_resp, resp_msg);
}

#[test]
fn kanban_command_fixtures_decode_and_roundtrip() {
    let cmd_msg = load_fixture("kanban_command_request_move.json");
    let cmd = KanbanCommandRequest::from_control_message(&cmd_msg).expect("valid command req");
    assert_eq!(cmd.action, "move_card_relative");
    assert_eq!(cmd.card_id.as_deref(), Some("101"));
    assert_eq!(cmd.delta, Some(1));
    assert_eq!(
        cmd.to_control_message(cmd_msg.request_id.clone(), cmd_msg.deadline_ms)
            .expect("re-encode"),
        cmd_msg
    );

    let ok_msg = load_fixture("kanban_command_response_ok.json");
    let ok = KanbanCommandResponse::from_control_message(&ok_msg).expect("valid ok resp");
    assert!(ok.accepted);
    assert_eq!(ok.status, "ok");
    assert!(ok.snapshot.is_some());
    assert_eq!(
        ok.to_control_message(ok_msg.request_id.clone(), ok_msg.deadline_ms)
            .expect("re-encode"),
        ok_msg
    );

    let dec_msg = load_fixture("kanban_command_response_declined.json");
    let dec = KanbanCommandResponse::from_control_message(&dec_msg).expect("valid declined resp");
    assert!(!dec.accepted);
    assert_eq!(dec.status, "declined");
    assert_eq!(dec.reason.as_deref(), Some("board_read_only"));
    assert_eq!(
        dec.to_control_message(dec_msg.request_id.clone(), dec_msg.deadline_ms)
            .expect("re-encode"),
        dec_msg
    );
}

#[test]
fn kanban_changed_fixture_decodes_and_validates() {
    let msg = load_fixture("kanban_changed.json");
    let evt = KanbanChangedEvent::from_control_message(&msg).expect("valid kanban.changed");
    assert_eq!(evt.active_board_key, "local:1");
    assert_eq!(evt.board_count, 2);
    assert_eq!(evt.column_count, 3);
    assert_eq!(evt.visible_card_count, 1);
    assert!(!evt.read_only);
    assert_eq!(
        evt.to_control_message(msg.request_id.clone(), msg.deadline_ms)
            .expect("re-encode"),
        msg
    );
}

#[test]
fn kanban_protocol_rejects_invalid_requests_snapshots_and_responses() {
    // Unknown action
    let err = KanbanCommandRequest::from_control_message(
        &ControlMessage::new(
            "kanban.command.request",
            "req-1",
            None,
            json!({"action": "nuke_board"}),
        )
        .expect("envelope"),
    )
    .expect_err("unknown action must fail");
    assert_eq!(err.code, "invalid_kanban_action");

    // Disallowed extra key on refresh
    let err = KanbanCommandRequest::from_control_message(
        &ControlMessage::new(
            "kanban.command.request",
            "req-2",
            None,
            json!({"action": "refresh", "card_id": "1"}),
        )
        .expect("envelope"),
    )
    .expect_err("extra key on refresh must fail");
    assert_eq!(err.code, "unknown_payload_field");

    // Invalid delta
    let err = KanbanCommandRequest::reorder_card("101", 2)
        .validate()
        .expect_err("delta 2 must fail");
    assert_eq!(err.code, "invalid_kanban_delta");

    // Invalid direction
    let err = KanbanCommandRequest::move_selection("sideways")
        .validate()
        .expect_err("invalid direction must fail");
    assert_eq!(err.code, "invalid_kanban_direction");

    // Control char in card_id
    let err = KanbanCommandRequest::select_card("101\x1b[31m")
        .validate()
        .expect_err("ANSI escape in card_id must fail");
    assert_eq!(err.code, "invalid_kanban_card_id");

    // Blank title on create_card
    let err = KanbanCommandRequest::create_card("   ", None)
        .validate()
        .expect_err("blank title must fail");
    assert_eq!(err.code, "invalid_payload_field");

    // Unsupported schema_version on snapshot
    let mut bad_snap = load_fixture("kanban_snapshot_response.json");
    bad_snap
        .payload
        .as_object_mut()
        .expect("object")
        .insert("schema_version".into(), json!(99));
    let err = KanbanSnapshotResponse::from_control_message(&bad_snap)
        .expect_err("unsupported schema_version must fail");
    assert_eq!(err.code, "unsupported_schema_version");

    // Declined response without reason
    let mut no_reason = load_fixture("kanban_command_response_declined.json");
    no_reason
        .payload
        .as_object_mut()
        .expect("object")
        .remove("reason");
    let err = KanbanCommandResponse::from_control_message(&no_reason)
        .expect_err("declined without reason must fail");
    assert_eq!(err.code, "invalid_payload_field");

    // Snapshot revision mismatch inside command response
    let mut rev_mismatch = load_fixture("kanban_command_response_ok.json");
    if let Some(Value::Object(snap_map)) = rev_mismatch
        .payload
        .as_object_mut()
        .expect("object")
        .get_mut("snapshot")
    {
        snap_map.insert("revision".into(), json!(999));
    }
    let err = KanbanCommandResponse::from_control_message(&rev_mismatch)
        .expect_err("revision mismatch must fail");
    assert_eq!(err.code, "invalid_payload_field");

    // Wrong message_type
    let wrong_type = load_fixture("kanban_changed.json");
    let err = KanbanSnapshotResponse::from_control_message(&wrong_type)
        .expect_err("wrong message_type must fail");
    assert_eq!(err.code, "unexpected_message_type");

    // Disallowed control chars in multiline description (ANSI ESC, NUL, C1 CSI)
    for bad_desc in ["line1\x1b[31mred", "line1\0nul", "line1\u{009B}31m"] {
        let mut req = KanbanCommandRequest::create_card("Valid title", None);
        req.description = Some(bad_desc.into());
        let err = req
            .validate()
            .expect_err("control char in description must fail");
        assert_eq!(err.code, "invalid_payload_field");
    }

    // Explicit null & wrong-type parity error codes on requests
    let err = KanbanSnapshotRequest::from_control_message(
        &ControlMessage::new(
            "kanban.snapshot.request",
            "req-null-refresh",
            None,
            json!({"refresh": null}),
        )
        .expect("envelope"),
    )
    .expect_err("explicit null refresh must fail");
    assert_eq!(err.code, "invalid_payload_field");

    let err = KanbanCommandRequest::from_control_message(
        &ControlMessage::new(
            "kanban.command.request",
            "req-bool-delta",
            None,
            json!({"action": "reorder_card", "card_id": "101", "delta": true}),
        )
        .expect("envelope"),
    )
    .expect_err("bool delta must fail with invalid_kanban_delta");
    assert_eq!(err.code, "invalid_kanban_delta");

    let err = KanbanCommandRequest::from_control_message(
        &ControlMessage::new(
            "kanban.command.request",
            "req-null-filter",
            None,
            json!({"action": "set_filter", "text": null}),
        )
        .expect("envelope"),
    )
    .expect_err("null filter must fail with invalid_payload_field");
    assert_eq!(err.code, "invalid_payload_field");

    let err = KanbanCommandRequest::from_control_message(
        &ControlMessage::new(
            "kanban.command.request",
            "req-int-filter",
            None,
            json!({"action": "set_filter", "text": 123}),
        )
        .expect("envelope"),
    )
    .expect_err("non-string filter must fail with invalid_kanban_filter");
    assert_eq!(err.code, "invalid_kanban_filter");

    let err = KanbanCommandRequest::from_control_message(
        &ControlMessage::new(
            "kanban.command.request",
            "req-null-desc",
            None,
            json!({"action": "create_card", "title": "Ok", "description": null}),
        )
        .expect("envelope"),
    )
    .expect_err("explicit null description must fail");
    assert_eq!(err.code, "invalid_payload_field");

    // Unknown / missing top-level keys on snapshot response match Python error codes
    let mut extra_snap = load_fixture("kanban_snapshot_response.json");
    extra_snap
        .payload
        .as_object_mut()
        .expect("object")
        .insert("extra_field".into(), json!(1));
    let err = KanbanSnapshotResponse::from_control_message(&extra_snap)
        .expect_err("unknown top-level key must fail");
    assert_eq!(err.code, "unknown_payload_field");

    let mut missing_snap = load_fixture("kanban_snapshot_response.json");
    missing_snap
        .payload
        .as_object_mut()
        .expect("object")
        .remove("board_name");
    let err = KanbanSnapshotResponse::from_control_message(&missing_snap)
        .expect_err("missing top-level key must fail");
    assert_eq!(err.code, "missing_payload_field");

    // Cross-field snapshot invariants: selected_card_id missing from columns & selected_card absent
    let mut bad_sel = load_fixture("kanban_snapshot_response.json");
    bad_sel
        .payload
        .as_object_mut()
        .expect("object")
        .insert("selected_card_id".into(), json!("999"));
    let err = KanbanSnapshotResponse::from_control_message(&bad_sel)
        .expect_err("unlisted selected_card_id must fail");
    assert_eq!(err.code, "invalid_payload_field");

    let mut no_detail = load_fixture("kanban_snapshot_response.json");
    no_detail
        .payload
        .as_object_mut()
        .expect("object")
        .remove("selected_card");
    let err = KanbanSnapshotResponse::from_control_message(&no_detail)
        .expect_err("missing selected_card for non-empty selected_card_id must fail");
    assert_eq!(err.code, "invalid_payload_field");

    // Large board unfiltered total_count (8308 tasks) with capped wire slice succeeds
    let mut large_snap = load_fixture("kanban_snapshot_response.json");
    if let Some(Value::Array(cols)) = large_snap
        .payload
        .as_object_mut()
        .expect("object")
        .get_mut("columns")
    {
        if let Some(Value::Object(col0)) = cols.get_mut(0) {
            col0.insert("total_count".into(), json!(8308));
        }
    }
    let decoded_large =
        KanbanSnapshotResponse::from_control_message(&large_snap).expect("8308 total_count valid");
    assert_eq!(decoded_large.columns[0].total_count, 8308);
}
