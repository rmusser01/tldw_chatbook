use serde_json::Value;

use tldw_shell::protocol::ControlMessage;
use tldw_shell::workflows_protocol::{
    WorkflowsChangedEvent, WorkflowsCommandRequest, WorkflowsCommandResponse,
    WorkflowsSnapshotRequest, WorkflowsSnapshotResponse,
};

const SNAP_REQ_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/workflows/workflows_snapshot_request.json");
const SNAP_RESP_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/workflows/workflows_snapshot_response.json");
const CMD_REQ_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/workflows/workflows_command_request.json");
const CMD_RESP_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/workflows/workflows_command_response.json");
const CHANGED_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/workflows/workflows_changed.json");
const INVALID_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/workflows/workflows_invalid_messages.json");

#[test]
fn workflows_snapshot_fixtures_decode_and_roundtrip() {
    let req_msg: ControlMessage = serde_json::from_str(SNAP_REQ_JSON).expect("parse req");
    let req = WorkflowsSnapshotRequest::from_control_message(&req_msg).expect("validate req");
    assert_eq!(req.refresh, Some(true));
    let rt_req = WorkflowsSnapshotRequest::from_control_message(
        &req.to_control_message("r1", Some(5000)).expect("encode"),
    )
    .expect("roundtrip");
    assert_eq!(rt_req, req);

    let resp_msg: ControlMessage = serde_json::from_str(SNAP_RESP_JSON).expect("parse resp");
    let resp = WorkflowsSnapshotResponse::from_control_message(&resp_msg).expect("validate resp");
    assert_eq!(resp.total_workflows_count, 2);
    assert_eq!(resp.step_rows.len(), 2);
    assert_eq!(resp.revision_rows.len(), 2);
    assert!(resp.selected_workflow_detail.is_some());
    assert!(resp.selected_step_detail.is_some());
    let rt_resp = WorkflowsSnapshotResponse::from_control_message(
        &resp.to_control_message("r2").expect("encode"),
    )
    .expect("roundtrip");
    assert_eq!(rt_resp, resp);
}

#[test]
fn workflows_command_fixtures_decode_and_roundtrip() {
    let req_msg: ControlMessage = serde_json::from_str(CMD_REQ_JSON).expect("parse cmd req");
    let req = WorkflowsCommandRequest::from_control_message(&req_msg).expect("validate cmd req");
    assert_eq!(req.action, "add_step");
    assert_eq!(req.step_type.as_deref(), Some("prompt"));
    let rt_req = WorkflowsCommandRequest::from_control_message(
        &req.to_control_message("c1", Some(5000)).expect("encode"),
    )
    .expect("roundtrip");
    assert_eq!(rt_req, req);

    let resp_msg: ControlMessage = serde_json::from_str(CMD_RESP_JSON).expect("parse cmd resp");
    let resp =
        WorkflowsCommandResponse::from_control_message(&resp_msg).expect("validate cmd resp");
    assert!(resp.accepted);
    let rt_resp = WorkflowsCommandResponse::from_control_message(
        &resp.to_control_message("c1").expect("encode"),
    )
    .expect("roundtrip");
    assert_eq!(rt_resp, resp);

    let eff_req =
        WorkflowsCommandRequest::answer_effect("run-7", "step-note", "a".repeat(64), true);
    let rt_eff = WorkflowsCommandRequest::from_control_message(
        &eff_req
            .to_control_message("c2", Some(5000))
            .expect("encode"),
    )
    .expect("roundtrip answer_effect");
    assert_eq!(rt_eff, eff_req);
}

#[test]
fn workflows_changed_fixture_decodes_and_validates() {
    let msg: ControlMessage = serde_json::from_str(CHANGED_JSON).expect("parse changed");
    let evt = WorkflowsChangedEvent::from_control_message(&msg).expect("validate changed");
    assert_eq!(evt.revision, 6);
    assert_eq!(evt.draft_status, "dirty");
    let rt =
        WorkflowsChangedEvent::from_control_message(&evt.to_control_message("e1").expect("encode"))
            .expect("roundtrip");
    assert_eq!(rt, evt);
}

#[test]
fn workflows_protocol_rejects_invalid_fixtures_and_invariants() {
    let cases: Vec<Value> = serde_json::from_str(INVALID_JSON).expect("parse invalid array");
    assert!(cases.len() >= 25);
    for case in cases {
        let name = case["case"].as_str().expect("case name");
        let expected_code = case["expected_code"].as_str().expect("expected code");
        let msg: ControlMessage =
            serde_json::from_value(case["message"].clone()).expect("control message envelope");
        let err = match msg.message_type.as_str() {
            "workflows.snapshot.request" => {
                WorkflowsSnapshotRequest::from_control_message(&msg).unwrap_err()
            }
            "workflows.snapshot.response" => {
                WorkflowsSnapshotResponse::from_control_message(&msg).unwrap_err()
            }
            "workflows.command.request" => {
                WorkflowsCommandRequest::from_control_message(&msg).unwrap_err()
            }
            "workflows.command.response" => {
                WorkflowsCommandResponse::from_control_message(&msg).unwrap_err()
            }
            "workflows.changed" => WorkflowsChangedEvent::from_control_message(&msg).unwrap_err(),
            other => panic!("unexpected fixture type {other}"),
        };
        assert_eq!(err.code, expected_code, "case '{name}' mismatch: {err}");
    }
}
