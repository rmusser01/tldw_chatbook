//! Real loopback TCP tests for `ShellControlBroker` / `ShellControlSession` (ADR-385 Rule 4).

use std::collections::BTreeMap;
use std::net::TcpStream;
use std::thread;
use std::time::Duration;

use serde_json::json;

use tldw_shell::protocol::{
    read_control_frame, write_control_frame, ControlMessage, LogsChangedEvent, LogsCommandRequest,
    LogsCommandResponse, LogsRenderedLine, LogsSnapshotResponse, CONTROL_PROTOCOL_VERSION,
    LOGS_PROTOCOL_SCHEMA_VERSION,
};
use tldw_shell::transport::ShellControlBroker;

fn sample_snapshot(revision: u64, level_chip: &str, total_buffered: usize) -> LogsSnapshotResponse {
    let mut chip_counts = BTreeMap::new();
    chip_counts.insert("all".to_string(), total_buffered);
    chip_counts.insert("info".to_string(), total_buffered);
    chip_counts.insert("warning".to_string(), 1);
    chip_counts.insert("error".to_string(), 1);
    LogsSnapshotResponse {
        schema_version: LOGS_PROTOCOL_SCHEMA_VERSION,
        revision,
        seeded_through: total_buffered as u64,
        is_empty: total_buffered == 0,
        rendered: vec![LogsRenderedLine {
            level: "ERROR".to_string(),
            name: "tldw.app.tts".to_string(),
            message: "2026-12-23 09:00:03 - tldw.app.tts - ERROR - voice failed".to_string(),
            display: "09:00:03 app.tts ERROR voice failed".to_string(),
        }],
        rendered_count: 1,
        visible_total: 1,
        total_buffered,
        max_records: 10_000,
        level_chip: level_chip.to_string(),
        filter_text: String::new(),
        chip_counts,
        paused: false,
        pending_while_paused: 0,
        status_line: format!("Showing 1 of {total_buffered} lines"),
        error_count: 1,
        header_status: "error".to_string(),
        header_label: "1 error in buffer".to_string(),
        error_row_indices: vec![0],
    }
}

#[test]
fn broker_authenticates_serves_logs_rpcs_and_coalesces_changed_burst() {
    let broker = ShellControlBroker::bind(
        "logs-child-1",
        "super-secret-token-value",
        Some("snap-0123456789abcdef".to_string()),
    )
    .expect("bind broker");
    let launch = broker.launch_env().clone();
    assert_eq!(launch.version, CONTROL_PROTOCOL_VERSION);

    let child_thread = thread::spawn(move || {
        let mut stream =
            TcpStream::connect((launch.host.as_str(), launch.port)).expect("connect loopback");
        // 1. Authenticate
        let auth_req = ControlMessage::new(
            "auth.request",
            "auth-1",
            None,
            json!({
                "child_id": launch.child_id,
                "secret": launch.secret,
                "runtime_snapshot_id": "snap-0123456789abcdef",
            }),
        )
        .expect("auth msg");
        write_control_frame(&mut stream, &auth_req).expect("write auth");
        let auth_resp = read_control_frame(&mut stream).expect("read auth resp");
        assert_eq!(auth_resp.message_type, "auth.response");
        assert_eq!(auth_resp.payload["status"], "accepted");

        // 2. Reply to logs.snapshot.request
        let req1 = read_control_frame(&mut stream).expect("read snap req");
        assert_eq!(req1.message_type, "logs.snapshot.request");
        assert!(req1.deadline_ms.is_some_and(|d| d > 0));
        let snap1 = sample_snapshot(1, "all", 4)
            .to_control_message(req1.request_id, None)
            .expect("snap1");
        write_control_frame(&mut stream, &snap1).expect("write snap1");

        // 3. Reply to logs.command.request(set_level=error)
        let req2 = read_control_frame(&mut stream).expect("read cmd req");
        assert_eq!(req2.message_type, "logs.command.request");
        let parsed_cmd = LogsCommandRequest::from_control_message(&req2).expect("parse cmd");
        assert_eq!(parsed_cmd.action, "set_level");
        assert_eq!(parsed_cmd.level_chip.as_deref(), Some("error"));
        let cmd_resp = LogsCommandResponse {
            action: "set_level".to_string(),
            accepted: true,
            revision: 2,
            snapshot: Some(sample_snapshot(2, "error", 4)),
            copy: None,
            persisted: Some(true),
            reason: None,
        }
        .to_control_message(req2.request_id, None)
        .expect("cmd resp");
        write_control_frame(&mut stream, &cmd_resp).expect("write cmd resp");

        // 4. Push 10 logs.changed events in a tight burst (must coalesce to latest revision 12)
        for idx in 1..=10u64 {
            let evt = LogsChangedEvent {
                revision: 2 + idx,
                total_buffered: 4 + idx as usize,
                error_count: 1,
                paused: false,
                pending_while_paused: 0,
            }
            .to_control_message(format!("evt-{idx}"), None)
            .expect("evt");
            write_control_frame(&mut stream, &evt).expect("write evt");
        }

        // 5. Final snapshot barrier to prove burst finished and channel stayed alive.
        let req3 = read_control_frame(&mut stream).expect("read barrier snap req");
        let snap3 = sample_snapshot(12, "error", 14)
            .to_control_message(req3.request_id, None)
            .expect("snap3");
        write_control_frame(&mut stream, &snap3).expect("write snap3");
    });

    let session = broker
        .accept_authenticated(Duration::from_secs(5))
        .expect("accept authenticated");
    assert_eq!(session.runtime_snapshot_id(), "snap-0123456789abcdef");

    let snap = session
        .request_logs_snapshot(true, Duration::from_secs(5))
        .expect("initial snapshot");
    assert_eq!(snap.revision, 1);
    assert_eq!(snap.total_buffered, 4);

    let cmd = session
        .send_logs_command(
            &LogsCommandRequest::set_level("error", None),
            Duration::from_secs(5),
        )
        .expect("set_level command");
    assert!(cmd.accepted);
    assert_eq!(cmd.persisted, Some(true));
    assert_eq!(cmd.snapshot.as_ref().unwrap().level_chip, "error");

    // Barrier snapshot ensures all 10 logs.changed frames were processed by reader thread.
    let reconciled = session
        .request_logs_snapshot(false, Duration::from_secs(5))
        .expect("reconciled snapshot");
    assert_eq!(reconciled.revision, 12);

    // Coalesced slot holds ONLY the latest revision (12), and a second take is None.
    let latest = session
        .take_logs_changed()
        .expect("coalesced logs.changed must be present");
    assert_eq!(latest.revision, 12);
    assert_eq!(latest.total_buffered, 14);
    assert!(session.take_logs_changed().is_none());

    child_thread.join().expect("child thread clean exit");
}

#[test]
fn broker_rejects_bad_secret() {
    let broker = ShellControlBroker::bind("logs-child-2", "real-secret", None).expect("bind");
    let launch = broker.launch_env().clone();

    let attacker = thread::spawn(move || {
        let mut stream = TcpStream::connect((launch.host.as_str(), launch.port)).expect("connect");
        let bad_auth = ControlMessage::new(
            "auth.request",
            "auth-bad",
            None,
            json!({
                "child_id": launch.child_id,
                "secret": "wrong-secret",
                "runtime_snapshot_id": "snap-1",
            }),
        )
        .expect("msg");
        let _ = write_control_frame(&mut stream, &bad_auth);
    });

    let err = match broker.accept_authenticated(Duration::from_secs(5)) {
        Ok(_) => panic!("wrong secret must fail"),
        Err(err) => err,
    };
    assert_eq!(err.code, "authentication_failed");
    attacker.join().expect("attacker thread exit");
}

#[test]
fn broker_surfaces_host_control_error_code() {
    let broker = ShellControlBroker::bind("logs-child-3", "secret-3", None).expect("bind");
    let launch = broker.launch_env().clone();

    let child = thread::spawn(move || {
        let mut stream = TcpStream::connect((launch.host.as_str(), launch.port)).expect("connect");
        let auth_req = ControlMessage::new(
            "auth.request",
            "auth-3",
            None,
            json!({
                "child_id": launch.child_id,
                "secret": launch.secret,
                "runtime_snapshot_id": "snap-3",
            }),
        )
        .expect("auth msg");
        write_control_frame(&mut stream, &auth_req).expect("write auth");
        let _ = read_control_frame(&mut stream).expect("read auth resp");

        let req = read_control_frame(&mut stream).expect("read req");
        let err_reply = ControlMessage::new(
            "control.error",
            req.request_id,
            None,
            json!({"code": "operation_failed"}),
        )
        .expect("err reply");
        write_control_frame(&mut stream, &err_reply).expect("write err reply");
    });

    let session = broker
        .accept_authenticated(Duration::from_secs(5))
        .expect("accept");
    let err = session
        .request_logs_snapshot(false, Duration::from_secs(5))
        .expect_err("control.error must surface as Err");
    assert_eq!(err.code, "host_control_error");
    assert_eq!(err.detail, "operation_failed");
    child.join().expect("child exit");
}
