//! Real loopback TCP tests for `ShellControlBroker` / `ShellControlSession` (ADR-385 Rule 4).

use std::collections::BTreeMap;
use std::net::TcpStream;
use std::thread;
use std::time::Duration;

use serde_json::json;

use tldw_shell::acp_protocol::AcpCommandRequest;
use tldw_shell::kanban_protocol::KanbanCommandRequest;
use tldw_shell::plugins_protocol::PluginsCommandRequest;
use tldw_shell::protocol::{
    read_control_frame, write_control_frame, ControlMessage, LogsChangedEvent, LogsCommandRequest,
    LogsCommandResponse, LogsRenderedLine, LogsSnapshotResponse, CONTROL_PROTOCOL_VERSION,
    LOGS_PROTOCOL_SCHEMA_VERSION,
};
use tldw_shell::schedules_protocol::SchedulesCommandRequest;
use tldw_shell::transport::ShellControlBroker;

const VALID_SECRET: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const WRONG_SECRET: &str = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";
const VALID_SNAPSHOT_ID: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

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
fn broker_validates_inputs_and_redacts_secret_in_debug() {
    assert_eq!(
        ShellControlBroker::bind("child-1", "too-short", None)
            .err()
            .unwrap()
            .code,
        "invalid_secret"
    );
    assert_eq!(
        ShellControlBroker::bind("child-1", VALID_SECRET, Some("not-64-hex".to_string()))
            .err()
            .unwrap()
            .code,
        "invalid_runtime_snapshot_id"
    );

    let broker = ShellControlBroker::bind("child-1", VALID_SECRET, None).expect("bind");
    let dbg = format!("{:?}", broker.launch_env());
    assert!(dbg.contains("<redacted>"));
    assert!(!dbg.contains(VALID_SECRET));
}

#[test]
fn broker_survives_attacker_probe_authenticates_host_and_coalesces_burst() {
    let broker = ShellControlBroker::bind(
        "logs-child-1",
        VALID_SECRET,
        Some(VALID_SNAPSHOT_ID.to_string()),
    )
    .expect("bind broker");
    let launch = broker.launch_env().clone();
    assert_eq!(launch.version, CONTROL_PROTOCOL_VERSION);

    let child_thread = thread::spawn(move || {
        // 0. First, an unauthorized probe connects with the wrong secret.
        //    The broker must reject it WITHOUT aborting or wiping the secret.
        {
            let mut probe =
                TcpStream::connect((launch.host.as_str(), launch.port)).expect("probe connect");
            let bad_auth = ControlMessage::new(
                "auth.request",
                "auth-probe",
                None,
                json!({
                    "child_id": launch.child_id,
                    "secret": WRONG_SECRET,
                    "runtime_snapshot_id": VALID_SNAPSHOT_ID,
                }),
            )
            .expect("bad auth msg");
            let _ = write_control_frame(&mut probe, &bad_auth);
        }

        // 1. Now the real host child connects and authenticates cleanly.
        let mut stream =
            TcpStream::connect((launch.host.as_str(), launch.port)).expect("connect loopback");
        let auth_req = ControlMessage::new(
            "auth.request",
            "auth-1",
            None,
            json!({
                "child_id": launch.child_id,
                "secret": launch.secret,
                "runtime_snapshot_id": VALID_SNAPSHOT_ID,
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
        .expect("accept authenticated after probe");
    assert_eq!(session.runtime_snapshot_id(), VALID_SNAPSHOT_ID);
    assert!(!session.is_closed());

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

    let reconciled = session
        .request_logs_snapshot(false, Duration::from_secs(5))
        .expect("reconciled snapshot");
    assert_eq!(reconciled.revision, 12);

    let latest = session
        .take_logs_changed()
        .expect("coalesced logs.changed must be present");
    assert_eq!(latest.revision, 12);
    assert_eq!(latest.total_buffered, 14);
    assert!(session.take_logs_changed().is_none());

    child_thread.join().expect("child thread clean exit");

    // Once the child drops the socket, the session marks itself closed and fails fast.
    for _ in 0..50 {
        if session.is_closed() {
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    assert!(session.is_closed());
    let closed_err = session
        .request_logs_snapshot(false, Duration::from_secs(5))
        .expect_err("closed session must fail immediately");
    assert_eq!(closed_err.code, "transport_closed");
}

#[test]
fn broker_coalesces_console_changed_preserving_reset_and_isolates_logs_wait() {
    let broker = ShellControlBroker::bind("console-child-4", VALID_SECRET, None).expect("bind");
    let launch = broker.launch_env().clone();
    let (proceed_tx, proceed_rx) = std::sync::mpsc::channel::<()>();

    let child = thread::spawn(move || {
        let mut stream = TcpStream::connect((launch.host.as_str(), launch.port)).expect("connect");
        let auth_req = ControlMessage::new(
            "auth.request",
            "auth-4",
            None,
            json!({
                "child_id": launch.child_id,
                "secret": launch.secret,
                "runtime_snapshot_id": VALID_SNAPSHOT_ID,
            }),
        )
        .expect("auth msg");
        write_control_frame(&mut stream, &auth_req).expect("write auth");
        let _ = read_control_frame(&mut stream).expect("read auth resp");

        // Burst: first sets reset_required=true, later events omit it -> must remain Some(true).
        let ev1 = ControlMessage::new(
            "console.changed",
            "cevt-1",
            None,
            json!({ "sequence": 4, "reset_required": true }),
        )
        .expect("cevt-1");
        let ev2 = ControlMessage::new("console.changed", "cevt-2", None, json!({ "sequence": 9 }))
            .expect("cevt-2");
        write_control_frame(&mut stream, &ev1).expect("write ev1");
        write_control_frame(&mut stream, &ev2).expect("write ev2");

        // Barrier health request proves both console.changed frames were processed.
        let req = read_control_frame(&mut stream).expect("read health req");
        let resp = ControlMessage::new(
            "health.response",
            req.request_id,
            None,
            json!({"status": "ok"}),
        )
        .expect("health resp");
        write_control_frame(&mut stream, &resp).expect("write health resp");

        // Wait until parent has drained the coalesced (seq=9, reset_required=true) event
        // before sending seq=10 + logs.changed, avoiding scheduler races on loaded runners.
        proceed_rx.recv().expect("parent drained coalesced event");
        let ev3 = ControlMessage::new("console.changed", "cevt-3", None, json!({ "sequence": 10 }))
            .expect("cevt-3");
        write_control_frame(&mut stream, &ev3).expect("write ev3");
        thread::sleep(Duration::from_millis(30));
        let logs_ev = LogsChangedEvent {
            revision: 7,
            total_buffered: 3,
            error_count: 0,
            paused: false,
            pending_while_paused: 0,
        }
        .to_control_message("levt-1", None)
        .expect("levt-1");
        write_control_frame(&mut stream, &logs_ev).expect("write logs_ev");
    });

    let session = broker
        .accept_authenticated(Duration::from_secs(5))
        .expect("accept");
    session
        .send_health_check(Duration::from_secs(5))
        .expect("barrier health");

    let coalesced = session
        .take_console_changed()
        .expect("coalesced console.changed");
    assert_eq!(coalesced.sequence, 9);
    assert_eq!(coalesced.reset_required, Some(true));
    proceed_tx
        .send(())
        .expect("signal child to send ev3 + logs_ev");

    // wait_logs_changed must NOT wake early and return None when console.changed arrives first.
    let logs_evt = session
        .wait_logs_changed(Duration::from_secs(2))
        .expect("logs.changed must not be preempted by console.changed");
    assert_eq!(logs_evt.revision, 7);

    let later_console = session
        .take_console_changed()
        .expect("console.changed slot stays intact after wait_logs_changed");
    assert_eq!(later_console.sequence, 10);

    child.join().expect("child exit");
}

#[test]
fn broker_surfaces_host_control_error_and_sends_cancel_on_timeout() {
    let broker = ShellControlBroker::bind("logs-child-3", VALID_SECRET, None).expect("bind");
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
                "runtime_snapshot_id": VALID_SNAPSHOT_ID,
            }),
        )
        .expect("auth msg");
        write_control_frame(&mut stream, &auth_req).expect("write auth");
        let _ = read_control_frame(&mut stream).expect("read auth resp");

        // 1. Reply with control.error.
        let req1 = read_control_frame(&mut stream).expect("read req1");
        let err_reply = ControlMessage::new(
            "control.error",
            req1.request_id,
            None,
            json!({"code": "operation_failed"}),
        )
        .expect("err reply");
        write_control_frame(&mut stream, &err_reply).expect("write err reply");

        // 2. Stall on req2 until the broker sends control.cancel, then send a late
        //    deadline_exceeded control.error (simulating Python CanvasControlClient)
        //    followed by a host relay event, and verify both a follow-up snapshot and
        //    health check succeed.
        let req2 = read_control_frame(&mut stream).expect("read req2");
        let cancel = read_control_frame(&mut stream).expect("read cancel");
        assert_eq!(cancel.message_type, "control.cancel");
        assert_eq!(cancel.payload["request_id"], req2.request_id);
        let late_err = ControlMessage::new(
            "control.error",
            req2.request_id,
            None,
            json!({"code": "deadline_exceeded"}),
        )
        .expect("late err");
        write_control_frame(&mut stream, &late_err).expect("write late err");

        // Valid host relay/console push events must not tear down the session.
        let relay_evt = ControlMessage::new(
            "console.changed",
            "evt-console-1",
            None,
            json!({"sequence": 1}),
        )
        .expect("console.changed");
        write_control_frame(&mut stream, &relay_evt).expect("write console.changed");

        // 3. Session must still be alive for subsequent snapshot and health requests.
        let req3 = read_control_frame(&mut stream).expect("read req3");
        let snap3 = sample_snapshot(3, "all", 4)
            .to_control_message(req3.request_id, None)
            .expect("snap3");
        write_control_frame(&mut stream, &snap3).expect("write snap3");

        let health_req = read_control_frame(&mut stream).expect("read health");
        assert_eq!(health_req.message_type, "health.request");
        let health_reply = ControlMessage::new(
            "health.response",
            health_req.request_id,
            None,
            json!({"status": "ok"}),
        )
        .expect("health reply");
        write_control_frame(&mut stream, &health_reply).expect("write health reply");
    });

    let session = broker
        .accept_authenticated(Duration::from_secs(5))
        .expect("accept");
    let err = session
        .request_logs_snapshot(false, Duration::from_secs(5))
        .expect_err("control.error must surface as Err");
    assert_eq!(err.code, "host_control_error");
    assert_eq!(err.detail, "operation_failed");

    let timeout_err = session
        .request_logs_snapshot(false, Duration::from_millis(80))
        .expect_err("stalled request must time out");
    assert_eq!(timeout_err.code, "request_timeout");

    // Late deadline_exceeded reply was absorbed via cancelled_ids; req3 and health check succeed.
    let recovered = session
        .request_logs_snapshot(false, Duration::from_secs(5))
        .expect("session stays alive after timeout + late reply");
    assert_eq!(recovered.revision, 3);
    session
        .send_health_check(Duration::from_secs(5))
        .expect("session must survive late reply to cancelled request");

    child.join().expect("child exit");
}

#[test]
fn broker_mints_valid_unique_host_identity_sends_auth_error_and_rejects_oversized_preauth() {
    use std::io::Write;
    use tldw_shell::protocol::validate_host_identity_component;

    // child_id with '/' and '@' is a valid wire identifier but NOT a valid ConsoleHostIdentity;
    // broker must mint its own ConsoleHostIdentity-safe server_epoch and console_id.
    let broker1 = ShellControlBroker::bind(
        "logs/child@1",
        VALID_SECRET,
        Some(VALID_SNAPSHOT_ID.to_string()),
    )
    .expect("bind broker1");
    let broker2 = ShellControlBroker::bind("logs/child@1", VALID_SECRET, None).expect("bind2");
    let launch1 = broker1.launch_env().clone();
    let launch2 = broker2.launch_env().clone();

    let child1 = thread::spawn(move || {
        // 1. Pre-auth oversized frame (> 4096 bytes) gets rejected promptly with control.error.
        {
            let mut probe = TcpStream::connect((launch1.host.as_str(), launch1.port)).expect("c");
            probe
                .write_all(&(100_000u32).to_be_bytes())
                .expect("write oversized header");
            let err_frame = read_control_frame(&mut probe).expect("read frame_too_large");
            assert_eq!(err_frame.message_type, "control.error");
            assert_eq!(err_frame.payload["code"], "frame_too_large");
        }
        // 2. Snapshot mismatch receives control.error(runtime_snapshot_mismatch).
        {
            let mut probe = TcpStream::connect((launch1.host.as_str(), launch1.port)).expect("c");
            let bad_snap = ControlMessage::new(
                "auth.request",
                "auth-bad-snap",
                None,
                json!({
                    "child_id": launch1.child_id,
                    "secret": launch1.secret,
                    "runtime_snapshot_id": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                }),
            )
            .expect("bad snap");
            write_control_frame(&mut probe, &bad_snap).expect("write bad snap");
            let err_frame = read_control_frame(&mut probe).expect("read snap mismatch");
            assert_eq!(err_frame.message_type, "control.error");
            assert_eq!(err_frame.payload["code"], "runtime_snapshot_mismatch");
        }
        // 3. Valid auth receives ConsoleHostIdentity-safe server_epoch & console_id.
        let mut stream = TcpStream::connect((launch1.host.as_str(), launch1.port)).expect("c");
        let auth = ControlMessage::new(
            "auth.request",
            "auth-ok-1",
            None,
            json!({
                "child_id": launch1.child_id,
                "secret": launch1.secret,
                "runtime_snapshot_id": VALID_SNAPSHOT_ID,
            }),
        )
        .expect("auth");
        write_control_frame(&mut stream, &auth).expect("write auth");
        let resp = read_control_frame(&mut stream).expect("read resp");
        let epoch1 = resp.payload["host_identity"]["server_epoch"]
            .as_str()
            .unwrap()
            .to_string();
        let cid1 = resp.payload["host_identity"]["console_id"]
            .as_str()
            .unwrap()
            .to_string();
        validate_host_identity_component(&epoch1).expect("valid server_epoch");
        validate_host_identity_component(&cid1).expect("valid console_id");
        // Wait for session drop to deliver EOF promptly.
        let eof = read_control_frame(&mut stream);
        assert!(eof.is_err(), "dropping session must deliver EOF to child");
        (epoch1, cid1)
    });

    let child2 = thread::spawn(move || {
        let mut stream = TcpStream::connect((launch2.host.as_str(), launch2.port)).expect("c");
        let auth = ControlMessage::new(
            "auth.request",
            "auth-ok-2",
            None,
            json!({
                "child_id": launch2.child_id,
                "secret": launch2.secret,
                "runtime_snapshot_id": VALID_SNAPSHOT_ID,
            }),
        )
        .expect("auth");
        write_control_frame(&mut stream, &auth).expect("write auth");
        let resp = read_control_frame(&mut stream).expect("read resp");
        (
            resp.payload["host_identity"]["server_epoch"]
                .as_str()
                .unwrap()
                .to_string(),
            resp.payload["host_identity"]["console_id"]
                .as_str()
                .unwrap()
                .to_string(),
        )
    });

    let session1 = broker1
        .accept_authenticated(Duration::from_secs(5))
        .expect("accept1");
    assert_eq!(
        session1
            .request_logs_snapshot(false, Duration::ZERO)
            .unwrap_err()
            .code,
        "invalid_timeout"
    );
    drop(session1);
    let session2 = broker2
        .accept_authenticated(Duration::from_secs(5))
        .expect("accept2");
    drop(session2);

    let (epoch1, cid1) = child1.join().expect("child1");
    let (epoch2, cid2) = child2.join().expect("child2");
    assert_ne!(epoch1, epoch2);
    assert_ne!(cid1, cid2);
}

#[test]
fn broker_roundtrips_acp_snapshot_command_and_coalesces_acp_changed_highest_revision() {
    let broker = ShellControlBroker::bind(
        "acp-loopback-child",
        VALID_SECRET,
        Some(VALID_SNAPSHOT_ID.to_string()),
    )
    .expect("bind");
    let launch = broker.launch_env().clone();

    let snap_fixture: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("Tests/fixtures/protocol/acp/acp_snapshot_response.json"),
        )
        .expect("read snap fixture"),
    )
    .expect("parse snap fixture");
    let cmd_fixture: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("Tests/fixtures/protocol/acp/acp_command_response.json"),
        )
        .expect("read cmd fixture"),
    )
    .expect("parse cmd fixture");

    let child = thread::spawn(move || {
        let mut stream = TcpStream::connect((launch.host.as_str(), launch.port)).expect("connect");
        let auth = ControlMessage::new(
            "auth.request",
            "auth-acp-1",
            None,
            json!({
                "child_id": launch.child_id,
                "secret": launch.secret,
                "runtime_snapshot_id": VALID_SNAPSHOT_ID,
            }),
        )
        .expect("auth");
        write_control_frame(&mut stream, &auth).expect("write auth");
        let _ = read_control_frame(&mut stream).expect("read auth resp");

        // Handle acp.snapshot.request.
        let req1 = read_control_frame(&mut stream).expect("read snap req");
        assert_eq!(req1.message_type, "acp.snapshot.request");
        let rep1 = ControlMessage::new(
            "acp.snapshot.response",
            req1.request_id,
            None,
            snap_fixture["payload"].clone(),
        )
        .expect("snap reply");
        write_control_frame(&mut stream, &rep1).expect("write snap reply");

        // Handle acp.command.request.
        let req2 = read_control_frame(&mut stream).expect("read cmd req");
        assert_eq!(req2.message_type, "acp.command.request");
        let rep2 = ControlMessage::new(
            "acp.command.response",
            req2.request_id,
            None,
            cmd_fixture["payload"].clone(),
        )
        .expect("cmd reply");
        write_control_frame(&mut stream, &rep2).expect("write cmd reply");

        // Push out-of-order acp.changed burst: rev 5 then stale rev 3; highest rev 5 must win.
        for (idx, rev) in [(1, 5u64), (2, 3u64)] {
            let evt = ControlMessage::new(
                "acp.changed",
                format!("acp-evt-{idx}"),
                None,
                json!({
                    "revision": rev,
                    "process_status": "running",
                    "runtime_configured": true,
                    "has_session_payload": true,
                    "session_id": format!("sess-{rev}"),
                }),
            )
            .expect("evt");
            write_control_frame(&mut stream, &evt).expect("write evt");
        }
        // Answer a FIFO health.request barrier so the parent knows both events have been
        // read and coalesced by the reader thread before draining the slot.
        let barrier = read_control_frame(&mut stream).expect("read barrier");
        assert_eq!(barrier.message_type, "health.request");
        let barrier_rep = ControlMessage::new(
            "health.response",
            barrier.request_id,
            None,
            json!({"status": "ok"}),
        )
        .expect("barrier reply");
        write_control_frame(&mut stream, &barrier_rep).expect("write barrier reply");
        // Keep socket alive until parent finishes draining.
        let _ = read_control_frame(&mut stream);
    });

    let session = broker
        .accept_authenticated(Duration::from_secs(5))
        .expect("accept");
    let snap = session
        .request_acp_snapshot(false, Duration::from_secs(5))
        .expect("request_acp_snapshot");
    assert_eq!(snap.process_status, "configured");

    let cmd = session
        .send_acp_command(
            &AcpCommandRequest {
                action: "launch".into(),
                title: Some("ACP Coding Agent".into()),
            },
            Duration::from_secs(5),
        )
        .expect("send_acp_command");
    assert!(cmd.accepted);
    assert_eq!(cmd.status, "running");

    // FIFO barrier ensures both out-of-order acp.changed frames have been processed by
    // the background reader thread before draining the coalesced slot.
    session
        .send_health_check(Duration::from_secs(2))
        .expect("fifo barrier");
    let evt = session
        .wait_acp_changed(Duration::from_secs(2))
        .expect("coalesced acp.changed");
    assert_eq!(evt.revision, 5);
    assert_eq!(evt.session_id, "sess-5");
    assert!(session.take_acp_changed().is_none());

    drop(session);
    child.join().expect("child join");
}

#[test]
fn broker_roundtrips_plugins_snapshot_command_and_coalesces_plugins_changed_highest_revision() {
    let broker = ShellControlBroker::bind(
        "plugins-loopback-child",
        VALID_SECRET.to_string(),
        Some(VALID_SNAPSHOT_ID.to_string()),
    )
    .expect("bind");
    let launch = broker.launch_env().clone();

    let snap_fixture: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("Tests/fixtures/protocol/plugins/plugins_snapshot_response.json"),
        )
        .expect("read snap fixture"),
    )
    .expect("parse snap fixture");
    let cmd_fixture: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("Tests/fixtures/protocol/plugins/plugins_command_response.json"),
        )
        .expect("read cmd fixture"),
    )
    .expect("parse cmd fixture");

    let child = thread::spawn(move || {
        let mut stream = TcpStream::connect((launch.host.as_str(), launch.port)).expect("connect");
        let auth = ControlMessage::new(
            "auth.request",
            "auth-plugins-1",
            None,
            json!({
                "child_id": launch.child_id,
                "secret": launch.secret,
                "runtime_snapshot_id": VALID_SNAPSHOT_ID,
            }),
        )
        .expect("auth");
        write_control_frame(&mut stream, &auth).expect("write auth");
        let _ = read_control_frame(&mut stream).expect("read auth resp");

        let req1 = read_control_frame(&mut stream).expect("read snap req");
        assert_eq!(req1.message_type, "plugins.snapshot.request");
        let rep1 = ControlMessage::new(
            "plugins.snapshot.response",
            req1.request_id,
            None,
            snap_fixture["payload"].clone(),
        )
        .expect("snap reply");
        write_control_frame(&mut stream, &rep1).expect("write snap reply");

        let req2 = read_control_frame(&mut stream).expect("read cmd req");
        assert_eq!(req2.message_type, "plugins.command.request");
        let rep2 = ControlMessage::new(
            "plugins.command.response",
            req2.request_id,
            None,
            cmd_fixture["payload"].clone(),
        )
        .expect("cmd reply");
        write_control_frame(&mut stream, &rep2).expect("write cmd reply");

        // Push out-of-order plugins.changed burst: rev 7 then stale rev 4; highest rev 7 must win.
        for (idx, rev) in [(1, 7u64), (2, 4u64)] {
            let evt = ControlMessage::new(
                "plugins.changed",
                format!("plugins-evt-{idx}"),
                None,
                json!({
                    "revision": rev,
                    "view": "installed",
                    "workspace_id": "workspace-a",
                    "authority_status": "ready",
                    "row_count": 1,
                    "stale_cache": false,
                }),
            )
            .expect("evt");
            write_control_frame(&mut stream, &evt).expect("write evt");
        }
        let barrier = read_control_frame(&mut stream).expect("read barrier");
        assert_eq!(barrier.message_type, "health.request");
        let barrier_rep = ControlMessage::new(
            "health.response",
            barrier.request_id,
            None,
            json!({"status": "ok"}),
        )
        .expect("barrier reply");
        write_control_frame(&mut stream, &barrier_rep).expect("write barrier reply");
        let _ = read_control_frame(&mut stream);
    });

    let session = broker
        .accept_authenticated(Duration::from_secs(5))
        .expect("accept");
    let snap = session
        .request_plugins_snapshot(true, Duration::from_secs(5))
        .expect("request_plugins_snapshot");
    assert_eq!(snap.view, "installed");
    assert_eq!(snap.plugin_rows.len(), 1);

    let cmd = session
        .send_plugins_command(
            &PluginsCommandRequest {
                action: "select_item".into(),
                view: None,
                query: None,
                page: None,
                item_id: Some("inst-review-001".into()),
                source_id: None,
                installation_id: None,
            },
            Duration::from_secs(5),
        )
        .expect("send_plugins_command");
    assert!(cmd.accepted);
    assert_eq!(cmd.status, "ok");

    session
        .send_health_check(Duration::from_secs(2))
        .expect("fifo barrier");
    let evt = session
        .wait_plugins_changed(Duration::from_secs(2))
        .expect("coalesced plugins.changed");
    assert_eq!(evt.revision, 7);
    assert_eq!(evt.workspace_id.as_deref(), Some("workspace-a"));
    assert!(session.take_plugins_changed().is_none());

    drop(session);
    child.join().expect("child join");
}

#[test]
fn broker_roundtrips_kanban_snapshot_command_and_coalesces_kanban_changed_highest_revision() {
    let broker = ShellControlBroker::bind(
        "kanban-loopback-child",
        VALID_SECRET.to_string(),
        Some(VALID_SNAPSHOT_ID.to_string()),
    )
    .expect("bind");
    let launch = broker.launch_env().clone();

    let snap_fixture: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("Tests/fixtures/protocol/kanban/kanban_snapshot_response.json"),
        )
        .expect("read snap fixture"),
    )
    .expect("parse snap fixture");
    let cmd_fixture: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("Tests/fixtures/protocol/kanban/kanban_command_response_ok.json"),
        )
        .expect("read cmd fixture"),
    )
    .expect("parse cmd fixture");

    let child = thread::spawn(move || {
        let mut stream = TcpStream::connect((launch.host.as_str(), launch.port)).expect("connect");
        let auth = ControlMessage::new(
            "auth.request",
            "auth-kanban-1",
            None,
            json!({
                "child_id": launch.child_id,
                "secret": launch.secret,
                "runtime_snapshot_id": VALID_SNAPSHOT_ID,
            }),
        )
        .expect("auth");
        write_control_frame(&mut stream, &auth).expect("write auth");
        let _ = read_control_frame(&mut stream).expect("read auth resp");

        let req1 = read_control_frame(&mut stream).expect("read snap req");
        assert_eq!(req1.message_type, "kanban.snapshot.request");
        let rep1 = ControlMessage::new(
            "kanban.snapshot.response",
            req1.request_id,
            None,
            snap_fixture["payload"].clone(),
        )
        .expect("snap reply");
        write_control_frame(&mut stream, &rep1).expect("write snap reply");

        let req2 = read_control_frame(&mut stream).expect("read cmd req");
        assert_eq!(req2.message_type, "kanban.command.request");
        let rep2 = ControlMessage::new(
            "kanban.command.response",
            req2.request_id,
            None,
            cmd_fixture["payload"].clone(),
        )
        .expect("cmd reply");
        write_control_frame(&mut stream, &rep2).expect("write cmd reply");

        // Out-of-order burst: rev 9 then stale rev 3; highest revision 9 must win.
        for (idx, rev) in [(1, 9u64), (2, 3u64)] {
            let evt = ControlMessage::new(
                "kanban.changed",
                format!("kanban-evt-{idx}"),
                None,
                json!({
                    "revision": rev,
                    "active_board_key": "local:1",
                    "board_count": 2,
                    "column_count": 3,
                    "visible_card_count": 3,
                    "read_only": false,
                }),
            )
            .expect("evt");
            write_control_frame(&mut stream, &evt).expect("write evt");
        }
        let barrier = read_control_frame(&mut stream).expect("read barrier");
        assert_eq!(barrier.message_type, "health.request");
        let barrier_rep = ControlMessage::new(
            "health.response",
            barrier.request_id,
            None,
            json!({"status": "ok"}),
        )
        .expect("barrier reply");
        write_control_frame(&mut stream, &barrier_rep).expect("write barrier reply");
        let _ = read_control_frame(&mut stream);
    });

    let session = broker
        .accept_authenticated(Duration::from_secs(5))
        .expect("accept");
    let snap = session
        .request_kanban_snapshot(true, Duration::from_secs(5))
        .expect("request_kanban_snapshot");
    assert_eq!(snap.board_name, "Personal");
    assert_eq!(snap.columns.len(), 3);

    let cmd = session
        .send_kanban_command(
            &KanbanCommandRequest::move_card_relative("101", 1),
            Duration::from_secs(5),
        )
        .expect("send_kanban_command");
    assert!(cmd.accepted);
    assert_eq!(cmd.status, "ok");

    session
        .send_health_check(Duration::from_secs(2))
        .expect("fifo barrier");
    let evt = session
        .wait_kanban_changed(Duration::from_secs(2))
        .expect("coalesced kanban.changed");
    assert_eq!(evt.revision, 9);
    assert_eq!(evt.active_board_key, "local:1");
    assert!(session.take_kanban_changed().is_none());

    drop(session);
    child.join().expect("child join");
}

#[test]
fn broker_roundtrips_schedules_snapshot_command_and_coalesces_schedules_changed_highest_revision() {
    let broker = ShellControlBroker::bind("schedules-child-1", VALID_SECRET, None).expect("bind");
    let launch = broker.launch_env();
    let addr = format!("{}:{}", launch.host, launch.port);
    let snap_fixture: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../Tests/fixtures/protocol/schedules/schedules_snapshot_response.json"),
        )
        .expect("read schedules snap fixture"),
    )
    .expect("parse schedules snap fixture");
    let cmd_fixture: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../Tests/fixtures/protocol/schedules/schedules_command_response.json"),
        )
        .expect("read schedules cmd fixture"),
    )
    .expect("parse schedules cmd fixture");

    let child = thread::spawn(move || {
        let mut stream = TcpStream::connect(&addr).expect("connect");
        let auth = ControlMessage::new(
            "auth.request",
            "auth-1",
            None,
            json!({
                "child_id": "schedules-child-1",
                "secret": VALID_SECRET,
                "runtime_snapshot_id": VALID_SNAPSHOT_ID,
            }),
        )
        .expect("auth");
        write_control_frame(&mut stream, &auth).expect("write auth");
        let auth_reply = read_control_frame(&mut stream).expect("read auth reply");
        assert_eq!(auth_reply.message_type, "auth.response");

        let req1 = read_control_frame(&mut stream).expect("read snap req");
        assert_eq!(req1.message_type, "schedules.snapshot.request");
        let rep1 = ControlMessage::new(
            "schedules.snapshot.response",
            req1.request_id,
            None,
            snap_fixture["payload"].clone(),
        )
        .expect("snap reply");
        write_control_frame(&mut stream, &rep1).expect("write snap reply");

        let req2 = read_control_frame(&mut stream).expect("read cmd req");
        assert_eq!(req2.message_type, "schedules.command.request");
        assert_eq!(req2.payload["action"], "toggle_enabled");
        let rep2 = ControlMessage::new(
            "schedules.command.response",
            req2.request_id,
            None,
            cmd_fixture["payload"].clone(),
        )
        .expect("cmd reply");
        write_control_frame(&mut stream, &rep2).expect("write cmd reply");

        // Out-of-order burst: rev 11 then stale rev 4 -> highest rev 11 wins.
        for (idx, rev) in [(1, 11u64), (2, 4u64)] {
            let evt = ControlMessage::new(
                "schedules.changed",
                format!("sched-evt-{idx}"),
                None,
                json!({
                    "revision": rev,
                    "view": "queue",
                    "active_count": 2,
                    "unread_results_count": 1,
                    "open_conflicts_count": 0,
                    "liveness_state": "live",
                }),
            )
            .expect("evt");
            write_control_frame(&mut stream, &evt).expect("write evt");
        }
        let barrier = read_control_frame(&mut stream).expect("read barrier");
        assert_eq!(barrier.message_type, "health.request");
        let barrier_rep = ControlMessage::new(
            "health.response",
            barrier.request_id,
            None,
            json!({"status": "ok"}),
        )
        .expect("barrier reply");
        write_control_frame(&mut stream, &barrier_rep).expect("write barrier reply");
        let _ = read_control_frame(&mut stream);
    });

    let session = broker
        .accept_authenticated(Duration::from_secs(5))
        .expect("accept");
    let snap = session
        .request_schedules_snapshot(true, Duration::from_secs(5))
        .expect("request_schedules_snapshot");
    assert_eq!(snap.view, "queue");
    assert_eq!(snap.queue_rows.len(), 3);

    let cmd = session
        .send_schedules_command(
            &SchedulesCommandRequest::toggle_enabled("reminder:rem-001"),
            Duration::from_secs(5),
        )
        .expect("send_schedules_command");
    assert!(cmd.accepted);
    assert_eq!(cmd.status, "ok");

    session
        .send_health_check(Duration::from_secs(2))
        .expect("fifo barrier");
    let evt = session
        .wait_schedules_changed(Duration::from_secs(2))
        .expect("coalesced schedules.changed");
    assert_eq!(evt.revision, 11);
    assert_eq!(evt.view, "queue");
    assert!(session.take_schedules_changed().is_none());

    drop(session);
    child.join().expect("child join");
}

#[test]
fn broker_roundtrips_workflows_snapshot_command_and_coalesces_workflows_changed_highest_revision() {
    use tldw_shell::workflows_protocol::WorkflowsCommandRequest;

    const WF_SNAP_JSON: &str =
        include_str!("../../Tests/fixtures/protocol/workflows/workflows_snapshot_response.json");
    const WF_CMD_RESP_JSON: &str =
        include_str!("../../Tests/fixtures/protocol/workflows/workflows_command_response.json");

    let secret = "7".repeat(48);
    let broker = ShellControlBroker::bind("workflows-loopback-child", secret.clone(), None)
        .expect("bind broker");
    let env_map = broker.launch_env();
    let host = env_map.host.clone();
    let port = env_map.port;
    let child_id = env_map.child_id.clone();

    let child = thread::spawn(move || {
        let mut stream = TcpStream::connect((host.as_str(), port)).expect("connect");
        let auth = ControlMessage::new(
            "auth.request",
            "auth-wf-1",
            None,
            json!({
                "child_id": child_id,
                "secret": secret,
                "runtime_snapshot_id": "1".repeat(64),
            }),
        )
        .expect("auth msg");
        write_control_frame(&mut stream, &auth).expect("write auth");
        let auth_rep = read_control_frame(&mut stream).expect("read auth reply");
        assert_eq!(auth_rep.message_type, "auth.response");

        let snap_req = read_control_frame(&mut stream).expect("read snap req");
        assert_eq!(snap_req.message_type, "workflows.snapshot.request");
        let mut snap_msg: ControlMessage =
            serde_json::from_str(WF_SNAP_JSON).expect("fixture snap");
        snap_msg.request_id = snap_req.request_id;
        write_control_frame(&mut stream, &snap_msg).expect("write snap");

        let cmd_req = read_control_frame(&mut stream).expect("read cmd req");
        assert_eq!(cmd_req.message_type, "workflows.command.request");
        let mut cmd_msg: ControlMessage =
            serde_json::from_str(WF_CMD_RESP_JSON).expect("fixture cmd resp");
        cmd_msg.request_id = cmd_req.request_id;
        write_control_frame(&mut stream, &cmd_msg).expect("write cmd resp");

        // Out-of-order burst: rev 10, rev 17, rev 12 -> highest rev 17 must win.
        for rev in [10u64, 17, 12] {
            let evt = ControlMessage::new(
                "workflows.changed",
                format!("wf-evt-{rev}"),
                None,
                json!({
                    "revision": rev,
                    "view": "steps",
                    "total_workflows_count": 2,
                    "issue_count": 1,
                    "draft_status": "dirty",
                    "run_state": "idle",
                }),
            )
            .expect("evt");
            write_control_frame(&mut stream, &evt).expect("write evt");
        }
        let barrier = read_control_frame(&mut stream).expect("read barrier");
        assert_eq!(barrier.message_type, "health.request");
        let barrier_rep = ControlMessage::new(
            "health.response",
            barrier.request_id,
            None,
            json!({"status": "ok"}),
        )
        .expect("barrier reply");
        write_control_frame(&mut stream, &barrier_rep).expect("write barrier reply");
        let _ = read_control_frame(&mut stream);
    });

    let session = broker
        .accept_authenticated(Duration::from_secs(5))
        .expect("accept");
    let snap = session
        .request_workflows_snapshot(true, Duration::from_secs(5))
        .expect("request_workflows_snapshot");
    assert_eq!(snap.view, "library");
    assert_eq!(snap.workflow_rows.len(), 2);

    let cmd = session
        .send_workflows_command(
            &WorkflowsCommandRequest::add_step("prompt", Some("step_prompt_1".to_string())),
            Duration::from_secs(5),
        )
        .expect("send_workflows_command");
    assert!(cmd.accepted);
    assert_eq!(cmd.status, "ok");

    session
        .send_health_check(Duration::from_secs(2))
        .expect("fifo barrier");
    let evt = session
        .wait_workflows_changed(Duration::from_secs(2))
        .expect("coalesced workflows.changed");
    assert_eq!(evt.revision, 17);
    assert_eq!(evt.view, "steps");
    assert!(session.take_workflows_changed().is_none());

    drop(session);
    child.join().expect("child join");
}

#[test]
fn broker_roundtrips_calendar_snapshot_command_and_coalesces_calendar_changed_highest_revision() {
    use tldw_shell::calendar_protocol::CalendarCommandRequest;

    const CAL_SNAP_JSON: &str =
        include_str!("../../Tests/fixtures/protocol/calendar/calendar_snapshot_response.json");
    const CAL_CMD_RESP_JSON: &str =
        include_str!("../../Tests/fixtures/protocol/calendar/calendar_command_response.json");

    let secret = "8".repeat(48);
    let broker = ShellControlBroker::bind("calendar-loopback-child", secret.clone(), None)
        .expect("bind broker");
    let env_map = broker.launch_env();
    let host = env_map.host.clone();
    let port = env_map.port;
    let child_id = env_map.child_id.clone();

    let child = thread::spawn(move || {
        let mut stream = TcpStream::connect((host.as_str(), port)).expect("connect");
        let auth = ControlMessage::new(
            "auth.request",
            "auth-cal-1",
            None,
            json!({
                "child_id": child_id,
                "secret": secret,
                "runtime_snapshot_id": "2".repeat(64),
            }),
        )
        .expect("auth msg");
        write_control_frame(&mut stream, &auth).expect("write auth");
        let auth_rep = read_control_frame(&mut stream).expect("read auth reply");
        assert_eq!(auth_rep.message_type, "auth.response");

        let snap_req = read_control_frame(&mut stream).expect("read snap req");
        assert_eq!(snap_req.message_type, "calendar.snapshot.request");
        let mut snap_msg: ControlMessage =
            serde_json::from_str(CAL_SNAP_JSON).expect("fixture snap");
        snap_msg.request_id = snap_req.request_id;
        write_control_frame(&mut stream, &snap_msg).expect("write snap");

        let cmd_req = read_control_frame(&mut stream).expect("read cmd req");
        assert_eq!(cmd_req.message_type, "calendar.command.request");
        assert_eq!(cmd_req.payload["action"], "open_linked");
        let mut cmd_msg: ControlMessage =
            serde_json::from_str(CAL_CMD_RESP_JSON).expect("fixture cmd resp");
        cmd_msg.request_id = cmd_req.request_id;
        write_control_frame(&mut stream, &cmd_msg).expect("write cmd resp");

        // Out-of-order burst: rev 12, rev 21, rev 15 -> highest rev 21 must win.
        for rev in [12u64, 21, 15] {
            let evt = ControlMessage::new(
                "calendar.changed",
                format!("cal-evt-{rev}"),
                None,
                json!({
                    "revision": rev,
                    "view_mode": "week",
                    "source_mode": "local",
                    "visible_item_count": 3,
                }),
            )
            .expect("evt");
            write_control_frame(&mut stream, &evt).expect("write evt");
        }
        let barrier = read_control_frame(&mut stream).expect("read barrier");
        assert_eq!(barrier.message_type, "health.request");
        let barrier_rep = ControlMessage::new(
            "health.response",
            barrier.request_id,
            None,
            json!({"status": "ok"}),
        )
        .expect("barrier reply");
        write_control_frame(&mut stream, &barrier_rep).expect("write barrier reply");
        let _ = read_control_frame(&mut stream);
    });

    let session = broker
        .accept_authenticated(Duration::from_secs(5))
        .expect("accept");
    let snap = session
        .request_calendar_snapshot(true, Duration::from_secs(5))
        .expect("request_calendar_snapshot");
    assert_eq!(snap.view_mode, "agenda");
    assert_eq!(snap.items.len(), 1);

    let cmd = session
        .send_calendar_command(
            &CalendarCommandRequest {
                action: "open_linked".to_string(),
                item_id: Some("calendar_item:101".to_string()),
                ..CalendarCommandRequest::default()
            },
            Duration::from_secs(5),
        )
        .expect("send_calendar_command");
    assert!(cmd.accepted);
    assert_eq!(cmd.status, "ok");
    assert_eq!(
        cmd.navigation.as_ref().map(|n| n.target_route.as_str()),
        Some("library")
    );

    session
        .send_health_check(Duration::from_secs(2))
        .expect("fifo barrier");
    let evt = session
        .wait_calendar_changed(Duration::from_secs(2))
        .expect("coalesced calendar.changed");
    assert_eq!(evt.revision, 21);
    assert_eq!(evt.view_mode, "week");
    assert!(session.take_calendar_changed().is_none());

    drop(session);
    child.join().expect("child join");
}

#[test]
fn broker_roundtrips_watchlists_snapshot_command_and_coalesces_watchlists_changed_highest_revision()
{
    use tldw_shell::watchlists_protocol::WatchlistsCommandRequest;

    const WL_SNAP_JSON: &str =
        include_str!("../../Tests/fixtures/protocol/watchlists/watchlists_snapshot_response.json");
    const WL_CMD_RESP_JSON: &str =
        include_str!("../../Tests/fixtures/protocol/watchlists/watchlists_command_response.json");

    let secret = "9".repeat(48);
    let broker = ShellControlBroker::bind("watchlists-loopback-child", secret.clone(), None)
        .expect("bind broker");
    let env_map = broker.launch_env();
    let host = env_map.host.clone();
    let port = env_map.port;
    let child_id = env_map.child_id.clone();

    let child = thread::spawn(move || {
        let mut stream = TcpStream::connect((host.as_str(), port)).expect("connect");
        let auth = ControlMessage::new(
            "auth.request",
            "auth-wl-1",
            None,
            json!({
                "child_id": child_id,
                "secret": secret,
                "runtime_snapshot_id": "3".repeat(64),
            }),
        )
        .expect("auth msg");
        write_control_frame(&mut stream, &auth).expect("write auth");
        let auth_rep = read_control_frame(&mut stream).expect("read auth reply");
        assert_eq!(auth_rep.message_type, "auth.response");

        let snap_req = read_control_frame(&mut stream).expect("read snap req");
        assert_eq!(snap_req.message_type, "watchlists.snapshot.request");
        let mut snap_msg: ControlMessage =
            serde_json::from_str(WL_SNAP_JSON).expect("fixture snap");
        snap_msg.request_id = snap_req.request_id;
        write_control_frame(&mut stream, &snap_msg).expect("write snap");

        let cmd_req = read_control_frame(&mut stream).expect("read cmd req");
        assert_eq!(cmd_req.message_type, "watchlists.command.request");
        let mut cmd_msg: ControlMessage =
            serde_json::from_str(WL_CMD_RESP_JSON).expect("fixture cmd resp");
        cmd_msg.request_id = cmd_req.request_id;
        write_control_frame(&mut stream, &cmd_msg).expect("write cmd resp");

        // Out-of-order burst: rev 14, rev 23, rev 19 -> highest rev 23 must win.
        for rev in [14u64, 23, 19] {
            let evt = ControlMessage::new(
                "watchlists.changed",
                format!("wl-evt-{rev}"),
                None,
                json!({
                    "revision": rev,
                    "backend": "local",
                    "section": "sources",
                    "unread_items": 4,
                    "unread_notifications": 2,
                }),
            )
            .expect("evt");
            write_control_frame(&mut stream, &evt).expect("write evt");
        }
        let barrier = read_control_frame(&mut stream).expect("read barrier");
        assert_eq!(barrier.message_type, "health.request");
        let barrier_rep = ControlMessage::new(
            "health.response",
            barrier.request_id,
            None,
            json!({"status": "ok"}),
        )
        .expect("barrier reply");
        write_control_frame(&mut stream, &barrier_rep).expect("write barrier reply");
        let _ = read_control_frame(&mut stream);
    });

    let session = broker
        .accept_authenticated(Duration::from_secs(5))
        .expect("accept");
    let snap = session
        .request_watchlists_snapshot(true, Duration::from_secs(5))
        .expect("request_watchlists_snapshot");
    assert_eq!(snap.section, "items");
    assert_eq!(snap.sources.len(), 1);

    let cmd = session
        .send_watchlists_command(
            &WatchlistsCommandRequest {
                action: "set_item_status".into(),
                item_id: Some("local:watchlist_item:101".into()),
                status: Some("reviewed".into()),
                ..WatchlistsCommandRequest::default()
            },
            Duration::from_secs(5),
        )
        .expect("send_watchlists_command");
    assert!(cmd.accepted);
    assert_eq!(cmd.status, "ok");

    session
        .send_health_check(Duration::from_secs(2))
        .expect("fifo barrier");
    let evt = session
        .wait_watchlists_changed(Duration::from_secs(2))
        .expect("coalesced watchlists.changed");
    assert_eq!(evt.revision, 23);
    assert_eq!(evt.section, "sources");
    assert_eq!(evt.unread_items, 4);
    assert!(session.take_watchlists_changed().is_none());

    drop(session);
    child.join().expect("child join");
}

#[test]
fn broker_roundtrips_writing_snapshot_command_and_coalesces_writing_changed_highest_revision() {
    use tldw_shell::writing_protocol::WritingCommandRequest;

    const WR_SNAP_JSON: &str =
        include_str!("../../Tests/fixtures/protocol/writing/writing_snapshot_response.json");
    const WR_CMD_RESP_JSON: &str =
        include_str!("../../Tests/fixtures/protocol/writing/writing_command_response.json");

    let secret = "7".repeat(48);
    let broker =
        ShellControlBroker::bind("writing-loopback-child", secret.clone(), None).expect("bind");
    let env_map = broker.launch_env();
    let host = env_map.host.clone();
    let port = env_map.port;
    let child_id = env_map.child_id.clone();

    let child = thread::spawn(move || {
        let mut stream = TcpStream::connect((host.as_str(), port)).expect("connect");
        let auth = ControlMessage::new(
            "auth.request",
            "auth-wr-1",
            None,
            json!({
                "child_id": child_id,
                "secret": secret,
                "runtime_snapshot_id": "4".repeat(64),
            }),
        )
        .expect("auth msg");
        write_control_frame(&mut stream, &auth).expect("write auth");
        let auth_rep = read_control_frame(&mut stream).expect("read auth reply");
        assert_eq!(auth_rep.message_type, "auth.response");

        let snap_req = read_control_frame(&mut stream).expect("read snap req");
        assert_eq!(snap_req.message_type, "writing.snapshot.request");
        let mut snap_msg: ControlMessage =
            serde_json::from_str(WR_SNAP_JSON).expect("fixture snap");
        snap_msg.request_id = snap_req.request_id;
        write_control_frame(&mut stream, &snap_msg).expect("write snap");

        let cmd_req = read_control_frame(&mut stream).expect("read cmd req");
        assert_eq!(cmd_req.message_type, "writing.command.request");
        let mut cmd_msg: ControlMessage =
            serde_json::from_str(WR_CMD_RESP_JSON).expect("fixture cmd resp");
        cmd_msg.request_id = cmd_req.request_id;
        write_control_frame(&mut stream, &cmd_msg).expect("write cmd resp");

        // Out-of-order burst: rev 11, rev 29, rev 17 -> highest rev 29 must win.
        for rev in [11u64, 29, 17] {
            let evt = ControlMessage::new(
                "writing.changed",
                format!("wr-evt-{rev}"),
                None,
                json!({
                    "revision": rev,
                    "backend": "local",
                    "mode": "quiet",
                    "section": "outline",
                    "selected_project_id": "proj-1",
                    "selected_scene_id": "sc-1",
                    "scene_count": 3,
                    "total_words": 512,
                }),
            )
            .expect("evt");
            write_control_frame(&mut stream, &evt).expect("write evt");
        }
        let barrier = read_control_frame(&mut stream).expect("read barrier");
        assert_eq!(barrier.message_type, "health.request");
        let barrier_rep = ControlMessage::new(
            "health.response",
            barrier.request_id,
            None,
            json!({"status": "ok"}),
        )
        .expect("barrier reply");
        write_control_frame(&mut stream, &barrier_rep).expect("write barrier reply");
        let _ = read_control_frame(&mut stream);
    });

    let session = broker
        .accept_authenticated(Duration::from_secs(5))
        .expect("accept");
    let snap = session
        .request_writing_snapshot(true, Duration::from_secs(5))
        .expect("request_writing_snapshot");
    assert_eq!(snap.section, "outline");
    assert_eq!(snap.projects.len(), 1);
    assert_eq!(snap.outline.len(), 3);

    let cmd = session
        .send_writing_command(
            &WritingCommandRequest {
                action: "save_scene".into(),
                scene_id: Some("sc-1".into()),
                body_markdown: Some("Updated prose.".into()),
                expected_version: Some(2),
                ..WritingCommandRequest::default()
            },
            Duration::from_secs(5),
        )
        .expect("send_writing_command");
    assert!(cmd.accepted);
    assert_eq!(cmd.revision, 5);

    session
        .send_health_check(Duration::from_secs(2))
        .expect("fifo barrier");
    let evt = session
        .wait_writing_changed(Duration::from_secs(2))
        .expect("coalesced writing.changed");
    assert_eq!(evt.revision, 29);
    assert_eq!(evt.mode, "quiet");
    assert_eq!(evt.total_words, 512);
    assert!(session.take_writing_changed().is_none());

    drop(session);
    child.join().expect("child join");
}
