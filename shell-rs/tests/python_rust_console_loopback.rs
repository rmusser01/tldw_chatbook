//! Cross-language Rust parent <-> Python Console host loopback test (ADR-385 Rule 5 Step 3).
//!
//! Spawns the REAL Textual-free `tldw_chatbook.Chat.console_shell_host` Python
//! child under `ShellControlBroker` over loopback TCP (protocol v3 + `host_identity`)
//! and verifies:
//! 1. Auth + `health.request`
//! 2. Discovery + targeted `console.snapshot.request`
//! 3. Live Q6 `console.changed` push + incremental Unicode `console.reply_tail.request`
//!    stitching into `ConsoleViewState` and rendering through Ratatui `TestBackend`
//! 4. Ticketed `send` flow (`console.ticket.request` -> `console.command.request` ->
//!    `console.receipt.request`) followed by live streamed echo stitching
//! 5. Graceful `shutdown.request` -> Python child exits 0.
//!
//! Activated when `CHATBOOK_LOOPBACK_PYTHON` points at a Python interpreter with
//! `tldw_chatbook` importable (invoked automatically by
//! `Tests/Chat/test_console_shell_host_loopback.py`).

use std::env;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use ratatui::backend::TestBackend;
use ratatui::Terminal;
use tldw_shell::console_protocol::{
    ConsoleCommandRequest, ConsoleEventsRequest, ConsoleSnapshotRequest,
};
use tldw_shell::console_view::{render_console_view, ConsoleViewState};
use tldw_shell::contract::ShellContract;
use tldw_shell::transport::ShellControlBroker;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("shell-rs sits directly under repo root")
        .to_path_buf()
}

#[test]
fn real_python_console_host_and_rust_broker_round_trip_q6_streaming_and_send() {
    let python = match env::var("CHATBOOK_LOOPBACK_PYTHON") {
        Ok(val) if !val.trim().is_empty() => val,
        _ => {
            eprintln!("skipping python_rust_console_loopback: CHATBOOK_LOOPBACK_PYTHON not set");
            return;
        }
    };

    let secret = "c".repeat(48);
    let broker = ShellControlBroker::bind("rust-py-console-loopback-1", secret, None)
        .expect("bind loopback broker");

    let mut cmd = Command::new(&python);
    cmd.current_dir(repo_root())
        .args([
            "-m",
            "tldw_chatbook.Chat.console_shell_host",
            "--seed-demo",
            "--emit-after-ms",
            "150",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    for (k, v) in broker.launch_env().as_env_map() {
        cmd.env(k, v);
    }

    let mut child = cmd.spawn().expect("spawn python Console host bridge");

    let session = broker
        .accept_authenticated(Duration::from_secs(15))
        .expect("Python Console host must authenticate with protocol v3 + host_identity");

    // 1. Health check.
    if let Err(err) = session.send_health_check(Duration::from_secs(5)) {
        let mut stderr_buf = String::new();
        let _ = child.wait();
        if let Some(mut stderr) = child.stderr.take() {
            let _ = std::io::Read::read_to_string(&mut stderr, &mut stderr_buf);
        }
        panic!("health.request failed: {err}\nchild stderr:\n{stderr_buf}");
    }

    // 2. Discovery snapshot + targeted hydration into ConsoleViewState.
    let discovery = session
        .request_console_snapshot(
            &ConsoleSnapshotRequest {
                target: None,
                cursor: None,
                limit: Some(50),
                receipt_cursor: None,
            },
            Duration::from_secs(5),
        )
        .expect("discovery console.snapshot.request");
    assert_eq!(discovery.chats.len(), 1);
    assert!(discovery.chats[0].live);
    assert_eq!(discovery.server_epoch, session.host_identity().server_epoch);
    assert_eq!(discovery.console_id, session.host_identity().console_id);

    let mut view = ConsoleViewState::new();
    view.apply_snapshot(discovery);
    let hydrated = session
        .request_console_snapshot(&view.build_snapshot_request(50), Duration::from_secs(5))
        .expect("targeted console.snapshot.request");
    assert_eq!(hydrated.messages.len(), 2);
    view.apply_snapshot(hydrated);

    // 3. Wait for live Q6 `console.changed` from `--emit-after-ms 150` and stitch reply tail.
    //    (The initial `poll_changes()` baseline may emit an earlier `console.changed` before
    //     the 150 ms append arrives; loop until the streamed delta lands.)
    let tail_deadline = Instant::now() + Duration::from_secs(5);
    let mut stitched_delta = String::new();
    while Instant::now() < tail_deadline {
        let evt = session
            .wait_console_changed(Duration::from_secs(2))
            .expect("expected live console.changed push from Python host");
        assert!(evt.sequence >= 1);
        view.note_changed_event(&evt);

        if let Some(tail_req) = view.next_reply_tail_request() {
            let tail = session
                .request_console_reply_tail(&tail_req, Duration::from_secs(5))
                .expect("console.reply_tail.request");
            assert!(!tail.reset_required);
            stitched_delta.push_str(&tail.delta);
            view.apply_reply_tail(tail);
            if stitched_delta == "🌍 live tail!" {
                break;
            }
        }
    }
    assert_eq!(stitched_delta, "🌍 live tail!");
    assert_eq!(
        view.active_reply_tail.as_ref().unwrap().content,
        "Initial — 🌍 live tail!"
    );

    // Render stitched transcript through Ratatui TestBackend using embedded ShellContract.
    let contract = ShellContract::load_embedded().expect("embedded shell contract");
    let palette = contract.resolved_palette().expect("resolved palette");
    let backend = TestBackend::new(100, 26);
    let mut terminal = Terminal::new(backend).expect("test terminal");
    terminal
        .draw(|frame| render_console_view(&mut view, &contract, &palette, frame))
        .expect("render live console view");

    // 4. Ticket -> Command -> Receipt roundtrip (`send`) + live streamed echo.
    let (target_val, payload_val) = view
        .build_send_command("Ping from Rust")
        .expect("build_send_command");
    let ticket = session
        .request_console_ticket(
            &ConsoleViewState::ticket_request_for("send", target_val, payload_val.clone()),
            Duration::from_secs(5),
        )
        .expect("console.ticket.request");
    let receipt = session
        .send_console_command(
            &ConsoleCommandRequest {
                ticket: ticket.token,
                payload: payload_val,
            },
            Duration::from_secs(5),
        )
        .expect("console.command.request");
    assert_eq!(receipt.command_id, ticket.command_id);
    assert_eq!(receipt.action, "send");
    assert_eq!(receipt.state, "pending");
    view.apply_receipt(receipt.clone());

    let queried = session
        .request_console_receipt(&receipt.command_id, Duration::from_secs(5))
        .expect("console.receipt.request")
        .expect("durable receipt present");
    assert_eq!(queried.command_id, receipt.command_id);

    // Verify `console.events.request` read batch succeeds.
    let batch = session
        .request_console_events(
            &ConsoleEventsRequest {
                operation: "read".to_string(),
                after_sequence: Some(0),
                client_id: None,
                sequence: None,
                target: None,
                answerable: None,
            },
            Duration::from_secs(5),
        )
        .expect("console.events.request");
    assert!(batch.sequence >= 1);

    // Wait for the streamed echo to finish and verify snapshot contains final text.
    let echo_deadline = Instant::now() + Duration::from_secs(5);
    let mut saw_echo = false;
    while Instant::now() < echo_deadline {
        let _ = session.wait_console_changed(Duration::from_millis(100));
        let snap = session
            .request_console_snapshot(&view.build_snapshot_request(50), Duration::from_secs(5))
            .expect("poll echo snapshot");
        if snap
            .messages
            .iter()
            .any(|m| m.content.contains("Echo — Ping from Rust 🌍 [ok]") && m.complete)
        {
            saw_echo = true;
            break;
        }
    }
    assert!(
        saw_echo,
        "did not observe completed streamed echo from Python Console host"
    );

    // 5. Graceful shutdown -> Python child exits 0.
    let shutdown_status = session
        .send_shutdown(Duration::from_secs(5))
        .expect("shutdown.request");
    assert_eq!(shutdown_status, "shutting_down");
    drop(session);

    let deadline = Instant::now() + Duration::from_secs(5);
    let exit_status = loop {
        if let Some(status) = child.try_wait().expect("try_wait") {
            break status;
        }
        assert!(
            Instant::now() < deadline,
            "Python Console host child did not exit within 5s after shutdown.request"
        );
        std::thread::sleep(Duration::from_millis(20));
    };
    if !exit_status.success() {
        let mut stderr_buf = String::new();
        if let Some(mut stderr) = child.stderr.take() {
            let _ = std::io::Read::read_to_string(&mut stderr, &mut stderr_buf);
        }
        panic!(
            "expected Python Console host exit code 0, got {:?}; stderr:\n{}",
            exit_status.code(),
            stderr_buf
        );
    }
}
