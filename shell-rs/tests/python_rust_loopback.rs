//! Cross-language Rust parent <-> Python host loopback test (ADR-385 Rule 5 Step 4).
//!
//! Runs the REAL `tldw_chatbook.Logs.shell_host_bridge` Python child process under
//! `ShellControlBroker` over loopback TCP (protocol v3 + `host_identity`).
//!
//! Activated when `CHATBOOK_LOOPBACK_PYTHON` points at a Python interpreter with
//! `tldw_chatbook` importable (automatically invoked by `Tests/Logs/test_logs_shell_host_bridge.py`).
//! When unset (e.g., pure-Rust CI without Python dependencies), the test prints a
//! skip note and passes cleanly.

use std::env;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use tldw_shell::contract::ShellContract;
use tldw_shell::logs_view::{render_logs_view, LogsViewState};
use tldw_shell::protocol::LogsCommandRequest;
use tldw_shell::transport::ShellControlBroker;

use ratatui::backend::TestBackend;
use ratatui::Terminal;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("shell-rs sits directly under repo root")
        .to_path_buf()
}

#[test]
fn real_python_host_and_rust_broker_round_trip_live_logs() {
    let python = match env::var("CHATBOOK_LOOPBACK_PYTHON") {
        Ok(val) if !val.trim().is_empty() => val,
        _ => {
            eprintln!("skipping python_rust_loopback: CHATBOOK_LOOPBACK_PYTHON not set");
            return;
        }
    };

    let secret = "e".repeat(48);
    let broker =
        ShellControlBroker::bind("rust-py-loopback-1", secret, None).expect("bind loopback broker");

    let mut cmd = Command::new(&python);
    cmd.current_dir(repo_root())
        .args([
            "-m",
            "tldw_chatbook.Logs.shell_host_bridge",
            "--seed-demo",
            "--emit-after-ms",
            "200",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    for (k, v) in broker.launch_env().as_env_map() {
        cmd.env(k, v);
    }

    let mut child = cmd.spawn().expect("spawn python Logs host bridge");

    let session = broker
        .accept_authenticated(Duration::from_secs(15))
        .expect("Python CanvasControlClient must authenticate with protocol v3 + host_identity");

    // 1. Health check.
    session
        .send_health_check(Duration::from_secs(5))
        .expect("health.request -> ok");

    // 2. Initial snapshot (reseed=true).
    let snap = session
        .request_logs_snapshot(true, Duration::from_secs(5))
        .expect("initial logs.snapshot.request");
    assert_eq!(snap.total_buffered, 4);
    assert_eq!(snap.level_chip, "info");
    assert_eq!(snap.rendered_count, 3);
    assert_eq!(snap.error_count, 1);

    // Verify snapshot renders cleanly through ratatui TestBackend using embedded ShellContract.
    let contract = ShellContract::load_embedded().expect("embedded shell contract");
    let palette = contract.resolved_palette().expect("resolved palette");
    let mut view = LogsViewState::new();
    view.apply_snapshot(snap);
    let backend = TestBackend::new(100, 24);
    let mut terminal = Terminal::new(backend).expect("test terminal");
    terminal
        .draw(|frame| render_logs_view(&mut view, &contract, &palette, frame))
        .expect("render live python snapshot");

    // 3. Host-validated commands over the wire.
    let err_cmd = session
        .send_logs_command(
            &LogsCommandRequest::set_level("error", Some(false)),
            Duration::from_secs(5),
        )
        .expect("set_level error");
    assert!(err_cmd.accepted);
    let err_snap = err_cmd.snapshot.expect("snapshot on set_level");
    assert_eq!(err_snap.rendered_count, 1);
    assert_eq!(err_snap.level_chip, "error");

    let filter_cmd = session
        .send_logs_command(
            &LogsCommandRequest::set_filter("provider", Some(false)),
            Duration::from_secs(5),
        )
        .expect("set_filter provider");
    assert!(filter_cmd.accepted);
    assert_eq!(filter_cmd.snapshot.as_ref().unwrap().rendered_count, 1);

    let copy_cmd = session
        .send_logs_command(
            &LogsCommandRequest::simple("copy_visible"),
            Duration::from_secs(5),
        )
        .expect("copy_visible");
    assert!(copy_cmd.accepted);
    let copy_view = copy_cmd.copy.expect("copy payload");
    assert!(copy_view.ok);
    assert!(copy_view.text.contains("provider request failed"));

    // Clear filter so live emitted record is visible too.
    let clear_cmd = session
        .send_logs_command(
            &LogsCommandRequest::set_filter("", Some(false)),
            Duration::from_secs(5),
        )
        .expect("clear filter");
    assert!(clear_cmd.accepted);

    // 4. Wait for live coalesced `logs.changed` pushed by Python `--emit-after-ms 200`.
    let evt = session
        .wait_logs_changed(Duration::from_secs(5))
        .expect("expected live logs.changed event from Python host");
    assert_eq!(evt.total_buffered, 5);
    assert_eq!(evt.error_count, 2);

    let refreshed = session
        .request_logs_snapshot(false, Duration::from_secs(5))
        .expect("refresh snapshot after logs.changed");
    assert_eq!(refreshed.total_buffered, 5);
    assert_eq!(refreshed.rendered_count, 2);
    assert!(refreshed
        .rendered
        .iter()
        .any(|line| line.message.contains("live push event from python host")));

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
            "Python host child did not exit within 5s after shutdown.request"
        );
        std::thread::sleep(Duration::from_millis(20));
    };
    if !exit_status.success() {
        let mut stderr_buf = String::new();
        if let Some(mut stderr) = child.stderr.take() {
            let _ = std::io::Read::read_to_string(&mut stderr, &mut stderr_buf);
        }
        panic!(
            "expected Python host exit code 0, got {:?}; stderr:\n{}",
            exit_status.code(),
            stderr_buf
        );
    }
}
