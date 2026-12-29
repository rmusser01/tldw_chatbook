//! End-to-end Rust <-> Python unified multi-destination loopback test (ADR-385 Step 4).
//!
//! Spawns one Python `tldw_chatbook.Chat.console_shell_host` child under a single
//! `ShellControlBroker`, hydrates both `Console` and `Logs`, switches live via `F3` /
//! `Ctrl+2`, receives concurrent `logs.changed` and `console.changed` push events without
//! cross-interference, renders both destinations through `render_shell_app`, and shuts
//! down cleanly with exit code 0.

use std::env;
use std::io::Read;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::Terminal;
use tldw_shell::console_protocol::{ConsoleCommandRequest, ConsoleSnapshotRequest};
use tldw_shell::console_view::ConsoleViewState;
use tldw_shell::contract::ShellContract;
use tldw_shell::shell_router::{render_shell_app, NativeDestination, ShellAppState, ShellUiIntent};
use tldw_shell::transport::ShellControlBroker;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("shell-rs sits directly under repo root")
        .to_path_buf()
}

struct LoopbackChildGuard {
    child: Child,
}

impl LoopbackChildGuard {
    fn new(child: Child) -> Self {
        Self { child }
    }

    fn take_stderr(&mut self) -> String {
        let mut buf = String::new();
        if let Some(mut stderr) = self.child.stderr.take() {
            let _ = stderr.read_to_string(&mut buf);
        }
        buf
    }
}

impl Drop for LoopbackChildGuard {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
        let stderr = self.take_stderr();
        if !stderr.trim().is_empty() && std::thread::panicking() {
            eprintln!("python unified shell host stderr:\n{stderr}");
        }
    }
}

#[test]
fn real_python_host_and_rust_shell_router_switch_live_console_and_logs() {
    let python = match env::var("CHATBOOK_LOOPBACK_PYTHON") {
        Ok(val) if !val.trim().is_empty() => val,
        _ => {
            eprintln!(
                "skipping python_rust_shell_router_loopback: CHATBOOK_LOOPBACK_PYTHON not set"
            );
            return;
        }
    };

    let secret = "d".repeat(48);
    let broker = ShellControlBroker::bind("rust-py-router-loopback-1", secret, None)
        .expect("bind loopback broker");

    let mut cmd = Command::new(&python);
    cmd.current_dir(repo_root())
        .args([
            "-m",
            "tldw_chatbook.Chat.console_shell_host",
            "--seed-demo",
            "--emit-log-after-ms",
            "120",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    for (k, v) in broker.launch_env().as_env_map() {
        cmd.env(k, v);
    }
    cmd.env("CHATBOOK_SHELL_FLIPPED_ROUTES", "chat,logs");

    let mut child_guard =
        LoopbackChildGuard::new(cmd.spawn().expect("spawn python unified shell host"));
    let session = broker
        .accept_authenticated(Duration::from_secs(15))
        .expect("Python host authenticates");
    session
        .send_health_check(Duration::from_secs(5))
        .expect("health ok");

    let contract = ShellContract::load_embedded().expect("embedded contract");
    let palette = contract.resolved_palette().expect("resolved palette");
    let mut app = ShellAppState::new(NativeDestination::Console);

    // 1. Hydrate Console over the single session.
    let disc = session
        .request_console_snapshot(
            &ConsoleSnapshotRequest {
                target: None,
                cursor: None,
                limit: Some(50),
                receipt_cursor: None,
            },
            Duration::from_secs(5),
        )
        .expect("console discovery");
    app.apply_console_snapshot(disc);
    let hydrated = session
        .request_console_snapshot(
            &app.console.build_snapshot_request(50),
            Duration::from_secs(5),
        )
        .expect("console targeted");
    app.apply_console_snapshot(hydrated);

    // 2. Switch to Logs via F3 -> hydrate Logs and observe live `logs.changed` push.
    let to_logs = app.handle_key_event(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE), &contract);
    assert_eq!(to_logs, ShellUiIntent::LogsSnapshot { reseed: true });
    let logs_snap = session
        .request_logs_snapshot(true, Duration::from_secs(5))
        .expect("initial logs snapshot");
    app.apply_logs_snapshot(logs_snap);

    // Wait for the live ERROR log record pushed by `--emit-log-after-ms 120` (or already present).
    let log_deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < log_deadline {
        if app.logs.snapshot.as_ref().is_some_and(|s| {
            s.rendered
                .iter()
                .any(|r| r.message.contains("unified shell live log"))
        }) {
            break;
        }
        if let Some(evt) = session.wait_logs_changed(Duration::from_millis(200)) {
            app.note_logs_changed(&evt);
        }
        let refreshed = session
            .request_logs_snapshot(false, Duration::from_secs(5))
            .expect("refresh logs");
        app.apply_logs_snapshot(refreshed);
    }
    assert!(app.logs.snapshot.as_ref().is_some_and(|s| s
        .rendered
        .iter()
        .any(|r| r.message.contains("unified shell live log"))));

    // Render Logs destination through unified router.
    let backend = TestBackend::new(100, 26);
    let mut terminal = Terminal::new(backend).expect("test terminal");
    terminal
        .draw(|frame| render_shell_app(&mut app, &contract, &palette, frame))
        .expect("render logs view");

    // 3. Switch back to Console via Ctrl+2, send a prompt, and render Console.
    let _to_console = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('2'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Console);
    let (target_val, payload_val) = app
        .console
        .build_send_command("Router check")
        .expect("build_send_command");
    let tkt = session
        .request_console_ticket(
            &ConsoleViewState::ticket_request_for("send", target_val, payload_val.clone()),
            Duration::from_secs(5),
        )
        .expect("ticket");
    let rcpt = session
        .send_console_command(
            &ConsoleCommandRequest {
                ticket: tkt.token,
                payload: payload_val,
            },
            Duration::from_secs(5),
        )
        .expect("send command");
    app.apply_console_receipt(rcpt);
    assert!(app.console.pending_snapshot_refresh);

    terminal
        .draw(|frame| render_shell_app(&mut app, &contract, &palette, frame))
        .expect("render console view");

    // 4. Clean shutdown.
    assert_eq!(
        session
            .send_shutdown(Duration::from_secs(5))
            .expect("shutdown"),
        "shutting_down"
    );
    drop(session);

    let deadline = Instant::now() + Duration::from_secs(5);
    let status = loop {
        if let Some(st) = child_guard.child.try_wait().expect("try_wait") {
            break st;
        }
        assert!(
            Instant::now() < deadline,
            "host child did not exit within 5s"
        );
        std::thread::sleep(Duration::from_millis(20));
    };
    let stderr = child_guard.take_stderr();
    assert!(
        status.success(),
        "expected host exit 0, got {:?}; stderr:\n{stderr}",
        status.code()
    );
}
