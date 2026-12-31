//! End-to-end Rust <-> Python unified multi-destination loopback test (ADR-385 Step 4).
//!
//! Spawns one Python `tldw_chatbook.Chat.console_shell_host` child under a single
//! `ShellControlBroker`, hydrates both `Console` and `Logs`, switches live via `F3` /
//! `Ctrl+2`, receives concurrent `logs.changed` and `console.changed` push events without
//! cross-interference, renders both destinations through `render_shell_app`, and shuts
//! down cleanly with exit code 0.

use std::env;
use std::fs;
use std::io::Read;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::Terminal;
use tldw_shell::console_protocol::{ConsoleCommandRequest, ConsoleSnapshotRequest};
use tldw_shell::console_view::ConsoleViewState;
use tldw_shell::contract::ShellContract;
use tldw_shell::protocol::ShellHandoffRequest;
use tldw_shell::shell_router::{render_shell_app, NativeDestination, ShellAppState, ShellUiIntent};
use tldw_shell::transport::ShellControlBroker;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("shell-rs sits directly under repo root")
        .to_path_buf()
}

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

fn make_isolated_probe_dir(tag: &str) -> PathBuf {
    let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!(
        "tldw-shell-loopback-{tag}-{}-{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create isolated loopback probe dir");
    dir
}

fn configure_isolated_python_env(cmd: &mut Command, probe_dir: &PathBuf) {
    for var in [
        "TLDW_CLI_CONFIG_PATH",
        "TLDW_CONFIG_PATH",
        "TLDW_CONFIG_DIR",
        "TLDW_PROFILE_DIR",
        "TLDW_CLI_DATA_DIR",
    ] {
        cmd.env_remove(var);
    }
    for var in [
        "HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "TLDW_DATA_DIR",
        "TLDW_CONFIG_DIR",
    ] {
        cmd.env(var, probe_dir);
    }
}

struct LoopbackChildGuard {
    child: Child,
    probe_dir: PathBuf,
}

impl LoopbackChildGuard {
    fn new(child: Child, probe_dir: PathBuf) -> Self {
        Self { child, probe_dir }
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
        let _ = fs::remove_dir_all(&self.probe_dir);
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

    let probe_dir = make_isolated_probe_dir("router");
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
    configure_isolated_python_env(&mut cmd, &probe_dir);

    let mut child_guard = LoopbackChildGuard::new(
        cmd.spawn().expect("spawn python unified shell host"),
        probe_dir,
    );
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

#[test]
fn real_python_host_and_rust_shell_round_trip_two_phase_terminal_handoff() {
    let python = match env::var("CHATBOOK_LOOPBACK_PYTHON") {
        Ok(val) if !val.trim().is_empty() => val,
        _ => {
            eprintln!(
                "skipping python_rust_shell_router_loopback: CHATBOOK_LOOPBACK_PYTHON not set"
            );
            return;
        }
    };

    let secret = "e".repeat(48);
    let broker = ShellControlBroker::bind("rust-py-handoff-loopback-1", secret, None)
        .expect("bind loopback broker");

    let probe_dir = make_isolated_probe_dir("handoff");
    let mut cmd = Command::new(&python);
    cmd.current_dir(repo_root())
        .args([
            "-m",
            "tldw_chatbook.Chat.console_shell_host",
            "--seed-demo",
            "--test-handoff-return-ms",
            "50",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    for (k, v) in broker.launch_env().as_env_map() {
        cmd.env(k, v);
    }
    cmd.env("CHATBOOK_SHELL_FLIPPED_ROUTES", "chat,logs");
    configure_isolated_python_env(&mut cmd, &probe_dir);

    let mut child_guard = LoopbackChildGuard::new(
        cmd.spawn().expect("spawn python unified shell host"),
        probe_dir,
    );
    let session = broker
        .accept_authenticated(Duration::from_secs(15))
        .expect("Python host authenticates");

    // 1. Health response advertises handoff capability.
    let health = session
        .send_health_check_detail(Duration::from_secs(5))
        .expect("health detail");
    assert_eq!(health.status, "ok");
    assert_eq!(health.handoff_supported, Some(true));

    // 2. Shell-owned destination is declined cleanly with matching handoff_id.
    let declined = session
        .request_shell_handoff(
            &ShellHandoffRequest {
                handoff_id: "ho-loopback-1".to_string(),
                destination: "console".to_string(),
                late_keys: None,
            },
            Duration::from_secs(5),
        )
        .expect("declined handoff");
    assert_eq!(declined.handoff_id, "ho-loopback-1");
    assert!(!declined.accepted);
    assert_eq!(declined.reason.as_deref(), Some("already_owned_by_shell"));

    // 3. Unmigrated destination ("settings") is accepted, then host emits `shell.handoff.returned`.
    let accepted = session
        .request_shell_handoff(
            &ShellHandoffRequest {
                handoff_id: "ho-loopback-2".to_string(),
                destination: "settings".to_string(),
                late_keys: Some(vec!["down".to_string()]),
            },
            Duration::from_secs(5),
        )
        .expect("accepted handoff");
    assert_eq!(accepted.handoff_id, "ho-loopback-2");
    assert!(accepted.accepted);
    assert_eq!(accepted.destination.as_deref(), Some("settings"));

    let returned = session
        .wait_shell_handoff_returned(Duration::from_secs(5))
        .expect("receive shell.handoff.returned");
    assert_eq!(returned.handoff_id, "ho-loopback-2");
    assert_eq!(returned.return_destination.as_deref(), Some("logs"));
    assert_eq!(returned.late_keys.as_deref(), Some(&["4".to_string()][..]));

    // 4. Router applies returned event and emits Logs refresh + level='error' command.
    let contract = ShellContract::load_embedded().expect("embedded contract");
    let mut app = ShellAppState::new(NativeDestination::Console);
    let outcome = app.apply_handoff_return(&returned, &contract);
    assert_eq!(app.active, NativeDestination::Logs);
    assert!(outcome.intents.iter().any(|i| matches!(
        i,
        ShellUiIntent::LogsCommand(cmd) if cmd.action == "set_level" && cmd.level_chip.as_deref() == Some("error")
    )));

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

#[test]
fn real_python_host_and_rust_shell_router_drive_live_home_console_and_logs() {
    let python = match env::var("CHATBOOK_LOOPBACK_PYTHON") {
        Ok(val) if !val.trim().is_empty() => val,
        _ => {
            eprintln!(
                "skipping python_rust_shell_router_loopback: CHATBOOK_LOOPBACK_PYTHON not set"
            );
            return;
        }
    };

    let secret = "f".repeat(48);
    let broker = ShellControlBroker::bind("rust-py-home-router-loopback-1", secret, None)
        .expect("bind loopback broker");

    let probe_dir = make_isolated_probe_dir("home-router");
    let mut cmd = Command::new(&python);
    cmd.current_dir(repo_root())
        .args([
            "-m",
            "tldw_chatbook.Chat.console_shell_host",
            "--seed-demo",
            "--emit-home-after-ms",
            "120",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    for (k, v) in broker.launch_env().as_env_map() {
        cmd.env(k, v);
    }
    cmd.env("CHATBOOK_SHELL_FLIPPED_ROUTES", "home,chat,logs");
    configure_isolated_python_env(&mut cmd, &probe_dir);

    let mut child_guard = LoopbackChildGuard::new(
        cmd.spawn().expect("spawn python unified shell host"),
        probe_dir,
    );
    let session = broker
        .accept_authenticated(Duration::from_secs(15))
        .expect("Python host authenticates");
    session
        .send_health_check(Duration::from_secs(5))
        .expect("health ok");

    let contract = ShellContract::load_embedded().expect("embedded contract");
    let palette = contract.resolved_palette().expect("resolved palette");
    let mut app = ShellAppState::new(NativeDestination::Home);

    // 1. Hydrate Home over the live Python bridge.
    let home_snap = session
        .request_home_snapshot(true, Duration::from_secs(5))
        .expect("initial home snapshot");
    assert_eq!(home_snap.selected_row_id, "run-approval-1");
    app.apply_home_snapshot(home_snap);

    // 2. Press 'j' -> select_row("run-active-2") round-trip against Python HomeProtocolHandler.
    let sel_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('j'), KeyModifiers::NONE),
        &contract,
    );
    let ShellUiIntent::HomeCommand(sel_cmd) = sel_intent else {
        panic!("expected HomeCommand(select_row), got {sel_intent:?}");
    };
    let sel_resp = session
        .send_home_command(&sel_cmd, Duration::from_secs(5))
        .expect("select_row response");
    assert!(sel_resp.accepted);
    assert_eq!(
        app.apply_home_command_response(sel_resp, &contract),
        ShellUiIntent::None
    );
    assert_eq!(
        app.home.snapshot.as_ref().unwrap().selected_row_id,
        "run-active-2"
    );

    // 3. Press '4' -> toggle_rail_section("details") opens System Details.
    let tog_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('4'), KeyModifiers::NONE),
        &contract,
    );
    let ShellUiIntent::HomeCommand(tog_cmd) = tog_intent else {
        panic!("expected HomeCommand(toggle_rail_section), got {tog_intent:?}");
    };
    let tog_resp = session
        .send_home_command(&tog_cmd, Duration::from_secs(5))
        .expect("toggle_rail_section response");
    assert!(tog_resp.accepted);
    assert_eq!(tog_resp.persisted, Some(true));
    let _ = app.apply_home_command_response(tog_resp, &contract);
    assert!(
        app.home
            .snapshot
            .as_ref()
            .unwrap()
            .rail_preferences
            .details_open
    );

    // 4. Wait for live `home.changed` push emitted by `--emit-home-after-ms 120`.
    let push_evt = session
        .wait_home_changed(Duration::from_secs(5))
        .expect("receive live home.changed push event");
    assert!(
        push_evt.pending_approvals >= 2,
        "expected updated pending_approvals in home.changed push, got {push_evt:?}"
    );
    let _ = app.note_home_changed(&push_evt);
    if app.home.pending_reconcile {
        let refreshed = session
            .request_home_snapshot(false, Duration::from_secs(5))
            .expect("refresh home snapshot after push");
        app.apply_home_snapshot(refreshed);
    }
    assert!(app.home.snapshot.as_ref().is_some_and(|s| s
        .rail_sections
        .iter()
        .flat_map(|sec| sec.rows.iter())
        .any(|row| row.title.contains("Approve live shell deploy"))));
    assert!(app.home.latest_pending_approvals >= 2);

    // Render Home through unified router and assert the live pushed approval is drawn.
    let backend = TestBackend::new(110, 28);
    let mut terminal = Terminal::new(backend).expect("test terminal");
    terminal
        .draw(|frame| render_shell_app(&mut app, &contract, &palette, frame))
        .expect("render home view");
    let rendered_home: String = (0..terminal.backend().buffer().area.height)
        .map(|y| {
            (0..terminal.backend().buffer().area.width)
                .map(|x| terminal.backend().buffer()[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        rendered_home.contains("Approve live shell deploy"),
        "expected pushed Home row in rendered buffer:\n{rendered_home}"
    );

    // 5. Press 'p' -> activate_primary returns navigation target "chat" -> switches to Console!
    let prim_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('p'), KeyModifiers::NONE),
        &contract,
    );
    let ShellUiIntent::HomeCommand(prim_cmd) = prim_intent else {
        panic!("expected HomeCommand(activate_primary), got {prim_intent:?}");
    };
    let prim_resp = session
        .send_home_command(&prim_cmd, Duration::from_secs(5))
        .expect("activate_primary response");
    assert!(prim_resp.accepted);
    let follow_up = app.apply_home_command_response(prim_resp, &contract);
    assert_eq!(app.active, NativeDestination::Console);
    assert!(matches!(follow_up, ShellUiIntent::ConsoleSnapshot(_)));

    // 6. Switch Console -> Logs (F3) -> Home (Ctrl+1) cleanly.
    let _ = app.handle_key_event(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE), &contract);
    assert_eq!(app.active, NativeDestination::Logs);
    let _ = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('1'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Home);

    // 7. Clean shutdown.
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

#[test]
fn real_python_host_and_rust_shell_router_drive_live_acp_and_follow_in_console() {
    let python = match env::var("CHATBOOK_LOOPBACK_PYTHON") {
        Ok(val) if !val.trim().is_empty() => val,
        _ => {
            eprintln!(
                "skipping python_rust_shell_router_loopback: CHATBOOK_LOOPBACK_PYTHON not set"
            );
            return;
        }
    };

    let secret = "a".repeat(48);
    let broker = ShellControlBroker::bind("rust-py-acp-router-loopback-1", secret, None)
        .expect("bind loopback broker");

    let probe_dir = make_isolated_probe_dir("acp-router");
    let mut cmd = Command::new(&python);
    cmd.current_dir(repo_root())
        .args([
            "-m",
            "tldw_chatbook.Chat.console_shell_host",
            "--seed-demo",
            "--emit-acp-after-ms",
            "120",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    for (k, v) in broker.launch_env().as_env_map() {
        cmd.env(k, v);
    }
    cmd.env("CHATBOOK_SHELL_FLIPPED_ROUTES", "acp,home,chat,logs");
    configure_isolated_python_env(&mut cmd, &probe_dir);

    let mut child_guard = LoopbackChildGuard::new(
        cmd.spawn().expect("spawn python unified shell host"),
        probe_dir,
    );
    let session = broker
        .accept_authenticated(Duration::from_secs(15))
        .expect("Python host authenticates");
    session
        .send_health_check(Duration::from_secs(5))
        .expect("health ok");

    let contract = ShellContract::load_embedded().expect("embedded contract");
    let palette = contract.resolved_palette().expect("resolved palette");
    let mut app = ShellAppState::new(NativeDestination::Acp);

    // 1. Hydrate ACP over the live Python bridge.
    let acp_snap = session
        .request_acp_snapshot(true, Duration::from_secs(5))
        .expect("initial acp snapshot");
    assert_eq!(acp_snap.runtime_id, "local-acp-runtime");
    app.apply_acp_snapshot_with_refresh(acp_snap, true);

    // 2. Receive live `acp.changed` push emitted by `--emit-acp-after-ms 120` and reconcile.
    let push_evt = session
        .wait_acp_changed(Duration::from_secs(5))
        .expect("receive live acp.changed push event");
    assert_eq!(push_evt.process_status, "running");
    assert!(push_evt.has_session_payload);
    let _ = app.note_acp_changed(&push_evt);
    if app.acp.pending_reconcile {
        let refreshed = session
            .request_acp_snapshot(false, Duration::from_secs(5))
            .expect("refresh acp snapshot after push");
        app.apply_acp_snapshot(refreshed);
    }
    assert!(app
        .acp
        .snapshot
        .as_ref()
        .is_some_and(|s| s.session_display_name == "Live ACP Agent"));

    // 3. Render ACP through render_shell_app and verify live session appears.
    let mut terminal = Terminal::new(TestBackend::new(110, 28)).expect("test terminal");
    terminal
        .draw(|frame| render_shell_app(&mut app, &contract, &palette, frame))
        .expect("render acp view");
    let rendered_acp: String = (0..terminal.backend().buffer().area.height)
        .map(|y| {
            (0..terminal.backend().buffer().area.width)
                .map(|x| terminal.backend().buffer()[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        rendered_acp.contains("Live ACP Agent"),
        "expected live ACP session in rendered buffer:\n{rendered_acp}"
    );

    // 4. Press 'f' -> follow_in_console round-trip -> switches natively to Console!
    let follow_key_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('f'), KeyModifiers::NONE),
        &contract,
    );
    let ShellUiIntent::AcpCommand(follow_cmd) = follow_key_intent else {
        panic!("expected AcpCommand(follow_in_console), got {follow_key_intent:?}");
    };
    let follow_resp = session
        .send_acp_command(&follow_cmd, Duration::from_secs(5))
        .expect("follow_in_console response");
    assert!(follow_resp.accepted);
    let follow_up = app.apply_acp_command_response(follow_resp, &contract);
    assert_eq!(app.active, NativeDestination::Console);
    assert!(matches!(follow_up, ShellUiIntent::ConsoleSnapshot(_)));

    // 5. Switch Console -> ACP (Ctrl+0) -> Stop ('s') round-trip.
    let _ = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('0'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Acp);
    let stop_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE),
        &contract,
    );
    let ShellUiIntent::AcpCommand(stop_cmd) = stop_intent else {
        panic!("expected AcpCommand(stop), got {stop_intent:?}");
    };
    let stop_resp = session
        .send_acp_command(&stop_cmd, Duration::from_secs(5))
        .expect("stop response");
    assert!(stop_resp.accepted);
    assert_eq!(stop_resp.status, "stopped");
    let _ = app.apply_acp_command_response(stop_resp, &contract);
    assert_eq!(app.acp.snapshot.as_ref().unwrap().process_status, "stopped");

    // 6. Clean shutdown.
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

#[test]
fn real_python_host_and_rust_shell_router_drive_live_plugins() {
    let python = match env::var("CHATBOOK_LOOPBACK_PYTHON") {
        Ok(val) if !val.trim().is_empty() => val,
        _ => {
            eprintln!(
                "skipping python_rust_shell_router_loopback: CHATBOOK_LOOPBACK_PYTHON not set"
            );
            return;
        }
    };

    let secret = "a".repeat(48);
    let broker = ShellControlBroker::bind("rust-py-plugins-router-loopback-1", secret, None)
        .expect("bind loopback broker");

    let probe_dir = make_isolated_probe_dir("plugins-router");
    let mut cmd = Command::new(&python);
    cmd.current_dir(repo_root())
        .args([
            "-m",
            "tldw_chatbook.Chat.console_shell_host",
            "--seed-demo",
            "--emit-plugins-after-ms",
            "120",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    for (k, v) in broker.launch_env().as_env_map() {
        cmd.env(k, v);
    }
    cmd.env(
        "CHATBOOK_SHELL_FLIPPED_ROUTES",
        "home,acp,plugins,chat,logs",
    );
    configure_isolated_python_env(&mut cmd, &probe_dir);

    let mut child_guard = LoopbackChildGuard::new(
        cmd.spawn().expect("spawn standalone console_shell_host"),
        probe_dir,
    );

    let session = broker
        .accept_authenticated(Duration::from_secs(20))
        .expect("authenticate real Python host");

    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");
    let mut app = ShellAppState::new(NativeDestination::Console);

    // 1. Switch Console -> Plugins via F8 and hydrate live snapshot.
    let f8_intent =
        app.handle_key_event(KeyEvent::new(KeyCode::F(8), KeyModifiers::NONE), &contract);
    assert_eq!(app.active, NativeDestination::Plugins);
    assert_eq!(f8_intent, ShellUiIntent::PluginsSnapshot { refresh: true });

    let init_snap = session
        .request_plugins_snapshot(true, Duration::from_secs(5))
        .expect("initial plugins snapshot");
    assert_eq!(init_snap.view, "installed");
    assert_eq!(init_snap.plugin_rows[0].item_id, "inst-review-001");
    app.apply_plugins_snapshot_with_refresh(init_snap, true);

    // 2. Press Enter -> select_item, then 'm' -> read_readme over real Python host.
    let sel_intent =
        app.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &contract);
    let ShellUiIntent::PluginsCommand(sel_cmd) = sel_intent else {
        panic!("expected PluginsCommand(select_item), got {sel_intent:?}");
    };
    let sel_resp = session
        .send_plugins_command(&sel_cmd, Duration::from_secs(5))
        .expect("select_item response");
    assert!(sel_resp.accepted);
    app.apply_plugins_command_response(sel_resp);

    let readme_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('m'), KeyModifiers::NONE),
        &contract,
    );
    let ShellUiIntent::PluginsCommand(readme_cmd) = readme_intent else {
        panic!("expected PluginsCommand(read_readme), got {readme_intent:?}");
    };
    let readme_resp = session
        .send_plugins_command(&readme_cmd, Duration::from_secs(5))
        .expect("read_readme response");
    assert!(readme_resp.accepted);
    app.apply_plugins_command_response(readme_resp);
    assert!(app
        .plugins
        .snapshot
        .as_ref()
        .is_some_and(|s| s.readme_text.contains("Retained revision")));

    // 3. Receive live pushed plugins.changed from --emit-plugins-after-ms and reconcile.
    let pushed = session
        .wait_plugins_changed(Duration::from_secs(5))
        .expect("live plugins.changed");
    assert!(app.note_plugins_changed(&pushed));
    assert!(app.has_runnable_plugins_work());
    let live_snap = session
        .request_plugins_snapshot(false, Duration::from_secs(5))
        .expect("reconcile plugins snapshot");
    app.apply_plugins_snapshot(live_snap);
    assert!(app
        .plugins
        .snapshot
        .as_ref()
        .is_some_and(|s| s.plugin_rows.iter().any(|r| r.item_id == "inst-live-002")));

    // 4. Render Plugins through render_shell_app and assert the live pushed plugin draws.
    let mut terminal = Terminal::new(TestBackend::new(110, 28)).expect("terminal");
    terminal
        .draw(|frame| render_shell_app(&mut app, &contract, &palette, frame))
        .expect("render plugins");
    let rendered: String = (0..terminal.backend().buffer().area.height)
        .map(|y| {
            (0..terminal.backend().buffer().area.width)
                .map(|x| terminal.backend().buffer()[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        rendered.contains("Live Audit Skill"),
        "expected pushed Plugins row in rendered buffer:\n{rendered}"
    );

    // 5. Switch Plugins -> Console (Ctrl+2) cleanly and shut down.
    let _ = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('2'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Console);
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

#[test]
fn real_python_host_and_rust_shell_router_drive_live_kanban() {
    let python = match env::var("CHATBOOK_LOOPBACK_PYTHON") {
        Ok(val) if !val.trim().is_empty() => val,
        _ => {
            eprintln!(
                "skipping python_rust_shell_router_loopback: CHATBOOK_LOOPBACK_PYTHON not set"
            );
            return;
        }
    };

    let secret = "a".repeat(48);
    let broker = ShellControlBroker::bind("rust-py-kanban-router-loopback-1", secret, None)
        .expect("bind loopback broker");

    let probe_dir = make_isolated_probe_dir("kanban-router");
    let mut cmd = Command::new(&python);
    cmd.current_dir(repo_root())
        .args([
            "-m",
            "tldw_chatbook.Chat.console_shell_host",
            "--seed-demo",
            "--emit-kanban-after-ms",
            "250",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    for (k, v) in broker.launch_env().as_env_map() {
        cmd.env(k, v);
    }
    cmd.env(
        "CHATBOOK_SHELL_FLIPPED_ROUTES",
        "home,acp,plugins,kanban,chat,logs",
    );
    configure_isolated_python_env(&mut cmd, &probe_dir);

    let mut child_guard = LoopbackChildGuard::new(
        cmd.spawn().expect("spawn standalone console_shell_host"),
        probe_dir,
    );

    let session = broker
        .accept_authenticated(Duration::from_secs(20))
        .expect("authenticate real Python host");

    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");
    let mut app = ShellAppState::new(NativeDestination::Console);

    // 1. Switch Console -> Kanban via F9 and hydrate live snapshot.
    let f9_intent =
        app.handle_key_event(KeyEvent::new(KeyCode::F(9), KeyModifiers::NONE), &contract);
    assert_eq!(app.active, NativeDestination::Kanban);
    assert_eq!(f9_intent, ShellUiIntent::KanbanSnapshot { refresh: true });

    let init_snap = session
        .request_kanban_snapshot(true, Duration::from_secs(10))
        .expect("initial kanban snapshot");
    assert!(init_snap.has_board);
    assert_eq!(init_snap.board_name, "Personal");
    assert_eq!(init_snap.columns.len(), 3);
    let init_rev = init_snap.revision;
    app.apply_kanban_snapshot_with_refresh(init_snap, true);

    // 2. Receive live pushed kanban.changed from --emit-kanban-after-ms and reconcile.
    // Wait for the push BEFORE sending local mutations so no client mutation can
    // overtake the emitter's revision under heavy CPU load.
    let pushed = session
        .wait_kanban_changed(Duration::from_secs(10))
        .expect("live kanban.changed");
    if pushed.revision > init_rev {
        assert!(app.note_kanban_changed(&pushed));
        assert!(app.has_runnable_kanban_work());
        let live_snap = session
            .request_kanban_snapshot(false, Duration::from_secs(10))
            .expect("reconcile kanban snapshot");
        app.apply_kanban_snapshot(live_snap);
    }
    assert!(app.kanban.snapshot.as_ref().is_some_and(|s| {
        s.columns
            .iter()
            .flat_map(|col| col.cards.iter())
            .any(|card| card.title == "Live pushed Kanban task")
    }));

    // 3. Move selection right (`l`) from To Do ("Live pushed Kanban task") to Doing
    // ("Wire Ratatui Kanban board") if needed, then Shift+L (Doing -> Done) and `x` checklist toggle.
    if app
        .kanban
        .snapshot
        .as_ref()
        .is_some_and(|s| s.selected_column == "To Do")
    {
        let right_intent = app.handle_key_event(
            KeyEvent::new(KeyCode::Char('l'), KeyModifiers::NONE),
            &contract,
        );
        let ShellUiIntent::KanbanCommand(right_cmd) = right_intent else {
            panic!("expected KanbanCommand(move_selection right), got {right_intent:?}");
        };
        let right_resp = session
            .send_kanban_command(&right_cmd, Duration::from_secs(10))
            .expect("move_selection right response");
        assert!(right_resp.accepted);
        app.apply_kanban_command_response(right_resp);
    }
    assert!(app
        .kanban
        .snapshot
        .as_ref()
        .and_then(|s| s.selected_card.as_ref())
        .is_some_and(|c| c.title == "Wire Ratatui Kanban board" && c.status == "Doing"));

    let move_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('L'), KeyModifiers::SHIFT),
        &contract,
    );
    let ShellUiIntent::KanbanCommand(move_cmd) = move_intent else {
        panic!("expected KanbanCommand(move_card_relative), got {move_intent:?}");
    };
    let move_resp = session
        .send_kanban_command(&move_cmd, Duration::from_secs(10))
        .expect("move_card_relative response");
    assert!(move_resp.accepted);
    app.apply_kanban_command_response(move_resp);
    assert!(app
        .kanban
        .snapshot
        .as_ref()
        .and_then(|s| s.selected_card.as_ref())
        .is_some_and(|c| c.status == "Done"));

    let toggle_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE),
        &contract,
    );
    let ShellUiIntent::KanbanCommand(toggle_cmd) = toggle_intent else {
        panic!("expected KanbanCommand(toggle_checklist_item), got {toggle_intent:?}");
    };
    let toggle_resp = session
        .send_kanban_command(&toggle_cmd, Duration::from_secs(10))
        .expect("toggle_checklist_item response");
    assert!(toggle_resp.accepted);
    app.apply_kanban_command_response(toggle_resp);
    assert!(app
        .kanban
        .snapshot
        .as_ref()
        .and_then(|s| s.selected_card.as_ref())
        .and_then(|c| c.checklists.first())
        .is_some_and(|item| item.text == "Verify live loopback" && item.checked));

    // 4. Render Kanban through render_shell_app and assert both cards draw.
    let mut terminal = Terminal::new(TestBackend::new(110, 28)).expect("terminal");
    terminal
        .draw(|frame| render_shell_app(&mut app, &contract, &palette, frame))
        .expect("render kanban");
    let rendered: String = (0..terminal.backend().buffer().area.height)
        .map(|y| {
            (0..terminal.backend().buffer().area.width)
                .map(|x| terminal.backend().buffer()[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        rendered.contains("Live pushed") && rendered.contains("Kanban task"),
        "expected pushed Kanban card in rendered buffer:\n{rendered}"
    );
    assert!(
        rendered.contains("Wire Ratatui Kanban board")
            && rendered.contains("Done (1)")
            && rendered.contains("[1/1]"),
        "expected moved + toggled seeded Kanban card in rendered buffer:\n{rendered}"
    );

    // 5. Switch Kanban -> Console (Ctrl+2) cleanly and shut down.
    let _ = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('2'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Console);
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

#[test]
fn real_python_host_and_rust_shell_router_drive_live_schedules() {
    let python = match env::var("CHATBOOK_LOOPBACK_PYTHON") {
        Ok(val) if !val.trim().is_empty() => val,
        _ => {
            eprintln!(
                "skipping python_rust_shell_router_loopback: CHATBOOK_LOOPBACK_PYTHON not set"
            );
            return;
        }
    };

    let secret = "b".repeat(48);
    let broker = ShellControlBroker::bind("rust-py-schedules-router-loopback-1", secret, None)
        .expect("bind loopback broker");

    let probe_dir = make_isolated_probe_dir("schedules-router");
    let mut cmd = Command::new(&python);
    cmd.current_dir(repo_root())
        .args([
            "-m",
            "tldw_chatbook.Chat.console_shell_host",
            "--seed-demo",
            "--emit-schedules-after-ms",
            "250",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    for (k, v) in broker.launch_env().as_env_map() {
        cmd.env(k, v);
    }
    cmd.env(
        "CHATBOOK_SHELL_FLIPPED_ROUTES",
        "home,acp,plugins,kanban,schedules,chat,logs",
    );
    configure_isolated_python_env(&mut cmd, &probe_dir);

    let mut child_guard = LoopbackChildGuard::new(
        cmd.spawn().expect("spawn standalone console_shell_host"),
        probe_dir,
    );

    let session = broker
        .accept_authenticated(Duration::from_secs(20))
        .expect("authenticate real Python host");

    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");
    let mut app = ShellAppState::new(NativeDestination::Console);

    // 1. Switch Console -> Schedules via Ctrl+7 and hydrate live snapshot.
    let ctrl7_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('7'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Schedules);
    assert_eq!(
        ctrl7_intent,
        ShellUiIntent::SchedulesSnapshot { refresh: true }
    );

    let init_snap = session
        .request_schedules_snapshot(true, Duration::from_secs(10))
        .expect("initial schedules snapshot");
    assert_eq!(init_snap.view, "queue");
    assert_eq!(init_snap.unread_results_count, 1);
    assert!(init_snap
        .queue_rows
        .iter()
        .any(|r| r.title == "Morning standup briefing"));
    let init_rev = init_snap.revision;
    app.apply_schedules_snapshot_with_refresh(init_snap, true);

    // 2. Receive live pushed schedules.changed from --emit-schedules-after-ms BEFORE local
    // mutations so no client command can overtake the emitter's revision under load.
    let pushed = session
        .wait_schedules_changed(Duration::from_secs(10))
        .expect("live schedules.changed");
    if pushed.revision > init_rev {
        assert!(app.note_schedules_changed(&pushed));
        assert!(app.has_runnable_schedules_work());
        let live_snap = session
            .request_schedules_snapshot(false, Duration::from_secs(10))
            .expect("reconcile schedules snapshot");
        app.apply_schedules_snapshot(live_snap);
    }
    assert!(app.schedules.snapshot.as_ref().is_some_and(|s| {
        s.queue_rows
            .iter()
            .any(|r| r.title == "Live pushed scheduled check")
    }));

    // 3. Toggle selected reminder paused ('p') over real Python host.
    let toggle_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('p'), KeyModifiers::NONE),
        &contract,
    );
    let ShellUiIntent::SchedulesCommand(toggle_cmd) = toggle_intent else {
        panic!("expected SchedulesCommand(toggle_enabled), got {toggle_intent:?}");
    };
    let toggle_resp = session
        .send_schedules_command(&toggle_cmd, Duration::from_secs(10))
        .expect("toggle_enabled response");
    assert!(toggle_resp.accepted);
    app.apply_schedules_command_response(toggle_resp);
    assert!(app
        .schedules
        .snapshot
        .as_ref()
        .is_some_and(|s| s.paused_count >= 1));

    // 4. Switch to Results ('2') and mark unread result as read ('m').
    let res_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('2'), KeyModifiers::NONE),
        &contract,
    );
    let ShellUiIntent::SchedulesCommand(res_cmd) = res_intent else {
        panic!("expected SchedulesCommand(set_view), got {res_intent:?}");
    };
    let res_resp = session
        .send_schedules_command(&res_cmd, Duration::from_secs(10))
        .expect("set_view results response");
    assert!(res_resp.accepted);
    app.apply_schedules_command_response(res_resp);
    assert!(app
        .schedules
        .snapshot
        .as_ref()
        .is_some_and(|s| s.view == "results" && s.result_rows.len() == 1));

    let read_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('m'), KeyModifiers::NONE),
        &contract,
    );
    let ShellUiIntent::SchedulesCommand(read_cmd) = read_intent else {
        panic!("expected SchedulesCommand(review_result), got {read_intent:?}");
    };
    let read_resp = session
        .send_schedules_command(&read_cmd, Duration::from_secs(10))
        .expect("review_result response");
    assert!(read_resp.accepted);
    app.apply_schedules_command_response(read_resp);
    assert!(app
        .schedules
        .snapshot
        .as_ref()
        .is_some_and(|s| s.unread_results_count == 0));

    // 5. Switch back to Queue ('1') and render through render_shell_app.
    let q_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('1'), KeyModifiers::NONE),
        &contract,
    );
    let ShellUiIntent::SchedulesCommand(q_cmd) = q_intent else {
        panic!("expected SchedulesCommand(set_view queue), got {q_intent:?}");
    };
    let q_resp = session
        .send_schedules_command(&q_cmd, Duration::from_secs(10))
        .expect("set_view queue response");
    assert!(q_resp.accepted);
    app.apply_schedules_command_response(q_resp);

    let mut terminal = Terminal::new(TestBackend::new(110, 28)).expect("terminal");
    terminal
        .draw(|frame| render_shell_app(&mut app, &contract, &palette, frame))
        .expect("render schedules");
    let rendered: String = (0..terminal.backend().buffer().area.height)
        .map(|y| {
            (0..terminal.backend().buffer().area.width)
                .map(|x| terminal.backend().buffer()[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        rendered.contains("Live pushed scheduled check"),
        "expected pushed Schedules reminder in rendered buffer:\n{rendered}"
    );
    assert!(
        rendered.contains("Morning standup briefing"),
        "expected seeded Schedules reminder in rendered buffer:\n{rendered}"
    );

    // 6. Switch Schedules -> Console (Ctrl+2) cleanly and shut down.
    let _ = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('2'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Console);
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

#[test]
fn real_python_host_and_rust_shell_router_drive_live_workflows() {
    let python = match env::var("CHATBOOK_LOOPBACK_PYTHON") {
        Ok(val) if !val.trim().is_empty() => val,
        _ => {
            eprintln!(
                "skipping python_rust_shell_router_loopback: CHATBOOK_LOOPBACK_PYTHON not set"
            );
            return;
        }
    };

    let secret = "c".repeat(48);
    let broker = ShellControlBroker::bind("rust-py-workflows-router-loopback-1", secret, None)
        .expect("bind loopback broker");

    let probe_dir = make_isolated_probe_dir("workflows-router");
    let mut cmd = Command::new(&python);
    cmd.current_dir(repo_root())
        .args([
            "-m",
            "tldw_chatbook.Chat.console_shell_host",
            "--seed-demo",
            "--emit-workflows-after-ms",
            "250",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    for (k, v) in broker.launch_env().as_env_map() {
        cmd.env(k, v);
    }
    cmd.env(
        "CHATBOOK_SHELL_FLIPPED_ROUTES",
        "home,acp,plugins,kanban,schedules,workflows,chat,logs",
    );
    configure_isolated_python_env(&mut cmd, &probe_dir);

    let mut child_guard = LoopbackChildGuard::new(
        cmd.spawn().expect("spawn standalone console_shell_host"),
        probe_dir,
    );

    let session = broker
        .accept_authenticated(Duration::from_secs(20))
        .expect("authenticate real Python host");

    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");
    let mut app = ShellAppState::new(NativeDestination::Console);

    // 1. Switch Console -> Workflows via Ctrl+8 and hydrate live snapshot.
    let ctrl8_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('8'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Workflows);
    assert_eq!(
        ctrl8_intent,
        ShellUiIntent::WorkflowsSnapshot { refresh: true }
    );

    let init_snap = session
        .request_workflows_snapshot(true, Duration::from_secs(10))
        .expect("initial workflows snapshot");
    assert_eq!(init_snap.view, "library");
    assert!(init_snap
        .workflow_rows
        .iter()
        .any(|r| r.name == "Daily Research Digest"));
    let init_rev = init_snap.revision;
    app.apply_workflows_snapshot_with_refresh(init_snap, true);

    // 2. Receive live pushed workflows.changed from --emit-workflows-after-ms BEFORE local
    // mutations so no client command can overtake the emitter's revision under load.
    let pushed = session
        .wait_workflows_changed(Duration::from_secs(10))
        .expect("live workflows.changed");
    if pushed.revision > init_rev {
        assert!(app.note_workflows_changed(&pushed));
        assert!(app.has_runnable_workflows_work());
        let live_snap = session
            .request_workflows_snapshot(false, Duration::from_secs(10))
            .expect("reconcile workflows snapshot");
        app.apply_workflows_snapshot(live_snap);
    }
    assert!(app.workflows.snapshot.as_ref().is_some_and(|s| s
        .workflow_rows
        .iter()
        .any(|r| r.name == "Live pushed workflow")));

    // 3. Switch to Steps view ('2'), add a prompt step ('a' -> '2' -> send), and save ('s').
    let steps_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('2'), KeyModifiers::NONE),
        &contract,
    );
    let ShellUiIntent::WorkflowsCommand(steps_cmd) = steps_intent else {
        panic!("expected WorkflowsCommand(set_view steps), got {steps_intent:?}");
    };
    let steps_resp = session
        .send_workflows_command(&steps_cmd, Duration::from_secs(10))
        .expect("set_view steps response");
    assert!(steps_resp.accepted);
    app.apply_workflows_command_response(steps_resp);
    assert!(app
        .workflows
        .snapshot
        .as_ref()
        .is_some_and(|s| s.view == "steps"));

    let _ = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE),
        &contract,
    );
    let add_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('2'), KeyModifiers::NONE),
        &contract,
    );
    let ShellUiIntent::WorkflowsCommand(add_cmd) = add_intent else {
        panic!("expected WorkflowsCommand(add_step), got {add_intent:?}");
    };
    let add_resp = session
        .send_workflows_command(&add_cmd, Duration::from_secs(10))
        .expect("add_step response");
    assert!(add_resp.accepted);
    app.apply_workflows_command_response(add_resp);
    assert!(app
        .workflows
        .snapshot
        .as_ref()
        .is_some_and(|s| s.draft_status == "dirty" && s.step_count >= 1));

    let save_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE),
        &contract,
    );
    let ShellUiIntent::WorkflowsCommand(save_cmd) = save_intent else {
        panic!("expected WorkflowsCommand(save_revision), got {save_intent:?}");
    };
    let save_resp = session
        .send_workflows_command(&save_cmd, Duration::from_secs(10))
        .expect("save_revision response");
    assert!(save_resp.accepted);
    app.apply_workflows_command_response(save_resp);
    assert!(app
        .workflows
        .snapshot
        .as_ref()
        .is_some_and(|s| s.draft_status == "clean"));

    // 4. Switch back to Library ('1') and render via render_shell_app.
    let lib_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('1'), KeyModifiers::NONE),
        &contract,
    );
    let ShellUiIntent::WorkflowsCommand(lib_cmd) = lib_intent else {
        panic!("expected WorkflowsCommand(set_view library), got {lib_intent:?}");
    };
    let lib_resp = session
        .send_workflows_command(&lib_cmd, Duration::from_secs(10))
        .expect("set_view library response");
    assert!(lib_resp.accepted);
    app.apply_workflows_command_response(lib_resp);

    let mut terminal = Terminal::new(TestBackend::new(110, 28)).expect("terminal");
    terminal
        .draw(|frame| render_shell_app(&mut app, &contract, &palette, frame))
        .expect("render workflows");
    let rendered: String = (0..terminal.backend().buffer().area.height)
        .map(|y| {
            (0..terminal.backend().buffer().area.width)
                .map(|x| terminal.backend().buffer()[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        rendered.contains("Daily Research Digest"),
        "expected seeded workflow in rendered buffer:\n{rendered}"
    );
    assert!(
        rendered.contains("Live pushed workflow"),
        "expected pushed workflow in rendered buffer:\n{rendered}"
    );

    // 5. Switch Workflows -> Console (Ctrl+2) cleanly and shut down.
    let _ = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('2'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Console);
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

#[test]
fn real_python_host_and_rust_shell_router_drive_live_calendar() {
    let python = match std::env::var("CHATBOOK_LOOPBACK_PYTHON") {
        Ok(val) if !val.trim().is_empty() => val,
        _ => {
            eprintln!(
                "skipping python_rust_shell_router_loopback: CHATBOOK_LOOPBACK_PYTHON not set"
            );
            return;
        }
    };

    let secret = "d".repeat(48);
    let broker = ShellControlBroker::bind("rust-py-calendar-router-loopback-1", secret, None)
        .expect("bind loopback broker");

    let probe_dir = make_isolated_probe_dir("calendar-router");
    let mut cmd = Command::new(&python);
    cmd.current_dir(repo_root())
        .args([
            "-m",
            "tldw_chatbook.Chat.console_shell_host",
            "--seed-demo",
            "--emit-calendar-after-ms",
            "250",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    for (k, v) in broker.launch_env().as_env_map() {
        cmd.env(k, v);
    }
    cmd.env(
        "CHATBOOK_SHELL_FLIPPED_ROUTES",
        "home,acp,plugins,kanban,schedules,workflows,calendar,chat,logs",
    );
    configure_isolated_python_env(&mut cmd, &probe_dir);

    let mut child_guard = LoopbackChildGuard::new(
        cmd.spawn().expect("spawn standalone console_shell_host"),
        probe_dir,
    );
    let session = broker
        .accept_authenticated(Duration::from_secs(20))
        .expect("authenticate real Python host");

    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");
    let mut app = ShellAppState::new(NativeDestination::Console);

    // 1. Switch Console -> Calendar via F11 and hydrate live snapshot.
    let f11_intent =
        app.handle_key_event(KeyEvent::new(KeyCode::F(11), KeyModifiers::NONE), &contract);
    assert_eq!(app.active, NativeDestination::Calendar);
    assert_eq!(
        f11_intent,
        ShellUiIntent::CalendarSnapshot { refresh: true }
    );

    let init_snap = session
        .request_calendar_snapshot(true, Duration::from_secs(10))
        .expect("initial calendar snapshot");
    assert_eq!(init_snap.view_mode, "agenda");
    assert!(init_snap.items.iter().any(|r| r.title == "Daily Standup"));
    let init_rev = init_snap.revision;
    app.apply_calendar_snapshot_with_refresh(init_snap, true);

    // 2. Receive live pushed calendar.changed from --emit-calendar-after-ms BEFORE local
    // mutations so no client command can overtake the emitter's revision under load.
    let pushed = session
        .wait_calendar_changed(Duration::from_secs(10))
        .expect("live calendar.changed");
    if pushed.revision > init_rev {
        assert!(app.note_calendar_changed(&pushed));
        assert!(app.has_runnable_calendar_work());
        let live_snap = session
            .request_calendar_snapshot(false, Duration::from_secs(10))
            .expect("reconcile calendar snapshot");
        app.apply_calendar_snapshot(live_snap);
    }
    assert!(app.calendar.snapshot.as_ref().is_some_and(|s| s
        .items
        .iter()
        .any(|r| r.title == "Live pushed Calendar check")));

    // 3. Switch to Month view ('4'), drill into anchor day with Enter -> Day view, back to Agenda ('1').
    let month_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('4'), KeyModifiers::NONE),
        &contract,
    );
    let ShellUiIntent::CalendarCommand(month_cmd) = month_intent else {
        panic!("expected CalendarCommand(set_view month), got {month_intent:?}");
    };
    let month_resp = session
        .send_calendar_command(&month_cmd, Duration::from_secs(10))
        .expect("set_view month response");
    assert!(month_resp.accepted);
    app.apply_calendar_command_response(month_resp, &contract);
    assert!(app
        .calendar
        .snapshot
        .as_ref()
        .is_some_and(|s| s.view_mode == "month"));

    let drill_intent =
        app.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &contract);
    let ShellUiIntent::CalendarCommand(drill_cmd) = drill_intent else {
        panic!("expected CalendarCommand(drill_into_day), got {drill_intent:?}");
    };
    let drill_resp = session
        .send_calendar_command(&drill_cmd, Duration::from_secs(10))
        .expect("drill_into_day response");
    assert!(drill_resp.accepted);
    app.apply_calendar_command_response(drill_resp, &contract);
    assert!(app
        .calendar
        .snapshot
        .as_ref()
        .is_some_and(|s| s.view_mode == "day"));

    let agenda_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('1'), KeyModifiers::NONE),
        &contract,
    );
    let ShellUiIntent::CalendarCommand(agenda_cmd) = agenda_intent else {
        panic!("expected CalendarCommand(set_view agenda), got {agenda_intent:?}");
    };
    let agenda_resp = session
        .send_calendar_command(&agenda_cmd, Duration::from_secs(10))
        .expect("set_view agenda response");
    assert!(agenda_resp.accepted);
    app.apply_calendar_command_response(agenda_resp, &contract);

    // 4. Create a new event via 'n' modal and verify it appears in rendered frame.
    let _ = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('n'), KeyModifiers::NONE),
        &contract,
    );
    for ch in "Rust Shell Sync".chars() {
        let _ = app.handle_key_event(
            KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            &contract,
        );
    }
    let create_intent =
        app.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &contract);
    let ShellUiIntent::CalendarCommand(create_cmd) = create_intent else {
        panic!("expected CalendarCommand(create_item), got {create_intent:?}");
    };
    let create_resp = session
        .send_calendar_command(&create_cmd, Duration::from_secs(10))
        .expect("create_item response");
    assert!(create_resp.accepted);
    app.apply_calendar_command_response(create_resp, &contract);

    let mut terminal = Terminal::new(TestBackend::new(120, 32)).expect("terminal");
    terminal
        .draw(|frame| render_shell_app(&mut app, &contract, &palette, frame))
        .expect("render calendar");
    let rendered: String = (0..terminal.backend().buffer().area.height)
        .map(|y| {
            (0..terminal.backend().buffer().area.width)
                .map(|x| terminal.backend().buffer()[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        rendered.contains("Daily Standup"),
        "expected seeded event in rendered buffer:\n{rendered}"
    );
    assert!(
        rendered.contains("Live pushed Calendar check"),
        "expected pushed event in rendered buffer:\n{rendered}"
    );
    assert!(
        rendered.contains("Rust Shell Sync"),
        "expected created event in rendered buffer:\n{rendered}"
    );

    // 5. Select "Daily Standup" (which has a scheduled_task link) and trigger open_linked ('o')
    //    -> verify native routing to Schedules with apply_nav_context!
    let standup_id = app
        .calendar
        .snapshot
        .as_ref()
        .and_then(|s| s.items.iter().find(|i| i.title == "Daily Standup"))
        .map(|i| i.item_id.clone())
        .expect("Daily Standup item_id");
    let sel_cmd = tldw_shell::calendar_protocol::CalendarCommandRequest {
        action: "select_item".into(),
        item_id: Some(standup_id),
        ..tldw_shell::calendar_protocol::CalendarCommandRequest::default()
    };
    let sel_resp = session
        .send_calendar_command(&sel_cmd, Duration::from_secs(10))
        .expect("select_item response");
    assert!(sel_resp.accepted);
    app.apply_calendar_command_response(sel_resp, &contract);

    let open_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('o'), KeyModifiers::NONE),
        &contract,
    );
    let ShellUiIntent::CalendarCommand(open_cmd) = open_intent else {
        panic!("expected CalendarCommand(open_linked), got {open_intent:?}");
    };
    let open_resp = session
        .send_calendar_command(&open_cmd, Duration::from_secs(10))
        .expect("open_linked response");
    assert!(open_resp.accepted);
    let follow_intent = app.apply_calendar_command_response(open_resp, &contract);
    assert_eq!(app.active, NativeDestination::Schedules);
    assert!(
        matches!(follow_intent, ShellUiIntent::SchedulesCommand(_)),
        "expected native Schedules follow-up intent, got {follow_intent:?}"
    );

    // 6. Switch back to Console (Ctrl+2) cleanly and shut down.
    let _ = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('2'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Console);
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

#[test]
fn real_python_host_and_rust_shell_router_drive_live_watchlists() {
    let python = match std::env::var("CHATBOOK_LOOPBACK_PYTHON") {
        Ok(val) if !val.trim().is_empty() => val,
        _ => {
            eprintln!(
                "skipping python_rust_shell_router_loopback: CHATBOOK_LOOPBACK_PYTHON not set"
            );
            return;
        }
    };

    let secret = "e".repeat(48);
    let broker = ShellControlBroker::bind("rust-py-watchlists-router-loopback-1", secret, None)
        .expect("bind loopback broker");

    let probe_dir = make_isolated_probe_dir("watchlists-router");
    let mut cmd = Command::new(&python);
    cmd.current_dir(repo_root())
        .args([
            "-m",
            "tldw_chatbook.Chat.console_shell_host",
            "--seed-demo",
            "--emit-watchlists-after-ms",
            "250",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    for (k, v) in broker.launch_env().as_env_map() {
        cmd.env(k, v);
    }
    cmd.env(
        "CHATBOOK_SHELL_FLIPPED_ROUTES",
        "home,acp,plugins,kanban,schedules,workflows,calendar,watchlists_collections,chat,logs",
    );
    configure_isolated_python_env(&mut cmd, &probe_dir);

    let mut child_guard = LoopbackChildGuard::new(
        cmd.spawn().expect("spawn standalone console_shell_host"),
        probe_dir,
    );
    let session = broker
        .accept_authenticated(Duration::from_secs(20))
        .expect("authenticate real Python host");

    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");
    let mut app = ShellAppState::new(NativeDestination::Console);

    // 1. Switch Console -> Watchlists via Ctrl+5 and hydrate live snapshot.
    let ctrl5_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('5'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Watchlists);
    assert_eq!(
        ctrl5_intent,
        ShellUiIntent::WatchlistsSnapshot { refresh: true }
    );

    let init_snap = session
        .request_watchlists_snapshot(true, Duration::from_secs(10))
        .expect("initial watchlists snapshot");
    assert_eq!(init_snap.backend, "local");
    assert_eq!(init_snap.section, "items");
    assert!(init_snap.sources.iter().any(|s| s.name == "Systems Weekly"));
    let init_rev = init_snap.revision;
    app.apply_watchlists_snapshot_with_refresh(init_snap, true);

    // 2. Receive live pushed watchlists.changed from --emit-watchlists-after-ms and reconcile.
    let pushed = session
        .wait_watchlists_changed(Duration::from_secs(10))
        .expect("live watchlists.changed");
    if pushed.revision > init_rev {
        assert!(app.note_watchlists_changed(&pushed));
        assert!(app.has_runnable_watchlists_work());
        let live_snap = session
            .request_watchlists_snapshot(false, Duration::from_secs(10))
            .expect("reconcile watchlists snapshot");
        app.apply_watchlists_snapshot(live_snap);
    }
    assert!(app.watchlists.snapshot.as_ref().is_some_and(|s| s
        .sources
        .iter()
        .any(|src| src.name == "Live Pushed Watchlists Feed")));

    // 3. Star the selected item ('s') and switch to Sources ('2'), then create a new source ('n').
    let star_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('s'), KeyModifiers::NONE),
        &contract,
    );
    let ShellUiIntent::WatchlistsCommand(star_cmd) = star_intent else {
        panic!("expected WatchlistsCommand(toggle_item_star), got {star_intent:?}");
    };
    let star_resp = session
        .send_watchlists_command(&star_cmd, Duration::from_secs(10))
        .expect("toggle_item_star response");
    assert!(star_resp.accepted);
    app.apply_watchlists_command_response(star_resp);
    assert!(app
        .watchlists
        .snapshot
        .as_ref()
        .is_some_and(|s| s.items[0].is_flagged));

    let src_sec_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('2'), KeyModifiers::NONE),
        &contract,
    );
    let ShellUiIntent::WatchlistsCommand(src_sec_cmd) = src_sec_intent else {
        panic!("expected WatchlistsCommand(set_section sources), got {src_sec_intent:?}");
    };
    let src_sec_resp = session
        .send_watchlists_command(&src_sec_cmd, Duration::from_secs(10))
        .expect("set_section sources response");
    assert!(src_sec_resp.accepted);
    app.apply_watchlists_command_response(src_sec_resp);
    assert!(app
        .watchlists
        .snapshot
        .as_ref()
        .is_some_and(|s| s.section == "sources"));

    // 4. Create a new source via 'n' modal and verify it appears in rendered frame.
    let _ = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('n'), KeyModifiers::NONE),
        &contract,
    );
    for ch in "Rust Shell Feed".chars() {
        let _ = app.handle_key_event(
            KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            &contract,
        );
    }
    let _ = app.handle_key_event(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &contract);
    for ch in "https://rust-shell.example.test/rss".chars() {
        let _ = app.handle_key_event(
            KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            &contract,
        );
    }
    let create_intent =
        app.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &contract);
    let ShellUiIntent::WatchlistsCommand(create_cmd) = create_intent else {
        panic!("expected WatchlistsCommand(create_source), got {create_intent:?}");
    };
    let create_resp = session
        .send_watchlists_command(&create_cmd, Duration::from_secs(10))
        .expect("create_source response");
    assert!(create_resp.accepted);
    app.apply_watchlists_command_response(create_resp);

    let mut terminal = Terminal::new(TestBackend::new(110, 28)).expect("terminal");
    terminal
        .draw(|frame| render_shell_app(&mut app, &contract, &palette, frame))
        .expect("render watchlists");
    let rendered: String = (0..terminal.backend().buffer().area.height)
        .map(|y| {
            (0..terminal.backend().buffer().area.width)
                .map(|x| terminal.backend().buffer()[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        rendered.contains("Rust Shell Feed"),
        "expected created source in rendered buffer:\n{rendered}"
    );
    assert!(
        rendered.contains("Live Pushed Watchlists Feed"),
        "expected live pushed source in rendered buffer:\n{rendered}"
    );

    // 5. Switch Watchlists -> Console (Ctrl+2) cleanly and shut down.
    let _ = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('2'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Console);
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

#[test]
fn real_python_host_and_rust_shell_router_drive_live_writing() {
    let python = match std::env::var("CHATBOOK_LOOPBACK_PYTHON") {
        Ok(val) if !val.trim().is_empty() => val,
        _ => {
            eprintln!(
                "skipping python_rust_shell_router_loopback: CHATBOOK_LOOPBACK_PYTHON not set"
            );
            return;
        }
    };

    let secret = "f".repeat(48);
    let broker = ShellControlBroker::bind("rust-py-writing-router-loopback-1", secret, None)
        .expect("bind loopback broker");

    let probe_dir = make_isolated_probe_dir("writing-router");
    let mut cmd = Command::new(&python);
    cmd.current_dir(repo_root())
        .args([
            "-m",
            "tldw_chatbook.Chat.console_shell_host",
            "--seed-demo",
            "--emit-writing-after-ms",
            "250",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    for (k, v) in broker.launch_env().as_env_map() {
        cmd.env(k, v);
    }
    cmd.env(
        "CHATBOOK_SHELL_FLIPPED_ROUTES",
        "home,acp,plugins,kanban,schedules,workflows,calendar,watchlists_collections,writing,chat,logs",
    );
    configure_isolated_python_env(&mut cmd, &probe_dir);

    let mut child_guard = LoopbackChildGuard::new(
        cmd.spawn().expect("spawn standalone console_shell_host"),
        probe_dir,
    );
    let session = broker
        .accept_authenticated(Duration::from_secs(20))
        .expect("authenticate real Python host");

    let contract = ShellContract::load_embedded().expect("contract");
    let palette = contract.resolved_palette().expect("palette");
    let mut app = ShellAppState::new(NativeDestination::Console);

    // 1. Switch Console -> Writing via F10 and hydrate live snapshot.
    let f10_intent =
        app.handle_key_event(KeyEvent::new(KeyCode::F(10), KeyModifiers::NONE), &contract);
    assert_eq!(app.active, NativeDestination::Writing);
    assert_eq!(f10_intent, ShellUiIntent::WritingSnapshot { refresh: true });

    let init_snap = session
        .request_writing_snapshot(true, Duration::from_secs(10))
        .expect("initial writing snapshot");
    assert_eq!(init_snap.backend, "local");
    assert_eq!(init_snap.mode, "workbench");
    assert_eq!(init_snap.section, "outline");
    assert!(init_snap
        .projects
        .iter()
        .any(|p| p.title == "Starlight Chronicle"));
    assert!(init_snap
        .outline
        .iter()
        .any(|r| r.kind == "scene" && r.title == "Opening Beat"));
    let init_rev = init_snap.revision;
    app.apply_writing_snapshot_with_refresh(init_snap, true);

    // 2. Receive live pushed writing.changed from --emit-writing-after-ms and reconcile.
    let pushed = session
        .wait_writing_changed(Duration::from_secs(10))
        .expect("live writing.changed");
    if pushed.revision > init_rev {
        assert!(app.note_writing_changed(&pushed));
        assert!(app.has_runnable_writing_work());
        let live_snap = session
            .request_writing_snapshot(false, Duration::from_secs(10))
            .expect("reconcile writing snapshot");
        app.apply_writing_snapshot(live_snap);
    }
    assert!(app.writing.snapshot.as_ref().is_some_and(|s| s
        .outline
        .iter()
        .any(|r| r.title == "Live Pushed Writing Scene")));

    // 3. Edit prose of the active scene via 'e' modal -> append prose -> Enter to save.
    let _ = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE),
        &contract,
    );
    for ch in " Stars rose above the harbor.".chars() {
        let _ = app.handle_key_event(
            KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            &contract,
        );
    }
    let save_intent =
        app.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &contract);
    let ShellUiIntent::WritingCommand(save_cmd) = save_intent else {
        panic!("expected WritingCommand(save_scene), got {save_intent:?}");
    };
    assert_eq!(save_cmd.action, "save_scene");
    let save_resp = session
        .send_writing_command(&save_cmd, Duration::from_secs(10))
        .expect("save_scene response");
    assert!(save_resp.accepted);
    app.apply_writing_command_response(save_resp);
    assert!(app.writing.snapshot.as_ref().is_some_and(|s| s
        .active_scene
        .as_ref()
        .is_some_and(|sc| sc.body_markdown.contains("Stars rose above the harbor."))));

    // 4. Switch to Versions ('3') and create a version snapshot via 'n' modal.
    let ver_sec_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('3'), KeyModifiers::NONE),
        &contract,
    );
    let ShellUiIntent::WritingCommand(ver_sec_cmd) = ver_sec_intent else {
        panic!("expected WritingCommand(set_section versions), got {ver_sec_intent:?}");
    };
    let ver_sec_resp = session
        .send_writing_command(&ver_sec_cmd, Duration::from_secs(10))
        .expect("set_section versions response");
    assert!(ver_sec_resp.accepted);
    app.apply_writing_command_response(ver_sec_resp);

    let _ = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('n'), KeyModifiers::NONE),
        &contract,
    );
    for ch in "Harbor Revision".chars() {
        let _ = app.handle_key_event(
            KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            &contract,
        );
    }
    let ver_create_intent =
        app.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &contract);
    let ShellUiIntent::WritingCommand(ver_create_cmd) = ver_create_intent else {
        panic!("expected WritingCommand(create_version), got {ver_create_intent:?}");
    };
    let ver_create_resp = session
        .send_writing_command(&ver_create_cmd, Duration::from_secs(10))
        .expect("create_version response");
    assert!(ver_create_resp.accepted);
    app.apply_writing_command_response(ver_create_resp);
    assert!(app
        .writing
        .snapshot
        .as_ref()
        .is_some_and(|s| s.versions.iter().any(|v| v.label == "Harbor Revision")));

    // 5. Switch to Story Bible ('2'), create a character entry via 'n' modal, and render.
    let bible_sec_intent = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('2'), KeyModifiers::NONE),
        &contract,
    );
    let ShellUiIntent::WritingCommand(bible_sec_cmd) = bible_sec_intent else {
        panic!("expected WritingCommand(set_section story_bible), got {bible_sec_intent:?}");
    };
    let bible_sec_resp = session
        .send_writing_command(&bible_sec_cmd, Duration::from_secs(10))
        .expect("set_section story_bible response");
    assert!(bible_sec_resp.accepted);
    app.apply_writing_command_response(bible_sec_resp);

    let _ = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('n'), KeyModifiers::NONE),
        &contract,
    );
    for ch in "First Mate Orion".chars() {
        let _ = app.handle_key_event(
            KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            &contract,
        );
    }
    let _ = app.handle_key_event(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &contract);
    for ch in "Keeps the star charts.".chars() {
        let _ = app.handle_key_event(
            KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            &contract,
        );
    }
    let bible_create_intent =
        app.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &contract);
    let ShellUiIntent::WritingCommand(bible_create_cmd) = bible_create_intent else {
        panic!("expected WritingCommand(create_bible_entry), got {bible_create_intent:?}");
    };
    let bible_create_resp = session
        .send_writing_command(&bible_create_cmd, Duration::from_secs(10))
        .expect("create_bible_entry response");
    assert!(bible_create_resp.accepted);
    app.apply_writing_command_response(bible_create_resp);

    let mut terminal = Terminal::new(TestBackend::new(110, 28)).expect("terminal");
    terminal
        .draw(|frame| render_shell_app(&mut app, &contract, &palette, frame))
        .expect("render writing");
    let rendered: String = (0..terminal.backend().buffer().area.height)
        .map(|y| {
            (0..terminal.backend().buffer().area.width)
                .map(|x| terminal.backend().buffer()[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        rendered.contains("First Mate Orion"),
        "expected created Story Bible entry in rendered buffer:\n{rendered}"
    );
    assert!(
        rendered.contains("Captain Aria"),
        "expected seeded Story Bible entry in rendered buffer:\n{rendered}"
    );

    // 6. Switch Writing -> Console (Ctrl+2) cleanly and shut down.
    let _ = app.handle_key_event(
        KeyEvent::new(KeyCode::Char('2'), KeyModifiers::CONTROL),
        &contract,
    );
    assert_eq!(app.active, NativeDestination::Console);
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
