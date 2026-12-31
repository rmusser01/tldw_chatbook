//! Standalone ratatui Logs shell binary (ADR-385 Rule 5 Steps 3 & 4).
//!
//! Modes:
//! - `--demo`: offline fixture preview (zero host process, zero profile I/O).
//! - `--live-logs -- <host-cmd> [args...]`: opt-in parent shell mode that binds
//!   the loopback control broker with an OS CSPRNG capability secret, renders
//!   the initial frame before Python boots (ADR-385 Rule 2), spawns the Python
//!   host child with `CHATBOOK_CANVAS_CONTROL_*`, drives live `logs.*` snapshots,
//!   commands, and coalesced `logs.changed` push events, and runs graceful
//!   bounded shutdown (120 s per ADR-385 Rule 2).

use std::env;
use std::io::{self, Write};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::time::{Duration, Instant};

use ratatui::crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};

use tldw_shell::acp_protocol::AcpSnapshotResponse;
use tldw_shell::acp_view::{render_acp_view, AcpUiIntent, AcpViewState};
use tldw_shell::calendar_protocol::CalendarSnapshotResponse;
use tldw_shell::calendar_view::{render_calendar_view, CalendarUiIntent, CalendarViewState};
use tldw_shell::console_protocol::{
    ConsoleCommandRequest, ConsoleSnapshot, ConsoleSnapshotRequest,
};
use tldw_shell::console_view::{render_console_view, ConsoleUiIntent, ConsoleViewState};
use tldw_shell::contract::ShellContract;
use tldw_shell::home_protocol::HomeSnapshotResponse;
use tldw_shell::home_view::{render_home_view, HomeUiIntent, HomeViewState};
use tldw_shell::kanban_protocol::KanbanSnapshotResponse;
use tldw_shell::kanban_view::{render_kanban_view, KanbanUiIntent, KanbanViewState};
use tldw_shell::logs_view::{
    encode_osc52_clipboard, matches_binding_key, render_logs_view, LogsUiIntent, LogsViewState,
    TransientNotice,
};
use tldw_shell::plugins_protocol::PluginsSnapshotResponse;
use tldw_shell::plugins_view::{render_plugins_view, PluginsUiIntent, PluginsViewState};
use tldw_shell::protocol::{
    validate_handoff_destination, ControlMessage, LogsSnapshotResponse, ShellHandoffRequest,
};
use tldw_shell::schedules_protocol::SchedulesSnapshotResponse;
use tldw_shell::schedules_view::{render_schedules_view, SchedulesUiIntent, SchedulesViewState};
use tldw_shell::shell_router::{render_shell_app, NativeDestination, ShellAppState, ShellUiIntent};
use tldw_shell::transport::ShellControlBroker;
use tldw_shell::watchlists_protocol::WatchlistsSnapshotResponse;
use tldw_shell::watchlists_view::{
    render_watchlists_view, WatchlistsUiIntent, WatchlistsViewState,
};
use tldw_shell::workflows_protocol::WorkflowsSnapshotResponse;
use tldw_shell::workflows_view::{render_workflows_view, WorkflowsUiIntent, WorkflowsViewState};
use tldw_shell::writing_protocol::WritingSnapshotResponse;
use tldw_shell::writing_view::{render_writing_view, WritingUiIntent, WritingViewState};

const DEMO_SNAPSHOT_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/logs/logs_snapshot_response_populated.json");
const DEMO_CONSOLE_SNAPSHOT_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/console/console_snapshot_response.json");
const DEMO_HOME_SNAPSHOT_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/home/home_snapshot_response.json");
const DEMO_ACP_SNAPSHOT_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/acp/acp_snapshot_response.json");
const DEMO_PLUGINS_SNAPSHOT_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/plugins/plugins_snapshot_response.json");
const DEMO_KANBAN_SNAPSHOT_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/kanban/kanban_snapshot_response.json");
const DEMO_SCHEDULES_SNAPSHOT_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/schedules/schedules_snapshot_response.json");
const DEMO_WORKFLOWS_SNAPSHOT_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/workflows/workflows_snapshot_response.json");
const DEMO_CALENDAR_SNAPSHOT_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/calendar/calendar_snapshot_response.json");
const DEMO_WATCHLISTS_SNAPSHOT_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/watchlists/watchlists_snapshot_response.json");
const DEMO_WRITING_SNAPSHOT_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/writing/writing_snapshot_response.json");

struct TerminalGuard;

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        restore_terminal_safely();
    }
}

const HOST_CONNECT_TIMEOUT: Duration = Duration::from_secs(60);
const HOST_RPC_TIMEOUT: Duration = Duration::from_secs(5);
/// ADR-385 Rule 2: never shorten the host's 120 s graceful shutdown bound.
const HOST_SHUTDOWN_GRACE: Duration = Duration::from_secs(120);
const RECONCILE_ERROR_BACKOFF: Duration = Duration::from_millis(500);

static TERMINATE_SIGNAL: AtomicI32 = AtomicI32::new(0);
static RESUME_REDRAW: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn handle_terminate_signal(sig: libc::c_int) {
    TERMINATE_SIGNAL.store(sig, Ordering::Release);
}

#[cfg(unix)]
extern "C" fn handle_sigcont(_sig: libc::c_int) {
    RESUME_REDRAW.store(true, Ordering::Release);
}

#[cfg(unix)]
fn install_posix_signal_handlers() {
    // SAFETY: Signal handlers only perform lock-free atomic stores (async-signal-safe).
    unsafe {
        for sig in [libc::SIGINT, libc::SIGHUP, libc::SIGTERM] {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = handle_terminate_signal as *const () as usize;
            libc::sigemptyset(&mut action.sa_mask);
            action.sa_flags = 0;
            libc::sigaction(sig, &action, std::ptr::null_mut());
        }
        let mut cont_action: libc::sigaction = std::mem::zeroed();
        cont_action.sa_sigaction = handle_sigcont as *const () as usize;
        libc::sigemptyset(&mut cont_action.sa_mask);
        cont_action.sa_flags = libc::SA_RESTART;
        libc::sigaction(libc::SIGCONT, &cont_action, std::ptr::null_mut());
    }
}

#[cfg(not(unix))]
fn install_posix_signal_handlers() {}

/// Restore terminal modes without stopping on background `SIGTTOU` (ADR-385 Gate 5).
#[cfg(unix)]
fn restore_terminal_safely() {
    // SAFETY: Using sigaction (safe in multithreaded processes) to ignore SIGTTOU
    // allows tcsetattr inside ratatui::restore() to complete without stopping a
    // backgrounded process group (returning EIO only on a revoked/orphaned ctty).
    unsafe {
        let mut ignore: libc::sigaction = std::mem::zeroed();
        ignore.sa_sigaction = libc::SIG_IGN;
        libc::sigemptyset(&mut ignore.sa_mask);
        ignore.sa_flags = 0;
        let mut prev: libc::sigaction = std::mem::zeroed();
        let saved = libc::sigaction(libc::SIGTTOU, &ignore, &mut prev) == 0;
        ratatui::restore();
        if saved {
            libc::sigaction(libc::SIGTTOU, &prev, std::ptr::null_mut());
        }
    }
}

#[cfg(not(unix))]
fn restore_terminal_safely() {
    ratatui::restore();
}

fn generate_launch_secret() -> Result<String, String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).map_err(|err| format!("OS CSPRNG unavailable: {err}"))?;
    let mut hex = String::with_capacity(64);
    for byte in bytes {
        hex.push_str(&format!("{byte:02x}"));
    }
    Ok(hex)
}

/// RAII child guard ensuring a panic or early exit never leaves an orphan host child.
struct ChildGuard {
    child: Option<Child>,
}

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self { child: Some(child) }
    }

    fn try_wait(&mut self) -> io::Result<Option<std::process::ExitStatus>> {
        match self.child.as_mut() {
            Some(child) => child.try_wait(),
            None => Ok(None),
        }
    }

    #[cfg(unix)]
    fn signal_graceful(&self, interrupt: bool) {
        if let Some(child) = self.child.as_ref() {
            let pid = child.id() as libc::pid_t;
            if pid > 0 {
                let sig = if interrupt {
                    libc::SIGINT
                } else {
                    libc::SIGTERM
                };
                // SAFETY: Sending SIGINT/SIGTERM to our own spawned child PID.
                unsafe {
                    libc::kill(pid, sig);
                }
            }
        }
    }

    #[cfg(not(unix))]
    fn signal_graceful(&self, _interrupt: bool) {}

    fn wait_graceful(&mut self, grace: Duration) -> Result<i32, String> {
        let Some(mut child) = self.child.take() else {
            return Ok(0);
        };
        let deadline = Instant::now() + grace;
        loop {
            match child.try_wait() {
                Ok(Some(status)) => return Ok(status.code().unwrap_or(1)),
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        return Err(
                            "host child exceeded shutdown grace period and was killed".to_string()
                        );
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
                Err(err) => return Err(format!("failed waiting on host child: {err}")),
            }
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn run_demo(contract: &ShellContract) -> Result<i32, String> {
    let palette = contract.resolved_palette()?;
    let msg: ControlMessage = serde_json::from_str(DEMO_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo fixture: {err}"))?;
    let snapshot = LogsSnapshotResponse::from_control_message(&msg)
        .map_err(|err| format!("invalid demo snapshot: {err}"))?;

    let mut state = LogsViewState::new();
    state.apply_snapshot(snapshot);
    state.notice = Some(TransientNotice::sticky(
        "Demo mode (offline fixture; no host attached)",
        false,
    ));

    let mut terminal = ratatui::try_init().map_err(|err| err.to_string())?;
    let _guard = TerminalGuard;
    let mut dirty = true;
    loop {
        if TERMINATE_SIGNAL.load(Ordering::Acquire) != 0 {
            break;
        }
        if RESUME_REDRAW.swap(false, Ordering::AcqRel) {
            let _ = terminal.clear();
            dirty = true;
        }
        let had_notice = state.notice.is_some();
        state.expire_notice_if_needed(Instant::now());
        if had_notice && state.notice.is_none() {
            dirty = true;
        }

        if dirty {
            terminal
                .draw(|frame| render_logs_view(&mut state, contract, &palette, frame))
                .map_err(|e| e.to_string())?;
            dirty = false;
        }

        if let Some(text) = state.take_pending_clipboard() {
            let seq = encode_osc52_clipboard(&text);
            let mut stdout = io::stdout();
            let _ = stdout.write_all(seq.as_bytes());
            let _ = stdout.flush();
        }

        let poll_ready = match event::poll(Duration::from_millis(50)) {
            Ok(ready) => ready,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.to_string()),
        };
        if poll_ready {
            let ev = match event::read() {
                Ok(ev) => ev,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err.to_string()),
            };
            match ev {
                Event::Key(key) => {
                    dirty = true;
                    match state.handle_key_event(key, contract) {
                        LogsUiIntent::Quit => break,
                        LogsUiIntent::SendCommand(cmd) => {
                            state.notice = Some(TransientNotice::info(format!(
                                "Demo mode: command '{}' requires live host",
                                cmd.action
                            )));
                        }
                        LogsUiIntent::SwitchDestination(dest) => {
                            state.notice = Some(TransientNotice::info(format!(
                                "Demo mode: use --demo-shell to switch to '{dest}'"
                            )));
                        }
                        LogsUiIntent::RequestSnapshot { .. } | LogsUiIntent::None => {}
                    }
                }
                Event::Resize(_, _) => {
                    dirty = true;
                }
                _ => {}
            }
        }
    }
    drop(_guard);
    let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
    if term_sig != 0 {
        return Ok(128 + term_sig);
    }
    Ok(0)
}

fn run_live_logs(contract: &ShellContract, host_cmd: &[String]) -> Result<i32, String> {
    if host_cmd.is_empty() {
        return Err("missing host command after --live-logs --".to_string());
    }
    let palette = contract.resolved_palette()?;
    let secret = generate_launch_secret()?;
    let mut broker = ShellControlBroker::bind("logs-shell-host", secret, None)
        .map_err(|e| format!("failed to bind control broker: {e}"))?;

    // Draw the shell's first frame BEFORE spawning/waiting on Python (ADR-385 Rule 2).
    let mut state = LogsViewState::new();
    let mut terminal = ratatui::init();

    let spawn_result = {
        let mut cmd = Command::new(&host_cmd[0]);
        cmd.args(&host_cmd[1..])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        for (k, v) in broker.launch_env().as_env_map() {
            cmd.env(k, v);
        }
        cmd.env("CHATBOOK_SHELL_PID", std::process::id().to_string());
        cmd.env("CHATBOOK_SHELL_START_HIDDEN", "1");
        // Scope `cmd` so its internal env map containing the launch secret drops immediately.
        cmd.spawn()
    };

    let mut child = match spawn_result {
        Ok(c) => ChildGuard::new(c),
        Err(err) => {
            restore_terminal_safely();
            return Err(format!("failed to spawn host '{}': {err}", host_cmd[0]));
        }
    };

    // Wait for authenticated connection while rendering "Connecting..." and accepting q / Ctrl+C.
    let connect_deadline = Instant::now() + HOST_CONNECT_TIMEOUT;
    let mut session = None;
    let mut early_exit_code: Option<i32> = None;
    let mut connect_error: Option<String> = None;
    let mut dirty = true;

    while session.is_none() {
        let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
        if term_sig != 0 {
            early_exit_code = Some(128 + term_sig);
            break;
        }
        if RESUME_REDRAW.swap(false, Ordering::AcqRel) {
            let _ = terminal.clear();
            dirty = true;
        }
        if dirty {
            if let Err(err) =
                terminal.draw(|frame| render_logs_view(&mut state, contract, &palette, frame))
            {
                connect_error = Some(err.to_string());
                break;
            }
            dirty = false;
        }

        if let Ok(Some(status)) = child.try_wait() {
            let code = status.code().unwrap_or(1);
            early_exit_code = Some(if code == 0 { 1 } else { code });
            connect_error = Some(format!("host exited before attaching (exit code {code})"));
            break;
        }

        if Instant::now() >= connect_deadline {
            connect_error = Some("timed out waiting for authenticated host child".to_string());
            break;
        }

        match broker.try_accept_once(Duration::from_secs(2)) {
            Ok(Some(sess)) => {
                session = Some(sess);
                break;
            }
            Ok(None) => {}
            Err(err) => {
                connect_error = Some(format!("control broker error: {err}"));
                break;
            }
        }

        match event::poll(Duration::from_millis(20)) {
            Ok(true) => match event::read() {
                Ok(Event::Key(key))
                    if key.code == KeyCode::Char('q')
                        || (key.code == KeyCode::Char('c')
                            && key.modifiers.contains(KeyModifiers::CONTROL)) =>
                {
                    early_exit_code = Some(0);
                    break;
                }
                Ok(Event::Resize(_, _)) => {
                    dirty = true;
                }
                Ok(_) => {}
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => {
                    connect_error = Some(err.to_string());
                    break;
                }
            },
            Ok(false) => {}
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => {
                connect_error = Some(err.to_string());
                break;
            }
        }
    }

    let Some(session) = session else {
        // Drop the broker first so a still-booting host sees ECONNREFUSED immediately,
        // then signal it gracefully and honor HOST_SHUTDOWN_GRACE (ADR-385 Rules 2 & 3).
        drop(broker);
        restore_terminal_safely();
        let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
        let resolved_code = if term_sig != 0 {
            Some(128 + term_sig)
        } else {
            early_exit_code
        };
        let host_still_running = matches!(child.try_wait(), Ok(None));
        if host_still_running {
            child.signal_graceful(term_sig == 0);
            let _ = child.wait_graceful(HOST_SHUTDOWN_GRACE);
        }
        if let Some(code) = resolved_code {
            if term_sig == 0 {
                if let Some(err) = connect_error {
                    eprintln!("tldw-shell: {err}");
                }
            }
            return Ok(code);
        }
        return Err(connect_error.unwrap_or_else(|| "host failed to attach".to_string()));
    };

    if let Err(err) = session.send_health_check(HOST_RPC_TIMEOUT) {
        restore_terminal_safely();
        let _ = session.send_shutdown(Duration::from_secs(1));
        drop(session);
        let _ = child.wait_graceful(HOST_SHUTDOWN_GRACE);
        let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
        if term_sig != 0 {
            return Ok(128 + term_sig);
        }
        return Err(format!("host health check failed: {err}"));
    }

    match session.request_logs_snapshot(true, HOST_RPC_TIMEOUT) {
        Ok(snap) => {
            state.apply_snapshot(snap);
            dirty = true;
        }
        Err(err) => {
            restore_terminal_safely();
            let _ = session.send_shutdown(Duration::from_secs(1));
            drop(session);
            let _ = child.wait_graceful(HOST_SHUTDOWN_GRACE);
            let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
            if term_sig != 0 {
                return Ok(128 + term_sig);
            }
            return Err(format!("initial logs snapshot failed: {err}"));
        }
    }

    let mut next_reconcile_attempt = Instant::now();
    let ui_result = (|| -> Result<(), String> {
        loop {
            if TERMINATE_SIGNAL.load(Ordering::Acquire) != 0 {
                break;
            }
            if RESUME_REDRAW.swap(false, Ordering::AcqRel) {
                let _ = terminal.clear();
                dirty = true;
            }
            let now = Instant::now();
            let had_notice = state.notice.is_some();
            state.expire_notice_if_needed(now);
            if had_notice && state.notice.is_none() {
                dirty = true;
            }

            if let Some(evt) = session.take_logs_changed() {
                state.note_changed_event(&evt);
            }

            if state.pending_reconcile && now >= next_reconcile_attempt {
                match session.request_logs_snapshot(false, HOST_RPC_TIMEOUT) {
                    Ok(snap) => {
                        state.apply_snapshot(snap);
                        dirty = true;
                    }
                    Err(err) => {
                        next_reconcile_attempt = now + RECONCILE_ERROR_BACKOFF;
                        state.notice = Some(TransientNotice::error(format!(
                            "Failed to refresh logs: {err}"
                        )));
                        dirty = true;
                    }
                }
            }

            if session.is_closed() {
                break;
            }

            if dirty {
                terminal
                    .draw(|frame| render_logs_view(&mut state, contract, &palette, frame))
                    .map_err(|e| e.to_string())?;
                dirty = false;
            }

            if let Some(text) = state.take_pending_clipboard() {
                let seq = encode_osc52_clipboard(&text);
                let mut stdout = io::stdout();
                let _ = stdout.write_all(seq.as_bytes());
                let _ = stdout.flush();
            }

            let poll_ready = match event::poll(Duration::from_millis(50)) {
                Ok(ready) => ready,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err.to_string()),
            };
            if poll_ready {
                let ev = match event::read() {
                    Ok(ev) => ev,
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => return Err(err.to_string()),
                };
                match ev {
                    Event::Key(key) => {
                        dirty = true;
                        match state.handle_key_event(key, contract) {
                            LogsUiIntent::Quit => break,
                            LogsUiIntent::SendCommand(cmd_req) => {
                                match session.send_logs_command(&cmd_req, HOST_RPC_TIMEOUT) {
                                    Ok(resp) => state.apply_command_response(resp),
                                    Err(err) => {
                                        state.notice = Some(TransientNotice::error(format!(
                                            "Command '{}' failed: {err}",
                                            cmd_req.action
                                        )));
                                    }
                                }
                            }
                            LogsUiIntent::RequestSnapshot { reseed } => {
                                match session.request_logs_snapshot(reseed, HOST_RPC_TIMEOUT) {
                                    Ok(snap) => state.apply_snapshot(snap),
                                    Err(err) => {
                                        state.notice = Some(TransientNotice::error(format!(
                                            "Snapshot failed: {err}"
                                        )));
                                    }
                                }
                            }
                            LogsUiIntent::SwitchDestination(dest) => {
                                state.notice = Some(TransientNotice::info(format!(
                                    "Use --live-shell to switch to '{dest}'"
                                )));
                            }
                            LogsUiIntent::None => {}
                        }
                    }
                    Event::Resize(_, _) => {
                        dirty = true;
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    })();
    restore_terminal_safely();

    let _ = session.send_shutdown(Duration::from_secs(2));
    drop(session);
    let exit_code = child.wait_graceful(HOST_SHUTDOWN_GRACE)?;
    let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
    if term_sig != 0 {
        return Ok(128 + term_sig);
    }
    ui_result?;
    Ok(exit_code)
}

fn run_demo_console(contract: &ShellContract) -> Result<i32, String> {
    let palette = contract.resolved_palette()?;
    let msg: ControlMessage = serde_json::from_str(DEMO_CONSOLE_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo console fixture: {err}"))?;
    let snapshot = ConsoleSnapshot::from_control_message(&msg)
        .map_err(|err| format!("invalid demo console snapshot: {err}"))?;

    let mut state = ConsoleViewState::new();
    state.apply_snapshot(snapshot);
    state.notice = Some(TransientNotice::sticky(
        "Demo Console (offline fixture; no host attached)",
        false,
    ));

    let mut terminal = ratatui::try_init().map_err(|err| err.to_string())?;
    let _guard = TerminalGuard;
    let mut dirty = true;
    loop {
        if TERMINATE_SIGNAL.load(Ordering::Acquire) != 0 {
            break;
        }
        if RESUME_REDRAW.swap(false, Ordering::AcqRel) {
            let _ = terminal.clear();
            dirty = true;
        }
        let had_notice = state.notice.is_some();
        state.expire_notice_if_needed(Instant::now());
        if had_notice && state.notice.is_none() {
            dirty = true;
        }

        if dirty {
            terminal
                .draw(|frame| render_console_view(&mut state, contract, &palette, frame))
                .map_err(|e| e.to_string())?;
            dirty = false;
        }

        let poll_ready = match event::poll(Duration::from_millis(50)) {
            Ok(ready) => ready,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.to_string()),
        };
        if poll_ready {
            let ev = match event::read() {
                Ok(ev) => ev,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err.to_string()),
            };
            match ev {
                Event::Key(key) => {
                    dirty = true;
                    match state.handle_key_event(key, contract) {
                        ConsoleUiIntent::Quit => break,
                        ConsoleUiIntent::SubmitCommand { action, .. } => {
                            state.notice = Some(TransientNotice::info(format!(
                                "Demo mode: command '{action}' requires live host"
                            )));
                        }
                        ConsoleUiIntent::SwitchDestination(dest) => {
                            state.notice = Some(TransientNotice::info(format!(
                                "Demo mode: destination '{dest}' requires live host"
                            )));
                        }
                        ConsoleUiIntent::RequestSnapshot(_)
                        | ConsoleUiIntent::RequestReplyTail(_)
                        | ConsoleUiIntent::None => {}
                    }
                }
                Event::Resize(_, _) => {
                    dirty = true;
                }
                _ => {}
            }
        }
    }
    drop(_guard);
    let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
    if term_sig != 0 {
        return Ok(128 + term_sig);
    }
    Ok(0)
}

fn run_live_console(contract: &ShellContract, host_cmd: &[String]) -> Result<i32, String> {
    if host_cmd.is_empty() {
        return Err("missing host command after --live-console --".to_string());
    }
    let palette = contract.resolved_palette()?;
    let secret = generate_launch_secret()?;
    let mut broker = ShellControlBroker::bind("console-shell-host", secret, None)
        .map_err(|e| format!("failed to bind control broker: {e}"))?;

    // Draw the shell's first frame BEFORE spawning/waiting on Python (ADR-385 Rule 2).
    let mut state = ConsoleViewState::new();
    let mut terminal = ratatui::try_init().map_err(|err| err.to_string())?;
    let term_guard = TerminalGuard;
    terminal
        .draw(|frame| render_console_view(&mut state, contract, &palette, frame))
        .map_err(|err| err.to_string())?;

    let spawn_result = {
        let mut cmd = Command::new(&host_cmd[0]);
        cmd.args(&host_cmd[1..])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        for (k, v) in broker.launch_env().as_env_map() {
            cmd.env(k, v);
        }
        cmd.env("CHATBOOK_SHELL_PID", std::process::id().to_string());
        cmd.env("CHATBOOK_SHELL_START_HIDDEN", "1");
        cmd.spawn()
    };

    let mut child = match spawn_result {
        Ok(c) => ChildGuard::new(c),
        Err(err) => {
            drop(term_guard);
            return Err(format!("failed to spawn host '{}': {err}", host_cmd[0]));
        }
    };

    let quit_key = contract
        .keybindings
        .global
        .iter()
        .find(|b| b.action == "quit")
        .map_or("ctrl+q", |b| b.key.as_str());
    let connect_deadline = Instant::now() + HOST_CONNECT_TIMEOUT;
    let mut session = None;
    let mut early_exit_code: Option<i32> = None;
    let mut connect_error: Option<String> = None;
    let mut dirty = false;

    while session.is_none() {
        let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
        if term_sig != 0 {
            early_exit_code = Some(128 + term_sig);
            break;
        }
        if RESUME_REDRAW.swap(false, Ordering::AcqRel) {
            let _ = terminal.clear();
            dirty = true;
        }
        if dirty {
            if let Err(err) =
                terminal.draw(|frame| render_console_view(&mut state, contract, &palette, frame))
            {
                connect_error = Some(err.to_string());
                break;
            }
            dirty = false;
        }
        if let Ok(Some(status)) = child.try_wait() {
            let code = status.code().unwrap_or(1);
            early_exit_code = Some(if code == 0 { 1 } else { code });
            connect_error = Some(format!("host exited before attaching (exit code {code})"));
            break;
        }
        if Instant::now() >= connect_deadline {
            connect_error = Some("timed out waiting for authenticated host child".to_string());
            break;
        }
        match broker.try_accept_once(Duration::from_secs(2)) {
            Ok(Some(sess)) => {
                session = Some(sess);
                break;
            }
            Ok(None) => {}
            Err(err) => {
                connect_error = Some(format!("control broker error: {err}"));
                break;
            }
        }
        match event::poll(Duration::from_millis(20)) {
            Ok(true) => match event::read() {
                Ok(Event::Key(key))
                    if key.code == KeyCode::Char('q')
                        || matches_binding_key(&key, quit_key)
                        || (key.code == KeyCode::Char('c')
                            && key.modifiers.contains(KeyModifiers::CONTROL)) =>
                {
                    early_exit_code = Some(0);
                    break;
                }
                Ok(Event::Resize(_, _)) => dirty = true,
                Ok(_) => {}
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => {
                    connect_error = Some(err.to_string());
                    break;
                }
            },
            Ok(false) => {}
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => {
                connect_error = Some(err.to_string());
                break;
            }
        }
    }

    let Some(session) = session else {
        drop(broker);
        drop(term_guard);
        let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
        let resolved_code = if term_sig != 0 {
            Some(128 + term_sig)
        } else {
            early_exit_code
        };
        if matches!(child.try_wait(), Ok(None)) {
            child.signal_graceful(term_sig == 0);
            let _ = child.wait_graceful(HOST_SHUTDOWN_GRACE);
        }
        if let Some(code) = resolved_code {
            if term_sig == 0 {
                if let Some(err) = connect_error {
                    eprintln!("tldw-shell: {err}");
                }
            }
            return Ok(code);
        }
        return Err(connect_error.unwrap_or_else(|| "host failed to attach".to_string()));
    };

    if let Err(err) = session.send_health_check(HOST_RPC_TIMEOUT) {
        drop(term_guard);
        let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
        if session.send_shutdown(Duration::from_secs(1)).is_err() {
            child.signal_graceful(term_sig == 0);
        }
        drop(session);
        let _ = child.wait_graceful(HOST_SHUTDOWN_GRACE);
        if term_sig != 0 {
            return Ok(128 + term_sig);
        }
        return Err(format!("host health check failed: {err}"));
    }

    let initial_req = ConsoleSnapshotRequest {
        target: None,
        cursor: None,
        limit: Some(50),
        receipt_cursor: None,
    };
    match session.request_console_snapshot(&initial_req, HOST_RPC_TIMEOUT) {
        Ok(snap) => {
            state.apply_snapshot(snap);
            // If discovery found a live chat, immediately hydrate its messages.
            if state.selected_live_target().is_some() {
                match session
                    .request_console_snapshot(&state.build_snapshot_request(50), HOST_RPC_TIMEOUT)
                {
                    Ok(hydrated) => state.apply_snapshot(hydrated),
                    Err(err) => {
                        state.pending_snapshot_refresh = true;
                        state.notice = Some(TransientNotice::error(format!(
                            "Initial chat hydration failed: {err}"
                        )));
                    }
                }
            }
            dirty = true;
        }
        Err(err) => {
            drop(term_guard);
            let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
            if session.send_shutdown(Duration::from_secs(1)).is_err() {
                child.signal_graceful(term_sig == 0);
            }
            drop(session);
            let _ = child.wait_graceful(HOST_SHUTDOWN_GRACE);
            if term_sig != 0 {
                return Ok(128 + term_sig);
            }
            return Err(format!("initial console snapshot failed: {err}"));
        }
    }

    let mut next_reconcile_attempt = Instant::now();
    let ui_result = (|| -> Result<(), String> {
        loop {
            if TERMINATE_SIGNAL.load(Ordering::Acquire) != 0 {
                break;
            }
            if RESUME_REDRAW.swap(false, Ordering::AcqRel) {
                let _ = terminal.clear();
                dirty = true;
            }
            let now = Instant::now();
            let had_notice = state.notice.is_some();
            state.expire_notice_if_needed(now);
            if had_notice && state.notice.is_none() {
                dirty = true;
            }

            if let Some(evt) = session.take_console_changed() {
                state.note_changed_event(&evt);
            }

            if now >= next_reconcile_attempt {
                // Prioritize full snapshot recovery/reset before incremental reply-tail reads.
                if state.pending_snapshot_refresh {
                    let snap_req = state.build_snapshot_request(50);
                    match session.request_console_snapshot(&snap_req, HOST_RPC_TIMEOUT) {
                        Ok(snap) => {
                            state.apply_snapshot(snap);
                            dirty = true;
                        }
                        Err(err) => {
                            next_reconcile_attempt = Instant::now() + RECONCILE_ERROR_BACKOFF;
                            state.notice = Some(TransientNotice::error(format!(
                                "Console snapshot failed: {err}"
                            )));
                            dirty = true;
                        }
                    }
                } else if let Some(tail_req) = state.next_reply_tail_request() {
                    match session.request_console_reply_tail(&tail_req, HOST_RPC_TIMEOUT) {
                        Ok(tail) => {
                            state.apply_reply_tail(tail);
                            dirty = true;
                        }
                        Err(err) => {
                            state.clear_reply_tail_for_snapshot_recovery();
                            next_reconcile_attempt = Instant::now() + RECONCILE_ERROR_BACKOFF;
                            state.notice = Some(TransientNotice::error(format!(
                                "Reply tail refresh failed: {err}"
                            )));
                            dirty = true;
                        }
                    }
                }
            }

            if session.is_closed() {
                break;
            }

            if dirty {
                terminal
                    .draw(|frame| render_console_view(&mut state, contract, &palette, frame))
                    .map_err(|e| e.to_string())?;
                dirty = false;
            }

            // Avoid artificial sleep between Q6 multi-chunk tails or immediate snapshot resets.
            let poll_budget = if (state.pending_snapshot_refresh
                || state.next_reply_tail_request().is_some())
                && Instant::now() >= next_reconcile_attempt
            {
                Duration::ZERO
            } else {
                Duration::from_millis(25)
            };
            let poll_ready = match event::poll(poll_budget) {
                Ok(ready) => ready,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err.to_string()),
            };
            if poll_ready {
                let ev = match event::read() {
                    Ok(ev) => ev,
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => return Err(err.to_string()),
                };
                match ev {
                    Event::Key(key) => {
                        dirty = true;
                        match state.handle_key_event(key, contract) {
                            ConsoleUiIntent::Quit => break,
                            ConsoleUiIntent::RequestSnapshot(snap_req) => {
                                match session.request_console_snapshot(&snap_req, HOST_RPC_TIMEOUT)
                                {
                                    Ok(snap) => state.apply_snapshot(snap),
                                    Err(err) => {
                                        state.notice = Some(TransientNotice::error(format!(
                                            "Snapshot failed: {err}"
                                        )));
                                    }
                                }
                            }
                            ConsoleUiIntent::RequestReplyTail(tail_req) => {
                                match session
                                    .request_console_reply_tail(&tail_req, HOST_RPC_TIMEOUT)
                                {
                                    Ok(tail) => state.apply_reply_tail(tail),
                                    Err(err) => {
                                        state.clear_reply_tail_for_snapshot_recovery();
                                        state.notice = Some(TransientNotice::error(format!(
                                            "Reply tail failed: {err}"
                                        )));
                                    }
                                }
                            }
                            ConsoleUiIntent::SubmitCommand {
                                action,
                                target,
                                payload,
                            } => {
                                let tkt_req = ConsoleViewState::ticket_request_for(
                                    action.clone(),
                                    target,
                                    payload.clone(),
                                );
                                match session.request_console_ticket(&tkt_req, HOST_RPC_TIMEOUT) {
                                    Ok(ticket) => {
                                        let cmd_id = ticket.command_id.clone();
                                        let cmd_req = ConsoleCommandRequest {
                                            ticket: ticket.token,
                                            payload,
                                        };
                                        match session
                                            .send_console_command(&cmd_req, HOST_RPC_TIMEOUT)
                                        {
                                            Ok(receipt) => state.apply_receipt(receipt),
                                            Err(err) if err.code == "request_timeout" => {
                                                // Reconcile durable receipt instead of blindly replaying (ADR-385 Rule 4).
                                                match session.request_console_receipt(
                                                    &cmd_id,
                                                    HOST_RPC_TIMEOUT,
                                                ) {
                                                    Ok(Some(receipt)) => {
                                                        state.apply_receipt(receipt)
                                                    }
                                                    Ok(None) => {
                                                        state.notice = Some(TransientNotice::error(
                                                            format!("Command '{action}' timed out (not recorded)"),
                                                        ));
                                                    }
                                                    Err(rcpt_err) => {
                                                        state.notice = Some(TransientNotice::error(
                                                            format!("Command '{action}' timed out; receipt check failed: {rcpt_err}"),
                                                        ));
                                                    }
                                                }
                                            }
                                            Err(err) => {
                                                state.notice = Some(TransientNotice::error(
                                                    format!("Command '{action}' failed: {err}"),
                                                ));
                                            }
                                        }
                                    }
                                    Err(err) => {
                                        state.notice = Some(TransientNotice::error(format!(
                                            "Ticket for '{action}' failed: {err}"
                                        )));
                                    }
                                }
                            }
                            ConsoleUiIntent::SwitchDestination(dest) => {
                                state.notice = Some(TransientNotice::info(format!(
                                    "Destination '{dest}' handoff lands in Step 4"
                                )));
                            }
                            ConsoleUiIntent::None => {}
                        }
                    }
                    Event::Resize(_, _) => dirty = true,
                    _ => {}
                }
            }
        }
        Ok(())
    })();
    drop(term_guard);

    let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
    if session.send_shutdown(Duration::from_secs(2)).is_err() {
        child.signal_graceful(term_sig == 0);
    }
    drop(session);
    let exit_code = child.wait_graceful(HOST_SHUTDOWN_GRACE)?;
    if term_sig != 0 {
        return Ok(128 + term_sig);
    }
    ui_result?;
    Ok(exit_code)
}

fn run_demo_home(contract: &ShellContract) -> Result<i32, String> {
    let palette = contract.resolved_palette()?;
    let msg: ControlMessage = serde_json::from_str(DEMO_HOME_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo home fixture: {err}"))?;
    let snapshot = HomeSnapshotResponse::from_control_message(&msg)
        .map_err(|err| format!("invalid demo home snapshot: {err}"))?;

    let mut state = HomeViewState::new();
    state.apply_snapshot(snapshot);
    state.notice = Some(TransientNotice::sticky(
        "Demo Home (offline fixture; no host attached)",
        false,
    ));

    let mut terminal = ratatui::try_init().map_err(|err| err.to_string())?;
    let _guard = TerminalGuard;
    let mut dirty = true;
    loop {
        if TERMINATE_SIGNAL.load(Ordering::Acquire) != 0 {
            break;
        }
        if RESUME_REDRAW.swap(false, Ordering::AcqRel) {
            let _ = terminal.clear();
            dirty = true;
        }
        let had_notice = state.notice.is_some();
        state.expire_notice_if_needed(Instant::now());
        if had_notice && state.notice.is_none() {
            dirty = true;
        }

        if dirty {
            terminal
                .draw(|frame| render_home_view(&mut state, contract, &palette, frame))
                .map_err(|e| e.to_string())?;
            dirty = false;
        }

        let poll_ready = match event::poll(Duration::from_millis(50)) {
            Ok(ready) => ready,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.to_string()),
        };
        if poll_ready {
            let ev = match event::read() {
                Ok(ev) => ev,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err.to_string()),
            };
            match ev {
                Event::Key(key) => {
                    if key.kind == KeyEventKind::Release {
                        continue;
                    }
                    dirty = true;
                    match state.handle_key_event(key, contract) {
                        HomeUiIntent::Quit => break,
                        HomeUiIntent::SendCommand(cmd) => {
                            state.notice = Some(TransientNotice::info(format!(
                                "Demo mode: command '{}' requires live host",
                                cmd.action
                            )));
                        }
                        HomeUiIntent::RequestSnapshot { .. } => {
                            state.notice = Some(TransientNotice::info(
                                "Demo mode: refresh requires live host",
                            ));
                        }
                        HomeUiIntent::SwitchDestination(dest) => {
                            state.notice = Some(TransientNotice::info(format!(
                                "Demo mode: use --demo-shell to switch to '{dest}'"
                            )));
                        }
                        HomeUiIntent::None => {}
                    }
                }
                Event::Resize(_, _) => dirty = true,
                _ => {}
            }
        }
    }
    drop(_guard);
    let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
    if term_sig != 0 {
        return Ok(128 + term_sig);
    }
    Ok(0)
}

fn run_demo_acp(contract: &ShellContract) -> Result<i32, String> {
    let palette = contract.resolved_palette()?;
    let msg: ControlMessage = serde_json::from_str(DEMO_ACP_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo acp fixture: {err}"))?;
    let snapshot = AcpSnapshotResponse::from_control_message(&msg)
        .map_err(|err| format!("invalid demo acp snapshot: {err}"))?;

    let mut state = AcpViewState::new();
    state.apply_snapshot(snapshot);
    state.notice = Some(TransientNotice::sticky(
        "Demo ACP mode (offline fixture; no host attached)",
        false,
    ));

    let mut terminal = ratatui::try_init().map_err(|err| err.to_string())?;
    let _guard = TerminalGuard;
    let mut dirty = true;
    loop {
        if TERMINATE_SIGNAL.load(Ordering::Acquire) != 0 {
            break;
        }
        if RESUME_REDRAW.swap(false, Ordering::AcqRel) {
            let _ = terminal.clear();
            dirty = true;
        }
        let had_notice = state.notice.is_some();
        state.expire_notice_if_needed(Instant::now());
        if had_notice && state.notice.is_none() {
            dirty = true;
        }
        if dirty {
            terminal
                .draw(|frame| render_acp_view(&mut state, contract, &palette, frame))
                .map_err(|e| e.to_string())?;
            dirty = false;
        }
        let poll_ready = match event::poll(Duration::from_millis(50)) {
            Ok(ready) => ready,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.to_string()),
        };
        if poll_ready {
            let ev = match event::read() {
                Ok(ev) => ev,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err.to_string()),
            };
            match ev {
                Event::Key(key) => {
                    if key.kind == KeyEventKind::Release {
                        continue;
                    }
                    dirty = true;
                    match state.handle_key_event(key, contract) {
                        AcpUiIntent::Quit => break,
                        AcpUiIntent::SendCommand(cmd) => {
                            state.notice = Some(TransientNotice::info(format!(
                                "Demo mode: command '{}' requires live host",
                                cmd.action
                            )));
                        }
                        AcpUiIntent::RequestSnapshot { .. } => {
                            state.notice = Some(TransientNotice::info(
                                "Demo mode: refresh requires live host",
                            ));
                        }
                        AcpUiIntent::SwitchDestination(dest) => {
                            state.notice = Some(TransientNotice::info(format!(
                                "Demo mode: use --demo-shell to switch to '{dest}'"
                            )));
                        }
                        AcpUiIntent::None => {}
                    }
                }
                Event::Resize(_, _) => dirty = true,
                _ => {}
            }
        }
    }
    drop(_guard);
    let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
    if term_sig != 0 {
        return Ok(128 + term_sig);
    }
    Ok(0)
}

fn run_demo_plugins(contract: &ShellContract) -> Result<i32, String> {
    let palette = contract.resolved_palette()?;
    let msg: ControlMessage = serde_json::from_str(DEMO_PLUGINS_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo plugins fixture: {err}"))?;
    let snapshot = PluginsSnapshotResponse::from_control_message(&msg)
        .map_err(|err| format!("invalid demo plugins snapshot: {err}"))?;

    let mut state = PluginsViewState::new();
    state.apply_snapshot(snapshot);
    state.notice = Some(TransientNotice::sticky(
        "Demo Plugins mode (offline fixture; no host attached)",
        false,
    ));

    let mut terminal = ratatui::try_init().map_err(|err| err.to_string())?;
    let _guard = TerminalGuard;
    let mut dirty = true;
    loop {
        if TERMINATE_SIGNAL.load(Ordering::Acquire) != 0 {
            break;
        }
        if RESUME_REDRAW.swap(false, Ordering::AcqRel) {
            let _ = terminal.clear();
            dirty = true;
        }
        let had_notice = state.notice.is_some();
        state.expire_notice_if_needed(Instant::now());
        if had_notice && state.notice.is_none() {
            dirty = true;
        }
        if dirty {
            terminal
                .draw(|frame| render_plugins_view(&mut state, contract, &palette, frame))
                .map_err(|e| e.to_string())?;
            dirty = false;
        }
        let poll_ready = match event::poll(Duration::from_millis(50)) {
            Ok(ready) => ready,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.to_string()),
        };
        if poll_ready {
            let ev = match event::read() {
                Ok(ev) => ev,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err.to_string()),
            };
            match ev {
                Event::Key(key) => {
                    if key.kind == KeyEventKind::Release {
                        continue;
                    }
                    dirty = true;
                    match state.handle_key_event(key, contract) {
                        PluginsUiIntent::Quit => break,
                        PluginsUiIntent::SendCommand(cmd) => {
                            state.notice = Some(TransientNotice::info(format!(
                                "Demo mode: command '{}' requires live host",
                                cmd.action
                            )));
                        }
                        PluginsUiIntent::RequestSnapshot { .. } => {
                            state.notice = Some(TransientNotice::info(
                                "Demo mode: refresh requires live host",
                            ));
                        }
                        PluginsUiIntent::SwitchDestination(dest) => {
                            state.notice = Some(TransientNotice::info(format!(
                                "Demo mode: use --demo-shell to switch to '{dest}'"
                            )));
                        }
                        PluginsUiIntent::None => {}
                    }
                }
                Event::Resize(_, _) => dirty = true,
                _ => {}
            }
        }
    }
    drop(_guard);
    let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
    if term_sig != 0 {
        return Ok(128 + term_sig);
    }
    Ok(0)
}

fn run_demo_kanban(contract: &ShellContract) -> Result<i32, String> {
    let palette = contract.resolved_palette()?;
    let msg: ControlMessage = serde_json::from_str(DEMO_KANBAN_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo kanban fixture: {err}"))?;
    let snapshot = KanbanSnapshotResponse::from_control_message(&msg)
        .map_err(|err| format!("invalid demo kanban snapshot: {err}"))?;

    let mut state = KanbanViewState::new();
    state.apply_snapshot(snapshot);
    state.notice = Some(TransientNotice::sticky(
        "Demo Kanban mode (offline fixture; no host attached)",
        false,
    ));

    let mut terminal = ratatui::try_init().map_err(|err| err.to_string())?;
    let _guard = TerminalGuard;
    let mut dirty = true;
    loop {
        if TERMINATE_SIGNAL.load(Ordering::Acquire) != 0 {
            break;
        }
        if RESUME_REDRAW.swap(false, Ordering::AcqRel) {
            let _ = terminal.clear();
            dirty = true;
        }
        let had_notice = state.notice.is_some();
        state.expire_notice_if_needed(Instant::now());
        if had_notice && state.notice.is_none() {
            dirty = true;
        }
        if dirty {
            terminal
                .draw(|frame| render_kanban_view(&mut state, contract, &palette, frame))
                .map_err(|e| e.to_string())?;
            dirty = false;
        }
        let poll_ready = match event::poll(Duration::from_millis(50)) {
            Ok(ready) => ready,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.to_string()),
        };
        if poll_ready {
            let ev = match event::read() {
                Ok(ev) => ev,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err.to_string()),
            };
            match ev {
                Event::Key(key) => {
                    if key.kind == KeyEventKind::Release {
                        continue;
                    }
                    dirty = true;
                    match state.handle_key_event(key, contract) {
                        KanbanUiIntent::Quit => break,
                        KanbanUiIntent::SendCommand(cmd) => {
                            state.notice = Some(TransientNotice::info(format!(
                                "Demo mode: command '{}' requires live host",
                                cmd.action
                            )));
                        }
                        KanbanUiIntent::RequestSnapshot { .. } => {
                            state.notice = Some(TransientNotice::info(
                                "Demo mode: refresh requires live host",
                            ));
                        }
                        KanbanUiIntent::SwitchDestination(dest) => {
                            state.notice = Some(TransientNotice::info(format!(
                                "Demo mode: use --demo-shell to switch to '{dest}'"
                            )));
                        }
                        KanbanUiIntent::None => {}
                    }
                }
                Event::Resize(_, _) => dirty = true,
                _ => {}
            }
        }
    }
    drop(_guard);
    let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
    if term_sig != 0 {
        return Ok(128 + term_sig);
    }
    Ok(0)
}

fn run_demo_schedules(contract: &ShellContract) -> Result<i32, String> {
    let palette = contract.resolved_palette()?;
    let msg: ControlMessage = serde_json::from_str(DEMO_SCHEDULES_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo schedules fixture: {err}"))?;
    let snapshot = SchedulesSnapshotResponse::from_control_message(&msg)
        .map_err(|err| format!("invalid demo schedules snapshot: {err}"))?;

    let mut state = SchedulesViewState::new();
    state.apply_snapshot(snapshot);
    state.notice = Some(TransientNotice::sticky(
        "Demo Schedules mode (offline fixture; no host attached)",
        false,
    ));

    let mut terminal = ratatui::try_init().map_err(|err| err.to_string())?;
    let _guard = TerminalGuard;
    let mut dirty = true;
    loop {
        if TERMINATE_SIGNAL.load(Ordering::Acquire) != 0 {
            break;
        }
        if RESUME_REDRAW.swap(false, Ordering::AcqRel) {
            let _ = terminal.clear();
            dirty = true;
        }
        let had_notice = state.notice.is_some();
        state.expire_notice_if_needed(Instant::now());
        if had_notice && state.notice.is_none() {
            dirty = true;
        }
        if dirty {
            terminal
                .draw(|frame| render_schedules_view(&mut state, contract, &palette, frame))
                .map_err(|e| e.to_string())?;
            dirty = false;
        }
        let poll_ready = match event::poll(Duration::from_millis(50)) {
            Ok(ready) => ready,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.to_string()),
        };
        if poll_ready {
            let ev = match event::read() {
                Ok(ev) => ev,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err.to_string()),
            };
            match ev {
                Event::Key(key) => {
                    if key.kind == KeyEventKind::Release {
                        continue;
                    }
                    dirty = true;
                    match state.handle_key_event(key, contract) {
                        SchedulesUiIntent::Quit => break,
                        SchedulesUiIntent::SendCommand(cmd) => {
                            state.notice = Some(TransientNotice::info(format!(
                                "Demo mode: command '{}' requires live host",
                                cmd.action
                            )));
                        }
                        SchedulesUiIntent::RequestSnapshot { .. } => {
                            state.notice = Some(TransientNotice::info(
                                "Demo mode: refresh requires live host",
                            ));
                        }
                        SchedulesUiIntent::SwitchDestination(dest) => {
                            state.notice = Some(TransientNotice::info(format!(
                                "Demo mode: use --demo-shell to switch to '{dest}'"
                            )));
                        }
                        SchedulesUiIntent::None => {}
                    }
                }
                Event::Resize(_, _) => dirty = true,
                _ => {}
            }
        }
    }
    drop(_guard);
    let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
    if term_sig != 0 {
        return Ok(128 + term_sig);
    }
    Ok(0)
}

fn run_demo_workflows(contract: &ShellContract) -> Result<i32, String> {
    let palette = contract.resolved_palette()?;
    let msg: ControlMessage = serde_json::from_str(DEMO_WORKFLOWS_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo workflows fixture: {err}"))?;
    let snapshot = WorkflowsSnapshotResponse::from_control_message(&msg)
        .map_err(|err| format!("invalid demo workflows snapshot: {err}"))?;

    let mut state = WorkflowsViewState::new();
    state.apply_snapshot(snapshot);
    state.notice = Some(TransientNotice::sticky(
        "Demo Workflows mode (offline fixture; no host attached)",
        false,
    ));

    let mut terminal = ratatui::try_init().map_err(|err| err.to_string())?;
    let _guard = TerminalGuard;
    let mut dirty = true;
    loop {
        if TERMINATE_SIGNAL.load(Ordering::Acquire) != 0 {
            break;
        }
        if RESUME_REDRAW.swap(false, Ordering::AcqRel) {
            let _ = terminal.clear();
            dirty = true;
        }
        let had_notice = state.notice.is_some();
        state.expire_notice_if_needed(Instant::now());
        if had_notice && state.notice.is_none() {
            dirty = true;
        }
        if dirty {
            terminal
                .draw(|frame| render_workflows_view(&mut state, contract, &palette, frame))
                .map_err(|e| e.to_string())?;
            dirty = false;
        }
        let poll_ready = match event::poll(Duration::from_millis(50)) {
            Ok(ready) => ready,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.to_string()),
        };
        if poll_ready {
            let ev = match event::read() {
                Ok(ev) => ev,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err.to_string()),
            };
            match ev {
                Event::Key(key) => {
                    if key.kind == KeyEventKind::Release {
                        continue;
                    }
                    dirty = true;
                    match state.handle_key_event(key, contract) {
                        WorkflowsUiIntent::Quit => break,
                        WorkflowsUiIntent::SendCommand(cmd) => {
                            state.notice = Some(TransientNotice::info(format!(
                                "Demo mode: command '{}' requires live host",
                                cmd.action
                            )));
                        }
                        WorkflowsUiIntent::RequestSnapshot { .. } => {
                            state.notice = Some(TransientNotice::info(
                                "Demo mode: refresh requires live host",
                            ));
                        }
                        WorkflowsUiIntent::SwitchDestination(dest) => {
                            state.notice = Some(TransientNotice::info(format!(
                                "Demo mode: use --demo-shell to switch to '{dest}'"
                            )));
                        }
                        WorkflowsUiIntent::None => {}
                    }
                }
                Event::Resize(_, _) => dirty = true,
                _ => {}
            }
        }
    }
    drop(_guard);
    let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
    if term_sig != 0 {
        return Ok(128 + term_sig);
    }
    Ok(0)
}

fn run_demo_calendar(contract: &ShellContract) -> Result<i32, String> {
    let palette = contract.resolved_palette()?;
    let msg: ControlMessage = serde_json::from_str(DEMO_CALENDAR_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo calendar fixture: {err}"))?;
    let snapshot = CalendarSnapshotResponse::from_control_message(&msg)
        .map_err(|err| format!("invalid demo calendar snapshot: {err}"))?;

    let mut state = CalendarViewState::new();
    state.apply_snapshot(snapshot);
    state.notice = Some(TransientNotice::sticky(
        "Demo Calendar mode (offline fixture; no host attached)",
        false,
    ));

    let mut terminal = ratatui::try_init().map_err(|err| err.to_string())?;
    let _guard = TerminalGuard;
    let mut dirty = true;
    loop {
        if TERMINATE_SIGNAL.load(Ordering::Acquire) != 0 {
            break;
        }
        if RESUME_REDRAW.swap(false, Ordering::AcqRel) {
            let _ = terminal.clear();
            dirty = true;
        }
        let had_notice = state.notice.is_some();
        state.expire_notice_if_needed(Instant::now());
        if had_notice && state.notice.is_none() {
            dirty = true;
        }
        if dirty {
            terminal
                .draw(|frame| render_calendar_view(&mut state, contract, &palette, frame))
                .map_err(|e| e.to_string())?;
            dirty = false;
        }
        let poll_ready = match event::poll(Duration::from_millis(50)) {
            Ok(ready) => ready,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.to_string()),
        };
        if poll_ready {
            let ev = match event::read() {
                Ok(ev) => ev,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err.to_string()),
            };
            match ev {
                Event::Key(key) => {
                    if key.kind == KeyEventKind::Release {
                        continue;
                    }
                    dirty = true;
                    match state.handle_key_event(key, contract, Instant::now()) {
                        CalendarUiIntent::Quit => break,
                        CalendarUiIntent::SendCommand(cmd) => {
                            state.notice = Some(TransientNotice::info(format!(
                                "Demo mode: command '{}' requires live host",
                                cmd.action
                            )));
                        }
                        CalendarUiIntent::RequestSnapshot { .. } => {
                            state.notice = Some(TransientNotice::info(
                                "Demo mode: refresh requires live host",
                            ));
                        }
                        CalendarUiIntent::SwitchDestination(dest) => {
                            state.notice = Some(TransientNotice::info(format!(
                                "Demo mode: use --demo-shell to switch to '{dest}'"
                            )));
                        }
                        CalendarUiIntent::None => {}
                    }
                }
                Event::Resize(_, _) => dirty = true,
                _ => {}
            }
        }
    }
    drop(_guard);
    let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
    if term_sig != 0 {
        return Ok(128 + term_sig);
    }
    Ok(0)
}

fn run_demo_watchlists(contract: &ShellContract) -> Result<i32, String> {
    let palette = contract.resolved_palette()?;
    let msg: ControlMessage = serde_json::from_str(DEMO_WATCHLISTS_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo watchlists fixture: {err}"))?;
    let snapshot = WatchlistsSnapshotResponse::from_control_message(&msg)
        .map_err(|err| format!("invalid demo watchlists snapshot: {err}"))?;

    let mut state = WatchlistsViewState::new();
    state.apply_snapshot(snapshot);
    state.notice = Some(TransientNotice::sticky(
        "Demo Watchlists mode (offline fixture; no host attached)",
        false,
    ));

    let mut terminal = ratatui::try_init().map_err(|err| err.to_string())?;
    let _guard = TerminalGuard;
    let mut dirty = true;
    loop {
        if TERMINATE_SIGNAL.load(Ordering::Acquire) != 0 {
            break;
        }
        if RESUME_REDRAW.swap(false, Ordering::AcqRel) {
            let _ = terminal.clear();
            dirty = true;
        }
        let had_notice = state.notice.is_some();
        state.expire_notice_if_needed(Instant::now());
        if had_notice && state.notice.is_none() {
            dirty = true;
        }
        if dirty {
            terminal
                .draw(|frame| render_watchlists_view(&mut state, contract, &palette, frame))
                .map_err(|e| e.to_string())?;
            dirty = false;
        }
        let poll_ready = match event::poll(Duration::from_millis(50)) {
            Ok(ready) => ready,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.to_string()),
        };
        if poll_ready {
            let ev = match event::read() {
                Ok(ev) => ev,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err.to_string()),
            };
            match ev {
                Event::Key(key) => {
                    if key.kind == KeyEventKind::Release {
                        continue;
                    }
                    dirty = true;
                    match state.handle_key_event(key, contract, Instant::now()) {
                        WatchlistsUiIntent::Quit => break,
                        WatchlistsUiIntent::SendCommand(cmd) => {
                            state.notice = Some(TransientNotice::info(format!(
                                "Demo mode: command '{}' requires live host",
                                cmd.action
                            )));
                        }
                        WatchlistsUiIntent::RequestSnapshot { .. } => {
                            state.notice = Some(TransientNotice::info(
                                "Demo mode: refresh requires live host",
                            ));
                        }
                        WatchlistsUiIntent::SwitchDestination(dest) => {
                            state.notice = Some(TransientNotice::info(format!(
                                "Demo mode: use --demo-shell to switch to '{dest}'"
                            )));
                        }
                        WatchlistsUiIntent::None => {}
                    }
                }
                Event::Resize(_, _) => dirty = true,
                _ => {}
            }
        }
    }
    drop(_guard);
    let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
    if term_sig != 0 {
        return Ok(128 + term_sig);
    }
    Ok(0)
}

fn run_demo_writing(contract: &ShellContract) -> Result<i32, String> {
    let palette = contract.resolved_palette()?;
    let msg: ControlMessage = serde_json::from_str(DEMO_WRITING_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo writing fixture: {err}"))?;
    let snapshot = WritingSnapshotResponse::from_control_message(&msg)
        .map_err(|err| format!("invalid demo writing snapshot: {err}"))?;

    let mut state = WritingViewState::new();
    state.apply_snapshot(snapshot);
    state.notice = Some(TransientNotice::sticky(
        "Demo Writing mode (offline fixture; no host attached)",
        false,
    ));

    let mut terminal = ratatui::try_init().map_err(|err| err.to_string())?;
    let _guard = TerminalGuard;
    let mut dirty = true;
    loop {
        if TERMINATE_SIGNAL.load(Ordering::Acquire) != 0 {
            break;
        }
        if RESUME_REDRAW.swap(false, Ordering::AcqRel) {
            let _ = terminal.clear();
            dirty = true;
        }
        let had_notice = state.notice.is_some();
        state.expire_notice_if_needed(Instant::now());
        if had_notice && state.notice.is_none() {
            dirty = true;
        }
        if dirty {
            terminal
                .draw(|frame| render_writing_view(&mut state, contract, &palette, frame))
                .map_err(|e| e.to_string())?;
            dirty = false;
        }
        let poll_ready = match event::poll(Duration::from_millis(50)) {
            Ok(ready) => ready,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.to_string()),
        };
        if poll_ready {
            let ev = match event::read() {
                Ok(ev) => ev,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err.to_string()),
            };
            match ev {
                Event::Key(key) => {
                    if key.kind == KeyEventKind::Release {
                        continue;
                    }
                    dirty = true;
                    match state.handle_key_event(key, contract, Instant::now()) {
                        WritingUiIntent::Quit => break,
                        WritingUiIntent::SendCommand(cmd) => {
                            state.notice = Some(TransientNotice::info(format!(
                                "Demo mode: command '{}' requires live host",
                                cmd.action
                            )));
                        }
                        WritingUiIntent::RequestSnapshot { .. } => {
                            state.notice = Some(TransientNotice::info(
                                "Demo mode: refresh requires live host",
                            ));
                        }
                        WritingUiIntent::SwitchDestination(dest) => {
                            state.notice = Some(TransientNotice::info(format!(
                                "Demo mode: use --demo-shell to switch to '{dest}'"
                            )));
                        }
                        WritingUiIntent::None => {}
                    }
                }
                Event::Resize(_, _) => dirty = true,
                _ => {}
            }
        }
    }
    drop(_guard);
    let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
    if term_sig != 0 {
        return Ok(128 + term_sig);
    }
    Ok(0)
}

fn run_demo_shell(contract: &ShellContract, start: NativeDestination) -> Result<i32, String> {
    let palette = contract.resolved_palette()?;
    let logs_msg: ControlMessage = serde_json::from_str(DEMO_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo logs fixture: {err}"))?;
    let logs_snap = LogsSnapshotResponse::from_control_message(&logs_msg)
        .map_err(|err| format!("invalid demo logs snapshot: {err}"))?;
    let console_msg: ControlMessage = serde_json::from_str(DEMO_CONSOLE_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo console fixture: {err}"))?;
    let console_snap = ConsoleSnapshot::from_control_message(&console_msg)
        .map_err(|err| format!("invalid demo console snapshot: {err}"))?;
    let home_msg: ControlMessage = serde_json::from_str(DEMO_HOME_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo home fixture: {err}"))?;
    let home_snap = HomeSnapshotResponse::from_control_message(&home_msg)
        .map_err(|err| format!("invalid demo home snapshot: {err}"))?;
    let acp_msg: ControlMessage = serde_json::from_str(DEMO_ACP_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo acp fixture: {err}"))?;
    let acp_snap = AcpSnapshotResponse::from_control_message(&acp_msg)
        .map_err(|err| format!("invalid demo acp snapshot: {err}"))?;
    let plugins_msg: ControlMessage = serde_json::from_str(DEMO_PLUGINS_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo plugins fixture: {err}"))?;
    let plugins_snap = PluginsSnapshotResponse::from_control_message(&plugins_msg)
        .map_err(|err| format!("invalid demo plugins snapshot: {err}"))?;
    let kanban_msg: ControlMessage = serde_json::from_str(DEMO_KANBAN_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo kanban fixture: {err}"))?;
    let kanban_snap = KanbanSnapshotResponse::from_control_message(&kanban_msg)
        .map_err(|err| format!("invalid demo kanban snapshot: {err}"))?;
    let schedules_msg: ControlMessage = serde_json::from_str(DEMO_SCHEDULES_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo schedules fixture: {err}"))?;
    let schedules_snap = SchedulesSnapshotResponse::from_control_message(&schedules_msg)
        .map_err(|err| format!("invalid demo schedules snapshot: {err}"))?;
    let workflows_msg: ControlMessage = serde_json::from_str(DEMO_WORKFLOWS_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo workflows fixture: {err}"))?;
    let workflows_snap = WorkflowsSnapshotResponse::from_control_message(&workflows_msg)
        .map_err(|err| format!("invalid demo workflows snapshot: {err}"))?;
    let calendar_msg: ControlMessage = serde_json::from_str(DEMO_CALENDAR_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo calendar fixture: {err}"))?;
    let calendar_snap = CalendarSnapshotResponse::from_control_message(&calendar_msg)
        .map_err(|err| format!("invalid demo calendar snapshot: {err}"))?;
    let watchlists_msg: ControlMessage = serde_json::from_str(DEMO_WATCHLISTS_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo watchlists fixture: {err}"))?;
    let watchlists_snap = WatchlistsSnapshotResponse::from_control_message(&watchlists_msg)
        .map_err(|err| format!("invalid demo watchlists snapshot: {err}"))?;
    let writing_msg: ControlMessage = serde_json::from_str(DEMO_WRITING_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo writing fixture: {err}"))?;
    let writing_snap = WritingSnapshotResponse::from_control_message(&writing_msg)
        .map_err(|err| format!("invalid demo writing snapshot: {err}"))?;

    let mut state = ShellAppState::new(start);
    state.apply_home_snapshot(home_snap);
    state.apply_logs_snapshot(logs_snap);
    state.apply_console_snapshot(console_snap);
    state.apply_acp_snapshot(acp_snap);
    state.apply_plugins_snapshot(plugins_snap);
    state.apply_kanban_snapshot(kanban_snap);
    state.apply_schedules_snapshot(schedules_snap);
    state.apply_workflows_snapshot(workflows_snap);
    state.apply_calendar_snapshot(calendar_snap);
    state.apply_watchlists_snapshot(watchlists_snap);
    state.apply_writing_snapshot(writing_snap);
    state.set_active_info(
        "Demo Shell (Ctrl+1 Home / Ctrl+2 Console / F3 Logs / Ctrl+5 Watchlists / Ctrl+7 Schedules / Ctrl+8 Workflows / F8 Plugins / F9 Kanban / F10 Writing / F11 Calendar / Ctrl+0 ACP; offline)",
    );

    let mut terminal = ratatui::try_init().map_err(|err| err.to_string())?;
    let _guard = TerminalGuard;
    let mut dirty = true;
    loop {
        if TERMINATE_SIGNAL.load(Ordering::Acquire) != 0 {
            break;
        }
        if RESUME_REDRAW.swap(false, Ordering::AcqRel) {
            let _ = terminal.clear();
            dirty = true;
        }
        if state.expire_notices_if_needed(Instant::now()) {
            dirty = true;
        }
        if dirty {
            terminal
                .draw(|frame| render_shell_app(&mut state, contract, &palette, frame))
                .map_err(|e| e.to_string())?;
            dirty = false;
        }
        let poll_ready = match event::poll(Duration::from_millis(50)) {
            Ok(ready) => ready,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.to_string()),
        };
        if poll_ready {
            let ev = match event::read() {
                Ok(ev) => ev,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err.to_string()),
            };
            match ev {
                Event::Key(key) => {
                    if key.kind == KeyEventKind::Release {
                        continue;
                    }
                    dirty = true;
                    match state.handle_key_event(key, contract) {
                        ShellUiIntent::Quit => break,
                        ShellUiIntent::HomeCommand(cmd) => {
                            state.set_active_info(format!(
                                "Demo mode: Home command '{}' requires live host",
                                cmd.action
                            ));
                        }
                        ShellUiIntent::HomeSnapshot { refresh: true } => {
                            state.set_active_info("Demo mode: Home refresh requires live host");
                        }
                        ShellUiIntent::ConsoleCommand { action, .. } => {
                            state.set_active_info(format!(
                                "Demo mode: Console command '{action}' requires live host"
                            ));
                        }
                        ShellUiIntent::LogsCommand(cmd) => {
                            state.set_active_info(format!(
                                "Demo mode: Logs command '{}' requires live host",
                                cmd.action
                            ));
                        }
                        ShellUiIntent::AcpCommand(cmd) => {
                            state.set_active_info(format!(
                                "Demo mode: ACP command '{}' requires live host",
                                cmd.action
                            ));
                        }
                        ShellUiIntent::AcpSnapshot { refresh: true } => {
                            state.set_active_info("Demo mode: ACP refresh requires live host");
                        }
                        ShellUiIntent::PluginsCommand(cmd) => {
                            state.set_active_info(format!(
                                "Demo mode: Plugins command '{}' requires live host",
                                cmd.action
                            ));
                        }
                        ShellUiIntent::PluginsSnapshot { refresh: true } => {
                            state.set_active_info("Demo mode: Plugins refresh requires live host");
                        }
                        ShellUiIntent::KanbanCommand(cmd) => {
                            state.set_active_info(format!(
                                "Demo mode: Kanban command '{}' requires live host",
                                cmd.action
                            ));
                        }
                        ShellUiIntent::KanbanSnapshot { refresh: true } => {
                            state.set_active_info("Demo mode: Kanban refresh requires live host");
                        }
                        ShellUiIntent::SchedulesCommand(cmd) => {
                            state.set_active_info(format!(
                                "Demo mode: Schedules command '{}' requires live host",
                                cmd.action
                            ));
                        }
                        ShellUiIntent::SchedulesSnapshot { refresh: true } => {
                            state
                                .set_active_info("Demo mode: Schedules refresh requires live host");
                        }
                        ShellUiIntent::WorkflowsCommand(cmd) => {
                            state.set_active_info(format!(
                                "Demo mode: Workflows command '{}' requires live host",
                                cmd.action
                            ));
                        }
                        ShellUiIntent::WorkflowsSnapshot { refresh: true } => {
                            state
                                .set_active_info("Demo mode: Workflows refresh requires live host");
                        }
                        ShellUiIntent::CalendarCommand(cmd) => {
                            state.set_active_info(format!(
                                "Demo mode: Calendar command '{}' requires live host",
                                cmd.action
                            ));
                        }
                        ShellUiIntent::CalendarSnapshot { refresh: true } => {
                            state.set_active_info("Demo mode: Calendar refresh requires live host");
                        }
                        ShellUiIntent::WatchlistsCommand(cmd) => {
                            state.set_active_info(format!(
                                "Demo mode: Watchlists command '{}' requires live host",
                                cmd.action
                            ));
                        }
                        ShellUiIntent::WatchlistsSnapshot { refresh: true } => {
                            state.set_active_info(
                                "Demo mode: Watchlists refresh requires live host",
                            );
                        }
                        ShellUiIntent::WritingCommand(cmd) => {
                            state.set_active_info(format!(
                                "Demo mode: Writing command '{}' requires live host",
                                cmd.action
                            ));
                        }
                        ShellUiIntent::WritingSnapshot { refresh: true } => {
                            state.set_active_info("Demo mode: Writing refresh requires live host");
                        }
                        ShellUiIntent::HomeSnapshot { refresh: false }
                        | ShellUiIntent::AcpSnapshot { refresh: false }
                        | ShellUiIntent::PluginsSnapshot { refresh: false }
                        | ShellUiIntent::KanbanSnapshot { refresh: false }
                        | ShellUiIntent::SchedulesSnapshot { refresh: false }
                        | ShellUiIntent::WorkflowsSnapshot { refresh: false }
                        | ShellUiIntent::CalendarSnapshot { refresh: false }
                        | ShellUiIntent::WatchlistsSnapshot { refresh: false }
                        | ShellUiIntent::WritingSnapshot { refresh: false }
                        | ShellUiIntent::ConsoleSnapshot(_)
                        | ShellUiIntent::ConsoleReplyTail(_)
                        | ShellUiIntent::LogsSnapshot { .. }
                        | ShellUiIntent::UnmigratedDestination(_)
                        | ShellUiIntent::None => {}
                    }
                }
                Event::Resize(_, _) => dirty = true,
                _ => {}
            }
        }
    }
    drop(_guard);
    let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
    if term_sig != 0 {
        return Ok(128 + term_sig);
    }
    Ok(0)
}

enum ShellLoopAction {
    Continue,
    Quit,
    Handoff(String),
}

struct ReconcileSchedule {
    home: Instant,
    console: Instant,
    logs: Instant,
    acp: Instant,
    plugins: Instant,
    kanban: Instant,
    schedules: Instant,
    workflows: Instant,
    calendar: Instant,
    watchlists: Instant,
    writing: Instant,
}

impl ReconcileSchedule {
    fn now() -> Self {
        let now = Instant::now();
        Self {
            home: now,
            console: now,
            logs: now,
            acp: now,
            plugins: now,
            kanban: now,
            schedules: now,
            workflows: now,
            calendar: now,
            watchlists: now,
            writing: now,
        }
    }
}

fn execute_shell_intent(
    intent: ShellUiIntent,
    state: &mut ShellAppState,
    contract: &ShellContract,
    session: &tldw_shell::transport::ShellControlSession,
    schedule: &mut ReconcileSchedule,
) -> ShellLoopAction {
    match intent {
        ShellUiIntent::Quit => return ShellLoopAction::Quit,
        ShellUiIntent::UnmigratedDestination(dest_id) => {
            return ShellLoopAction::Handoff(dest_id);
        }
        ShellUiIntent::HomeSnapshot { refresh } => {
            match session.request_home_snapshot(refresh, HOST_RPC_TIMEOUT) {
                Ok(snap) => {
                    state.apply_home_snapshot_with_refresh(snap, refresh);
                    if state.home.pending_reconcile {
                        schedule.home = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    }
                }
                Err(err) => {
                    schedule.home = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    state.set_active_error(format!("Home snapshot failed: {err}"));
                }
            }
        }
        ShellUiIntent::HomeCommand(cmd_req) => {
            match session.send_home_command(&cmd_req, HOST_RPC_TIMEOUT) {
                Ok(resp) => {
                    let follow_up = state.apply_home_command_response(resp, contract);
                    if follow_up != ShellUiIntent::None
                        && !matches!(follow_up, ShellUiIntent::HomeCommand(_))
                    {
                        return execute_shell_intent(follow_up, state, contract, session, schedule);
                    }
                }
                Err(err) => state
                    .set_active_error(format!("Home command '{}' failed: {err}", cmd_req.action)),
            }
        }
        ShellUiIntent::ConsoleSnapshot(snap_req) => {
            let prev_seq = state.console.snapshot.as_ref().map_or(0, |s| s.sequence);
            match session.request_console_snapshot(&snap_req, HOST_RPC_TIMEOUT) {
                Ok(snap) => {
                    let new_seq = snap.sequence;
                    state.apply_console_snapshot(snap);
                    if state.console.pending_snapshot_refresh
                        && snap_req.target.is_some()
                        && new_seq <= prev_seq
                    {
                        schedule.console = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    }
                }
                Err(err) => {
                    if state.console_needs_hydration {
                        state.console.pending_snapshot_refresh = true;
                    }
                    schedule.console = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    state.set_active_error(format!("Console snapshot failed: {err}"));
                }
            }
        }
        ShellUiIntent::ConsoleReplyTail(tail_req) => {
            match session.request_console_reply_tail(&tail_req, HOST_RPC_TIMEOUT) {
                Ok(tail) => state.apply_console_reply_tail(tail),
                Err(err) => {
                    state.console.clear_reply_tail_for_snapshot_recovery();
                    schedule.console = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    state.set_active_error(format!("Reply tail failed: {err}"));
                }
            }
        }
        ShellUiIntent::ConsoleCommand {
            action,
            target,
            payload,
        } => {
            let tkt_req =
                ConsoleViewState::ticket_request_for(action.clone(), target, payload.clone());
            match session.request_console_ticket(&tkt_req, HOST_RPC_TIMEOUT) {
                Ok(ticket) => {
                    let cmd_id = ticket.command_id.clone();
                    let cmd_req = ConsoleCommandRequest {
                        ticket: ticket.token,
                        payload,
                    };
                    match session.send_console_command(&cmd_req, HOST_RPC_TIMEOUT) {
                        Ok(receipt) => state.apply_console_receipt(receipt),
                        Err(err) if err.code == "request_timeout" => {
                            match session.request_console_receipt(&cmd_id, HOST_RPC_TIMEOUT) {
                                Ok(Some(receipt)) => state.apply_console_receipt(receipt),
                                Ok(None) => state.set_active_error(format!(
                                    "Command '{action}' timed out (not recorded)"
                                )),
                                Err(rcpt_err) => state.set_active_error(format!(
                                    "Command '{action}' timed out; receipt check failed: {rcpt_err}"
                                )),
                            }
                        }
                        Err(err) => {
                            state.set_active_error(format!("Command '{action}' failed: {err}"))
                        }
                    }
                }
                Err(err) => state.set_active_error(format!("Ticket for '{action}' failed: {err}")),
            }
        }
        ShellUiIntent::LogsSnapshot { reseed } => {
            let prev_rev = state.logs.snapshot.as_ref().map_or(0, |s| s.revision);
            match session.request_logs_snapshot(reseed, HOST_RPC_TIMEOUT) {
                Ok(snap) => {
                    let new_rev = snap.revision;
                    state.apply_logs_snapshot(snap);
                    if state.logs.pending_reconcile && new_rev <= prev_rev {
                        schedule.logs = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    }
                }
                Err(err) => {
                    schedule.logs = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    state.set_active_error(format!("Logs snapshot failed: {err}"));
                }
            }
        }
        ShellUiIntent::LogsCommand(cmd_req) => {
            match session.send_logs_command(&cmd_req, HOST_RPC_TIMEOUT) {
                Ok(resp) => state.apply_logs_command_response(resp),
                Err(err) => state
                    .set_active_error(format!("Logs command '{}' failed: {err}", cmd_req.action)),
            }
        }
        ShellUiIntent::AcpSnapshot { refresh } => {
            match session.request_acp_snapshot(refresh, HOST_RPC_TIMEOUT) {
                Ok(snap) => {
                    state.apply_acp_snapshot_with_refresh(snap, refresh);
                    if state.acp.pending_reconcile {
                        schedule.acp = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    }
                }
                Err(err) => {
                    schedule.acp = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    state.set_active_error(format!("ACP snapshot failed: {err}"));
                }
            }
        }
        ShellUiIntent::AcpCommand(cmd_req) => {
            match session.send_acp_command(&cmd_req, HOST_RPC_TIMEOUT) {
                Ok(resp) => {
                    let follow_up = state.apply_acp_command_response(resp, contract);
                    if follow_up != ShellUiIntent::None
                        && !matches!(follow_up, ShellUiIntent::AcpCommand(_))
                    {
                        return execute_shell_intent(follow_up, state, contract, session, schedule);
                    }
                }
                Err(err) => state
                    .set_active_error(format!("ACP command '{}' failed: {err}", cmd_req.action)),
            }
        }
        ShellUiIntent::PluginsSnapshot { refresh } => {
            match session.request_plugins_snapshot(refresh, HOST_RPC_TIMEOUT) {
                Ok(snap) => {
                    state.apply_plugins_snapshot_with_refresh(snap, refresh);
                    if state.plugins.pending_reconcile {
                        schedule.plugins = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    }
                }
                Err(err) => {
                    schedule.plugins = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    state.set_active_error(format!("Plugins snapshot failed: {err}"));
                }
            }
        }
        ShellUiIntent::PluginsCommand(cmd_req) => {
            match session.send_plugins_command(&cmd_req, HOST_RPC_TIMEOUT) {
                Ok(resp) => state.apply_plugins_command_response(resp),
                Err(err) => state.set_active_error(format!(
                    "Plugins command '{}' failed: {err}",
                    cmd_req.action
                )),
            }
        }
        ShellUiIntent::KanbanSnapshot { refresh } => {
            match session.request_kanban_snapshot(refresh, HOST_RPC_TIMEOUT) {
                Ok(snap) => {
                    state.apply_kanban_snapshot_with_refresh(snap, refresh);
                    if state.kanban.pending_reconcile {
                        schedule.kanban = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    }
                }
                Err(err) => {
                    schedule.kanban = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    state.set_active_error(format!("Kanban snapshot failed: {err}"));
                }
            }
        }
        ShellUiIntent::KanbanCommand(cmd_req) => {
            match session.send_kanban_command(&cmd_req, HOST_RPC_TIMEOUT) {
                Ok(resp) => state.apply_kanban_command_response(resp),
                Err(err) => state
                    .set_active_error(format!("Kanban command '{}' failed: {err}", cmd_req.action)),
            }
        }
        ShellUiIntent::SchedulesSnapshot { refresh } => {
            match session.request_schedules_snapshot(refresh, HOST_RPC_TIMEOUT) {
                Ok(snap) => {
                    state.apply_schedules_snapshot_with_refresh(snap, refresh);
                    if state.schedules.pending_reconcile {
                        schedule.schedules = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    }
                }
                Err(err) => {
                    schedule.schedules = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    state.set_active_error(format!("Schedules snapshot failed: {err}"));
                }
            }
        }
        ShellUiIntent::SchedulesCommand(cmd_req) => {
            match session.send_schedules_command(&cmd_req, HOST_RPC_TIMEOUT) {
                Ok(resp) => state.apply_schedules_command_response(resp),
                Err(err) => state.set_active_error(format!(
                    "Schedules command '{}' failed: {err}",
                    cmd_req.action
                )),
            }
        }
        ShellUiIntent::WorkflowsSnapshot { refresh } => {
            match session.request_workflows_snapshot(refresh, HOST_RPC_TIMEOUT) {
                Ok(snap) => {
                    state.apply_workflows_snapshot_with_refresh(snap, refresh);
                    if state.workflows.pending_reconcile {
                        schedule.workflows = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    }
                }
                Err(err) => {
                    schedule.workflows = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    state.set_active_error(format!("Workflows snapshot failed: {err}"));
                }
            }
        }
        ShellUiIntent::WorkflowsCommand(cmd_req) => {
            match session.send_workflows_command(&cmd_req, HOST_RPC_TIMEOUT) {
                Ok(resp) => state.apply_workflows_command_response(resp),
                Err(err) => state.set_active_error(format!(
                    "Workflows command '{}' failed: {err}",
                    cmd_req.action
                )),
            }
        }
        ShellUiIntent::CalendarSnapshot { refresh } => {
            match session.request_calendar_snapshot(refresh, HOST_RPC_TIMEOUT) {
                Ok(snap) => {
                    state.apply_calendar_snapshot_with_refresh(snap, refresh);
                    if state.calendar.pending_reconcile {
                        schedule.calendar = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    }
                }
                Err(err) => {
                    schedule.calendar = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    state.set_active_error(format!("Calendar snapshot failed: {err}"));
                }
            }
        }
        ShellUiIntent::CalendarCommand(cmd_req) => {
            match session.send_calendar_command(&cmd_req, HOST_RPC_TIMEOUT) {
                Ok(resp) => {
                    let follow_up = state.apply_calendar_command_response(resp, contract);
                    if follow_up != ShellUiIntent::None
                        && !matches!(follow_up, ShellUiIntent::CalendarCommand(_))
                    {
                        return execute_shell_intent(follow_up, state, contract, session, schedule);
                    }
                }
                Err(err) => state.set_active_error(format!(
                    "Calendar command '{}' failed: {err}",
                    cmd_req.action
                )),
            }
        }
        ShellUiIntent::WatchlistsSnapshot { refresh } => {
            match session.request_watchlists_snapshot(refresh, HOST_RPC_TIMEOUT) {
                Ok(snap) => {
                    state.apply_watchlists_snapshot_with_refresh(snap, refresh);
                    if state.watchlists.pending_reconcile {
                        schedule.watchlists = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    }
                }
                Err(err) => {
                    schedule.watchlists = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    state.set_active_error(format!("Watchlists snapshot failed: {err}"));
                }
            }
        }
        ShellUiIntent::WatchlistsCommand(cmd_req) => {
            match session.send_watchlists_command(&cmd_req, HOST_RPC_TIMEOUT) {
                Ok(resp) => state.apply_watchlists_command_response(resp),
                Err(err) => state.set_active_error(format!(
                    "Watchlists command '{}' failed: {err}",
                    cmd_req.action
                )),
            }
        }
        ShellUiIntent::WritingSnapshot { refresh } => {
            match session.request_writing_snapshot(refresh, HOST_RPC_TIMEOUT) {
                Ok(snap) => {
                    state.apply_writing_snapshot_with_refresh(snap, refresh);
                    if state.writing.pending_reconcile {
                        schedule.writing = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    }
                }
                Err(err) => {
                    schedule.writing = Instant::now() + RECONCILE_ERROR_BACKOFF;
                    state.set_active_error(format!("Writing snapshot failed: {err}"));
                }
            }
        }
        ShellUiIntent::WritingCommand(cmd_req) => {
            match session.send_writing_command(&cmd_req, HOST_RPC_TIMEOUT) {
                Ok(resp) => state.apply_writing_command_response(resp),
                Err(err) => state.set_active_error(format!(
                    "Writing command '{}' failed: {err}",
                    cmd_req.action
                )),
            }
        }
        ShellUiIntent::None => {}
    }
    ShellLoopAction::Continue
}

fn run_live_shell(
    contract: &ShellContract,
    start: NativeDestination,
    host_cmd: &[String],
) -> Result<i32, String> {
    if host_cmd.is_empty() {
        return Err("missing host command after --live-shell --".to_string());
    }
    let palette = contract.resolved_palette()?;
    let secret = generate_launch_secret()?;
    let mut broker = ShellControlBroker::bind("unified-shell-host", secret, None)
        .map_err(|e| format!("failed to bind control broker: {e}"))?;

    // Draw the shell's first frame BEFORE spawning/waiting on Python (ADR-385 Rule 2).
    let mut state = ShellAppState::new(start);
    let mut terminal = ratatui::try_init().map_err(|err| err.to_string())?;
    let term_guard = TerminalGuard;
    terminal
        .draw(|frame| render_shell_app(&mut state, contract, &palette, frame))
        .map_err(|err| err.to_string())?;

    let spawn_result = {
        let mut cmd = Command::new(&host_cmd[0]);
        cmd.args(&host_cmd[1..])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        for (k, v) in broker.launch_env().as_env_map() {
            cmd.env(k, v);
        }
        cmd.env("CHATBOOK_SHELL_PID", std::process::id().to_string());
        cmd.env("CHATBOOK_SHELL_START_HIDDEN", "1");
        cmd.env(
            "CHATBOOK_SHELL_FLIPPED_ROUTES",
            "home,acp,plugins,kanban,schedules,workflows,calendar,watchlists_collections,writing,chat,logs",
        );
        cmd.spawn()
    };

    let mut child = match spawn_result {
        Ok(c) => ChildGuard::new(c),
        Err(err) => {
            drop(term_guard);
            return Err(format!("failed to spawn host '{}': {err}", host_cmd[0]));
        }
    };

    let quit_key = contract
        .keybindings
        .global
        .iter()
        .find(|b| b.action == "quit")
        .map_or("ctrl+q", |b| b.key.as_str());
    let connect_deadline = Instant::now() + HOST_CONNECT_TIMEOUT;
    let mut session = None;
    let mut early_exit_code: Option<i32> = None;
    let mut connect_error: Option<String> = None;
    let mut dirty = false;

    while session.is_none() {
        let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
        if term_sig != 0 {
            early_exit_code = Some(128 + term_sig);
            break;
        }
        if RESUME_REDRAW.swap(false, Ordering::AcqRel) {
            let _ = terminal.clear();
            dirty = true;
        }
        if dirty {
            if let Err(err) =
                terminal.draw(|frame| render_shell_app(&mut state, contract, &palette, frame))
            {
                connect_error = Some(err.to_string());
                break;
            }
            dirty = false;
        }
        if let Ok(Some(status)) = child.try_wait() {
            let code = status.code().unwrap_or(1);
            early_exit_code = Some(if code == 0 { 1 } else { code });
            connect_error = Some(format!("host exited before attaching (exit code {code})"));
            break;
        }
        if Instant::now() >= connect_deadline {
            connect_error = Some("timed out waiting for authenticated host child".to_string());
            break;
        }
        match broker.try_accept_once(Duration::from_secs(2)) {
            Ok(Some(sess)) => {
                session = Some(sess);
                break;
            }
            Ok(None) => {}
            Err(err) => {
                connect_error = Some(format!("control broker error: {err}"));
                break;
            }
        }
        match event::poll(Duration::from_millis(20)) {
            Ok(true) => match event::read() {
                Ok(Event::Key(key))
                    if key.kind != KeyEventKind::Release
                        && (key.code == KeyCode::Char('q')
                            || matches_binding_key(&key, quit_key)
                            || (key.code == KeyCode::Char('c')
                                && key.modifiers.contains(KeyModifiers::CONTROL))) =>
                {
                    early_exit_code = Some(0);
                    break;
                }
                Ok(Event::Resize(_, _)) => dirty = true,
                Ok(_) => {}
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => {
                    connect_error = Some(err.to_string());
                    break;
                }
            },
            Ok(false) => {}
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => {
                connect_error = Some(err.to_string());
                break;
            }
        }
    }

    let Some(session) = session else {
        drop(broker);
        drop(term_guard);
        let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
        if matches!(child.try_wait(), Ok(None)) {
            child.signal_graceful(term_sig == 0);
            let _ = child.wait_graceful(HOST_SHUTDOWN_GRACE);
        }
        let final_term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
        let resolved_code = if final_term_sig != 0 {
            Some(128 + final_term_sig)
        } else {
            early_exit_code
        };
        if let Some(code) = resolved_code {
            if final_term_sig == 0 {
                if let Some(err) = connect_error {
                    eprintln!("tldw-shell: {err}");
                }
            }
            return Ok(code);
        }
        return Err(connect_error.unwrap_or_else(|| "host failed to attach".to_string()));
    };
    drop(broker);

    let health = match session.send_health_check_detail(HOST_RPC_TIMEOUT) {
        Ok(h) => h,
        Err(err) => {
            drop(term_guard);
            let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
            if session.send_shutdown(Duration::from_secs(1)).is_err() {
                child.signal_graceful(term_sig == 0);
            }
            drop(session);
            let _ = child.wait_graceful(HOST_SHUTDOWN_GRACE);
            let final_term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
            if final_term_sig != 0 {
                return Ok(128 + final_term_sig);
            }
            return Err(format!("host health check failed: {err}"));
        }
    };
    let handoff_supported = health.handoff_supported.unwrap_or(false);

    // Hydrate the active start destination FIRST so a slow/failing secondary destination
    // never blocks initial startup; seed the secondary destination best-effort afterward.
    let hydrate_console =
        |state: &mut ShellAppState, hydrate_selected: bool| -> Result<(), String> {
            let discovery_req = ConsoleSnapshotRequest {
                target: None,
                cursor: None,
                limit: Some(50),
                receipt_cursor: None,
            };
            let snap = session
                .request_console_snapshot(&discovery_req, HOST_RPC_TIMEOUT)
                .map_err(|err| format!("initial console snapshot failed: {err}"))?;
            state.apply_console_snapshot(snap);
            if hydrate_selected && state.console.selected_live_target().is_some() {
                match session.request_console_snapshot(
                    &state.console.build_snapshot_request(50),
                    HOST_RPC_TIMEOUT,
                ) {
                    Ok(hydrated) => state.apply_console_snapshot(hydrated),
                    Err(err) => {
                        state.console.pending_snapshot_refresh = true;
                        state.console.notice = Some(TransientNotice::error(format!(
                            "Initial chat hydration failed: {err}"
                        )));
                    }
                }
            }
            Ok(())
        };

    let hydrate_logs = |state: &mut ShellAppState| -> Result<(), String> {
        let snap = session
            .request_logs_snapshot(true, HOST_RPC_TIMEOUT)
            .map_err(|err| format!("initial logs snapshot failed: {err}"))?;
        state.apply_logs_snapshot(snap);
        Ok(())
    };

    let hydrate_home =
        |state: &mut ShellAppState| -> Result<(), tldw_shell::protocol::ProtocolError> {
            let snap = session.request_home_snapshot(true, HOST_RPC_TIMEOUT)?;
            state.apply_home_snapshot_with_refresh(snap, true);
            Ok(())
        };

    let hydrate_acp =
        |state: &mut ShellAppState| -> Result<(), tldw_shell::protocol::ProtocolError> {
            let snap = session.request_acp_snapshot(true, HOST_RPC_TIMEOUT)?;
            state.apply_acp_snapshot_with_refresh(snap, true);
            Ok(())
        };

    let hydrate_plugins =
        |state: &mut ShellAppState| -> Result<(), tldw_shell::protocol::ProtocolError> {
            let snap = session.request_plugins_snapshot(true, HOST_RPC_TIMEOUT)?;
            state.apply_plugins_snapshot_with_refresh(snap, true);
            Ok(())
        };

    let hydrate_kanban =
        |state: &mut ShellAppState| -> Result<(), tldw_shell::protocol::ProtocolError> {
            let snap = session.request_kanban_snapshot(true, HOST_RPC_TIMEOUT)?;
            state.apply_kanban_snapshot_with_refresh(snap, true);
            Ok(())
        };

    let hydrate_schedules =
        |state: &mut ShellAppState| -> Result<(), tldw_shell::protocol::ProtocolError> {
            let snap = session.request_schedules_snapshot(true, HOST_RPC_TIMEOUT)?;
            state.apply_schedules_snapshot_with_refresh(snap, true);
            Ok(())
        };

    let hydrate_workflows =
        |state: &mut ShellAppState| -> Result<(), tldw_shell::protocol::ProtocolError> {
            let snap = session.request_workflows_snapshot(true, HOST_RPC_TIMEOUT)?;
            state.apply_workflows_snapshot_with_refresh(snap, true);
            Ok(())
        };

    let hydrate_calendar =
        |state: &mut ShellAppState| -> Result<(), tldw_shell::protocol::ProtocolError> {
            let snap = session.request_calendar_snapshot(true, HOST_RPC_TIMEOUT)?;
            state.apply_calendar_snapshot_with_refresh(snap, true);
            Ok(())
        };

    let hydrate_watchlists =
        |state: &mut ShellAppState| -> Result<(), tldw_shell::protocol::ProtocolError> {
            let snap = session.request_watchlists_snapshot(true, HOST_RPC_TIMEOUT)?;
            state.apply_watchlists_snapshot_with_refresh(snap, true);
            Ok(())
        };

    let hydrate_writing =
        |state: &mut ShellAppState| -> Result<(), tldw_shell::protocol::ProtocolError> {
            let snap = session.request_writing_snapshot(true, HOST_RPC_TIMEOUT)?;
            state.apply_writing_snapshot_with_refresh(snap, true);
            Ok(())
        };

    let probe_optional_acp = |state: &mut ShellAppState| {
        if let Err(err) = hydrate_acp(state) {
            if err.code == "host_control_error" && err.detail == "authority_unavailable" {
                state.acp_available = false;
            }
        }
    };

    let probe_optional_plugins = |state: &mut ShellAppState| {
        if let Err(err) = hydrate_plugins(state) {
            if err.code == "host_control_error" && err.detail == "authority_unavailable" {
                state.plugins_available = false;
            }
        }
    };

    let probe_optional_kanban = |state: &mut ShellAppState| {
        if let Err(err) = hydrate_kanban(state) {
            if err.code == "host_control_error" && err.detail == "authority_unavailable" {
                state.kanban_available = false;
            }
        }
    };

    let probe_optional_schedules = |state: &mut ShellAppState| {
        if let Err(err) = hydrate_schedules(state) {
            if err.code == "host_control_error" && err.detail == "authority_unavailable" {
                state.schedules_available = false;
            }
        }
    };

    let probe_optional_workflows = |state: &mut ShellAppState| {
        if let Err(err) = hydrate_workflows(state) {
            if err.code == "host_control_error" && err.detail == "authority_unavailable" {
                state.workflows_available = false;
            }
        }
    };

    let probe_optional_calendar = |state: &mut ShellAppState| {
        if let Err(err) = hydrate_calendar(state) {
            if err.code == "host_control_error" && err.detail == "authority_unavailable" {
                state.calendar_available = false;
            }
        }
    };

    let probe_optional_watchlists = |state: &mut ShellAppState| {
        if let Err(err) = hydrate_watchlists(state) {
            if err.code == "host_control_error" && err.detail == "authority_unavailable" {
                state.watchlists_available = false;
            }
        }
    };

    let probe_optional_writing = |state: &mut ShellAppState| {
        if let Err(err) = hydrate_writing(state) {
            if err.code == "host_control_error" && err.detail == "authority_unavailable" {
                state.writing_available = false;
            }
        }
    };

    let probe_optional_home = |state: &mut ShellAppState| {
        if let Err(err) = hydrate_home(state) {
            if err.code == "host_control_error" && err.detail == "authority_unavailable" {
                state.home_available = false;
            }
        }
    };

    let primary_err = match start {
        NativeDestination::Home => {
            let res = hydrate_home(&mut state)
                .map_err(|err| format!("initial home snapshot failed: {err}"));
            if res.is_ok() {
                let _ = hydrate_console(&mut state, false);
                let _ = hydrate_logs(&mut state);
                probe_optional_acp(&mut state);
                probe_optional_plugins(&mut state);
                probe_optional_kanban(&mut state);
                probe_optional_schedules(&mut state);
                probe_optional_workflows(&mut state);
                probe_optional_calendar(&mut state);
                probe_optional_watchlists(&mut state);
                probe_optional_writing(&mut state);
            }
            res.err()
        }
        NativeDestination::Console => {
            let res = hydrate_console(&mut state, true);
            if res.is_ok() {
                probe_optional_home(&mut state);
                let _ = hydrate_logs(&mut state);
                probe_optional_acp(&mut state);
                probe_optional_plugins(&mut state);
                probe_optional_kanban(&mut state);
                probe_optional_schedules(&mut state);
                probe_optional_workflows(&mut state);
                probe_optional_calendar(&mut state);
                probe_optional_watchlists(&mut state);
                probe_optional_writing(&mut state);
            }
            res.err()
        }
        NativeDestination::Logs => {
            let res = hydrate_logs(&mut state);
            if res.is_ok() {
                let _ = hydrate_console(&mut state, false);
                probe_optional_home(&mut state);
                probe_optional_acp(&mut state);
                probe_optional_plugins(&mut state);
                probe_optional_kanban(&mut state);
                probe_optional_schedules(&mut state);
                probe_optional_workflows(&mut state);
                probe_optional_calendar(&mut state);
                probe_optional_watchlists(&mut state);
                probe_optional_writing(&mut state);
            }
            res.err()
        }
        NativeDestination::Acp => {
            let res = hydrate_acp(&mut state)
                .map_err(|err| format!("initial acp snapshot failed: {err}"));
            if res.is_ok() {
                let _ = hydrate_console(&mut state, false);
                let _ = hydrate_logs(&mut state);
                probe_optional_home(&mut state);
                probe_optional_plugins(&mut state);
                probe_optional_kanban(&mut state);
                probe_optional_schedules(&mut state);
                probe_optional_workflows(&mut state);
                probe_optional_calendar(&mut state);
                probe_optional_watchlists(&mut state);
                probe_optional_writing(&mut state);
            }
            res.err()
        }
        NativeDestination::Plugins => {
            let res = hydrate_plugins(&mut state)
                .map_err(|err| format!("initial plugins snapshot failed: {err}"));
            if res.is_ok() {
                let _ = hydrate_console(&mut state, false);
                let _ = hydrate_logs(&mut state);
                probe_optional_home(&mut state);
                probe_optional_acp(&mut state);
                probe_optional_kanban(&mut state);
                probe_optional_schedules(&mut state);
                probe_optional_workflows(&mut state);
                probe_optional_calendar(&mut state);
                probe_optional_watchlists(&mut state);
                probe_optional_writing(&mut state);
            }
            res.err()
        }
        NativeDestination::Kanban => {
            let res = hydrate_kanban(&mut state)
                .map_err(|err| format!("initial kanban snapshot failed: {err}"));
            if res.is_ok() {
                let _ = hydrate_console(&mut state, false);
                let _ = hydrate_logs(&mut state);
                probe_optional_home(&mut state);
                probe_optional_acp(&mut state);
                probe_optional_plugins(&mut state);
                probe_optional_schedules(&mut state);
                probe_optional_workflows(&mut state);
                probe_optional_calendar(&mut state);
                probe_optional_watchlists(&mut state);
                probe_optional_writing(&mut state);
            }
            res.err()
        }
        NativeDestination::Schedules => {
            let res = hydrate_schedules(&mut state)
                .map_err(|err| format!("initial schedules snapshot failed: {err}"));
            if res.is_ok() {
                let _ = hydrate_console(&mut state, false);
                let _ = hydrate_logs(&mut state);
                probe_optional_home(&mut state);
                probe_optional_acp(&mut state);
                probe_optional_plugins(&mut state);
                probe_optional_kanban(&mut state);
                probe_optional_workflows(&mut state);
                probe_optional_calendar(&mut state);
                probe_optional_watchlists(&mut state);
                probe_optional_writing(&mut state);
            }
            res.err()
        }
        NativeDestination::Workflows => {
            let res = hydrate_workflows(&mut state)
                .map_err(|err| format!("initial workflows snapshot failed: {err}"));
            if res.is_ok() {
                let _ = hydrate_console(&mut state, false);
                let _ = hydrate_logs(&mut state);
                probe_optional_home(&mut state);
                probe_optional_acp(&mut state);
                probe_optional_plugins(&mut state);
                probe_optional_kanban(&mut state);
                probe_optional_schedules(&mut state);
                probe_optional_calendar(&mut state);
                probe_optional_watchlists(&mut state);
                probe_optional_writing(&mut state);
            }
            res.err()
        }
        NativeDestination::Calendar => {
            let res = hydrate_calendar(&mut state)
                .map_err(|err| format!("initial calendar snapshot failed: {err}"));
            if res.is_ok() {
                let _ = hydrate_console(&mut state, false);
                let _ = hydrate_logs(&mut state);
                probe_optional_home(&mut state);
                probe_optional_acp(&mut state);
                probe_optional_plugins(&mut state);
                probe_optional_kanban(&mut state);
                probe_optional_schedules(&mut state);
                probe_optional_workflows(&mut state);
                probe_optional_watchlists(&mut state);
                probe_optional_writing(&mut state);
            }
            res.err()
        }
        NativeDestination::Watchlists => {
            let res = hydrate_watchlists(&mut state)
                .map_err(|err| format!("initial watchlists snapshot failed: {err}"));
            if res.is_ok() {
                let _ = hydrate_console(&mut state, false);
                let _ = hydrate_logs(&mut state);
                probe_optional_home(&mut state);
                probe_optional_acp(&mut state);
                probe_optional_plugins(&mut state);
                probe_optional_kanban(&mut state);
                probe_optional_schedules(&mut state);
                probe_optional_workflows(&mut state);
                probe_optional_calendar(&mut state);
                probe_optional_writing(&mut state);
            }
            res.err()
        }
        NativeDestination::Writing => {
            let res = hydrate_writing(&mut state)
                .map_err(|err| format!("initial writing snapshot failed: {err}"));
            if res.is_ok() {
                let _ = hydrate_console(&mut state, false);
                let _ = hydrate_logs(&mut state);
                probe_optional_home(&mut state);
                probe_optional_acp(&mut state);
                probe_optional_plugins(&mut state);
                probe_optional_kanban(&mut state);
                probe_optional_schedules(&mut state);
                probe_optional_workflows(&mut state);
                probe_optional_calendar(&mut state);
                probe_optional_watchlists(&mut state);
            }
            res.err()
        }
    };

    if let Some(err_msg) = primary_err {
        drop(term_guard);
        let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
        if session.send_shutdown(Duration::from_secs(1)).is_err() {
            child.signal_graceful(term_sig == 0);
        }
        drop(session);
        let _ = child.wait_graceful(HOST_SHUTDOWN_GRACE);
        let final_term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
        if final_term_sig != 0 {
            return Ok(128 + final_term_sig);
        }
        return Err(err_msg);
    }
    dirty = true;

    let mut schedule = ReconcileSchedule::now();
    let mut handoff_seq = 0u64;
    let ui_result = (|| -> Result<(), String> {
        loop {
            if TERMINATE_SIGNAL.load(Ordering::Acquire) != 0 {
                break;
            }
            if RESUME_REDRAW.swap(false, Ordering::AcqRel) {
                let _ = terminal.clear();
                dirty = true;
            }
            let now = Instant::now();
            if state.expire_notices_if_needed(now) {
                dirty = true;
            }

            if let Some(evt) = session.take_home_changed() {
                if state.note_home_changed(&evt) {
                    dirty = true;
                }
            }
            if let Some(evt) = session.take_console_changed() {
                state.note_console_changed(&evt);
            }
            if let Some(evt) = session.take_logs_changed() {
                if state.note_logs_changed(&evt) && state.active != NativeDestination::Logs {
                    // Live Logs error badge updates immediately on nav bar.
                    dirty = true;
                }
            }
            if let Some(evt) = session.take_acp_changed() {
                if state.note_acp_changed(&evt) && state.active == NativeDestination::Acp {
                    dirty = true;
                }
            }
            if let Some(evt) = session.take_plugins_changed() {
                if state.note_plugins_changed(&evt) && state.active == NativeDestination::Plugins {
                    dirty = true;
                }
            }
            if let Some(evt) = session.take_kanban_changed() {
                if state.note_kanban_changed(&evt) && state.active == NativeDestination::Kanban {
                    dirty = true;
                }
            }
            if let Some(evt) = session.take_schedules_changed() {
                if state.note_schedules_changed(&evt)
                    && state.active == NativeDestination::Schedules
                {
                    dirty = true;
                }
            }
            if let Some(evt) = session.take_workflows_changed() {
                if state.note_workflows_changed(&evt)
                    && state.active == NativeDestination::Workflows
                {
                    dirty = true;
                }
            }
            if let Some(evt) = session.take_calendar_changed() {
                if state.note_calendar_changed(&evt) && state.active == NativeDestination::Calendar
                {
                    dirty = true;
                }
            }
            if let Some(evt) = session.take_watchlists_changed() {
                if state.note_watchlists_changed(&evt)
                    && state.active == NativeDestination::Watchlists
                {
                    dirty = true;
                }
            }
            if let Some(evt) = session.take_writing_changed() {
                if state.note_writing_changed(&evt) && state.active == NativeDestination::Writing {
                    dirty = true;
                }
            }

            if state.has_runnable_home_work() && now >= schedule.home {
                let do_refresh = state.home.needs_host_refresh;
                match session.request_home_snapshot(do_refresh, HOST_RPC_TIMEOUT) {
                    Ok(snap) => {
                        state.apply_home_snapshot_with_refresh(snap, do_refresh);
                        if state.home.pending_reconcile {
                            schedule.home = Instant::now() + RECONCILE_ERROR_BACKOFF;
                        }
                        dirty = true;
                    }
                    Err(err) => {
                        schedule.home = Instant::now() + RECONCILE_ERROR_BACKOFF;
                        state.home.notice = Some(TransientNotice::error(format!(
                            "Failed to refresh home: {err}"
                        )));
                        dirty = true;
                    }
                }
            }

            if now >= schedule.console {
                if state.console.pending_snapshot_refresh {
                    let prev_seq = state.console.snapshot.as_ref().map_or(0, |s| s.sequence);
                    let snap_req = state.build_console_reconcile_request(50);
                    match session.request_console_snapshot(&snap_req, HOST_RPC_TIMEOUT) {
                        Ok(snap) => {
                            let new_seq = snap.sequence;
                            state.apply_console_snapshot(snap);
                            if state.console.pending_snapshot_refresh && new_seq <= prev_seq {
                                schedule.console = Instant::now() + RECONCILE_ERROR_BACKOFF;
                            }
                            dirty = true;
                        }
                        Err(err) => {
                            schedule.console = Instant::now() + RECONCILE_ERROR_BACKOFF;
                            if state.active == NativeDestination::Console {
                                state.console.notice = Some(TransientNotice::error(format!(
                                    "Console snapshot failed: {err}"
                                )));
                                dirty = true;
                            }
                        }
                    }
                } else if state.active == NativeDestination::Console {
                    if let Some(tail_req) = state.console.next_reply_tail_request() {
                        match session.request_console_reply_tail(&tail_req, HOST_RPC_TIMEOUT) {
                            Ok(tail) => {
                                state.apply_console_reply_tail(tail);
                                dirty = true;
                            }
                            Err(err) => {
                                state.console.clear_reply_tail_for_snapshot_recovery();
                                schedule.console = Instant::now() + RECONCILE_ERROR_BACKOFF;
                                state.console.notice = Some(TransientNotice::error(format!(
                                    "Reply tail refresh failed: {err}"
                                )));
                                dirty = true;
                            }
                        }
                    }
                }
            }

            if state.has_runnable_logs_work() && now >= schedule.logs {
                let prev_rev = state.logs.snapshot.as_ref().map_or(0, |s| s.revision);
                match session.request_logs_snapshot(false, HOST_RPC_TIMEOUT) {
                    Ok(snap) => {
                        let new_rev = snap.revision;
                        state.apply_logs_snapshot(snap);
                        if state.logs.pending_reconcile && new_rev <= prev_rev {
                            schedule.logs = Instant::now() + RECONCILE_ERROR_BACKOFF;
                        }
                        dirty = true;
                    }
                    Err(err) => {
                        schedule.logs = Instant::now() + RECONCILE_ERROR_BACKOFF;
                        state.logs.notice = Some(TransientNotice::error(format!(
                            "Failed to refresh logs: {err}"
                        )));
                        dirty = true;
                    }
                }
            }

            if state.has_runnable_acp_work() && now >= schedule.acp {
                let do_refresh = state.acp.needs_host_refresh;
                match session.request_acp_snapshot(do_refresh, HOST_RPC_TIMEOUT) {
                    Ok(snap) => {
                        state.apply_acp_snapshot_with_refresh(snap, do_refresh);
                        if state.acp.pending_reconcile {
                            schedule.acp = Instant::now() + RECONCILE_ERROR_BACKOFF;
                        }
                        dirty = true;
                    }
                    Err(err) => {
                        schedule.acp = Instant::now() + RECONCILE_ERROR_BACKOFF;
                        state.acp.notice = Some(TransientNotice::error(format!(
                            "Failed to refresh ACP: {err}"
                        )));
                        dirty = true;
                    }
                }
            }

            if state.has_runnable_plugins_work() && now >= schedule.plugins {
                let do_refresh = state.plugins.needs_host_refresh;
                match session.request_plugins_snapshot(do_refresh, HOST_RPC_TIMEOUT) {
                    Ok(snap) => {
                        state.apply_plugins_snapshot_with_refresh(snap, do_refresh);
                        if state.plugins.pending_reconcile {
                            schedule.plugins = Instant::now() + RECONCILE_ERROR_BACKOFF;
                        }
                        dirty = true;
                    }
                    Err(err) => {
                        schedule.plugins = Instant::now() + RECONCILE_ERROR_BACKOFF;
                        state.plugins.notice = Some(TransientNotice::error(format!(
                            "Failed to refresh Plugins: {err}"
                        )));
                        dirty = true;
                    }
                }
            }

            if state.has_runnable_kanban_work() && now >= schedule.kanban {
                let do_refresh = state.kanban.needs_host_refresh;
                match session.request_kanban_snapshot(do_refresh, HOST_RPC_TIMEOUT) {
                    Ok(snap) => {
                        state.apply_kanban_snapshot_with_refresh(snap, do_refresh);
                        if state.kanban.pending_reconcile {
                            schedule.kanban = Instant::now() + RECONCILE_ERROR_BACKOFF;
                        }
                        dirty = true;
                    }
                    Err(err) => {
                        schedule.kanban = Instant::now() + RECONCILE_ERROR_BACKOFF;
                        state.kanban.notice = Some(TransientNotice::error(format!(
                            "Failed to refresh Kanban: {err}"
                        )));
                        dirty = true;
                    }
                }
            }

            if state.has_runnable_schedules_work() && now >= schedule.schedules {
                let do_refresh = state.schedules.needs_host_refresh;
                match session.request_schedules_snapshot(do_refresh, HOST_RPC_TIMEOUT) {
                    Ok(snap) => {
                        state.apply_schedules_snapshot_with_refresh(snap, do_refresh);
                        if state.schedules.pending_reconcile {
                            schedule.schedules = Instant::now() + RECONCILE_ERROR_BACKOFF;
                        }
                        dirty = true;
                    }
                    Err(err) => {
                        schedule.schedules = Instant::now() + RECONCILE_ERROR_BACKOFF;
                        state.schedules.notice = Some(TransientNotice::error(format!(
                            "Failed to refresh Schedules: {err}"
                        )));
                        dirty = true;
                    }
                }
            }

            if state.has_runnable_workflows_work() && now >= schedule.workflows {
                let do_refresh = state.workflows.needs_host_refresh;
                match session.request_workflows_snapshot(do_refresh, HOST_RPC_TIMEOUT) {
                    Ok(snap) => {
                        state.apply_workflows_snapshot_with_refresh(snap, do_refresh);
                        if state.workflows.pending_reconcile {
                            schedule.workflows = Instant::now() + RECONCILE_ERROR_BACKOFF;
                        }
                        dirty = true;
                    }
                    Err(err) => {
                        schedule.workflows = Instant::now() + RECONCILE_ERROR_BACKOFF;
                        state.workflows.notice = Some(TransientNotice::error(format!(
                            "Failed to refresh Workflows: {err}"
                        )));
                        dirty = true;
                    }
                }
            }

            if state.has_runnable_calendar_work() && now >= schedule.calendar {
                let do_refresh = state.calendar.needs_host_refresh;
                match session.request_calendar_snapshot(do_refresh, HOST_RPC_TIMEOUT) {
                    Ok(snap) => {
                        state.apply_calendar_snapshot_with_refresh(snap, do_refresh);
                        if state.calendar.pending_reconcile {
                            schedule.calendar = Instant::now() + RECONCILE_ERROR_BACKOFF;
                        }
                        dirty = true;
                    }
                    Err(err) => {
                        schedule.calendar = Instant::now() + RECONCILE_ERROR_BACKOFF;
                        state.calendar.notice = Some(TransientNotice::error(format!(
                            "Failed to refresh Calendar: {err}"
                        )));
                        dirty = true;
                    }
                }
            }

            if state.has_runnable_watchlists_work() && now >= schedule.watchlists {
                let do_refresh = state.watchlists.needs_host_refresh;
                match session.request_watchlists_snapshot(do_refresh, HOST_RPC_TIMEOUT) {
                    Ok(snap) => {
                        state.apply_watchlists_snapshot_with_refresh(snap, do_refresh);
                        if state.watchlists.pending_reconcile {
                            schedule.watchlists = Instant::now() + RECONCILE_ERROR_BACKOFF;
                        }
                        dirty = true;
                    }
                    Err(err) => {
                        schedule.watchlists = Instant::now() + RECONCILE_ERROR_BACKOFF;
                        state.watchlists.notice = Some(TransientNotice::error(format!(
                            "Failed to refresh Watchlists: {err}"
                        )));
                        dirty = true;
                    }
                }
            }

            if state.has_runnable_writing_work() && now >= schedule.writing {
                let do_refresh = state.writing.needs_host_refresh;
                match session.request_writing_snapshot(do_refresh, HOST_RPC_TIMEOUT) {
                    Ok(snap) => {
                        state.apply_writing_snapshot_with_refresh(snap, do_refresh);
                        if state.writing.pending_reconcile {
                            schedule.writing = Instant::now() + RECONCILE_ERROR_BACKOFF;
                        }
                        dirty = true;
                    }
                    Err(err) => {
                        schedule.writing = Instant::now() + RECONCILE_ERROR_BACKOFF;
                        state.writing.notice = Some(TransientNotice::error(format!(
                            "Failed to refresh Writing: {err}"
                        )));
                        dirty = true;
                    }
                }
            }

            if session.is_closed() {
                break;
            }

            if dirty {
                terminal
                    .draw(|frame| render_shell_app(&mut state, contract, &palette, frame))
                    .map_err(|e| e.to_string())?;
                dirty = false;
            }

            if let Some(text) = state.take_pending_clipboard() {
                let seq = encode_osc52_clipboard(&text);
                let mut stdout = io::stdout();
                let _ = stdout.write_all(seq.as_bytes());
                let _ = stdout.flush();
            }

            let now_after = Instant::now();
            let runnable_home = state.has_runnable_home_work() && now_after >= schedule.home;
            let runnable_console =
                state.has_runnable_console_work() && now_after >= schedule.console;
            let runnable_logs = state.has_runnable_logs_work() && now_after >= schedule.logs;
            let runnable_acp = state.has_runnable_acp_work() && now_after >= schedule.acp;
            let runnable_plugins =
                state.has_runnable_plugins_work() && now_after >= schedule.plugins;
            let runnable_kanban = state.has_runnable_kanban_work() && now_after >= schedule.kanban;
            let runnable_schedules =
                state.has_runnable_schedules_work() && now_after >= schedule.schedules;
            let runnable_workflows =
                state.has_runnable_workflows_work() && now_after >= schedule.workflows;
            let runnable_calendar =
                state.has_runnable_calendar_work() && now_after >= schedule.calendar;
            let runnable_watchlists =
                state.has_runnable_watchlists_work() && now_after >= schedule.watchlists;
            let runnable_writing =
                state.has_runnable_writing_work() && now_after >= schedule.writing;
            let poll_budget = if runnable_home
                || runnable_console
                || runnable_logs
                || runnable_acp
                || runnable_plugins
                || runnable_kanban
                || runnable_schedules
                || runnable_workflows
                || runnable_calendar
                || runnable_watchlists
                || runnable_writing
            {
                Duration::ZERO
            } else {
                Duration::from_millis(25)
            };

            let poll_ready = match event::poll(poll_budget) {
                Ok(ready) => ready,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(err) => return Err(err.to_string()),
            };
            if poll_ready {
                let ev = match event::read() {
                    Ok(ev) => ev,
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(err) => return Err(err.to_string()),
                };
                match ev {
                    Event::Key(key) => {
                        if key.kind == KeyEventKind::Release {
                            continue;
                        }
                        dirty = true;
                        let intent = state.handle_key_event(key, contract);
                        let mut pending_handoff: Option<(String, Vec<String>)> =
                            match execute_shell_intent(
                                intent,
                                &mut state,
                                contract,
                                &session,
                                &mut schedule,
                            ) {
                                ShellLoopAction::Continue => None,
                                ShellLoopAction::Quit => break,
                                ShellLoopAction::Handoff(dest_id) => Some((dest_id, Vec::new())),
                            };

                        let mut handoff_hops = 0u8;
                        let mut terminal_released = false;
                        while let Some((dest_id, forwarded_keys)) = pending_handoff.take() {
                            if validate_handoff_destination(&dest_id).is_err() {
                                if terminal_released {
                                    terminal =
                                        ratatui::try_init().map_err(|err| err.to_string())?;
                                    let _ = terminal.clear();
                                }
                                state.set_active_error(format!(
                                    "Invalid handoff destination '{}'",
                                    tldw_shell::logs_view::sanitize_display_line(&dest_id)
                                ));
                                break;
                            }
                            if !handoff_supported {
                                let label = contract
                                    .destination(&dest_id)
                                    .map_or(dest_id.as_str(), |d| d.label.as_str());
                                state.set_active_info(format!(
                                    "'{label}' stays on Textual host (headless host has no Textual UI)"
                                ));
                                break;
                            }
                            handoff_hops = handoff_hops.saturating_add(1);
                            if handoff_hops > 4 {
                                if terminal_released {
                                    terminal =
                                        ratatui::try_init().map_err(|err| err.to_string())?;
                                    let _ = terminal.clear();
                                }
                                state.set_active_error(
                                    "Stopped repeated terminal handoff loop".to_string(),
                                );
                                break;
                            }

                            handoff_seq = handoff_seq.saturating_add(1);
                            let handoff_id = format!("ho-{}-{handoff_seq}", std::process::id());
                            // Drain any stale return event from a prior cycle before initiating.
                            let _ = session.take_shell_handoff_returned();

                            // ADR-385 Rule 3: release terminal completely before asking the
                            // Python host to show Textual (strictly one reader at a time).
                            if !terminal_released {
                                restore_terminal_safely();
                                terminal_released = true;
                            }
                            let handoff_req = ShellHandoffRequest {
                                handoff_id: handoff_id.clone(),
                                destination: dest_id.clone(),
                                late_keys: if forwarded_keys.is_empty() {
                                    None
                                } else {
                                    Some(forwarded_keys)
                                },
                            };
                            match session.request_shell_handoff(&handoff_req, HOST_RPC_TIMEOUT) {
                                Ok(resp) if resp.accepted => {
                                    // Park without reading stdin until a matching handoff_id
                                    // returns, the host closes the channel, or a signal arrives.
                                    let returned = loop {
                                        if TERMINATE_SIGNAL.load(Ordering::Acquire) != 0
                                            || session.is_closed()
                                        {
                                            break None;
                                        }
                                        if let Some(evt) = session
                                            .wait_shell_handoff_returned(Duration::from_millis(50))
                                        {
                                            if evt.handoff_id == handoff_id {
                                                break Some(evt);
                                            }
                                        }
                                    };
                                    let Some(returned) = returned else {
                                        return Ok(());
                                    };
                                    // Evaluate return intents BEFORE re-entering ratatui so an
                                    // immediate late-key re-handoff causes zero terminal flash.
                                    let outcome = state.apply_handoff_return(&returned, contract);
                                    let immediate_re_handoff =
                                        outcome.intents.iter().find_map(|i| match i {
                                            ShellUiIntent::UnmigratedDestination(next_dest) => {
                                                Some(next_dest.clone())
                                            }
                                            _ => None,
                                        });
                                    let immediate_quit = outcome
                                        .intents
                                        .iter()
                                        .any(|i| matches!(i, ShellUiIntent::Quit));
                                    if immediate_quit {
                                        return Ok(());
                                    }
                                    if let Some(mut next_dest) = immediate_re_handoff {
                                        let mut next_forwarded_keys = outcome.forwarded_late_keys;
                                        for ret_intent in outcome.intents {
                                            if matches!(
                                                ret_intent,
                                                ShellUiIntent::UnmigratedDestination(_)
                                                    | ShellUiIntent::HomeSnapshot { .. }
                                                    | ShellUiIntent::ConsoleSnapshot(_)
                                                    | ShellUiIntent::LogsSnapshot { .. }
                                                    | ShellUiIntent::AcpSnapshot { .. }
                                                    | ShellUiIntent::PluginsSnapshot { .. }
                                                    | ShellUiIntent::KanbanSnapshot { .. }
                                                    | ShellUiIntent::SchedulesSnapshot { .. }
                                                    | ShellUiIntent::WorkflowsSnapshot { .. }
                                                    | ShellUiIntent::CalendarSnapshot { .. }
                                                    | ShellUiIntent::WatchlistsSnapshot { .. }
                                                    | ShellUiIntent::WritingSnapshot { .. }
                                            ) {
                                                continue;
                                            }
                                            match execute_shell_intent(
                                                ret_intent,
                                                &mut state,
                                                contract,
                                                &session,
                                                &mut schedule,
                                            ) {
                                                ShellLoopAction::Continue => {}
                                                ShellLoopAction::Quit => return Ok(()),
                                                ShellLoopAction::Handoff(cmd_dest) => {
                                                    next_dest = cmd_dest;
                                                    next_forwarded_keys.clear();
                                                    break;
                                                }
                                            }
                                        }
                                        pending_handoff = Some((next_dest, next_forwarded_keys));
                                        continue;
                                    }
                                    terminal =
                                        ratatui::try_init().map_err(|err| err.to_string())?;
                                    let _ = terminal.clear();
                                    terminal_released = false;
                                    for ret_intent in outcome.intents {
                                        match execute_shell_intent(
                                            ret_intent,
                                            &mut state,
                                            contract,
                                            &session,
                                            &mut schedule,
                                        ) {
                                            ShellLoopAction::Continue => {}
                                            ShellLoopAction::Quit => return Ok(()),
                                            ShellLoopAction::Handoff(next_dest) => {
                                                pending_handoff =
                                                    Some((next_dest, outcome.forwarded_late_keys));
                                                break;
                                            }
                                        }
                                    }
                                    dirty = true;
                                }
                                Ok(resp) => {
                                    terminal =
                                        ratatui::try_init().map_err(|err| err.to_string())?;
                                    let _ = terminal.clear();
                                    terminal_released = false;
                                    let reason = resp
                                        .reason
                                        .unwrap_or_else(|| "handoff_refused".to_string());
                                    state.set_active_info(format!(
                                        "Handoff to '{dest_id}' declined ({reason})"
                                    ));
                                    dirty = true;
                                }
                                Err(err) if err.code == "host_control_error" => {
                                    // Allowlist ONLY explicit host control.error replies: the host
                                    // definitely rejected the request and did not take the terminal.
                                    terminal =
                                        ratatui::try_init().map_err(|err| err.to_string())?;
                                    let _ = terminal.clear();
                                    terminal_released = false;
                                    state.set_active_error(format!(
                                        "Terminal handoff to '{dest_id}' failed: {err}"
                                    ));
                                    dirty = true;
                                }
                                Err(err) => {
                                    // Fail closed (ADR-385 Rule 3): any timeout, EOF, closed socket,
                                    // or decode error after releasing the terminal leaves ownership
                                    // ambiguous; never reclaim stdin alongside a possibly live Textual.
                                    return Err(format!(
                                        "Terminal handoff to '{dest_id}' ambiguous ({err}); shutting down fail-closed"
                                    ));
                                }
                            }
                        }
                    }
                    Event::Resize(_, _) => dirty = true,
                    _ => {}
                }
            }
        }
        Ok(())
    })();
    drop(term_guard);

    let term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
    if session.send_shutdown(Duration::from_secs(2)).is_err() {
        child.signal_graceful(term_sig == 0);
    }
    drop(session);
    let exit_code = child.wait_graceful(HOST_SHUTDOWN_GRACE)?;
    let final_term_sig = TERMINATE_SIGNAL.load(Ordering::Acquire);
    if final_term_sig != 0 {
        return Ok(128 + final_term_sig);
    }
    ui_result?;
    Ok(exit_code)
}

fn parse_start_and_host_cmd(args: &[String]) -> Result<(NativeDestination, &[String]), String> {
    let mut start = NativeDestination::Console;
    let mut idx = 0;
    while idx < args.len() {
        let arg = args[idx].as_str();
        if arg == "--" {
            return Ok((start, &args[idx + 1..]));
        }
        if arg == "--start" {
            let val = args.get(idx + 1).ok_or_else(|| {
                "missing value after --start (expected home|console|chat|logs|acp|plugins|kanban|schedules|workflows|calendar|watchlists|writing)"
                    .to_string()
            })?;
            start = NativeDestination::from_destination_id(val).ok_or_else(|| {
                format!(
                    "unsupported --start destination '{val}' (expected home|console|chat|logs|acp|plugins|kanban|schedules|workflows|calendar|watchlists|writing)"
                )
            })?;
            idx += 2;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--start=") {
            start = NativeDestination::from_destination_id(val).ok_or_else(|| {
                format!(
                    "unsupported --start destination '{val}' (expected home|console|chat|logs|acp|plugins|kanban|schedules|workflows|calendar|watchlists|writing)"
                )
            })?;
            idx += 1;
            continue;
        }
        if arg.starts_with('-') {
            return Err(format!("unknown option '{arg}' before '--'"));
        }
        return Ok((start, &args[idx..]));
    }
    Ok((start, &[]))
}

fn main() {
    install_posix_signal_handlers();
    let args: Vec<String> = env::args().skip(1).collect();
    let contract = match ShellContract::load_embedded() {
        Ok(c) => c,
        Err(err) => {
            eprintln!("tldw-shell: {err}");
            std::process::exit(2);
        }
    };

    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        eprintln!("Usage:");
        eprintln!("  tldw-shell --demo");
        eprintln!("  tldw-shell --demo-home");
        eprintln!("  tldw-shell --demo-acp");
        eprintln!("  tldw-shell --demo-plugins");
        eprintln!("  tldw-shell --demo-kanban");
        eprintln!("  tldw-shell --demo-schedules");
        eprintln!("  tldw-shell --demo-workflows");
        eprintln!("  tldw-shell --demo-calendar");
        eprintln!("  tldw-shell --demo-watchlists");
        eprintln!("  tldw-shell --demo-writing");
        eprintln!("  tldw-shell --demo-console");
        eprintln!("  tldw-shell --demo-shell [--start home|console|chat|logs|acp|plugins|kanban|schedules|workflows|calendar|watchlists|writing]");
        eprintln!("  tldw-shell --live-logs -- <host-command> [args...]");
        eprintln!("  tldw-shell --live-console -- <host-command> [args...]");
        eprintln!(
            "  tldw-shell --live-shell [--start home|console|chat|logs|acp|plugins|kanban|schedules|workflows|calendar|watchlists|writing] -- <host-command> [args...]"
        );
        std::process::exit(0);
    }

    if args[0] == "--demo" && args.len() == 1 {
        match run_demo(&contract) {
            Ok(code) => std::process::exit(code),
            Err(err) => {
                eprintln!("tldw-shell: {err}");
                std::process::exit(1);
            }
        }
    }

    if args[0] == "--demo-home" && args.len() == 1 {
        match run_demo_home(&contract) {
            Ok(code) => std::process::exit(code),
            Err(err) => {
                eprintln!("tldw-shell: {err}");
                std::process::exit(1);
            }
        }
    }

    if args[0] == "--demo-acp" && args.len() == 1 {
        match run_demo_acp(&contract) {
            Ok(code) => std::process::exit(code),
            Err(err) => {
                eprintln!("tldw-shell: {err}");
                std::process::exit(1);
            }
        }
    }

    if args[0] == "--demo-plugins" && args.len() == 1 {
        match run_demo_plugins(&contract) {
            Ok(code) => std::process::exit(code),
            Err(err) => {
                eprintln!("tldw-shell: {err}");
                std::process::exit(1);
            }
        }
    }

    if args[0] == "--demo-kanban" && args.len() == 1 {
        match run_demo_kanban(&contract) {
            Ok(code) => std::process::exit(code),
            Err(err) => {
                eprintln!("tldw-shell: {err}");
                std::process::exit(1);
            }
        }
    }

    if args[0] == "--demo-schedules" && args.len() == 1 {
        match run_demo_schedules(&contract) {
            Ok(code) => std::process::exit(code),
            Err(err) => {
                eprintln!("tldw-shell: {err}");
                std::process::exit(1);
            }
        }
    }

    if args[0] == "--demo-workflows" && args.len() == 1 {
        match run_demo_workflows(&contract) {
            Ok(code) => std::process::exit(code),
            Err(err) => {
                eprintln!("tldw-shell: {err}");
                std::process::exit(1);
            }
        }
    }

    if args[0] == "--demo-calendar" && args.len() == 1 {
        match run_demo_calendar(&contract) {
            Ok(code) => std::process::exit(code),
            Err(err) => {
                eprintln!("tldw-shell: {err}");
                std::process::exit(1);
            }
        }
    }

    if args[0] == "--demo-watchlists" && args.len() == 1 {
        match run_demo_watchlists(&contract) {
            Ok(code) => std::process::exit(code),
            Err(err) => {
                eprintln!("tldw-shell: {err}");
                std::process::exit(1);
            }
        }
    }

    if args[0] == "--demo-writing" && args.len() == 1 {
        match run_demo_writing(&contract) {
            Ok(code) => std::process::exit(code),
            Err(err) => {
                eprintln!("tldw-shell: {err}");
                std::process::exit(1);
            }
        }
    }

    if args[0] == "--demo-console" && args.len() == 1 {
        match run_demo_console(&contract) {
            Ok(code) => std::process::exit(code),
            Err(err) => {
                eprintln!("tldw-shell: {err}");
                std::process::exit(1);
            }
        }
    }

    if args[0] == "--demo-shell" {
        let (start, rest) = match parse_start_and_host_cmd(&args[1..]) {
            Ok(v) => v,
            Err(err) => {
                eprintln!("tldw-shell: {err}");
                std::process::exit(1);
            }
        };
        if !rest.is_empty() {
            eprintln!("tldw-shell: unexpected arguments after --demo-shell");
            std::process::exit(1);
        }
        match run_demo_shell(&contract, start) {
            Ok(code) => std::process::exit(code),
            Err(err) => {
                eprintln!("tldw-shell: {err}");
                std::process::exit(1);
            }
        }
    }

    if args[0] == "--live-logs" {
        let host_cmd = if args.get(1).map(String::as_str) == Some("--") {
            &args[2..]
        } else {
            &args[1..]
        };
        match run_live_logs(&contract, host_cmd) {
            Ok(code) => std::process::exit(code),
            Err(err) => {
                eprintln!("tldw-shell: {err}");
                std::process::exit(1);
            }
        }
    }

    if args[0] == "--live-console" {
        let host_cmd = if args.get(1).map(String::as_str) == Some("--") {
            &args[2..]
        } else {
            &args[1..]
        };
        match run_live_console(&contract, host_cmd) {
            Ok(code) => std::process::exit(code),
            Err(err) => {
                eprintln!("tldw-shell: {err}");
                std::process::exit(1);
            }
        }
    }

    if args[0] == "--live-shell" {
        let (start, host_cmd) = match parse_start_and_host_cmd(&args[1..]) {
            Ok(v) => v,
            Err(err) => {
                eprintln!("tldw-shell: {err}");
                std::process::exit(1);
            }
        };
        match run_live_shell(&contract, start, host_cmd) {
            Ok(code) => std::process::exit(code),
            Err(err) => {
                eprintln!("tldw-shell: {err}");
                std::process::exit(1);
            }
        }
    }

    eprintln!(
        "tldw-shell: unrecognized arguments; pass --demo, --demo-home, --demo-acp, --demo-plugins, --demo-kanban, --demo-schedules, --demo-workflows, --demo-calendar, --demo-watchlists, --demo-writing, --demo-console, --demo-shell, --live-logs, --live-console, or --live-shell"
    );
    std::process::exit(1);
}
