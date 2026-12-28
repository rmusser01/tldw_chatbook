//! Standalone ratatui Logs shell binary (ADR-385 Rule 5 Steps 3 & 4).
//!
//! Modes:
//! - `--demo`: offline fixture preview (zero host process, zero profile I/O).
//! - `--live-logs -- <host-cmd> [args...]`: opt-in parent shell mode that binds
//!   the loopback control broker, spawns the Python host child with
//!   `CHATBOOK_CANVAS_CONTROL_*`, renders live `logs.*` snapshots/commands,
//!   reacts to coalesced `logs.changed` push events, and runs graceful shutdown.

use std::collections::hash_map::RandomState;
use std::env;
use std::hash::{BuildHasher, Hasher};
use std::io::{self, Write};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use ratatui::crossterm::event::{self, Event};

use tldw_shell::contract::ShellContract;
use tldw_shell::logs_view::{
    encode_osc52_clipboard, render_logs_view, LogsUiIntent, LogsViewState, TransientNotice,
};
use tldw_shell::protocol::{ControlMessage, LogsSnapshotResponse};
use tldw_shell::transport::ShellControlBroker;

const DEMO_SNAPSHOT_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/logs/logs_snapshot_response_populated.json");

struct TerminalGuard;

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        ratatui::restore();
    }
}

const HOST_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const HOST_RPC_TIMEOUT: Duration = Duration::from_secs(5);
const HOST_SHUTDOWN_GRACE: Duration = Duration::from_secs(5);

fn generate_launch_secret() -> String {
    // Combine OS/process entropy across multiple RandomState hashers into a 48-char ASCII token.
    let mut out = String::with_capacity(48);
    let now_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let pid = std::process::id();
    for round in 0u64..3 {
        let state = RandomState::new();
        let mut hasher = state.build_hasher();
        hasher.write_u128(now_ns);
        hasher.write_u32(pid);
        hasher.write_u64(round);
        out.push_str(&format!("{:016x}", hasher.finish()));
    }
    out
}

fn wait_for_child_exit(child: &mut Child, grace: Duration) -> Result<i32, String> {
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

fn run_demo(contract: &ShellContract) -> Result<(), String> {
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
        let before_notice = state.notice.is_some();
        state.expire_notice_if_needed(Instant::now());
        if before_notice && state.notice.is_none() {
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

        if event::poll(Duration::from_millis(50)).map_err(|e| e.to_string())? {
            match event::read().map_err(|e| e.to_string())? {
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
    Ok(())
}

fn run_live_logs(contract: &ShellContract, host_cmd: &[String]) -> Result<i32, String> {
    if host_cmd.is_empty() {
        return Err("missing host command after --live-logs --".to_string());
    }
    let palette = contract.resolved_palette()?;
    let secret = generate_launch_secret();
    let broker = ShellControlBroker::bind("logs-shell-host", secret, None)
        .map_err(|e| format!("failed to bind control broker: {e}"))?;

    let mut cmd = Command::new(&host_cmd[0]);
    cmd.args(&host_cmd[1..])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    for (k, v) in broker.launch_env().as_env_map() {
        cmd.env(k, v);
    }

    let mut child = cmd
        .spawn()
        .map_err(|err| format!("failed to spawn host '{}': {err}", host_cmd[0]))?;

    let session = match broker.accept_authenticated(HOST_CONNECT_TIMEOUT) {
        Ok(s) => s,
        Err(err) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("host authentication failed: {err}"));
        }
    };

    if let Err(err) = session.send_health_check(HOST_RPC_TIMEOUT) {
        let _ = session.send_shutdown(Duration::from_secs(1));
        let _ = wait_for_child_exit(&mut child, HOST_SHUTDOWN_GRACE);
        return Err(format!("host health check failed: {err}"));
    }

    let initial_snapshot = match session.request_logs_snapshot(true, HOST_RPC_TIMEOUT) {
        Ok(snap) => snap,
        Err(err) => {
            let _ = session.send_shutdown(Duration::from_secs(1));
            let _ = wait_for_child_exit(&mut child, HOST_SHUTDOWN_GRACE);
            return Err(format!("initial logs snapshot failed: {err}"));
        }
    };

    let mut state = LogsViewState::new();
    state.apply_snapshot(initial_snapshot);

    let mut terminal = ratatui::init();
    let ui_result = (|| -> Result<(), String> {
        loop {
            state.expire_notice_if_needed(Instant::now());

            if session.take_logs_changed().is_some() {
                match session.request_logs_snapshot(false, HOST_RPC_TIMEOUT) {
                    Ok(snap) => state.apply_snapshot(snap),
                    Err(err) => {
                        state.notice = Some(TransientNotice::error(format!(
                            "Failed to refresh logs: {err}"
                        )));
                    }
                }
            }

            if session.is_closed() {
                break;
            }

            terminal
                .draw(|frame| render_logs_view(&mut state, contract, &palette, frame))
                .map_err(|e| e.to_string())?;

            if let Some(text) = state.take_pending_clipboard() {
                let seq = encode_osc52_clipboard(&text);
                let mut stdout = io::stdout();
                let _ = stdout.write_all(seq.as_bytes());
                let _ = stdout.flush();
            }

            if event::poll(Duration::from_millis(50)).map_err(|e| e.to_string())? {
                if let Event::Key(key) = event::read().map_err(|e| e.to_string())? {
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
                        LogsUiIntent::None => {}
                    }
                }
            }
        }
        Ok(())
    })();
    ratatui::restore();

    let _ = session.send_shutdown(Duration::from_secs(2));
    drop(session);
    let exit_code = wait_for_child_exit(&mut child, HOST_SHUTDOWN_GRACE)?;
    ui_result?;
    Ok(exit_code)
}

fn main() {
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
        eprintln!("  tldw-shell --live-logs -- <host-command> [args...]");
        std::process::exit(0);
    }

    if args[0] == "--demo" && args.len() == 1 {
        if let Err(err) = run_demo(&contract) {
            eprintln!("tldw-shell: {err}");
            std::process::exit(1);
        }
        return;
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

    eprintln!("tldw-shell: unrecognized arguments; pass --demo or --live-logs -- <host-cmd>");
    std::process::exit(1);
}
