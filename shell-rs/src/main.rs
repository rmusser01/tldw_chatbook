//! Standalone ratatui Logs view client binary (ADR-385 Rule 5 Step 3).
//!
//! Modes:
//! - `tldw-shell --demo`: renders the Logs view offline using the canonical
//!   populated fixture (zero host process, zero profile I/O).
//! - `tldw-shell -- <host command...>`: binds a loopback `ShellControlBroker`,
//!   spawns the host child with `CHATBOOK_CANVAS_CONTROL_*` environment
//!   variables, authenticates over `Canvas/control_protocol.py` framing, and
//!   drives the live Logs destination.

use std::env;
use std::io;
use std::process::{Command, Stdio};
use std::time::Duration;

use ratatui::{
    backend::CrosstermBackend,
    crossterm::{
        event::{self, Event},
        execute,
        terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
    },
    Terminal,
};

use tldw_shell::contract::ShellContract;
use tldw_shell::logs_view::{render_logs_view, LogsUiIntent, LogsViewState, TransientNotice};
use tldw_shell::protocol::{ControlMessage, LogsSnapshotResponse};
use tldw_shell::transport::ShellControlBroker;

const DEMO_SNAPSHOT_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/logs/logs_snapshot_response_populated.json");

struct TerminalGuard {
    terminal: Terminal<CrosstermBackend<io::Stdout>>,
}

impl TerminalGuard {
    fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen)?;
        let backend = CrosstermBackend::new(stdout);
        let terminal = Terminal::new(backend)?;
        Ok(Self { terminal })
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(self.terminal.backend_mut(), LeaveAlternateScreen);
        let _ = self.terminal.show_cursor();
    }
}

fn generate_ephemeral_secret() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};

    let mut out = String::with_capacity(64);
    for _ in 0..4 {
        let h = RandomState::new().build_hasher().finish();
        out.push_str(&format!("{h:016x}"));
    }
    out
}

fn run_demo(contract: &ShellContract) -> Result<(), String> {
    let palette = contract.resolved_palette()?;
    let msg: ControlMessage = serde_json::from_str(DEMO_SNAPSHOT_JSON)
        .map_err(|err| format!("failed to parse demo fixture: {err}"))?;
    let snapshot = LogsSnapshotResponse::from_control_message(&msg)
        .map_err(|err| format!("invalid demo snapshot: {err}"))?;

    let mut state = LogsViewState::new();
    state.apply_snapshot(snapshot);
    state.notice = Some(TransientNotice {
        text: "Demo mode (offline fixture; no host attached)".to_string(),
        is_error: false,
    });

    let mut guard = TerminalGuard::enter().map_err(|e| e.to_string())?;
    loop {
        guard
            .terminal
            .draw(|frame| render_logs_view(&state, contract, &palette, frame))
            .map_err(|e| e.to_string())?;

        if event::poll(Duration::from_millis(50)).map_err(|e| e.to_string())? {
            if let Event::Key(key) = event::read().map_err(|e| e.to_string())? {
                match state.handle_key_event(key, contract) {
                    LogsUiIntent::Quit => break,
                    LogsUiIntent::SendCommand(cmd) => {
                        state.notice = Some(TransientNotice {
                            text: format!("Demo mode: command '{}' requires live host", cmd.action),
                            is_error: false,
                        });
                    }
                    LogsUiIntent::RequestSnapshot { .. } | LogsUiIntent::None => {}
                }
            }
        }
    }
    Ok(())
}

fn run_with_host(contract: &ShellContract, host_cmd: &[String]) -> Result<(), String> {
    let palette = contract.resolved_palette()?;
    let secret = generate_ephemeral_secret();
    let broker = ShellControlBroker::bind("logs-host-1", secret, None)
        .map_err(|err| format!("failed to bind loopback broker: {err}"))?;
    let env_map = broker.launch_env().as_env_map();

    let mut child = Command::new(&host_cmd[0])
        .args(&host_cmd[1..])
        .envs(&env_map)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|err| format!("failed to spawn host {:?}: {err}", host_cmd[0]))?;

    let session = match broker.accept_authenticated(Duration::from_secs(15)) {
        Ok(session) => session,
        Err(err) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("host authentication failed: {err}"));
        }
    };

    let mut state = LogsViewState::new();
    let initial = session
        .request_logs_snapshot(true, Duration::from_secs(5))
        .map_err(|err| format!("initial logs.snapshot.request failed: {err}"))?;
    state.apply_snapshot(initial);

    let mut guard = TerminalGuard::enter().map_err(|e| e.to_string())?;
    let mut run_result: Result<(), String> = Ok(());

    loop {
        if let Some(evt) = session.take_logs_changed() {
            if state.note_changed_event(&evt) {
                match session.request_logs_snapshot(false, Duration::from_secs(5)) {
                    Ok(snap) => state.apply_snapshot(snap),
                    Err(err) => {
                        state.notice = Some(TransientNotice {
                            text: format!("Snapshot sync failed: {err}"),
                            is_error: true,
                        });
                    }
                }
            }
        }

        if let Err(err) = guard
            .terminal
            .draw(|frame| render_logs_view(&state, contract, &palette, frame))
        {
            run_result = Err(err.to_string());
            break;
        }

        match event::poll(Duration::from_millis(25)) {
            Ok(true) => match event::read() {
                Ok(Event::Key(key)) => match state.handle_key_event(key, contract) {
                    LogsUiIntent::Quit => break,
                    LogsUiIntent::SendCommand(cmd) => {
                        match session.send_logs_command(&cmd, Duration::from_secs(5)) {
                            Ok(reply) => state.apply_command_response(reply),
                            Err(err) => {
                                state.notice = Some(TransientNotice {
                                    text: format!("Host error: {err}"),
                                    is_error: true,
                                });
                            }
                        }
                    }
                    LogsUiIntent::RequestSnapshot { reseed } => {
                        match session.request_logs_snapshot(reseed, Duration::from_secs(5)) {
                            Ok(snap) => state.apply_snapshot(snap),
                            Err(err) => {
                                state.notice = Some(TransientNotice {
                                    text: format!("Snapshot failed: {err}"),
                                    is_error: true,
                                });
                            }
                        }
                    }
                    LogsUiIntent::None => {}
                },
                Ok(_) => {}
                Err(err) => {
                    run_result = Err(err.to_string());
                    break;
                }
            },
            Ok(false) => {}
            Err(err) => {
                run_result = Err(err.to_string());
                break;
            }
        }
    }

    drop(guard);
    let _ = child.kill();
    let _ = child.wait();
    run_result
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
        eprintln!("  tldw-shell -- <host command...>");
        std::process::exit(0);
    }

    let result = if args[0] == "--demo" {
        run_demo(&contract)
    } else if args[0] == "--" && args.len() > 1 {
        run_with_host(&contract, &args[1..])
    } else {
        Err("unrecognized arguments; pass --demo or -- <host command...>".to_string())
    };

    if let Err(err) = result {
        eprintln!("tldw-shell: {err}");
        std::process::exit(1);
    }
}
