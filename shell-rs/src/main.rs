//! Standalone ratatui Logs view preview binary (ADR-385 Rule 5 Step 3).
//!
//! Renders the Logs view offline using the canonical populated fixture
//! (`--demo`, zero host process, zero profile I/O). Live host spawning,
//! quiet start, 120 s bounded shutdown, and terminal handoff belong to
//! Step 4 once the Python host implements `logs.*` and ADR-385 Rule 6 gates pass.

use std::env;
use std::io::{self, Write};
use std::time::{Duration, Instant};

use ratatui::crossterm::event::{self, Event};

use tldw_shell::contract::ShellContract;
use tldw_shell::logs_view::{
    encode_osc52_clipboard, render_logs_view, LogsUiIntent, LogsViewState, TransientNotice,
};
use tldw_shell::protocol::{ControlMessage, LogsSnapshotResponse};

const DEMO_SNAPSHOT_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/logs/logs_snapshot_response_populated.json");

struct TerminalGuard;

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        ratatui::restore();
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
        std::process::exit(0);
    }

    let result = if args[0] == "--demo" && args.len() == 1 {
        run_demo(&contract)
    } else {
        Err("unrecognized arguments; pass --demo".to_string())
    };

    if let Err(err) = result {
        eprintln!("tldw-shell: {err}");
        std::process::exit(1);
    }
}
