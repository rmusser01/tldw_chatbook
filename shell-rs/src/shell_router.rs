//! Unified multi-destination Ratatui shell router (ADR-385 Rule 5 Step 4).
//!
//! Owns both migrated Ratatui destinations (`Console` / `"chat"` and `Logs` /
//! `"logs"`) over a single authenticated `ShellControlSession`:
//! - Switches active views cleanly via generated `ShellContract` shortcuts
//!   (`F2` Console, `F8` Logs, compatibility shortcuts) while preserving each
//!   view's transient client state (scroll, draft, selection, filter).
//! - Keeps background `console.changed` and `logs.changed` push events coalesced
//!   and reconciles the active destination immediately (and the newly activated
//!   destination on switch) without cross-destination starvation.
//! - Surfaces global attention badges (pending Console approvals take priority
//!   even while viewing Logs; Logs error count surfaces when no approvals wait).

use std::time::Instant;

use ratatui::{crossterm::event::KeyEvent, Frame};
use serde_json::Value;

use crate::console_protocol::{
    ConsoleChangedEvent, ConsoleReceipt, ConsoleReplyTail, ConsoleReplyTailRequest,
    ConsoleSnapshot, ConsoleSnapshotRequest,
};
use crate::console_view::{render_console_view, ConsoleUiIntent, ConsoleViewState};
use crate::contract::{ResolvedPalette, ShellContract};
use crate::logs_view::{
    render_logs_view_with_attention, LogsUiIntent, LogsViewState, TransientNotice,
};
use crate::protocol::{
    LogsChangedEvent, LogsCommandRequest, LogsCommandResponse, LogsSnapshotResponse,
};

/// Destinations currently native to the Ratatui shell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeDestination {
    Console,
    Logs,
}

impl NativeDestination {
    pub fn destination_id(self) -> &'static str {
        match self {
            Self::Console => "console",
            Self::Logs => "logs",
        }
    }

    pub fn from_destination_id(id: &str) -> Option<Self> {
        match id {
            "console" | "chat" => Some(Self::Console),
            "logs" => Some(Self::Logs),
            _ => None,
        }
    }
}

/// Unified action emitted by `ShellAppState::handle_key_event`.
#[derive(Debug, Clone, PartialEq)]
pub enum ShellUiIntent {
    None,
    ConsoleSnapshot(ConsoleSnapshotRequest),
    ConsoleReplyTail(ConsoleReplyTailRequest),
    ConsoleCommand {
        action: String,
        target: Value,
        payload: Value,
    },
    LogsSnapshot {
        reseed: bool,
    },
    LogsCommand(LogsCommandRequest),
    /// User requested a destination not yet migrated to Ratatui (Textual handoff boundary).
    UnmigratedDestination(String),
    Quit,
}

/// Multi-destination Ratatui shell state spanning Console + Logs over one host session.
#[derive(Debug, Clone)]
pub struct ShellAppState {
    pub active: NativeDestination,
    pub console: ConsoleViewState,
    pub logs: LogsViewState,
}

impl Default for ShellAppState {
    fn default() -> Self {
        Self::new(NativeDestination::Console)
    }
}

impl ShellAppState {
    pub fn new(start: NativeDestination) -> Self {
        Self {
            active: start,
            console: ConsoleViewState::new(),
            logs: LogsViewState::new(),
        }
    }

    /// Global attention badge visible in the shared top nav bar across all views.
    ///
    /// Pending Console approvals (ADR-385 Rule 3 / ADR-236) take precedence over
    /// Logs error counts so an approval raised while viewing Logs is never hidden.
    pub fn global_attention_badge(&self) -> Option<String> {
        if let Some(badge) = &self.console.attention_badge {
            return Some(badge.clone());
        }
        self.logs
            .snapshot
            .as_ref()
            .filter(|s| s.error_count > 0)
            .map(|s| format!("{} err", s.error_count))
    }

    /// Expire transient notices on both views and return `true` if either cleared.
    pub fn expire_notices_if_needed(&mut self, now: Instant) -> bool {
        let had_console = self.console.notice.is_some();
        let had_logs = self.logs.notice.is_some();
        self.console.expire_notice_if_needed(now);
        self.logs.expire_notice_if_needed(now);
        (had_console && self.console.notice.is_none()) || (had_logs && self.logs.notice.is_none())
    }

    /// Take pending OSC 52 clipboard text from whichever destination produced it.
    pub fn take_pending_clipboard(&mut self) -> Option<String> {
        self.logs.take_pending_clipboard()
    }

    /// Record a `console.changed` push event even when Logs is active.
    pub fn note_console_changed(&mut self, event: &ConsoleChangedEvent) -> bool {
        self.console.note_changed_event(event)
    }

    /// Record a `logs.changed` push event even when Console is active.
    pub fn note_logs_changed(&mut self, event: &LogsChangedEvent) -> bool {
        self.logs.note_changed_event(event)
    }

    pub fn apply_console_snapshot(&mut self, snapshot: ConsoleSnapshot) {
        self.console.apply_snapshot(snapshot);
    }

    pub fn apply_console_reply_tail(&mut self, tail: ConsoleReplyTail) {
        self.console.apply_reply_tail(tail);
    }

    pub fn apply_console_receipt(&mut self, receipt: ConsoleReceipt) {
        self.console.apply_receipt(receipt);
    }

    pub fn apply_logs_snapshot(&mut self, snapshot: LogsSnapshotResponse) {
        self.logs.apply_snapshot(snapshot);
    }

    pub fn apply_logs_command_response(&mut self, response: LogsCommandResponse) {
        self.logs.apply_command_response(response);
    }

    /// Switch active native destination and return any immediate catch-up intent
    /// needed if the target destination has no snapshot yet or has pending updates.
    pub fn switch_to(&mut self, dest: NativeDestination) -> ShellUiIntent {
        if self.active == dest {
            return ShellUiIntent::None;
        }
        self.active = dest;
        match dest {
            NativeDestination::Console => {
                if self.console.snapshot.is_none() || self.console.pending_snapshot_refresh {
                    ShellUiIntent::ConsoleSnapshot(self.console.build_snapshot_request(50))
                } else if let Some(tail_req) = self.console.next_reply_tail_request() {
                    ShellUiIntent::ConsoleReplyTail(tail_req)
                } else {
                    ShellUiIntent::None
                }
            }
            NativeDestination::Logs => {
                if self.logs.snapshot.is_none() {
                    ShellUiIntent::LogsSnapshot { reseed: true }
                } else if self.logs.pending_reconcile {
                    ShellUiIntent::LogsSnapshot { reseed: false }
                } else {
                    ShellUiIntent::None
                }
            }
        }
    }

    /// Whether the active destination (or a background Console approval check) has
    /// immediate reconcile work runnable right now.
    pub fn has_immediate_work(&self) -> bool {
        match self.active {
            NativeDestination::Console => {
                self.console.pending_snapshot_refresh
                    || self.console.next_reply_tail_request().is_some()
            }
            NativeDestination::Logs => {
                // Keep Console snapshot reconciled in background when `console.changed`
                // arrived while viewing Logs so approval badges stay live (Rule 3).
                self.logs.pending_reconcile || self.console.pending_snapshot_refresh
            }
        }
    }

    /// Set a transient error notice on the currently active destination.
    pub fn set_active_error(&mut self, msg: impl Into<String>) {
        let notice = TransientNotice::error(msg);
        match self.active {
            NativeDestination::Console => self.console.notice = Some(notice),
            NativeDestination::Logs => self.logs.notice = Some(notice),
        }
    }

    /// Set a transient info notice on the currently active destination.
    pub fn set_active_info(&mut self, msg: impl Into<String>) {
        let notice = TransientNotice::info(msg);
        match self.active {
            NativeDestination::Console => self.console.notice = Some(notice),
            NativeDestination::Logs => self.logs.notice = Some(notice),
        }
    }

    /// Dispatch a keyboard event to the active destination and handle native switching.
    pub fn handle_key_event(&mut self, key: KeyEvent, contract: &ShellContract) -> ShellUiIntent {
        match self.active {
            NativeDestination::Console => match self.console.handle_key_event(key, contract) {
                ConsoleUiIntent::None => ShellUiIntent::None,
                ConsoleUiIntent::Quit => ShellUiIntent::Quit,
                ConsoleUiIntent::RequestSnapshot(req) => ShellUiIntent::ConsoleSnapshot(req),
                ConsoleUiIntent::RequestReplyTail(req) => ShellUiIntent::ConsoleReplyTail(req),
                ConsoleUiIntent::SubmitCommand {
                    action,
                    target,
                    payload,
                } => ShellUiIntent::ConsoleCommand {
                    action,
                    target,
                    payload,
                },
                ConsoleUiIntent::SwitchDestination(dest_id) => {
                    self.route_destination_id(&dest_id, contract)
                }
            },
            NativeDestination::Logs => match self.logs.handle_key_event(key, contract) {
                LogsUiIntent::None => ShellUiIntent::None,
                LogsUiIntent::Quit => ShellUiIntent::Quit,
                LogsUiIntent::RequestSnapshot { reseed } => ShellUiIntent::LogsSnapshot { reseed },
                LogsUiIntent::SendCommand(cmd) => ShellUiIntent::LogsCommand(cmd),
                LogsUiIntent::SwitchDestination(dest_id) => {
                    self.route_destination_id(&dest_id, contract)
                }
            },
        }
    }

    fn route_destination_id(&mut self, dest_id: &str, contract: &ShellContract) -> ShellUiIntent {
        if let Some(native) = NativeDestination::from_destination_id(dest_id) {
            return self.switch_to(native);
        }
        let label = contract
            .destination(dest_id)
            .map_or(dest_id, |d| d.label.as_str());
        self.set_active_info(format!(
            "'{label}' stays on Textual host (terminal handoff required)"
        ));
        ShellUiIntent::UnmigratedDestination(dest_id.to_string())
    }
}

/// Render the active destination of `ShellAppState` using shared `ShellContract` tokens
/// and unified global attention badge.
pub fn render_shell_app(
    state: &mut ShellAppState,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
) {
    let global_badge = state.global_attention_badge();
    match state.active {
        NativeDestination::Console => {
            // Temporarily surface Logs error badge in nav bar if Console has no pending approvals.
            let saved = state.console.attention_badge.clone();
            if saved.is_none() {
                state.console.attention_badge = global_badge;
            }
            render_console_view(&mut state.console, contract, palette, frame);
            state.console.attention_badge = saved;
        }
        NativeDestination::Logs => {
            render_logs_view_with_attention(
                &mut state.logs,
                global_badge.as_deref(),
                contract,
                palette,
                frame,
            );
        }
    }
}
