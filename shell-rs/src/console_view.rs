//! Ratatui Console destination view (ADR-385 Rule 5 Step 3 & Rule 4/8 Q6).
//!
//! Pure UI state + rendering: owns only transient client-side state (active
//! focus pane, chat selection, transcript scroll offset, follow-tail flag,
//! composer draft, in-flight Q6 reply-tail cursor/prefix digest, and expiring
//! receipt/status notice). All durable data, provider calls, tool permissions,
//! and command custody stay in the Python host (ADR-385 Rule 1).

use std::time::Instant;

use ratatui::{
    crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers},
    layout::{Constraint, Direction, Layout, Rect},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph},
    Frame,
};
use serde_json::{json, Value};

use crate::chrome::{render_shell_footer, render_shell_nav_bar, resolve_destination_shortcut};
use crate::console_protocol::{
    ConsoleChangedEvent, ConsoleChatSummary, ConsoleMessageRow, ConsoleReceipt, ConsoleReplyTail,
    ConsoleReplyTailRequest, ConsoleSnapshot, ConsoleSnapshotRequest, ConsoleTarget,
    ConsoleTicketRequest, MAX_REPLY_TAIL_CHARS,
};
use crate::contract::{ResolvedPalette, ShellContract};
use crate::logs_view::{matches_binding_key, sanitize_display_line, TransientNotice};
use crate::protocol::validate_console_json_budget;

/// Default chunk size requested per Q6 `console.reply_tail.request` (Unicode scalars).
pub const DEFAULT_REPLY_TAIL_CHUNK_CHARS: u32 = 2048;

/// Maximum composer draft length in Unicode scalar values.
///
/// Bounded at 8,192 characters so even worst-case 6-byte escaped non-ASCII
/// text (`8192 * 6 = 49,152`) stays well inside the 64 KiB `console.*` JSON
/// budget alongside target and revision metadata.
pub const MAX_COMPOSER_DRAFT_CHARS: usize = 8_192;

/// Which pane currently owns keyboard focus inside the Console destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsoleFocusPane {
    Chats,
    Transcript,
    Composer,
}

/// High-level action the Console view requests the event loop / transport to run.
#[derive(Debug, Clone, PartialEq)]
pub enum ConsoleUiIntent {
    None,
    RequestSnapshot(ConsoleSnapshotRequest),
    RequestReplyTail(ConsoleReplyTailRequest),
    SubmitCommand {
        action: String,
        target: Value,
        payload: Value,
    },
    SwitchDestination(String),
    Quit,
}

/// Client-side Q6 reply-tail stitching state for the currently streaming message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveReplyTailState {
    pub target: ConsoleTarget,
    pub message_id: String,
    pub role: String,
    pub status: String,
    pub content: String,
    /// Number of Unicode scalar values currently held in `content`.
    pub char_len: u64,
    pub total_chars: u64,
    /// Last authoritative SHA-256 prefix digest returned by `console.reply_tail.response`.
    pub prefix_sha256: Option<String>,
    pub has_more: bool,
    pub last_sequence: u64,
}

impl ActiveReplyTailState {
    pub fn build_request(&self, max_chars: u32) -> ConsoleReplyTailRequest {
        let bounded = max_chars.clamp(1, MAX_REPLY_TAIL_CHARS);
        ConsoleReplyTailRequest {
            target: self.target.clone(),
            message_id: self.message_id.clone(),
            after_offset: Some(self.char_len),
            max_chars: Some(bounded),
            expected_prefix_sha256: self.prefix_sha256.clone(),
        }
    }
}

/// Client-side state for the Ratatui Console destination.
#[derive(Debug, Clone)]
pub struct ConsoleViewState {
    pub snapshot: Option<ConsoleSnapshot>,
    /// Retained chat catalog across targeted snapshots (which only return 1 chat row).
    pub discovered_chats: Vec<ConsoleChatSummary>,
    pub selected_chat_index: usize,
    pub selected_target: Option<ConsoleTarget>,
    pub focus: ConsoleFocusPane,
    pub composer_draft: String,
    pub viewport_height: usize,
    pub viewport_width: usize,
    pub scroll_offset: usize,
    pub follow_tail: bool,
    pub latest_known_sequence: u64,
    pub pending_snapshot_refresh: bool,
    /// Set after host-level mutations like `open` so the next snapshot uses discovery (`target: None`).
    pub pending_discovery_refresh: bool,
    pub pending_reply_tail: bool,
    pub active_reply_tail: Option<ActiveReplyTailState>,
    pub last_receipt: Option<ConsoleReceipt>,
    pub notice: Option<TransientNotice>,
    pub attention_badge: Option<String>,
}

impl Default for ConsoleViewState {
    fn default() -> Self {
        Self {
            snapshot: None,
            discovered_chats: Vec::new(),
            selected_chat_index: 0,
            selected_target: None,
            focus: ConsoleFocusPane::Composer,
            composer_draft: String::new(),
            viewport_height: 18,
            viewport_width: 72,
            scroll_offset: 0,
            follow_tail: true,
            latest_known_sequence: 0,
            pending_snapshot_refresh: false,
            pending_discovery_refresh: false,
            pending_reply_tail: false,
            active_reply_tail: None,
            last_receipt: None,
            notice: None,
            attention_badge: None,
        }
    }
}

impl ConsoleViewState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Expire the transient notice once its deadline has elapsed.
    pub fn expire_notice_if_needed(&mut self, now: Instant) {
        if let Some(notice) = &self.notice {
            if notice.expires_at.is_some_and(|exp| now >= exp) {
                self.notice = None;
            }
        }
    }

    /// Return the currently selected chat summary row from the retained chat catalog.
    pub fn selected_chat(&self) -> Option<&ConsoleChatSummary> {
        self.discovered_chats.get(self.selected_chat_index)
    }

    /// Build a `ConsoleTarget` for the selected live chat, returning `None` for
    /// saved non-live discovery rows (never leaking a previously selected live target).
    pub fn selected_live_target(&self) -> Option<ConsoleTarget> {
        if let Some(chat) = self.selected_chat() {
            return target_from_chat_summary(chat);
        }
        None
    }

    /// Build a `ConsoleSnapshotRequest` targeting the active live chat, or discovery
    /// (`target: None`) when `pending_discovery_refresh` is set or no live chat is selected.
    pub fn build_snapshot_request(&self, limit: u32) -> ConsoleSnapshotRequest {
        let target = if self.pending_discovery_refresh {
            None
        } else {
            self.selected_live_target()
        };
        ConsoleSnapshotRequest {
            target,
            cursor: None,
            limit: Some(limit.clamp(1, 100)),
            receipt_cursor: None,
        }
    }

    /// Build the next Q6 `console.reply_tail.request` when incremental tail
    /// stitching is pending or `has_more` is set.
    pub fn next_reply_tail_request(&self) -> Option<ConsoleReplyTailRequest> {
        let tail = self.active_reply_tail.as_ref()?;
        if !self.pending_reply_tail && !tail.has_more {
            return None;
        }
        Some(tail.build_request(DEFAULT_REPLY_TAIL_CHUNK_CHARS))
    }

    /// Drop in-flight Q6 tail state after a reply-tail RPC error so the next
    /// reconcile tick unconditionally runs snapshot recovery (never livelocking on `has_more`).
    pub fn clear_reply_tail_for_snapshot_recovery(&mut self) {
        self.active_reply_tail = None;
        self.pending_reply_tail = false;
        self.pending_snapshot_refresh = true;
    }

    /// Apply an authoritative `ConsoleSnapshot` from the host.
    ///
    /// Ignores stale sequences (unless `snapshot.reset_required` is set),
    /// merges targeted single-chat snapshots into `discovered_chats` without
    /// wiping other live/saved chats, and synchronizes Q6 reply-tail state.
    pub fn apply_snapshot(&mut self, snapshot: ConsoleSnapshot) {
        if let Some(current) = &self.snapshot {
            if !snapshot.reset_required && snapshot.sequence < current.sequence {
                self.pending_snapshot_refresh = self.latest_known_sequence > current.sequence;
                return;
            }
        }

        if snapshot.reset_required {
            // Authoritative reset snapshot establishes the new sequence baseline so
            // mismatched upstream publisher counters cannot leave `pending_snapshot_refresh` stuck.
            self.latest_known_sequence = snapshot.sequence;
            self.pending_snapshot_refresh = false;
        } else {
            self.latest_known_sequence = self.latest_known_sequence.max(snapshot.sequence);
            self.pending_snapshot_refresh = self.latest_known_sequence > snapshot.sequence;
        }

        let is_discovery = self.pending_discovery_refresh
            || self.discovered_chats.is_empty()
            || snapshot.chats.is_empty()
            || snapshot.chats.len() > 1
            || snapshot.chats.iter().any(|c| !c.live);
        if is_discovery {
            self.discovered_chats = snapshot.chats.clone();
            self.pending_discovery_refresh = false;
        } else {
            for incoming in &snapshot.chats {
                if let Some(existing) = self
                    .discovered_chats
                    .iter_mut()
                    .find(|c| same_chat_row(c, incoming))
                {
                    *existing = incoming.clone();
                } else {
                    self.discovered_chats.push(incoming.clone());
                }
            }
        }

        // Preserve selected chat by live incarnation or conversation_id when possible.
        if let Some(prev_target) = &self.selected_target {
            if let Some(idx) = self.discovered_chats.iter().position(|c| {
                c.live
                    && c.session_id.as_deref() == Some(prev_target.session_id.as_str())
                    && c.incarnation_id.as_deref() == Some(prev_target.incarnation_id.as_str())
            }) {
                self.selected_chat_index = idx;
            } else if !self.discovered_chats.is_empty() {
                self.selected_chat_index = self
                    .selected_chat_index
                    .min(self.discovered_chats.len() - 1);
            } else {
                self.selected_chat_index = 0;
            }
        } else if !self.discovered_chats.is_empty() {
            if self.selected_chat_index >= self.discovered_chats.len() {
                self.selected_chat_index = self
                    .discovered_chats
                    .iter()
                    .position(|c| c.live)
                    .unwrap_or(0);
            } else if self.snapshot.is_none() {
                self.selected_chat_index = self
                    .discovered_chats
                    .iter()
                    .position(|c| c.live)
                    .unwrap_or(0);
            }
        } else {
            self.selected_chat_index = 0;
        }

        self.selected_target = self
            .discovered_chats
            .get(self.selected_chat_index)
            .and_then(target_from_chat_summary);

        // Update global attention badge from pending decisions across known chats + snapshot.
        let pending_decisions: u64 = self
            .discovered_chats
            .iter()
            .filter_map(|c| c.pending_decision_count)
            .sum::<u64>()
            .max(snapshot.decisions.len() as u64);
        self.attention_badge = if pending_decisions > 0 {
            Some(format!("! {pending_decisions} approval"))
        } else {
            None
        };

        // Sync or seed Q6 active reply-tail state from `latest_message`.
        if let Some(latest) = &snapshot.latest_message {
            let latest_target = ConsoleTarget {
                server_epoch: latest.server_epoch.clone(),
                console_id: latest.console_id.clone(),
                session_id: latest.session_id.clone(),
                incarnation_id: latest.incarnation_id.clone(),
                turn_id: None,
                run_id: None,
                handle_id: None,
                round_id: None,
            };
            let matches_existing = !snapshot.reset_required
                && self.active_reply_tail.as_ref().is_some_and(|existing| {
                    same_chat_target(&existing.target, &latest_target)
                        && existing.message_id == latest.message_id
                        && latest.total_chars >= existing.char_len
                });
            if matches_existing {
                if let Some(existing) = self.active_reply_tail.as_mut() {
                    existing.status = latest.status.clone();
                    existing.total_chars = existing.total_chars.max(latest.total_chars);
                    existing.last_sequence = existing.last_sequence.max(snapshot.sequence);
                    if latest.total_chars > existing.char_len {
                        existing.has_more = true;
                        self.pending_reply_tail = true;
                    } else if latest.status == "streaming" {
                        self.pending_reply_tail = true;
                    }
                }
            } else if latest.offset == 0 {
                // Full prefix arrived in snapshot; seed Q6 tracker at exact char_len.
                let chars = latest.content.chars().count() as u64;
                let has_more = chars < latest.total_chars;
                self.active_reply_tail = Some(ActiveReplyTailState {
                    target: latest_target,
                    message_id: latest.message_id.clone(),
                    role: latest.role.clone(),
                    status: latest.status.clone(),
                    content: latest.content.clone(),
                    char_len: chars,
                    total_chars: latest.total_chars,
                    prefix_sha256: None,
                    has_more,
                    last_sequence: snapshot.sequence,
                });
                self.pending_reply_tail = has_more || latest.status == "streaming";
            } else {
                // Snapshot carried a truncated suffix (`offset > 0`); pull full prefix via Q6 tail.
                self.active_reply_tail = Some(ActiveReplyTailState {
                    target: latest_target,
                    message_id: latest.message_id.clone(),
                    role: latest.role.clone(),
                    status: latest.status.clone(),
                    content: String::new(),
                    char_len: 0,
                    total_chars: latest.total_chars,
                    prefix_sha256: None,
                    has_more: latest.total_chars > 0,
                    last_sequence: snapshot.sequence,
                });
                self.pending_reply_tail = true;
            }
        } else {
            self.active_reply_tail = None;
            self.pending_reply_tail = false;
        }

        self.snapshot = Some(snapshot);
        if self.follow_tail {
            self.scroll_offset = usize::MAX;
        }
    }

    /// Record a content-free `console.changed` push event from the host (ADR-385 Q6).
    ///
    /// - If `reset_required == Some(true)` or no active streaming tail is tracked,
    ///   marks `pending_snapshot_refresh = true`.
    /// - If a streaming reply tail is active and `reset_required != Some(true)`,
    ///   triggers an immediate incremental `console.reply_tail.request` first so
    ///   streaming tokens stitch without waiting on a full snapshot round-trip.
    pub fn note_changed_event(&mut self, event: &ConsoleChangedEvent) -> bool {
        let current_seq = self.snapshot.as_ref().map_or(0, |s| s.sequence);
        self.latest_known_sequence = self.latest_known_sequence.max(event.sequence);

        if event.reset_required == Some(true) {
            self.pending_snapshot_refresh = true;
            self.pending_reply_tail = false;
            return true;
        }

        let tail_stale = self
            .active_reply_tail
            .as_ref()
            .is_some_and(|t| event.sequence > t.last_sequence);

        if event.sequence > current_seq || tail_stale {
            if self
                .active_reply_tail
                .as_ref()
                .is_some_and(|t| t.status == "streaming" || t.has_more)
            {
                self.pending_reply_tail = true;
            } else {
                self.pending_snapshot_refresh = true;
            }
            return true;
        }
        false
    }

    /// Stitch an authoritative `ConsoleReplyTail` (ADR-385 Q6) into the transcript.
    ///
    /// Guards against:
    /// - Cross-chat tails that do not match the currently selected live target.
    /// - Stale sequence replies (`!reset_required && tail.sequence < existing.last_sequence`).
    /// - Non-contiguous offsets (falls back cleanly to a full snapshot instead of corrupting).
    /// - Non-text `console.changed` events while streaming (e.g., mid-stream approval
    ///   decisions where `delta == ""`, `!has_more`, `tail.sequence > snap.sequence`),
    ///   which schedule `pending_snapshot_refresh = true` so approval badges surface immediately.
    pub fn apply_reply_tail(&mut self, tail: ConsoleReplyTail) {
        self.latest_known_sequence = self.latest_known_sequence.max(tail.sequence);
        let tail_target = ConsoleTarget {
            server_epoch: tail.server_epoch.clone(),
            console_id: tail.console_id.clone(),
            session_id: tail.session_id.clone(),
            incarnation_id: tail.incarnation_id.clone(),
            turn_id: None,
            run_id: None,
            handle_id: None,
            round_id: None,
        };

        // Ignore tails belonging to a different chat incarnation.
        if let Some(selected) = &self.selected_target {
            if !same_chat_target(selected, &tail_target) {
                return;
            }
        }

        // Ignore stale tail responses unless the host explicitly requires a reset.
        if let Some(existing) = &self.active_reply_tail {
            if !tail.reset_required
                && same_chat_target(&existing.target, &tail_target)
                && existing.message_id == tail.message_id
                && tail.sequence < existing.last_sequence
            {
                return;
            }
        }

        let prev_snap_seq = self.snapshot.as_ref().map_or(0, |s| s.sequence);

        let next_content = match &self.active_reply_tail {
            Some(existing)
                if same_chat_target(&existing.target, &tail_target)
                    && existing.message_id == tail.message_id
                    && !tail.reset_required
                    && tail.offset == existing.char_len =>
            {
                let mut combined = existing.content.clone();
                combined.push_str(&tail.delta);
                combined
            }
            _ if tail.offset == 0 => tail.delta.clone(),
            _ => {
                // Unexpected non-contiguous offset: fall back to authoritative snapshot.
                self.clear_reply_tail_for_snapshot_recovery();
                return;
            }
        };

        let final_char_len = next_content.chars().count() as u64;
        if final_char_len != tail.offset + tail.delta.chars().count() as u64 {
            // Never store a mismatched `prefix_sha256` against truncated/corrupted content.
            self.clear_reply_tail_for_snapshot_recovery();
            return;
        }

        // Reflect the stitched content directly into the matching snapshot message row
        // (or append a live row if it was not yet present in `snapshot.messages`).
        if let Some(snap) = self.snapshot.as_mut() {
            if let Some(row) = snap
                .messages
                .iter_mut()
                .rev()
                .find(|m| m.message_id == tail.message_id && m.session_id == tail.session_id)
            {
                row.content = next_content.clone();
                row.status = Some(tail.status.clone());
                row.offset = 0;
                row.complete = tail.status != "streaming" && !tail.has_more;
            } else {
                snap.messages.push(ConsoleMessageRow {
                    server_epoch: Some(tail.server_epoch.clone()),
                    console_id: Some(tail.console_id.clone()),
                    session_id: tail.session_id.clone(),
                    incarnation_id: Some(tail.incarnation_id.clone()),
                    message_id: tail.message_id.clone(),
                    role: tail.role.clone(),
                    status: Some(tail.status.clone()),
                    content: next_content.clone(),
                    offset: 0,
                    complete: tail.status != "streaming" && !tail.has_more,
                    revision: None,
                });
            }
            if let Some(latest) = snap.latest_message.as_mut() {
                if latest.message_id == tail.message_id && latest.session_id == tail.session_id {
                    latest.content = next_content.clone();
                    latest.status = tail.status.clone();
                    latest.offset = 0;
                    latest.total_chars = tail.total_chars;
                }
            }
        }

        let still_has_more = tail.has_more;
        let finished_stream = tail.status != "streaming" && !tail.has_more;
        let non_text_sequence_bump = tail.delta.is_empty()
            && !tail.has_more
            && !tail.reset_required
            && tail.sequence > prev_snap_seq;

        self.active_reply_tail = Some(ActiveReplyTailState {
            target: tail_target,
            message_id: tail.message_id,
            role: tail.role,
            status: tail.status,
            content: next_content,
            char_len: final_char_len,
            total_chars: tail.total_chars,
            prefix_sha256: Some(tail.prefix_sha256),
            has_more: still_has_more,
            last_sequence: tail.sequence,
        });
        self.pending_reply_tail = still_has_more;
        if finished_stream || non_text_sequence_bump {
            // Reconcile non-message sections (approval decisions, fleet, revisions, final status).
            self.pending_snapshot_refresh = true;
        }
        if self.follow_tail {
            self.scroll_offset = usize::MAX;
        }
    }

    /// Record a host-issued `ConsoleReceipt` after submitting a ticketed command.
    ///
    /// Clears `composer_draft` only once a `send` command is accepted/pending/queued/applied
    /// so refusals (e.g. stale `expected_revisions`) or transport errors never lose user input.
    pub fn apply_receipt(&mut self, receipt: ConsoleReceipt) {
        let is_error = matches!(receipt.state.as_str(), "refused" | "outcome_unknown");
        let detail = match &receipt.reason {
            Some(reason) if !reason.is_empty() => {
                format!("{} {} ({reason})", receipt.action, receipt.state)
            }
            _ => format!("{} {}", receipt.action, receipt.state),
        };
        self.notice = Some(if is_error {
            TransientNotice::error(detail)
        } else {
            TransientNotice::info(detail)
        });
        if matches!(
            receipt.state.as_str(),
            "pending" | "accepted" | "queued" | "applied"
        ) {
            if receipt.action == "send" {
                self.composer_draft.clear();
            }
            if receipt.action == "open" || receipt.action == "create" {
                self.selected_target = None;
                self.pending_discovery_refresh = true;
            }
            self.pending_snapshot_refresh = true;
        }
        self.last_receipt = Some(receipt);
    }

    /// Build a validated `send` target & payload for the selected live chat with
    /// its exact 5 native `expected_revisions` fence and 64 KiB JSON budget check.
    pub fn build_send_command(&self, text: &str) -> Result<(Value, Value), String> {
        let chat = self
            .selected_chat()
            .ok_or_else(|| "No chat selected; wait for snapshot".to_string())?;
        if !chat.live {
            return Err("Selected chat is archived; press Enter in Chats to open it".to_string());
        }
        let target = target_from_chat_summary(chat)
            .ok_or_else(|| "Selected chat is missing live target identity".to_string())?;
        let revisions = chat
            .expected_revisions
            .as_ref()
            .ok_or_else(|| "Selected chat is missing expected_revisions".to_string())?;
        let target_val = serde_json::to_value(target)
            .map_err(|err| format!("failed to serialize ConsoleTarget: {err}"))?;
        let rev_val = serde_json::to_value(revisions)
            .map_err(|err| format!("failed to serialize expected_revisions: {err}"))?;
        let payload = json!({
            "text": text,
            "expected_revisions": rev_val,
        });
        let ticket_envelope = json!({
            "request": {
                "action": "send",
                "target": target_val,
                "payload": payload,
            }
        });
        validate_console_json_budget(&ticket_envelope).map_err(|_| {
            "Message exceeds the 64 KiB Console wire payload budget; shorten draft".to_string()
        })?;
        Ok((target_val, payload))
    }

    /// Helper to construct a validated `ConsoleTicketRequest` from a `SubmitCommand` intent.
    pub fn ticket_request_for(
        action: impl Into<String>,
        target: Value,
        payload: Value,
    ) -> ConsoleTicketRequest {
        ConsoleTicketRequest {
            action: action.into(),
            target,
            payload,
        }
    }

    /// Scroll transcript vertically by `delta` lines.
    pub fn scroll_transcript_by(&mut self, delta: isize, total_lines: usize) {
        let max_scroll = total_lines.saturating_sub(self.viewport_height.max(1));
        let cur = self.scroll_offset.min(max_scroll);
        let next = if delta < 0 {
            cur.saturating_sub(delta.unsigned_abs())
        } else {
            cur.saturating_add(delta as usize).min(max_scroll)
        };
        self.scroll_offset = next;
        self.follow_tail = next >= max_scroll;
    }

    /// Handle one keyboard event using global `ShellContract` bindings + Console pane controls.
    pub fn handle_key_event(&mut self, key: KeyEvent, contract: &ShellContract) -> ConsoleUiIntent {
        if key.kind == KeyEventKind::Release {
            return ConsoleUiIntent::None;
        }

        // Global quit shortcut from shell_contract.json (e.g. ctrl+q) + Ctrl+C.
        let quit_key = contract
            .keybindings
            .global
            .iter()
            .find(|b| b.action == "quit")
            .map_or("ctrl+q", |b| b.key.as_str());
        if matches_binding_key(&key, quit_key)
            || (key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL))
        {
            return ConsoleUiIntent::Quit;
        }

        // Global destination shortcuts (from shell_contract.json) switch destinations even while focused.
        if let Some(dest_id) = resolve_destination_shortcut(key, contract) {
            if dest_id != "console" {
                return ConsoleUiIntent::SwitchDestination(dest_id.to_string());
            }
            return ConsoleUiIntent::None;
        }

        // Tab cycles focus across Composer -> Chats -> Transcript -> Composer.
        if key.code == KeyCode::Tab && key.modifiers == KeyModifiers::NONE {
            self.focus = match self.focus {
                ConsoleFocusPane::Composer => ConsoleFocusPane::Chats,
                ConsoleFocusPane::Chats => ConsoleFocusPane::Transcript,
                ConsoleFocusPane::Transcript => ConsoleFocusPane::Composer,
            };
            return ConsoleUiIntent::None;
        }
        if key.code == KeyCode::BackTab {
            self.focus = match self.focus {
                ConsoleFocusPane::Composer => ConsoleFocusPane::Transcript,
                ConsoleFocusPane::Chats => ConsoleFocusPane::Composer,
                ConsoleFocusPane::Transcript => ConsoleFocusPane::Chats,
            };
            return ConsoleUiIntent::None;
        }

        match self.focus {
            ConsoleFocusPane::Composer => self.handle_composer_key(key),
            ConsoleFocusPane::Chats => self.handle_chats_key(key),
            ConsoleFocusPane::Transcript => self.handle_transcript_key(key),
        }
    }

    fn handle_composer_key(&mut self, key: KeyEvent) -> ConsoleUiIntent {
        match key.code {
            KeyCode::Esc => {
                self.focus = ConsoleFocusPane::Transcript;
                ConsoleUiIntent::None
            }
            KeyCode::Enter if key.modifiers == KeyModifiers::NONE => {
                let text = self.composer_draft.trim().to_string();
                if text.is_empty() {
                    return ConsoleUiIntent::None;
                }
                match self.build_send_command(&text) {
                    Ok((target, payload)) => ConsoleUiIntent::SubmitCommand {
                        action: "send".to_string(),
                        target,
                        payload,
                    },
                    Err(msg) => {
                        self.notice = Some(TransientNotice::error(msg));
                        ConsoleUiIntent::None
                    }
                }
            }
            KeyCode::Backspace => {
                self.composer_draft.pop();
                ConsoleUiIntent::None
            }
            KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.composer_draft.clear();
                ConsoleUiIntent::None
            }
            KeyCode::Char(ch)
                if !key.modifiers.intersects(
                    KeyModifiers::CONTROL
                        | KeyModifiers::ALT
                        | KeyModifiers::SUPER
                        | KeyModifiers::META,
                ) =>
            {
                if !ch.is_control()
                    && self.composer_draft.chars().count() < MAX_COMPOSER_DRAFT_CHARS
                {
                    self.composer_draft.push(ch);
                }
                ConsoleUiIntent::None
            }
            _ => ConsoleUiIntent::None,
        }
    }

    fn handle_chats_key(&mut self, key: KeyEvent) -> ConsoleUiIntent {
        let count = self.discovered_chats.len();
        match (key.code, key.modifiers) {
            (KeyCode::Char('q'), KeyModifiers::NONE) => ConsoleUiIntent::Quit,
            (KeyCode::Char('i'), KeyModifiers::NONE) => {
                self.focus = ConsoleFocusPane::Composer;
                ConsoleUiIntent::None
            }
            (KeyCode::Char('r'), KeyModifiers::NONE) => {
                ConsoleUiIntent::RequestSnapshot(self.build_snapshot_request(50))
            }
            // j/k/Up/Down only move selection (read-only snapshot for live chats, never mutating `open`).
            (KeyCode::Up | KeyCode::Char('k'), KeyModifiers::NONE) if count > 0 => {
                if self.selected_chat_index > 0 {
                    self.selected_chat_index -= 1;
                    return self.select_highlighted_chat(false);
                }
                ConsoleUiIntent::None
            }
            (KeyCode::Down | KeyCode::Char('j'), KeyModifiers::NONE) if count > 0 => {
                if self.selected_chat_index + 1 < count {
                    self.selected_chat_index += 1;
                    return self.select_highlighted_chat(false);
                }
                ConsoleUiIntent::None
            }
            // Enter explicitly opens a saved chat or refreshes the selected live chat.
            (KeyCode::Enter, KeyModifiers::NONE) if count > 0 => self.select_highlighted_chat(true),
            _ => ConsoleUiIntent::None,
        }
    }

    fn select_highlighted_chat(&mut self, allow_open_saved: bool) -> ConsoleUiIntent {
        let Some(chat) = self.selected_chat().cloned() else {
            return ConsoleUiIntent::None;
        };
        if let Some(target) = target_from_chat_summary(&chat) {
            self.selected_target = Some(target.clone());
            self.active_reply_tail = None;
            self.pending_reply_tail = false;
            self.follow_tail = true;
            self.scroll_offset = usize::MAX;
            return ConsoleUiIntent::RequestSnapshot(ConsoleSnapshotRequest {
                target: Some(target),
                cursor: None,
                limit: Some(50),
                receipt_cursor: None,
            });
        }
        // Saved non-live chat: clear `selected_target` immediately so no action leaks to prior live chat.
        self.selected_target = None;
        self.active_reply_tail = None;
        self.pending_reply_tail = false;
        if allow_open_saved {
            if let (Some(snap), Some(conv_id)) = (&self.snapshot, &chat.conversation_id) {
                return ConsoleUiIntent::SubmitCommand {
                    action: "open".to_string(),
                    target: json!({
                        "server_epoch": snap.server_epoch,
                        "console_id": snap.console_id,
                    }),
                    payload: json!({ "conversation_id": conv_id }),
                };
            }
        }
        ConsoleUiIntent::None
    }

    fn handle_transcript_key(&mut self, key: KeyEvent) -> ConsoleUiIntent {
        let total = self.rendered_transcript_line_count();
        match (key.code, key.modifiers) {
            (KeyCode::Char('q'), KeyModifiers::NONE) => ConsoleUiIntent::Quit,
            (KeyCode::Char('i') | KeyCode::Enter, KeyModifiers::NONE) => {
                self.focus = ConsoleFocusPane::Composer;
                ConsoleUiIntent::None
            }
            (KeyCode::Char('r'), KeyModifiers::NONE) => {
                ConsoleUiIntent::RequestSnapshot(self.build_snapshot_request(50))
            }
            (KeyCode::Char('s'), KeyModifiers::NONE) => {
                if let Some(target) = self.selected_live_target() {
                    if let Ok(target_val) = serde_json::to_value(target) {
                        return ConsoleUiIntent::SubmitCommand {
                            action: "stop".to_string(),
                            target: target_val,
                            payload: json!({}),
                        };
                    }
                }
                ConsoleUiIntent::None
            }
            (KeyCode::Up | KeyCode::Char('k'), KeyModifiers::NONE) => {
                self.scroll_transcript_by(-1, total);
                ConsoleUiIntent::None
            }
            (KeyCode::Down | KeyCode::Char('j'), KeyModifiers::NONE) => {
                self.scroll_transcript_by(1, total);
                ConsoleUiIntent::None
            }
            (KeyCode::PageUp, _) => {
                let page = isize::try_from(self.viewport_height.max(1)).unwrap_or(isize::MAX);
                self.scroll_transcript_by(-page, total);
                ConsoleUiIntent::None
            }
            (KeyCode::PageDown, _) => {
                let page = isize::try_from(self.viewport_height.max(1)).unwrap_or(isize::MAX);
                self.scroll_transcript_by(page, total);
                ConsoleUiIntent::None
            }
            (KeyCode::Home | KeyCode::Char('g'), KeyModifiers::NONE) => {
                self.scroll_offset = 0;
                self.follow_tail = total <= self.viewport_height.max(1);
                ConsoleUiIntent::None
            }
            (KeyCode::End, _) | (KeyCode::Char('G'), KeyModifiers::SHIFT | KeyModifiers::NONE) => {
                self.scroll_offset = total.saturating_sub(self.viewport_height.max(1));
                self.follow_tail = true;
                ConsoleUiIntent::None
            }
            _ => ConsoleUiIntent::None,
        }
    }

    fn rendered_transcript_line_count(&self) -> usize {
        let Some(snap) = &self.snapshot else {
            return 0;
        };
        let wrap_cols = self.viewport_width.saturating_sub(3).max(12);
        let mut count = 0usize;
        for msg in &snap.messages {
            // Header line + wrapped content lines + blank separator.
            count += 1;
            if msg.content.is_empty() {
                count += 1;
            } else {
                for raw_line in msg.content.lines() {
                    let clean = sanitize_display_line(raw_line);
                    let chars = clean.chars().count().max(1);
                    count += chars.div_ceil(wrap_cols);
                }
            }
            count += 1;
        }
        count
    }
}

fn same_chat_target(a: &ConsoleTarget, b: &ConsoleTarget) -> bool {
    a.server_epoch == b.server_epoch
        && a.console_id == b.console_id
        && a.session_id == b.session_id
        && a.incarnation_id == b.incarnation_id
}

fn same_chat_row(a: &ConsoleChatSummary, b: &ConsoleChatSummary) -> bool {
    if a.live && b.live {
        return a.session_id.is_some()
            && a.session_id == b.session_id
            && a.incarnation_id == b.incarnation_id;
    }
    a.conversation_id.is_some() && a.conversation_id == b.conversation_id
}

fn target_from_chat_summary(chat: &ConsoleChatSummary) -> Option<ConsoleTarget> {
    if !chat.live {
        return None;
    }
    Some(ConsoleTarget {
        server_epoch: chat.server_epoch.clone()?,
        console_id: chat.console_id.clone()?,
        session_id: chat.session_id.clone()?,
        incarnation_id: chat.incarnation_id.clone()?,
        turn_id: chat.turn_id.clone(),
        run_id: chat.run_id.clone(),
        handle_id: None,
        round_id: None,
    })
}

fn wrap_sanitized_text(text: &str, max_chars: usize) -> Vec<String> {
    let clean = sanitize_display_line(text);
    if clean.is_empty() {
        return vec![String::new()];
    }
    let width = max_chars.max(1);
    let mut out = Vec::new();
    let mut buf = String::new();
    let mut count = 0usize;
    for ch in clean.chars() {
        buf.push(ch);
        count += 1;
        if count >= width {
            out.push(std::mem::take(&mut buf));
            count = 0;
        }
    }
    if !buf.is_empty() {
        out.push(buf);
    }
    out
}

/// Render the full Ratatui Console destination using shared ADR-385 shell chrome
/// and `ShellContract` semantic colors.
pub fn render_console_view(
    state: &mut ConsoleViewState,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
) {
    render_console_view_with_attention(state, None, contract, palette, frame);
}

/// Render the Ratatui Console destination with an optional shell-wide attention
/// badge override (e.g. Logs error count when Console has no pending approvals).
pub fn render_console_view_with_attention(
    state: &mut ConsoleViewState,
    global_attention: Option<&str>,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
) {
    let area = frame.area();
    let vertical = Layout::vertical([
        Constraint::Length(1), // Shared top nav bar
        Constraint::Min(6),    // Main split (chat rail + transcript)
        Constraint::Length(3), // Composer input box
        Constraint::Length(1), // Status + receipt/notice line
        Constraint::Length(1), // Shared footer hints
    ])
    .split(area);

    let badge = state.attention_badge.as_deref().or(global_attention);
    render_shell_nav_bar("console", badge, contract, palette, frame, vertical[0]);

    // Responsive split: show chat rail when width >= 72, full-width transcript below.
    let transcript_area = if vertical[1].width >= 72 {
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Length(26), Constraint::Min(40)])
            .split(vertical[1]);
        render_chats_rail(state, palette, frame, cols[0]);
        cols[1]
    } else {
        vertical[1]
    };

    let inner_height = usize::from(transcript_area.height.saturating_sub(2)).max(1);
    let inner_width = usize::from(transcript_area.width.saturating_sub(2)).max(16);
    state.viewport_height = inner_height;
    state.viewport_width = inner_width;
    render_transcript(state, palette, frame, transcript_area);
    render_composer(state, palette, frame, vertical[2]);
    render_status_bar(state, palette, frame, vertical[3]);
    render_console_footer(state, contract, palette, frame, vertical[4]);
}

fn render_chats_rail(
    state: &ConsoleViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let focused = state.focus == ConsoleFocusPane::Chats;
    let border_color = if focused {
        palette.focus_accent
    } else {
        palette.border
    };
    let block = Block::default()
        .title(" Chats ")
        .borders(Borders::ALL)
        .border_style(Style::default().fg(border_color))
        .style(Style::default().bg(palette.panel).fg(palette.text_primary));

    if state.snapshot.is_none() {
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                " Connecting...",
                Style::default().fg(palette.text_muted),
            )))
            .block(block),
            area,
        );
        return;
    }

    if state.discovered_chats.is_empty() {
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                " No chats",
                Style::default().fg(palette.text_muted),
            )))
            .block(block),
            area,
        );
        return;
    }

    let inner_rows = usize::from(area.height.saturating_sub(2)).max(1);
    let start = if state.selected_chat_index >= inner_rows {
        state.selected_chat_index + 1 - inner_rows
    } else {
        0
    };
    let end = (start + inner_rows).min(state.discovered_chats.len());
    let mut lines: Vec<Line<'_>> = Vec::with_capacity(end - start);
    for (idx, chat) in state
        .discovered_chats
        .iter()
        .enumerate()
        .skip(start)
        .take(end - start)
    {
        let is_selected = idx == state.selected_chat_index;
        let marker = if chat.live {
            if chat.status.as_deref() == Some("streaming") {
                "*"
            } else {
                ">"
            }
        } else {
            "o"
        };
        let title = sanitize_display_line(&chat.title);
        let style = if is_selected {
            Style::default()
                .bg(palette.focus_bg)
                .fg(palette.focus_fg)
                .add_modifier(Modifier::BOLD)
        } else if chat.live {
            Style::default().fg(palette.text_primary)
        } else {
            Style::default().fg(palette.text_muted)
        };
        lines.push(Line::from(Span::styled(
            format!(" {marker} {title}"),
            style,
        )));
    }
    frame.render_widget(Paragraph::new(lines).block(block), area);
}

fn render_transcript(
    state: &mut ConsoleViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let focused = state.focus == ConsoleFocusPane::Transcript;
    let border_color = if focused {
        palette.focus_accent
    } else {
        palette.border
    };
    let header_title = state
        .selected_chat()
        .map(|c| format!(" Console — {} ", sanitize_display_line(&c.title)))
        .unwrap_or_else(|| " Console ".to_string());
    let block = Block::default()
        .title(header_title)
        .borders(Borders::ALL)
        .border_style(Style::default().fg(border_color))
        .style(
            Style::default()
                .bg(palette.surface)
                .fg(palette.text_primary),
        );

    let Some(snap) = &state.snapshot else {
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                " Waiting for initial Console snapshot from host...",
                Style::default().fg(palette.text_muted),
            )))
            .block(block),
            area,
        );
        return;
    };

    if snap.messages.is_empty() {
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                " No messages yet. Type in the composer and press Enter to send.",
                Style::default().fg(palette.text_muted),
            )))
            .block(block),
            area,
        );
        return;
    }

    let wrap_cols = state.viewport_width.saturating_sub(3).max(12);
    let mut all_lines: Vec<Line<'_>> = Vec::new();
    for msg in &snap.messages {
        let (role_label, role_color) = match msg.role.as_str() {
            "user" => ("You", palette.focus_accent),
            "assistant" => ("Assistant", palette.status_ready_readable),
            "tool" => ("Tool", palette.status_warning_readable),
            other => (other, palette.text_muted),
        };
        let streaming_badge = if msg.status.as_deref() == Some("streaming") || !msg.complete {
            " [streaming]"
        } else {
            ""
        };
        all_lines.push(Line::from(vec![
            Span::styled(
                format!(" {role_label}"),
                Style::default().fg(role_color).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                streaming_badge.to_string(),
                Style::default().fg(palette.value_fg),
            ),
        ]));
        if msg.content.is_empty() {
            all_lines.push(Line::from(Span::styled(
                "   ...",
                Style::default().fg(palette.text_muted),
            )));
        } else {
            for raw_line in msg.content.lines() {
                for segment in wrap_sanitized_text(raw_line, wrap_cols) {
                    all_lines.push(Line::from(Span::styled(
                        format!("   {segment}"),
                        Style::default().fg(palette.text_primary),
                    )));
                }
            }
        }
        all_lines.push(Line::from(""));
    }

    let total = all_lines.len();
    let visible = state.viewport_height.max(1);
    let max_scroll = total.saturating_sub(visible);
    if state.follow_tail || state.scroll_offset > max_scroll {
        state.scroll_offset = max_scroll;
    }
    let start = state.scroll_offset.min(max_scroll);
    let end = (start + visible).min(total);
    let slice: Vec<Line<'_>> = all_lines
        .into_iter()
        .skip(start)
        .take(end - start)
        .collect();

    frame.render_widget(Paragraph::new(slice).block(block), area);
}

fn render_composer(
    state: &ConsoleViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let focused = state.focus == ConsoleFocusPane::Composer;
    let border_color = if focused {
        palette.focus_accent
    } else {
        palette.border
    };
    let cursor = if focused { "_" } else { "" };
    let inner_width = usize::from(area.width.saturating_sub(2));
    let text = if state.composer_draft.is_empty() && !focused {
        " Press i or Tab to compose a message...".to_string()
    } else {
        let clean = sanitize_display_line(&state.composer_draft);
        // Reserve 4 columns for " > " prefix and trailing cursor so typed tail stays visible.
        let visible_cap = inner_width.saturating_sub(4).max(1);
        let char_count = clean.chars().count();
        let tail: String = if char_count > visible_cap {
            clean.chars().skip(char_count - visible_cap).collect()
        } else {
            clean
        };
        format!(" > {tail}{cursor}")
    };
    let style = if state.composer_draft.is_empty() && !focused {
        Style::default().fg(palette.text_muted)
    } else {
        Style::default().fg(palette.text_primary)
    };
    let block = Block::default()
        .title(" Composer (Enter: send) ")
        .borders(Borders::ALL)
        .border_style(Style::default().fg(border_color))
        .style(
            Style::default()
                .bg(palette.surface_sunken)
                .fg(palette.text_primary),
        );
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(text, style))).block(block),
        area,
    );
}

fn render_status_bar(
    state: &ConsoleViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let mut spans: Vec<Span<'_>> = Vec::new();
    match &state.snapshot {
        Some(snap) => {
            let admit = if snap.execution_admitted {
                "admitted"
            } else {
                "read-only"
            };
            spans.push(Span::styled(
                format!(
                    " seq={}  chats={}  [{admit}]",
                    snap.sequence,
                    state.discovered_chats.len()
                ),
                Style::default().fg(palette.text_muted),
            ));
        }
        None => {
            spans.push(Span::styled(
                " Connecting to Console host...",
                Style::default().fg(palette.text_muted),
            ));
        }
    }

    if let Some(tail) = &state.active_reply_tail {
        if tail.status == "streaming" || tail.has_more {
            spans.push(Span::styled(
                format!("  [tail {}/{} chars]", tail.char_len, tail.total_chars),
                Style::default().fg(palette.value_fg),
            ));
        }
    }

    if let Some(notice) = &state.notice {
        let color = if notice.is_error {
            palette.status_error_readable
        } else {
            palette.status_ready_readable
        };
        spans.push(Span::styled(
            format!("  |  {}", sanitize_display_line(&notice.text)),
            Style::default().fg(color).add_modifier(Modifier::BOLD),
        ));
    }

    let line = Paragraph::new(Line::from(spans))
        .style(Style::default().bg(palette.panel).fg(palette.text_primary));
    frame.render_widget(line, area);
}

fn render_console_footer(
    state: &ConsoleViewState,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let hints: &[(&str, &str)] = match state.focus {
        ConsoleFocusPane::Composer => &[
            ("Enter", "send"),
            ("Esc", "transcript"),
            ("Tab", "next pane"),
        ],
        ConsoleFocusPane::Chats => &[
            ("j/k", "select"),
            ("Enter", "open"),
            ("i", "compose"),
            ("r", "refresh"),
            ("Tab", "next pane"),
        ],
        ConsoleFocusPane::Transcript => &[
            ("j/k", "scroll"),
            ("G", "tail"),
            ("i", "compose"),
            ("s", "stop"),
            ("r", "refresh"),
            ("Tab", "next pane"),
        ],
    };
    render_shell_footer(hints, contract, palette, frame, area);
}
