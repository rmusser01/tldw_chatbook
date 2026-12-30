//! Pure Ratatui Schedules destination view (`Ctrl+7`, ADR-385 Rule 5 Step 3).
//!
//! Renders the unified Queue, Automation Results inbox, and Sync Conflicts
//! workbench strictly from `SchedulesSnapshotResponse` using generated
//! `ShellContract` `$ds-*` tokens and shared chrome. Owns only transient UI
//! state (focus, scroll offsets, inline filter/create/confirm drafts); all
//! durable state and mutations live in Python's `SchedulesViewService`
//! (ADR-385 Rule 1).

use std::time::Instant;

use ratatui::{
    crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers},
    layout::{Constraint, Direction, Layout, Rect},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph, Wrap},
    Frame,
};

use crate::chrome::{render_shell_footer, render_shell_nav_bar, resolve_destination_shortcut};
use crate::contract::{ResolvedPalette, ShellContract};
use crate::logs_view::{matches_binding_key, sanitize_display_line, TransientNotice};
use crate::schedules_protocol::{
    ScheduleConflictDetailPayload, ScheduleQueueDetailPayload, ScheduleResultDetailPayload,
    SchedulesChangedEvent, SchedulesCommandRequest, SchedulesCommandResponse,
    SchedulesSnapshotResponse, MAX_SCHEDULES_QUERY_CHARS, MAX_SCHEDULES_TITLE_CHARS,
};

/// Minimum width for side-by-side List + Inspector split layout.
const SPLIT_MIN_WIDTH: u16 = 96;
/// Minimum height for side-by-side List + Inspector split layout.
const SPLIT_MIN_HEIGHT: u16 = 14;
/// Minimum height for stacked List-over-Inspector layout.
const STACKED_MIN_HEIGHT: u16 = 16;

/// Active pane focus within the Schedules workbench.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SchedulesPaneFocus {
    #[default]
    List,
    Inspector,
}

/// Responsive layout mode chosen from content area dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchedulesLayoutMode {
    Split,
    Stacked,
    ListOnly,
}

/// Compute the responsive Schedules layout mode for the given content area.
pub fn schedules_layout_mode(width: u16, height: u16) -> SchedulesLayoutMode {
    if width >= SPLIT_MIN_WIDTH && height >= SPLIT_MIN_HEIGHT {
        SchedulesLayoutMode::Split
    } else if height >= STACKED_MIN_HEIGHT {
        SchedulesLayoutMode::Stacked
    } else {
        SchedulesLayoutMode::ListOnly
    }
}

/// Transient inline interaction mode on the Schedules view.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum SchedulesInputMode {
    #[default]
    Normal,
    FilterEdit,
    NewReminder {
        draft: String,
    },
    ConfirmDelete {
        row_id: String,
        title: String,
        action_label: String,
    },
}

/// Action emitted by `SchedulesViewState::handle_key_event`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchedulesUiIntent {
    None,
    RequestSnapshot { refresh: bool },
    SendCommand(Box<SchedulesCommandRequest>),
    SwitchDestination(String),
    Quit,
}

/// Transient client-side state for the Ratatui Schedules view.
#[derive(Debug, Clone)]
pub struct SchedulesViewState {
    pub snapshot: Option<SchedulesSnapshotResponse>,
    pub latest_known_revision: u64,
    pub pending_reconcile: bool,
    pub needs_host_refresh: bool,
    pub focus: SchedulesPaneFocus,
    pub last_layout_mode: SchedulesLayoutMode,
    pub mode: SchedulesInputMode,
    pub filter_draft: String,
    pub list_scroll: usize,
    pub inspector_scroll: usize,
    pub notice: Option<TransientNotice>,
}

impl Default for SchedulesViewState {
    fn default() -> Self {
        Self::new()
    }
}

impl SchedulesViewState {
    pub fn new() -> Self {
        Self {
            snapshot: None,
            latest_known_revision: 0,
            pending_reconcile: false,
            needs_host_refresh: false,
            focus: SchedulesPaneFocus::List,
            last_layout_mode: SchedulesLayoutMode::Split,
            mode: SchedulesInputMode::Normal,
            filter_draft: String::new(),
            list_scroll: 0,
            inspector_scroll: 0,
            notice: None,
        }
    }

    pub fn expire_notice_if_needed(&mut self, now: Instant) {
        if self
            .notice
            .as_ref()
            .and_then(|n| n.expires_at)
            .is_some_and(|exp| now >= exp)
        {
            self.notice = None;
        }
    }

    /// Record a content-free `schedules.changed` push event.
    pub fn note_changed_event(&mut self, event: &SchedulesChangedEvent) -> bool {
        let prev_known = self.latest_known_revision;
        self.latest_known_revision = self.latest_known_revision.max(event.revision);
        let rendered_rev = self.snapshot.as_ref().map_or(0, |s| s.revision);
        if event.revision > prev_known || event.revision > rendered_rev {
            self.pending_reconcile = true;
            true
        } else {
            false
        }
    }

    pub fn apply_snapshot(&mut self, snapshot: SchedulesSnapshotResponse) {
        self.apply_snapshot_with_refresh(snapshot, false);
    }

    pub fn apply_snapshot_with_refresh(
        &mut self,
        snapshot: SchedulesSnapshotResponse,
        was_refresh: bool,
    ) {
        self.latest_known_revision = self.latest_known_revision.max(snapshot.revision);
        if let Some(current) = &self.snapshot {
            if snapshot.revision < current.revision {
                self.pending_reconcile =
                    self.latest_known_revision > current.revision || self.needs_host_refresh;
                return;
            }
        }

        let (prev_view, prev_chip, prev_filter, prev_selected) = match &self.snapshot {
            Some(prev) => (
                prev.view.clone(),
                prev.chip.clone(),
                prev.filter_text.clone(),
                prev.selected_row_id.clone(),
            ),
            None => (String::new(), String::new(), String::new(), String::new()),
        };

        let view_changed = prev_view != snapshot.view;
        let filter_changed = prev_chip != snapshot.chip || prev_filter != snapshot.filter_text;
        let selection_changed = prev_selected != snapshot.selected_row_id;

        if view_changed || filter_changed {
            self.list_scroll = 0;
        }
        if view_changed || selection_changed {
            self.inspector_scroll = 0;
        }

        // Reconcile stale inline prompts against background snapshot updates.
        match &self.mode {
            SchedulesInputMode::ConfirmDelete { row_id, .. } => {
                let still_exists = snapshot.view == "queue"
                    && snapshot.queue_rows.iter().any(|r| r.row_id == *row_id);
                let locked_by_detail = snapshot
                    .selected_queue_detail
                    .as_ref()
                    .is_some_and(|d| d.row_id == *row_id && !d.can_delete);
                if !still_exists || locked_by_detail {
                    self.mode = SchedulesInputMode::Normal;
                }
            }
            SchedulesInputMode::NewReminder { .. } => {
                if !snapshot.capabilities.can_create_reminder {
                    self.mode = SchedulesInputMode::Normal;
                }
            }
            SchedulesInputMode::FilterEdit => {
                if snapshot.view == "conflicts" {
                    self.mode = SchedulesInputMode::Normal;
                }
            }
            SchedulesInputMode::Normal => {}
        }

        if !matches!(self.mode, SchedulesInputMode::FilterEdit) {
            self.filter_draft = snapshot.filter_text.clone();
        }

        if was_refresh {
            self.needs_host_refresh = false;
        }
        self.pending_reconcile =
            self.latest_known_revision > snapshot.revision || self.needs_host_refresh;
        self.snapshot = Some(snapshot);
    }

    pub fn apply_command_response(&mut self, response: SchedulesCommandResponse) {
        if response.revision > self.latest_known_revision {
            self.latest_known_revision = response.revision;
        }
        if let Some(snap) = response.snapshot {
            let is_refresh = response.action == "refresh" || response.action == "apply_nav_context";
            self.apply_snapshot_with_refresh(snap, is_refresh);
        } else if response.accepted
            || self
                .snapshot
                .as_ref()
                .is_none_or(|s| self.latest_known_revision > s.revision)
        {
            self.pending_reconcile = true;
        }

        if !response.message.is_empty() {
            let clean = sanitize_display_line(&response.message);
            if !clean.is_empty() {
                self.notice = Some(match response.severity.as_str() {
                    "error" => TransientNotice::error(clean),
                    _ => TransientNotice::info(clean),
                });
            }
        } else if !response.accepted {
            let reason = response
                .reason
                .as_deref()
                .map(sanitize_display_line)
                .filter(|r| !r.is_empty())
                .unwrap_or_else(|| "declined".to_string());
            self.notice = Some(TransientNotice::info(format!(
                "Action '{}' declined ({reason})",
                sanitize_display_line(&response.action)
            )));
        }
    }

    pub fn snap_focus_for_layout(&mut self, layout_mode: SchedulesLayoutMode) {
        self.last_layout_mode = layout_mode;
        if layout_mode == SchedulesLayoutMode::ListOnly
            && self.focus == SchedulesPaneFocus::Inspector
        {
            self.focus = SchedulesPaneFocus::List;
        }
    }

    /// Translate one terminal key event into a `SchedulesUiIntent`.
    pub fn handle_key_event(
        &mut self,
        key: KeyEvent,
        contract: &ShellContract,
    ) -> SchedulesUiIntent {
        if key.kind == KeyEventKind::Release {
            return SchedulesUiIntent::None;
        }

        let quit_key = contract
            .keybindings
            .global
            .iter()
            .find(|b| b.action == "quit")
            .map_or("ctrl+q", |b| b.key.as_str());
        if matches_binding_key(&key, quit_key)
            || (key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL))
        {
            return SchedulesUiIntent::Quit;
        }

        let in_text_input = matches!(
            self.mode,
            SchedulesInputMode::FilterEdit | SchedulesInputMode::NewReminder { .. }
        );
        let is_plain_char = matches!(key.code, KeyCode::Char(_))
            && !key.modifiers.contains(KeyModifiers::CONTROL)
            && !key.modifiers.contains(KeyModifiers::ALT);

        if !(in_text_input && is_plain_char) {
            if let Some(dest) = resolve_destination_shortcut(key, contract) {
                if dest != "schedules" {
                    return SchedulesUiIntent::SwitchDestination(dest.to_string());
                }
                return SchedulesUiIntent::None;
            }
        }

        match self.mode.clone() {
            SchedulesInputMode::FilterEdit => self.handle_filter_key(key),
            SchedulesInputMode::NewReminder { draft } => self.handle_new_reminder_key(key, draft),
            SchedulesInputMode::ConfirmDelete { row_id, .. } => {
                self.handle_confirm_delete_key(key, row_id)
            }
            SchedulesInputMode::Normal => self.handle_normal_key(key),
        }
    }

    fn handle_filter_key(&mut self, key: KeyEvent) -> SchedulesUiIntent {
        let has_ctrl_or_alt = key.modifiers.contains(KeyModifiers::CONTROL)
            || key.modifiers.contains(KeyModifiers::ALT);
        match key.code {
            KeyCode::Esc if !has_ctrl_or_alt => {
                self.mode = SchedulesInputMode::Normal;
                self.filter_draft = self
                    .snapshot
                    .as_ref()
                    .map_or_else(String::new, |s| s.filter_text.clone());
                SchedulesUiIntent::None
            }
            KeyCode::Enter if !has_ctrl_or_alt => {
                self.mode = SchedulesInputMode::Normal;
                let query = self.filter_draft.trim().to_string();
                SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::set_filter(query)))
            }
            KeyCode::Backspace if !has_ctrl_or_alt => {
                self.filter_draft.pop();
                SchedulesUiIntent::None
            }
            KeyCode::Char(ch) if !has_ctrl_or_alt && !ch.is_control() => {
                if self.filter_draft.chars().count() < MAX_SCHEDULES_QUERY_CHARS {
                    self.filter_draft.push(ch);
                }
                SchedulesUiIntent::None
            }
            _ => SchedulesUiIntent::None,
        }
    }

    fn handle_new_reminder_key(&mut self, key: KeyEvent, mut draft: String) -> SchedulesUiIntent {
        let has_ctrl_or_alt = key.modifiers.contains(KeyModifiers::CONTROL)
            || key.modifiers.contains(KeyModifiers::ALT);
        match key.code {
            KeyCode::Esc if !has_ctrl_or_alt => {
                self.mode = SchedulesInputMode::Normal;
                SchedulesUiIntent::None
            }
            KeyCode::Enter if !has_ctrl_or_alt => {
                let trimmed = draft.trim();
                if trimmed.is_empty() {
                    self.notice = Some(TransientNotice::info("Reminder title cannot be empty."));
                    return SchedulesUiIntent::None;
                }
                let (title_part, cron_part) = match trimmed.split_once('|') {
                    Some((t, c)) => (t.trim(), Some(c.trim()).filter(|s| !s.is_empty())),
                    None => (trimmed, None),
                };
                if title_part.is_empty() {
                    self.notice = Some(TransientNotice::info("Reminder title cannot be empty."));
                    return SchedulesUiIntent::None;
                }
                if let Some(cron_str) = cron_part {
                    if cron_str.len() > 128 {
                        self.notice = Some(TransientNotice::error(
                            "Cron expression exceeds 128-byte wire limit.",
                        ));
                        return SchedulesUiIntent::None;
                    }
                }
                let title = title_part
                    .chars()
                    .take(MAX_SCHEDULES_TITLE_CHARS)
                    .collect::<String>();
                let cron = cron_part.map(ToOwned::to_owned);
                let cmd = SchedulesCommandRequest::create_reminder(
                    title,
                    Some("recurring".to_string()),
                    cron,
                    None,
                );
                if let Err(err) = cmd.validate() {
                    self.notice = Some(TransientNotice::error(format!(
                        "Invalid reminder input: {}",
                        sanitize_display_line(&err.detail)
                    )));
                    return SchedulesUiIntent::None;
                }
                self.mode = SchedulesInputMode::Normal;
                SchedulesUiIntent::SendCommand(Box::new(cmd))
            }
            KeyCode::Backspace if !has_ctrl_or_alt => {
                draft.pop();
                self.mode = SchedulesInputMode::NewReminder { draft };
                SchedulesUiIntent::None
            }
            KeyCode::Char(ch) if !has_ctrl_or_alt && !ch.is_control() => {
                if draft.chars().count() < MAX_SCHEDULES_TITLE_CHARS {
                    draft.push(ch);
                }
                self.mode = SchedulesInputMode::NewReminder { draft };
                SchedulesUiIntent::None
            }
            _ => SchedulesUiIntent::None,
        }
    }

    fn handle_confirm_delete_key(&mut self, key: KeyEvent, row_id: String) -> SchedulesUiIntent {
        let has_ctrl_or_alt = key.modifiers.contains(KeyModifiers::CONTROL)
            || key.modifiers.contains(KeyModifiers::ALT);
        match key.code {
            KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter if !has_ctrl_or_alt => {
                self.mode = SchedulesInputMode::Normal;
                SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::delete_reminder(
                    row_id,
                )))
            }
            KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc if !has_ctrl_or_alt => {
                self.mode = SchedulesInputMode::Normal;
                SchedulesUiIntent::None
            }
            _ => SchedulesUiIntent::None,
        }
    }

    fn handle_normal_key(&mut self, key: KeyEvent) -> SchedulesUiIntent {
        let has_ctrl_or_alt = key.modifiers.contains(KeyModifiers::CONTROL)
            || key.modifiers.contains(KeyModifiers::ALT);

        match key.code {
            KeyCode::Tab | KeyCode::BackTab if !has_ctrl_or_alt => {
                if self.last_layout_mode != SchedulesLayoutMode::ListOnly {
                    self.focus = match self.focus {
                        SchedulesPaneFocus::List => SchedulesPaneFocus::Inspector,
                        SchedulesPaneFocus::Inspector => SchedulesPaneFocus::List,
                    };
                }
                SchedulesUiIntent::None
            }
            KeyCode::Esc if !has_ctrl_or_alt => {
                if self.focus == SchedulesPaneFocus::Inspector {
                    self.focus = SchedulesPaneFocus::List;
                    return SchedulesUiIntent::None;
                }
                let has_filter = self.snapshot.as_ref().is_some_and(|s| {
                    s.view != "conflicts" && (!s.filter_text.is_empty() || s.chip != "all")
                });
                if has_filter {
                    SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::simple(
                        "clear_filters",
                    )))
                } else {
                    SchedulesUiIntent::None
                }
            }
            KeyCode::Down if !has_ctrl_or_alt => self.handle_vertical_nav(1),
            KeyCode::Up if !has_ctrl_or_alt => self.handle_vertical_nav(-1),
            KeyCode::PageDown if !has_ctrl_or_alt => {
                if self.focus == SchedulesPaneFocus::Inspector {
                    self.inspector_scroll = self.inspector_scroll.saturating_add(8);
                    SchedulesUiIntent::None
                } else {
                    self.handle_vertical_nav(1)
                }
            }
            KeyCode::PageUp if !has_ctrl_or_alt => {
                if self.focus == SchedulesPaneFocus::Inspector {
                    self.inspector_scroll = self.inspector_scroll.saturating_sub(8);
                    SchedulesUiIntent::None
                } else {
                    self.handle_vertical_nav(-1)
                }
            }
            KeyCode::Enter if !has_ctrl_or_alt => self.handle_enter_key(),
            KeyCode::Char('q') if !has_ctrl_or_alt => SchedulesUiIntent::Quit,
            KeyCode::Char('j') if !has_ctrl_or_alt => self.handle_vertical_nav(1),
            KeyCode::Char('k') if !has_ctrl_or_alt => self.handle_vertical_nav(-1),
            KeyCode::Char('1') if !has_ctrl_or_alt => {
                SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::set_view("queue")))
            }
            KeyCode::Char('2') if !has_ctrl_or_alt => SchedulesUiIntent::SendCommand(Box::new(
                SchedulesCommandRequest::set_view("results"),
            )),
            KeyCode::Char('3') if !has_ctrl_or_alt => SchedulesUiIntent::SendCommand(Box::new(
                SchedulesCommandRequest::set_view("conflicts"),
            )),
            KeyCode::Char('c') if !has_ctrl_or_alt => self.cycle_queue_chip(),
            KeyCode::Char('/') if !has_ctrl_or_alt => {
                if self
                    .snapshot
                    .as_ref()
                    .is_some_and(|s| s.view == "conflicts")
                {
                    self.notice = Some(TransientNotice::info(
                        "Filtering applies to Queue and Results views.",
                    ));
                    return SchedulesUiIntent::None;
                }
                self.filter_draft = self
                    .snapshot
                    .as_ref()
                    .map_or_else(String::new, |s| s.filter_text.clone());
                self.mode = SchedulesInputMode::FilterEdit;
                SchedulesUiIntent::None
            }
            KeyCode::Char('r') if !has_ctrl_or_alt => {
                SchedulesUiIntent::RequestSnapshot { refresh: true }
            }
            KeyCode::Char('s') if !has_ctrl_or_alt => self.trigger_sync_now(),
            KeyCode::Char('n') if !has_ctrl_or_alt => self.start_new_reminder(),
            KeyCode::Char('p') | KeyCode::Char(' ') if !has_ctrl_or_alt => {
                self.toggle_selected_queue_row()
            }
            KeyCode::Char('g') if !has_ctrl_or_alt => self.run_selected_queue_row(),
            KeyCode::Char('d') if !has_ctrl_or_alt => self.duplicate_selected_queue_row(),
            KeyCode::Char('x') if !has_ctrl_or_alt => self.delete_or_dismiss_selected(),
            KeyCode::Char('m') if !has_ctrl_or_alt => self.toggle_selected_result_read(),
            KeyCode::Char('i') if !has_ctrl_or_alt => self.acknowledge_top_incident(),
            _ => SchedulesUiIntent::None,
        }
    }

    fn handle_vertical_nav(&mut self, delta: isize) -> SchedulesUiIntent {
        if self.focus == SchedulesPaneFocus::Inspector {
            if delta < 0 {
                self.inspector_scroll = self.inspector_scroll.saturating_sub(1);
            } else {
                self.inspector_scroll = self.inspector_scroll.saturating_add(1);
            }
            return SchedulesUiIntent::None;
        }
        let dir = if delta < 0 { "up" } else { "down" };
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::move_selection(dir)))
    }

    fn handle_enter_key(&mut self) -> SchedulesUiIntent {
        let Some(snap) = &self.snapshot else {
            return SchedulesUiIntent::None;
        };
        if snap.view == "results" {
            return self.toggle_selected_result_read();
        }
        if self.last_layout_mode != SchedulesLayoutMode::ListOnly
            && self.focus == SchedulesPaneFocus::List
        {
            self.focus = SchedulesPaneFocus::Inspector;
        }
        SchedulesUiIntent::None
    }

    fn cycle_queue_chip(&mut self) -> SchedulesUiIntent {
        let Some(snap) = &self.snapshot else {
            return SchedulesUiIntent::None;
        };
        if snap.view != "queue" {
            self.notice = Some(TransientNotice::info(
                "Status chips apply to the Queue view ([1]).",
            ));
            return SchedulesUiIntent::None;
        }
        let next = match snap.chip.as_str() {
            "all" => "active",
            "active" => "paused",
            "paused" => "completed",
            _ => "all",
        };
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::set_chip(next)))
    }

    fn trigger_sync_now(&mut self) -> SchedulesUiIntent {
        let Some(snap) = &self.snapshot else {
            return SchedulesUiIntent::None;
        };
        if !snap.capabilities.can_sync {
            self.notice = Some(TransientNotice::info(
                "Server sync is unavailable in local-only mode.",
            ));
            return SchedulesUiIntent::None;
        }
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::simple("sync_now")))
    }

    fn start_new_reminder(&mut self) -> SchedulesUiIntent {
        let Some(snap) = &self.snapshot else {
            return SchedulesUiIntent::None;
        };
        if !snap.capabilities.can_create_reminder {
            self.notice = Some(TransientNotice::info(
                "Scheduling service is unavailable for creating reminders.",
            ));
            return SchedulesUiIntent::None;
        }
        self.mode = SchedulesInputMode::NewReminder {
            draft: String::new(),
        };
        SchedulesUiIntent::None
    }

    fn toggle_selected_queue_row(&mut self) -> SchedulesUiIntent {
        let Some(snap) = &self.snapshot else {
            return SchedulesUiIntent::None;
        };
        if snap.view != "queue" {
            return SchedulesUiIntent::None;
        }
        let Some(detail) = &snap.selected_queue_detail else {
            self.notice = Some(TransientNotice::info("Select a scheduled item first."));
            return SchedulesUiIntent::None;
        };
        if !detail.can_toggle {
            let reason = if !detail.transfer_locked_reason.is_empty() {
                sanitize_display_line(&detail.transfer_locked_reason)
            } else {
                "Selected item cannot be toggled right now.".to_string()
            };
            self.notice = Some(TransientNotice::info(reason));
            return SchedulesUiIntent::None;
        }
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::toggle_enabled(
            detail.row_id.clone(),
        )))
    }

    fn run_selected_queue_row(&mut self) -> SchedulesUiIntent {
        let Some(snap) = &self.snapshot else {
            return SchedulesUiIntent::None;
        };
        if snap.view != "queue" {
            return SchedulesUiIntent::None;
        }
        let Some(detail) = &snap.selected_queue_detail else {
            self.notice = Some(TransientNotice::info("Select a scheduled item first."));
            return SchedulesUiIntent::None;
        };
        if !detail.can_run_now {
            let reason = if !detail.run_now_reason.is_empty() {
                sanitize_display_line(&detail.run_now_reason)
            } else {
                "Manual run is unavailable for the selected item.".to_string()
            };
            self.notice = Some(TransientNotice::info(reason));
            return SchedulesUiIntent::None;
        }
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::run_now(
            detail.row_id.clone(),
        )))
    }

    fn duplicate_selected_queue_row(&mut self) -> SchedulesUiIntent {
        let Some(snap) = &self.snapshot else {
            return SchedulesUiIntent::None;
        };
        if snap.view != "queue" {
            return SchedulesUiIntent::None;
        }
        let Some(detail) = &snap.selected_queue_detail else {
            self.notice = Some(TransientNotice::info("Select a scheduled item first."));
            return SchedulesUiIntent::None;
        };
        if !detail.can_duplicate {
            self.notice = Some(TransientNotice::info(
                "Duplicating this item type is not supported.",
            ));
            return SchedulesUiIntent::None;
        }
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::duplicate_row(
            detail.row_id.clone(),
        )))
    }

    fn delete_or_dismiss_selected(&mut self) -> SchedulesUiIntent {
        let Some(snap) = &self.snapshot else {
            return SchedulesUiIntent::None;
        };
        if snap.view == "results" {
            let Some(detail) = &snap.selected_result_detail else {
                self.notice = Some(TransientNotice::info("Select a result first."));
                return SchedulesUiIntent::None;
            };
            return SchedulesUiIntent::SendCommand(Box::new(
                SchedulesCommandRequest::review_result(detail.result_id.clone(), "dismissed"),
            ));
        }
        if snap.view != "queue" {
            return SchedulesUiIntent::None;
        }
        let Some(detail) = &snap.selected_queue_detail else {
            self.notice = Some(TransientNotice::info("Select a scheduled item first."));
            return SchedulesUiIntent::None;
        };
        if !detail.can_delete {
            let reason = if !detail.transfer_locked_reason.is_empty() {
                sanitize_display_line(&detail.transfer_locked_reason)
            } else {
                "Selected item cannot be deleted or archived right now.".to_string()
            };
            self.notice = Some(TransientNotice::info(reason));
            return SchedulesUiIntent::None;
        }
        let action_label = if detail.delete_label.is_empty() {
            "Delete".to_string()
        } else {
            sanitize_display_line(&detail.delete_label)
        };
        self.mode = SchedulesInputMode::ConfirmDelete {
            row_id: detail.row_id.clone(),
            title: sanitize_display_line(&detail.title),
            action_label,
        };
        SchedulesUiIntent::None
    }

    fn toggle_selected_result_read(&mut self) -> SchedulesUiIntent {
        let Some(snap) = &self.snapshot else {
            return SchedulesUiIntent::None;
        };
        if snap.view != "results" {
            return SchedulesUiIntent::None;
        }
        let Some(detail) = &snap.selected_result_detail else {
            self.notice = Some(TransientNotice::info("Select a result first."));
            return SchedulesUiIntent::None;
        };
        let target_state = if detail.review_state == "read" {
            "unread"
        } else {
            "read"
        };
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::review_result(
            detail.result_id.clone(),
            target_state,
        )))
    }

    fn acknowledge_top_incident(&mut self) -> SchedulesUiIntent {
        let Some(snap) = &self.snapshot else {
            return SchedulesUiIntent::None;
        };
        if snap.view != "queue" {
            return SchedulesUiIntent::None;
        }
        let Some(detail) = &snap.selected_queue_detail else {
            return SchedulesUiIntent::None;
        };
        let Some(inc) = detail.open_incidents.iter().find(|i| !i.acknowledged) else {
            self.notice = Some(TransientNotice::info(
                "No open incidents on the selected item.",
            ));
            return SchedulesUiIntent::None;
        };
        SchedulesUiIntent::SendCommand(Box::new(SchedulesCommandRequest::acknowledge_incident(
            inc.incident_id,
        )))
    }
}

/// Render the Schedules view standalone (demo/single-view mode).
pub fn render_schedules_view(
    state: &mut SchedulesViewState,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
) {
    render_schedules_view_with_attention(state, None, contract, palette, frame);
}

/// Render the Schedules view with a unified global attention badge (ADR-385 Rule 3).
pub fn render_schedules_view_with_attention(
    state: &mut SchedulesViewState,
    attention_badge: Option<&str>,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
) {
    let area = frame.area();
    if area.width < 12 || area.height < 5 {
        let tiny = Paragraph::new("Schedules").style(Style::default().fg(palette.text_primary));
        frame.render_widget(tiny, area);
        return;
    }

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(2),
            Constraint::Min(2),
            Constraint::Length(1),
        ])
        .split(area);

    render_shell_nav_bar(
        "schedules",
        attention_badge,
        contract,
        palette,
        frame,
        chunks[0],
    );
    render_schedules_toolbar(state, palette, frame, chunks[1]);

    let layout_mode = schedules_layout_mode(chunks[2].width, chunks[2].height);
    state.snap_focus_for_layout(layout_mode);

    match layout_mode {
        SchedulesLayoutMode::Split => {
            let body = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(48), Constraint::Percentage(52)])
                .split(chunks[2]);
            render_list_pane(state, palette, frame, body[0]);
            render_inspector_pane(state, palette, frame, body[1]);
        }
        SchedulesLayoutMode::Stacked => {
            let body = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
                .split(chunks[2]);
            render_list_pane(state, palette, frame, body[0]);
            render_inspector_pane(state, palette, frame, body[1]);
        }
        SchedulesLayoutMode::ListOnly => {
            render_list_pane(state, palette, frame, chunks[2]);
        }
    }

    let footer_actions = build_footer_actions(state);
    render_shell_footer(&footer_actions, contract, palette, frame, chunks[3]);
}

fn render_schedules_toolbar(
    state: &SchedulesViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let mut lines: Vec<Line<'static>> = Vec::with_capacity(2);
    if let Some(snap) = &state.snapshot {
        let queue_style = tab_style(snap.view == "queue", palette);
        let results_style = tab_style(snap.view == "results", palette);
        let conflicts_style = tab_style(snap.view == "conflicts", palette);

        let (live_glyph, live_color) = match snap.liveness_state.as_str() {
            "live" => ("●", palette.status_ready_readable),
            "stale" => ("▲", palette.status_warning_readable),
            _ => ("○", palette.text_muted),
        };
        let liveness_line = sanitize_display_line(&snap.liveness_line);
        let sync_line = sanitize_display_line(&snap.sync_status_line);

        let mut line1 = vec![
            Span::styled(
                format!(" [1] Queue ({}) ", snap.total_queue_count),
                queue_style,
            ),
            Span::raw(" "),
            Span::styled(
                format!(
                    "[2] Results ({}/{}) ",
                    snap.unread_results_count, snap.total_results_count
                ),
                results_style,
            ),
            Span::raw(" "),
            Span::styled(
                format!("[3] Conflicts ({}) ", snap.open_conflicts_count),
                conflicts_style,
            ),
            Span::styled(" | ", Style::default().fg(palette.border)),
            Span::styled(
                format!("{live_glyph} {liveness_line}"),
                Style::default().fg(live_color),
            ),
        ];
        if !sync_line.is_empty() {
            line1.push(Span::styled(
                format!(" | {sync_line}"),
                Style::default().fg(palette.text_muted),
            ));
        }
        lines.push(Line::from(line1));

        let line2 = match &state.mode {
            SchedulesInputMode::FilterEdit => Line::from(vec![
                Span::styled(
                    " Filter: /",
                    Style::default()
                        .fg(palette.focus_accent)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("{}_", sanitize_display_line(&state.filter_draft)),
                    Style::default().fg(palette.text_primary),
                ),
                Span::styled(
                    "  [Enter apply, Esc cancel]",
                    Style::default().fg(palette.text_muted),
                ),
            ]),
            SchedulesInputMode::NewReminder { draft } => Line::from(vec![
                Span::styled(
                    " New reminder (Title | optional cron): ",
                    Style::default()
                        .fg(palette.focus_accent)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("{}_", sanitize_display_line(draft)),
                    Style::default().fg(palette.text_primary),
                ),
                Span::styled(
                    "  [Enter create, Esc cancel]",
                    Style::default().fg(palette.text_muted),
                ),
            ]),
            SchedulesInputMode::ConfirmDelete {
                title,
                action_label,
                ..
            } => Line::from(vec![
                Span::styled(
                    format!(
                        " {} '{}'? ",
                        sanitize_display_line(action_label),
                        sanitize_display_line(title),
                    ),
                    Style::default()
                        .fg(palette.status_warning_readable)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    "[y/Enter confirm, n/Esc cancel]",
                    Style::default().fg(palette.text_primary),
                ),
            ]),
            SchedulesInputMode::Normal => {
                if let Some(notice) = &state.notice {
                    let color = if notice.is_error {
                        palette.status_error_readable
                    } else {
                        palette.status_ready_readable
                    };
                    Line::from(Span::styled(
                        format!(" {}", sanitize_display_line(&notice.text)),
                        Style::default().fg(color),
                    ))
                } else if snap.view == "queue" {
                    let mut spans = vec![
                        Span::raw(" "),
                        chip_span("All", snap.total_queue_count, snap.chip == "all", palette),
                        Span::raw(" "),
                        chip_span("Active", snap.active_count, snap.chip == "active", palette),
                        Span::raw(" "),
                        chip_span("Paused", snap.paused_count, snap.chip == "paused", palette),
                        Span::raw(" "),
                        chip_span(
                            "Completed",
                            snap.completed_count,
                            snap.chip == "completed",
                            palette,
                        ),
                    ];
                    if !snap.filter_text.is_empty() {
                        spans.push(Span::styled(
                            format!("  /{}", sanitize_display_line(&snap.filter_text)),
                            Style::default().fg(palette.focus_accent),
                        ));
                    }
                    let status = sanitize_display_line(&snap.status_line);
                    if !status.is_empty() {
                        spans.push(Span::styled(
                            format!("  | {status}"),
                            Style::default().fg(palette.text_muted),
                        ));
                    }
                    Line::from(spans)
                } else {
                    let mut spans = Vec::new();
                    if !snap.filter_text.is_empty() {
                        spans.push(Span::styled(
                            format!(" /{}", sanitize_display_line(&snap.filter_text)),
                            Style::default().fg(palette.focus_accent),
                        ));
                        spans.push(Span::raw(" | "));
                    } else {
                        spans.push(Span::raw(" "));
                    }
                    spans.push(Span::styled(
                        sanitize_display_line(&snap.status_line),
                        Style::default().fg(palette.text_muted),
                    ));
                    Line::from(spans)
                }
            }
        };
        lines.push(line2);
    } else {
        lines.push(Line::from(Span::styled(
            " Schedules — Connecting to host…",
            Style::default().fg(palette.text_muted),
        )));
        if let Some(notice) = &state.notice {
            let color = if notice.is_error {
                palette.status_error_readable
            } else {
                palette.status_ready_readable
            };
            lines.push(Line::from(Span::styled(
                format!(" {}", sanitize_display_line(&notice.text)),
                Style::default().fg(color),
            )));
        } else {
            lines.push(Line::from(""));
        }
    }

    frame.render_widget(
        Paragraph::new(lines).style(Style::default().bg(palette.surface)),
        area,
    );
}

fn tab_style(active: bool, palette: &ResolvedPalette) -> Style {
    if active {
        Style::default()
            .fg(palette.focus_fg)
            .bg(palette.focus_bg)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(palette.text_muted)
    }
}

fn chip_span(label: &str, count: usize, active: bool, palette: &ResolvedPalette) -> Span<'static> {
    if active {
        Span::styled(
            format!("[{label} {count}]"),
            Style::default()
                .fg(palette.focus_accent)
                .add_modifier(Modifier::BOLD),
        )
    } else {
        Span::styled(
            format!("{label} {count}"),
            Style::default().fg(palette.text_muted),
        )
    }
}

fn render_list_pane(
    state: &mut SchedulesViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let focused = state.focus == SchedulesPaneFocus::List;
    let border_color = if focused {
        palette.focus_accent
    } else {
        palette.border
    };

    let Some(snap) = &state.snapshot else {
        let block = Block::default()
            .title(" Schedules ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(border_color));
        frame.render_widget(
            Paragraph::new("Waiting for schedules snapshot…")
                .style(Style::default().fg(palette.text_muted))
                .wrap(Wrap { trim: true })
                .block(block),
            area,
        );
        return;
    };

    let (pane_title, total_rows, selected_idx) = match snap.view.as_str() {
        "results" => {
            let idx = snap
                .result_rows
                .iter()
                .position(|r| r.result_id == snap.selected_row_id);
            ("Results", snap.result_rows.len(), idx)
        }
        "conflicts" => {
            let idx = snap
                .conflict_rows
                .iter()
                .position(|r| r.conflict_id == snap.selected_row_id);
            ("Conflicts", snap.conflict_rows.len(), idx)
        }
        _ => {
            let idx = snap
                .queue_rows
                .iter()
                .position(|r| r.row_id == snap.selected_row_id);
            ("Queue", snap.queue_rows.len(), idx)
        }
    };

    let pos_suffix = match selected_idx {
        Some(i) if total_rows > 0 => format!(" [{}/{}] ", i + 1, total_rows),
        _ => format!(" [0/{total_rows}] "),
    };
    let block = Block::default()
        .title(format!(" {pane_title}{pos_suffix}"))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(border_color));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    if inner.width == 0 || inner.height == 0 {
        return;
    }

    if total_rows == 0 {
        let empty_msg = match snap.view.as_str() {
            "results" => "No automation results match the current filter.",
            "conflicts" => "No sync conflicts. Local and server state are aligned.",
            _ if !snap.filter_text.is_empty() || snap.chip != "all" => {
                "No scheduled items match the current chip/filter. Press Esc to clear."
            }
            _ if snap.capabilities.can_create_reminder => {
                "No scheduled items yet. Press [n] to create a reminder."
            }
            _ => "No scheduled items yet.",
        };
        frame.render_widget(
            Paragraph::new(empty_msg)
                .style(Style::default().fg(palette.text_muted))
                .wrap(Wrap { trim: true }),
            inner,
        );
        return;
    }

    // Each row renders as 2 compact lines (title + schedule/meta), or 1 line if tight.
    let rows_per_item = if inner.height >= 6 { 2usize } else { 1usize };
    let visible_items = (inner.height as usize / rows_per_item).max(1);
    if let Some(sel) = selected_idx {
        if sel < state.list_scroll {
            state.list_scroll = sel;
        } else if sel >= state.list_scroll.saturating_add(visible_items) {
            state.list_scroll = sel.saturating_add(1).saturating_sub(visible_items);
        }
    }
    let max_scroll = total_rows.saturating_sub(visible_items);
    state.list_scroll = state.list_scroll.min(max_scroll);

    let start = state.list_scroll;
    let end = (start + visible_items).min(total_rows);
    let max_w = inner.width as usize;
    let mut rendered_lines: Vec<Line<'static>> = Vec::with_capacity((end - start) * rows_per_item);

    match snap.view.as_str() {
        "results" => {
            for (idx, row) in snap.result_rows[start..end].iter().enumerate() {
                let is_sel = selected_idx == Some(start + idx);
                let (glyph, g_color) = match row.review_state.as_str() {
                    "unread" => ("★", palette.focus_accent),
                    "dismissed" => ("×", palette.text_muted),
                    _ => ("✓", palette.status_ready_readable),
                };
                let title =
                    truncate_cells(&sanitize_display_line(&row.title), max_w.saturating_sub(4));
                let row_bg = if is_sel {
                    palette.focus_bg
                } else {
                    palette.background
                };
                let title_fg = if is_sel {
                    palette.focus_fg
                } else {
                    palette.text_primary
                };
                rendered_lines.push(Line::from(vec![
                    Span::styled(
                        format!("{glyph} "),
                        Style::default()
                            .fg(g_color)
                            .bg(row_bg)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        title,
                        Style::default()
                            .fg(title_fg)
                            .bg(row_bg)
                            .add_modifier(if is_sel {
                                Modifier::BOLD
                            } else {
                                Modifier::empty()
                            }),
                    ),
                ]));
                if rows_per_item >= 2 {
                    let meta = truncate_cells(
                        &format!(
                            "  {} · {} · {}",
                            sanitize_display_line(&row.definition_name),
                            sanitize_display_line(&row.review_state),
                            sanitize_display_line(&row.created_at),
                        ),
                        max_w,
                    );
                    rendered_lines.push(Line::from(Span::styled(
                        meta,
                        Style::default().fg(palette.text_muted).bg(row_bg),
                    )));
                }
            }
        }
        "conflicts" => {
            for (idx, row) in snap.conflict_rows[start..end].iter().enumerate() {
                let is_sel = selected_idx == Some(start + idx);
                let row_bg = if is_sel {
                    palette.focus_bg
                } else {
                    palette.background
                };
                let title_fg = if is_sel {
                    palette.focus_fg
                } else {
                    palette.text_primary
                };
                let title =
                    truncate_cells(&sanitize_display_line(&row.title), max_w.saturating_sub(4));
                rendered_lines.push(Line::from(vec![
                    Span::styled(
                        "! ",
                        Style::default()
                            .fg(palette.status_warning_readable)
                            .bg(row_bg)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        title,
                        Style::default()
                            .fg(title_fg)
                            .bg(row_bg)
                            .add_modifier(if is_sel {
                                Modifier::BOLD
                            } else {
                                Modifier::empty()
                            }),
                    ),
                ]));
                if rows_per_item >= 2 {
                    let meta = truncate_cells(
                        &format!(
                            "  {} · {} · retries {}",
                            sanitize_display_line(&row.entity_kind),
                            sanitize_display_line(&row.owner_label),
                            row.retry_count,
                        ),
                        max_w,
                    );
                    rendered_lines.push(Line::from(Span::styled(
                        meta,
                        Style::default().fg(palette.text_muted).bg(row_bg),
                    )));
                }
            }
        }
        _ => {
            for (idx, row) in snap.queue_rows[start..end].iter().enumerate() {
                let is_sel = selected_idx == Some(start + idx);
                let (glyph, g_color) = match row.bucket.as_str() {
                    "active" => ("●", palette.status_ready_readable),
                    "paused" => ("⏸", palette.status_paused),
                    _ => ("✓", palette.text_muted),
                };
                let row_bg = if is_sel {
                    palette.focus_bg
                } else {
                    palette.background
                };
                let title_fg = if is_sel {
                    palette.focus_fg
                } else {
                    palette.text_primary
                };
                let badge = if row.unread_count > 0 {
                    format!(" [{} new]", row.unread_count)
                } else {
                    String::new()
                };
                let title = truncate_cells(
                    &format!("{}{badge}", sanitize_display_line(&row.title)),
                    max_w.saturating_sub(4),
                );
                rendered_lines.push(Line::from(vec![
                    Span::styled(
                        format!("{glyph} "),
                        Style::default()
                            .fg(g_color)
                            .bg(row_bg)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        title,
                        Style::default()
                            .fg(title_fg)
                            .bg(row_bg)
                            .add_modifier(if is_sel {
                                Modifier::BOLD
                            } else {
                                Modifier::empty()
                            }),
                    ),
                ]));
                if rows_per_item >= 2 {
                    let meta = truncate_cells(
                        &format!(
                            "  {} · {} · next {}",
                            sanitize_display_line(&row.schedule_summary),
                            sanitize_display_line(&row.owner_label),
                            sanitize_display_line(&row.next_run_label),
                        ),
                        max_w,
                    );
                    rendered_lines.push(Line::from(Span::styled(
                        meta,
                        Style::default().fg(palette.text_muted).bg(row_bg),
                    )));
                }
            }
        }
    }

    frame.render_widget(Paragraph::new(rendered_lines), inner);
}

fn render_inspector_pane(
    state: &mut SchedulesViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let focused = state.focus == SchedulesPaneFocus::Inspector;
    let border_color = if focused {
        palette.focus_accent
    } else {
        palette.border
    };

    let Some(snap) = &state.snapshot else {
        let block = Block::default()
            .title(" Inspector ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(border_color));
        frame.render_widget(Paragraph::new("").block(block), area);
        return;
    };

    let inner_width = area.width.saturating_sub(2).max(1) as usize;
    let inner_height = area.height.saturating_sub(2) as usize;

    let mut lines: Vec<Line<'static>> = Vec::new();
    match snap.view.as_str() {
        "results" => {
            if let Some(detail) = &snap.selected_result_detail {
                build_result_detail_lines(detail, inner_width, palette, &mut lines);
            } else {
                push_wrapped_styled(
                    &mut lines,
                    "Select an automation result to inspect its output.",
                    inner_width,
                    Style::default().fg(palette.text_muted),
                );
            }
        }
        "conflicts" => {
            if let Some(detail) = &snap.selected_conflict_detail {
                build_conflict_detail_lines(detail, inner_width, palette, &mut lines);
            } else {
                push_wrapped_styled(
                    &mut lines,
                    "Select a conflict to compare local and server state.",
                    inner_width,
                    Style::default().fg(palette.text_muted),
                );
            }
        }
        _ => {
            if let Some(detail) = &snap.selected_queue_detail {
                build_queue_detail_lines(detail, inner_width, palette, &mut lines);
            } else {
                push_wrapped_styled(
                    &mut lines,
                    "Select a reminder or automation to inspect schedule details.",
                    inner_width,
                    Style::default().fg(palette.text_muted),
                );
            }
        }
    }

    let max_scroll = lines.len().saturating_sub(inner_height);
    state.inspector_scroll = state.inspector_scroll.min(max_scroll);

    let title = if max_scroll > 0 {
        format!(
            " Inspector [{}/{}] ",
            state.inspector_scroll + 1,
            max_scroll + 1
        )
    } else {
        " Inspector ".to_string()
    };
    let block = Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_style(Style::default().fg(border_color));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    if inner.width == 0 || inner.height == 0 {
        return;
    }

    let visible: Vec<Line<'static>> = lines
        .into_iter()
        .skip(state.inspector_scroll)
        .take(inner.height as usize)
        .collect();
    frame.render_widget(Paragraph::new(visible), inner);
}

fn build_queue_detail_lines(
    detail: &ScheduleQueueDetailPayload,
    width: usize,
    palette: &ResolvedPalette,
    out: &mut Vec<Line<'static>>,
) {
    push_wrapped_styled(
        out,
        &sanitize_display_line(&detail.title),
        width,
        Style::default()
            .fg(palette.text_primary)
            .add_modifier(Modifier::BOLD),
    );
    if !detail.subtitle.is_empty() {
        push_wrapped_styled(
            out,
            &sanitize_display_line(&detail.subtitle),
            width,
            Style::default().fg(palette.text_muted),
        );
    }
    out.push(Line::from(""));

    push_kv(out, "Schedule", &detail.schedule_summary, width, palette);
    push_kv(out, "Next run", &detail.next_run_label, width, palette);
    push_kv(out, "Last run", &detail.last_run_label, width, palette);
    push_kv(
        out,
        "State",
        &format!(
            "{} · {} · {}",
            sanitize_display_line(&detail.bucket),
            sanitize_display_line(&detail.status_label),
            sanitize_display_line(&detail.health_label),
        ),
        width,
        palette,
    );
    push_kv(out, "Owner", &detail.owner_label, width, palette);
    if detail.missed_count > 0 {
        push_kv(
            out,
            "Missed",
            &detail.missed_count.to_string(),
            width,
            palette,
        );
    }
    if !detail.transfer_locked_reason.is_empty() {
        push_wrapped_styled(
            out,
            &format!(
                "Locked: {}",
                sanitize_display_line(&detail.transfer_locked_reason)
            ),
            width,
            Style::default().fg(palette.status_warning_readable),
        );
    }
    if !detail.can_run_now && !detail.run_now_reason.is_empty() {
        push_wrapped_styled(
            out,
            &format!("Run now: {}", sanitize_display_line(&detail.run_now_reason)),
            width,
            Style::default().fg(palette.text_muted),
        );
    }

    if !detail.body_text.is_empty() {
        out.push(Line::from(""));
        out.push(Line::from(Span::styled(
            "Details",
            Style::default()
                .fg(palette.focus_accent)
                .add_modifier(Modifier::BOLD),
        )));
        push_multiline_sanitized(
            out,
            &detail.body_text,
            width,
            Style::default().fg(palette.text_primary),
        );
    }

    if !detail.open_incidents.is_empty() {
        out.push(Line::from(""));
        let has_unacked = detail.open_incidents.iter().any(|i| !i.acknowledged);
        let inc_header = if has_unacked {
            format!("Open Incidents ({}) — [i] ack", detail.open_incidents.len())
        } else {
            format!("Open Incidents ({})", detail.open_incidents.len())
        };
        out.push(Line::from(Span::styled(
            inc_header,
            Style::default()
                .fg(palette.status_error_readable)
                .add_modifier(Modifier::BOLD),
        )));
        for inc in &detail.open_incidents {
            let line = format!(
                "! [{}] {} ({})",
                sanitize_display_line(&inc.severity),
                sanitize_display_line(&inc.summary),
                sanitize_display_line(&inc.created_at),
            );
            push_wrapped_styled(
                out,
                &line,
                width,
                Style::default().fg(palette.status_warning_readable),
            );
        }
    }

    if !detail.recent_runs.is_empty() {
        out.push(Line::from(""));
        out.push(Line::from(Span::styled(
            format!("Recent Runs ({})", detail.recent_runs.len()),
            Style::default()
                .fg(palette.focus_accent)
                .add_modifier(Modifier::BOLD),
        )));
        for run in &detail.recent_runs {
            let summary_part = if run.summary.is_empty() {
                String::new()
            } else {
                format!(" — {}", sanitize_display_line(&run.summary))
            };
            let line = format!(
                "• {} ({}){summary_part}",
                sanitize_display_line(&run.status),
                sanitize_display_line(&run.started_at),
            );
            let color = if run.status == "failed" {
                palette.status_error_readable
            } else {
                palette.text_primary
            };
            push_wrapped_styled(out, &line, width, Style::default().fg(color));
        }
    }
}

fn build_result_detail_lines(
    detail: &ScheduleResultDetailPayload,
    width: usize,
    palette: &ResolvedPalette,
    out: &mut Vec<Line<'static>>,
) {
    push_wrapped_styled(
        out,
        &sanitize_display_line(&detail.title),
        width,
        Style::default()
            .fg(palette.text_primary)
            .add_modifier(Modifier::BOLD),
    );
    out.push(Line::from(""));
    push_kv(out, "Automation", &detail.definition_name, width, palette);
    push_kv(out, "Review", &detail.review_state, width, palette);
    push_kv(out, "Created", &detail.created_at, width, palette);
    push_kv(out, "Owner", &detail.owner_label, width, palette);
    if !detail.review_note.is_empty() {
        out.push(Line::from(Span::styled(
            "Note:",
            Style::default().fg(palette.text_muted),
        )));
        push_multiline_sanitized(
            out,
            &detail.review_note,
            width,
            Style::default().fg(palette.value_fg),
        );
    }

    if !detail.summary.is_empty() {
        out.push(Line::from(""));
        out.push(Line::from(Span::styled(
            "Summary",
            Style::default()
                .fg(palette.focus_accent)
                .add_modifier(Modifier::BOLD),
        )));
        push_multiline_sanitized(
            out,
            &detail.summary,
            width,
            Style::default().fg(palette.text_primary),
        );
    }

    if !detail.answer_text.is_empty() {
        out.push(Line::from(""));
        out.push(Line::from(Span::styled(
            "Answer",
            Style::default()
                .fg(palette.focus_accent)
                .add_modifier(Modifier::BOLD),
        )));
        push_multiline_sanitized(
            out,
            &detail.answer_text,
            width,
            Style::default().fg(palette.text_primary),
        );
    }

    if !detail.source_refs.is_empty() {
        out.push(Line::from(""));
        out.push(Line::from(Span::styled(
            format!("Sources ({})", detail.source_refs.len()),
            Style::default()
                .fg(palette.focus_accent)
                .add_modifier(Modifier::BOLD),
        )));
        for src in &detail.source_refs {
            push_wrapped_styled(
                out,
                &format!("• {}", sanitize_display_line(src)),
                width,
                Style::default().fg(palette.text_muted),
            );
        }
    }
}

fn build_conflict_detail_lines(
    detail: &ScheduleConflictDetailPayload,
    width: usize,
    palette: &ResolvedPalette,
    out: &mut Vec<Line<'static>>,
) {
    push_wrapped_styled(
        out,
        &sanitize_display_line(&detail.title),
        width,
        Style::default()
            .fg(palette.status_warning_readable)
            .add_modifier(Modifier::BOLD),
    );
    out.push(Line::from(""));
    push_kv(out, "Entity", &detail.entity_kind, width, palette);
    push_kv(out, "Owner", &detail.owner_label, width, palette);
    push_kv(out, "Local at", &detail.local_updated_at, width, palette);
    push_kv(out, "Server at", &detail.server_updated_at, width, palette);
    push_kv(
        out,
        "Retries",
        &detail.retry_count.to_string(),
        width,
        palette,
    );

    if !detail.summary.is_empty() {
        out.push(Line::from(""));
        push_wrapped_styled(
            out,
            &sanitize_display_line(&detail.summary),
            width,
            Style::default().fg(palette.text_primary),
        );
    }

    if !detail.local_excerpt.is_empty() {
        out.push(Line::from(""));
        out.push(Line::from(Span::styled(
            "Local State",
            Style::default()
                .fg(palette.focus_accent)
                .add_modifier(Modifier::BOLD),
        )));
        push_multiline_sanitized(
            out,
            &detail.local_excerpt,
            width,
            Style::default().fg(palette.text_primary),
        );
    }

    if !detail.server_excerpt.is_empty() {
        out.push(Line::from(""));
        out.push(Line::from(Span::styled(
            "Server State",
            Style::default()
                .fg(palette.status_warning_readable)
                .add_modifier(Modifier::BOLD),
        )));
        push_multiline_sanitized(
            out,
            &detail.server_excerpt,
            width,
            Style::default().fg(palette.text_primary),
        );
    }
}

fn cell_width(text: &str) -> usize {
    Span::raw(text).width()
}

fn push_kv(
    out: &mut Vec<Line<'static>>,
    label: &str,
    value: &str,
    width: usize,
    palette: &ResolvedPalette,
) {
    let clean = sanitize_display_line(value);
    if clean.is_empty() {
        return;
    }
    let prefix = format!("{label}: ");
    let prefix_w = cell_width(&prefix);
    if prefix_w + 4 > width {
        out.push(Line::from(Span::styled(
            truncate_cells(&prefix, width.max(1)),
            Style::default().fg(palette.text_muted),
        )));
        for chunk in wrap_words(&clean, width.max(1)) {
            out.push(Line::from(Span::styled(
                chunk,
                Style::default().fg(palette.value_fg),
            )));
        }
        return;
    }
    let avail = width.saturating_sub(prefix_w).max(1);
    let wrapped = wrap_words(&clean, avail);
    for (idx, chunk) in wrapped.into_iter().enumerate() {
        if idx == 0 {
            out.push(Line::from(vec![
                Span::styled(prefix.clone(), Style::default().fg(palette.text_muted)),
                Span::styled(chunk, Style::default().fg(palette.value_fg)),
            ]));
        } else {
            out.push(Line::from(Span::styled(
                format!("  {chunk}"),
                Style::default().fg(palette.value_fg),
            )));
        }
    }
}

fn push_multiline_sanitized(out: &mut Vec<Line<'static>>, text: &str, width: usize, style: Style) {
    for raw_line in text.lines() {
        let clean = sanitize_display_line(raw_line);
        if clean.is_empty() {
            out.push(Line::from(""));
        } else {
            push_wrapped_styled(out, &clean, width, style);
        }
    }
}

fn push_wrapped_styled(out: &mut Vec<Line<'static>>, text: &str, width: usize, style: Style) {
    for line in wrap_words(text, width.max(1)) {
        out.push(Line::from(Span::styled(line, style)));
    }
}

fn split_word_by_cells(word: &str, max_width: usize) -> Vec<String> {
    let width = max_width.max(1);
    let mut chunks: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut cur_w = 0usize;
    let mut buf = [0u8; 4];
    for ch in word.chars() {
        let ch_str = ch.encode_utf8(&mut buf);
        let cw = cell_width(ch_str);
        if cur_w > 0 && cur_w + cw > width {
            chunks.push(std::mem::take(&mut cur));
            cur_w = 0;
        }
        cur.push(ch);
        cur_w += cw;
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

fn wrap_words(text: &str, max_width: usize) -> Vec<String> {
    let width = max_width.max(1);
    if text.is_empty() {
        return vec![String::new()];
    }
    let mut lines: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut current_w = 0usize;

    for word in text.split_whitespace() {
        let w = cell_width(word);
        if current_w == 0 {
            if w <= width {
                current.push_str(word);
                current_w = w;
            } else {
                let mut parts = split_word_by_cells(word, width);
                if let Some(last) = parts.pop() {
                    lines.extend(parts);
                    current_w = cell_width(&last);
                    current = last;
                }
            }
        } else if current_w + 1 + w <= width {
            current.push(' ');
            current.push_str(word);
            current_w += 1 + w;
        } else {
            lines.push(std::mem::take(&mut current));
            current_w = 0;
            if w <= width {
                current.push_str(word);
                current_w = w;
            } else {
                let mut parts = split_word_by_cells(word, width);
                if let Some(last) = parts.pop() {
                    lines.extend(parts);
                    current_w = cell_width(&last);
                    current = last;
                }
            }
        }
    }
    if !current.is_empty() || lines.is_empty() {
        lines.push(current);
    }
    lines
}

fn truncate_cells(text: &str, max_cells: usize) -> String {
    if max_cells == 0 {
        return String::new();
    }
    if cell_width(text) <= max_cells {
        return text.to_string();
    }
    if max_cells == 1 {
        return "…".to_string();
    }
    let limit = max_cells - 1;
    let mut out = String::new();
    let mut used = 0usize;
    let mut buf = [0u8; 4];
    for ch in text.chars() {
        let ch_str = ch.encode_utf8(&mut buf);
        let cw = cell_width(ch_str);
        if used + cw > limit {
            break;
        }
        out.push(ch);
        used += cw;
    }
    out.push('…');
    out
}

fn build_footer_actions(state: &SchedulesViewState) -> Vec<(&'static str, &'static str)> {
    match &state.mode {
        SchedulesInputMode::FilterEdit => {
            vec![("Enter", "Apply"), ("Esc", "Cancel")]
        }
        SchedulesInputMode::NewReminder { .. } => {
            vec![("Enter", "Create"), ("Esc", "Cancel")]
        }
        SchedulesInputMode::ConfirmDelete { .. } => {
            vec![("y", "Confirm"), ("n/Esc", "Cancel")]
        }
        SchedulesInputMode::Normal => {
            let Some(snap) = &state.snapshot else {
                return vec![("r", "Refresh")];
            };
            let mut actions: Vec<(&'static str, &'static str)> = Vec::new();
            if state.focus == SchedulesPaneFocus::Inspector {
                actions.push(("j/k", "Scroll"));
                actions.push(("Esc", "List"));
            } else {
                actions.push(("j/k", "Move"));
            }
            actions.push(("1/2/3", "Views"));

            match snap.view.as_str() {
                "results" => {
                    if snap.selected_result_detail.is_some() {
                        actions.push(("m", "Read"));
                        actions.push(("x", "Dismiss"));
                    }
                    actions.push(("/", "Filter"));
                }
                "conflicts" => {
                    if snap.capabilities.can_sync {
                        actions.push(("s", "Sync"));
                    }
                }
                _ => {
                    actions.push(("c", "Chip"));
                    if snap.capabilities.can_create_reminder {
                        actions.push(("n", "New"));
                    }
                    if let Some(detail) = &snap.selected_queue_detail {
                        if detail.can_toggle {
                            actions.push(("p", "Toggle"));
                        }
                        if detail.can_run_now {
                            actions.push(("g", "Run"));
                        }
                        if detail.can_delete {
                            actions.push(("x", "Del"));
                        }
                        if detail.open_incidents.iter().any(|i| !i.acknowledged) {
                            actions.push(("i", "Ack"));
                        }
                    }
                    actions.push(("/", "Filter"));
                }
            }

            if state.last_layout_mode != SchedulesLayoutMode::ListOnly {
                actions.push(("Tab", "Pane"));
            }
            actions.push(("r", "Refresh"));
            actions
        }
    }
}
