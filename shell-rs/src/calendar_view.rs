//! Pure Ratatui Calendar destination view (`F11`, ADR-385 Rule 5 Step 3).
//!
//! Renders all six ADR-386 / ADR-431 Calendar views (`agenda`, `week`, `sync`,
//! `month`, `day`, `free_busy`) strictly from `CalendarSnapshotResponse` using
//! generated `ShellContract` `$ds-*` tokens and shared chrome. Owns only
//! transient UI state (pane focus, scroll offsets, inspector toggle, inline
//! filter/CRUD/sync prompts); all durable state lives in Python's
//! `CalendarWorkbenchService` (ADR-385 Rule 1).

use std::time::{Duration, Instant};

use ratatui::{
    crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers},
    layout::{Constraint, Direction, Layout, Rect},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph, Wrap},
    Frame,
};

use crate::calendar_protocol::{
    CalendarChangedEvent, CalendarCommandRequest, CalendarCommandResponse,
    CalendarItemDetailPayload, CalendarNavigationTargetPayload, CalendarSnapshotResponse,
    CALENDAR_SAFE_LINK_TARGETS, MAX_CALENDAR_BODY_BYTES, MAX_CALENDAR_QUERY_CHARS,
};
use crate::chrome::{render_shell_footer, render_shell_nav_bar, resolve_destination_shortcut};
use crate::contract::{ResolvedPalette, ShellContract};
use crate::logs_view::{matches_binding_key, sanitize_display_line, TransientNotice};

const SPLIT_MIN_WIDTH: u16 = 96;
const SPLIT_MIN_HEIGHT: u16 = 14;
const STACKED_MIN_HEIGHT: u16 = 16;
const NOTICE_TTL: Duration = Duration::from_secs(5);

/// Active pane focus within the Calendar workbench.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CalendarPaneFocus {
    #[default]
    Main,
    Inspector,
}

/// Responsive layout mode chosen from content area dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalendarLayoutMode {
    Split,
    Stacked,
    MainOnly,
}

/// Compute the responsive Calendar layout mode for the given content area.
pub fn calendar_layout_mode(width: u16, height: u16, inspector_open: bool) -> CalendarLayoutMode {
    if !inspector_open {
        return CalendarLayoutMode::MainOnly;
    }
    if width >= SPLIT_MIN_WIDTH && height >= SPLIT_MIN_HEIGHT {
        CalendarLayoutMode::Split
    } else if height >= STACKED_MIN_HEIGHT {
        CalendarLayoutMode::Stacked
    } else {
        CalendarLayoutMode::MainOnly
    }
}

/// Transient inline interaction mode on the Calendar view.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum CalendarInputMode {
    #[default]
    Normal,
    FilterEdit,
    NewCalendar {
        draft: String,
    },
    NewItem {
        kind_index: usize, // 0 = event, 1 = todo
        draft_title: String,
        anchor_date: String,
    },
    EditItem {
        item_id: String,
        calendar_item_id: i64,
        is_recurring: bool,
        supports_exceptions: bool,
        occurrence_start: String,
        scope_index: usize, // 0 = series, 1 = single, 2 = following
        draft_title: String,
    },
    ConfirmDeleteItem {
        item_id: String,
        calendar_item_id: i64,
        title: String,
        is_recurring: bool,
        supports_exceptions: bool,
        occurrence_start: String,
        scope_index: usize, // 0 = series, 1 = single
    },
    AddAnnotation {
        item_id: String,
        calendar_item_id: i64,
        title: String,
        draft_body: String,
    },
    EditTags {
        item_id: String,
        calendar_item_id: i64,
        title: String,
        draft_tags: String,
    },
    AddLink {
        item_id: String,
        calendar_item_id: i64,
        title: String,
        target_type_index: usize,
        draft_target_id: String,
    },
    CreateReminder {
        item_id: String,
        calendar_item_id: i64,
        default_run_at: String,
        draft_title: String,
    },
    ConfirmDeleteBinding {
        binding_id: i64,
        remote_label: String,
    },
}

/// Action emitted by `CalendarViewState::handle_key_event`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CalendarUiIntent {
    None,
    RequestSnapshot { refresh: bool },
    SendCommand(Box<CalendarCommandRequest>),
    SwitchDestination(String),
    Quit,
}

/// Transient client-side state for the Ratatui Calendar view.
#[derive(Debug, Clone)]
pub struct CalendarViewState {
    pub snapshot: Option<CalendarSnapshotResponse>,
    pub latest_known_revision: u64,
    pub pending_reconcile: bool,
    pub needs_host_refresh: bool,
    pub focus: CalendarPaneFocus,
    pub inspector_open: bool,
    pub last_layout_mode: CalendarLayoutMode,
    pub mode: CalendarInputMode,
    pub filter_draft: String,
    pub list_scroll: usize,
    pub list_follow_selection: bool,
    pub inspector_scroll: usize,
    pub notice: Option<TransientNotice>,
    pub pending_navigation: Option<CalendarNavigationTargetPayload>,
}

impl Default for CalendarViewState {
    fn default() -> Self {
        Self::new()
    }
}

impl CalendarViewState {
    pub fn new() -> Self {
        Self {
            snapshot: None,
            latest_known_revision: 0,
            pending_reconcile: false,
            needs_host_refresh: false,
            focus: CalendarPaneFocus::Main,
            inspector_open: true,
            last_layout_mode: CalendarLayoutMode::Split,
            mode: CalendarInputMode::Normal,
            filter_draft: String::new(),
            list_scroll: 0,
            list_follow_selection: true,
            inspector_scroll: 0,
            notice: None,
            pending_navigation: None,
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

    pub fn set_notice(&mut self, message: impl Into<String>, is_error: bool, now: Instant) {
        let text = sanitize_display_line(&message.into());
        if text.is_empty() {
            return;
        }
        self.notice = Some(TransientNotice {
            text,
            is_error,
            expires_at: Some(now + NOTICE_TTL),
        });
    }

    pub fn take_navigation(&mut self) -> Option<CalendarNavigationTargetPayload> {
        self.pending_navigation.take()
    }

    /// Record a content-free `calendar.changed` event; returns `true` when the
    /// caller should issue a `calendar.snapshot.request`.
    pub fn note_changed_event(&mut self, event: CalendarChangedEvent) -> bool {
        let prev_known = self.latest_known_revision;
        let rendered_rev = self.snapshot.as_ref().map_or(0, |s| s.revision);
        if event.revision > self.latest_known_revision {
            self.latest_known_revision = event.revision;
        }
        let should_fetch = event.revision > prev_known
            || (event.revision > rendered_rev && !self.pending_reconcile);
        if event.revision > rendered_rev {
            self.pending_reconcile = true;
        }
        should_fetch
    }

    /// Apply a fresh `CalendarSnapshotResponse`, enforcing revision monotonicity.
    pub fn apply_snapshot(&mut self, snapshot: CalendarSnapshotResponse) -> bool {
        self.apply_snapshot_with_refresh(snapshot, false)
    }

    /// Apply a fresh `CalendarSnapshotResponse` with explicit `was_refresh` tracking.
    pub fn apply_snapshot_with_refresh(
        &mut self,
        snapshot: CalendarSnapshotResponse,
        was_refresh: bool,
    ) -> bool {
        if let Some(current) = &self.snapshot {
            if snapshot.revision < current.revision {
                return false;
            }
        }
        let prev_selected = self
            .snapshot
            .as_ref()
            .map(|s| s.selected_item_id.clone())
            .unwrap_or_default();
        let prev_view = self
            .snapshot
            .as_ref()
            .map(|s| s.view_mode.clone())
            .unwrap_or_default();
        if snapshot.revision >= self.latest_known_revision {
            self.latest_known_revision = snapshot.revision;
            self.pending_reconcile = false;
        }
        if prev_selected != snapshot.selected_item_id || prev_view != snapshot.view_mode {
            self.inspector_scroll = 0;
            self.list_follow_selection = true;
        }
        if !matches!(self.mode, CalendarInputMode::FilterEdit) {
            self.filter_draft = snapshot.filters.query.clone();
        }
        self.reconcile_mode_with_snapshot(&snapshot);
        self.snapshot = Some(snapshot);
        if was_refresh || !self.pending_reconcile {
            self.needs_host_refresh = false;
        }
        true
    }

    /// Apply a `CalendarCommandResponse`, updating snapshot, notice, and optional navigation.
    pub fn apply_command_response(&mut self, response: CalendarCommandResponse, now: Instant) {
        if let Some(snap) = response.snapshot {
            self.apply_snapshot(snap);
        }
        if response.accepted {
            if let Some(nav) = response.navigation {
                self.pending_navigation = Some(nav);
            }
        }
        if !response.message.is_empty() {
            let is_err = !response.accepted || response.severity == "error";
            self.set_notice(response.message, is_err, now);
        } else if let Some(reason) = response.reason {
            self.set_notice(reason, true, now);
        }
    }

    fn reconcile_mode_with_snapshot(&mut self, snap: &CalendarSnapshotResponse) {
        let is_sync = snap.view_mode == "sync";
        let has_item = |iid: &str, cal_item_id: i64| {
            snap.items
                .iter()
                .any(|row| row.item_id == iid && row.calendar_item_id == Some(cal_item_id))
        };
        let stale = match &self.mode {
            CalendarInputMode::Normal => false,
            CalendarInputMode::FilterEdit => is_sync,
            CalendarInputMode::NewCalendar { .. } | CalendarInputMode::NewItem { .. } => {
                is_sync || snap.route_disabled
            }
            CalendarInputMode::EditItem {
                item_id,
                calendar_item_id,
                ..
            }
            | CalendarInputMode::ConfirmDeleteItem {
                item_id,
                calendar_item_id,
                ..
            }
            | CalendarInputMode::AddAnnotation {
                item_id,
                calendar_item_id,
                ..
            }
            | CalendarInputMode::EditTags {
                item_id,
                calendar_item_id,
                ..
            }
            | CalendarInputMode::AddLink {
                item_id,
                calendar_item_id,
                ..
            }
            | CalendarInputMode::CreateReminder {
                item_id,
                calendar_item_id,
                ..
            } => is_sync || !has_item(item_id, *calendar_item_id),
            CalendarInputMode::ConfirmDeleteBinding { binding_id, .. } => {
                !is_sync
                    || !snap
                        .sync
                        .bindings
                        .iter()
                        .any(|b| b.binding_id == *binding_id)
            }
        };
        if stale {
            self.mode = CalendarInputMode::Normal;
        }
    }

    pub fn is_modal_open(&self) -> bool {
        !matches!(self.mode, CalendarInputMode::Normal)
    }

    /// Translate one keyboard event into a `CalendarUiIntent`.
    pub fn handle_key_event(
        &mut self,
        key: KeyEvent,
        contract: &ShellContract,
        now: Instant,
    ) -> CalendarUiIntent {
        if key.kind == KeyEventKind::Release {
            return CalendarUiIntent::None;
        }

        // Global quit & destination shortcuts always take precedence over modals.
        let quit_key = contract
            .keybindings
            .global
            .iter()
            .find(|b| b.action == "quit")
            .map_or("ctrl+q", |b| b.key.as_str());
        if matches_binding_key(&key, quit_key) {
            return CalendarUiIntent::Quit;
        }
        if let Some(dest) = resolve_destination_shortcut(key, contract) {
            if dest != "calendar" {
                self.mode = CalendarInputMode::Normal;
                return CalendarUiIntent::SwitchDestination(dest.to_string());
            }
            return CalendarUiIntent::None;
        }

        if self.is_modal_open() {
            return self.handle_modal_key(key, now);
        }

        // Global Ctrl+C exits cleanly in normal mode (no modal open).
        if key.modifiers.contains(KeyModifiers::CONTROL) && matches!(key.code, KeyCode::Char('c')) {
            return CalendarUiIntent::Quit;
        }

        let Some(snap) = self.snapshot.clone() else {
            return match key.code {
                KeyCode::Char('r') if key.modifiers.is_empty() => {
                    CalendarUiIntent::RequestSnapshot { refresh: true }
                }
                _ => CalendarUiIntent::None,
            };
        };

        // Ignore unexpected Ctrl/Alt-modified character keys in normal mode.
        if key
            .modifiers
            .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT)
        {
            return CalendarUiIntent::None;
        }

        // Pane focus cycling (Tab / F6) when both panes are visible.
        if matches!(key.code, KeyCode::Tab | KeyCode::F(6)) {
            if self.last_layout_mode != CalendarLayoutMode::MainOnly {
                self.focus = match self.focus {
                    CalendarPaneFocus::Main => CalendarPaneFocus::Inspector,
                    CalendarPaneFocus::Inspector => CalendarPaneFocus::Main,
                };
            }
            return CalendarUiIntent::None;
        }

        // Scrolling (PageUp / PageDown) respects focused pane.
        match key.code {
            KeyCode::PageDown => {
                match self.focus {
                    CalendarPaneFocus::Main => {
                        self.list_follow_selection = false;
                        self.list_scroll = self.list_scroll.saturating_add(8);
                    }
                    CalendarPaneFocus::Inspector => {
                        self.inspector_scroll = self.inspector_scroll.saturating_add(8);
                    }
                }
                return CalendarUiIntent::None;
            }
            KeyCode::PageUp => {
                match self.focus {
                    CalendarPaneFocus::Main => {
                        self.list_follow_selection = false;
                        self.list_scroll = self.list_scroll.saturating_sub(8);
                    }
                    CalendarPaneFocus::Inspector => {
                        self.inspector_scroll = self.inspector_scroll.saturating_sub(8);
                    }
                }
                return CalendarUiIntent::None;
            }
            _ => {}
        }

        // View switching (1-6, matching ADR-431 numbering).
        if let KeyCode::Char(ch @ '1'..='6') = key.code {
            let target = match ch {
                '1' => "agenda",
                '2' => "week",
                '3' => "sync",
                '4' => "month",
                '5' => "day",
                '6' => "free_busy",
                _ => "agenda",
            };
            if snap.view_mode != target {
                self.list_scroll = 0;
                self.list_follow_selection = true;
                self.inspector_scroll = 0;
                return CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                    action: "set_view".to_string(),
                    view_mode: Some(target.to_string()),
                    ..CalendarCommandRequest::default()
                }));
            }
            return CalendarUiIntent::None;
        }

        let is_sync = snap.view_mode == "sync";

        match key.code {
            KeyCode::Char('r') => CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                action: "refresh".to_string(),
                ..CalendarCommandRequest::default()
            })),
            KeyCode::Char('i') => {
                self.inspector_open = !self.inspector_open;
                if !self.inspector_open {
                    self.focus = CalendarPaneFocus::Main;
                }
                CalendarUiIntent::None
            }
            KeyCode::Char('s') => {
                if !snap.capabilities.can_switch_source {
                    self.set_notice("Alternate Calendar source is unavailable.", true, now);
                    return CalendarUiIntent::None;
                }
                let next_source = if snap.source_mode == "local" {
                    "server"
                } else {
                    "local"
                };
                CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                    action: "switch_source".to_string(),
                    source_mode: Some(next_source.to_string()),
                    ..CalendarCommandRequest::default()
                }))
            }
            KeyCode::Char('c') if !is_sync => {
                if snap.route_disabled {
                    self.set_notice("Server Calendar route is disabled.", true, now);
                    return CalendarUiIntent::None;
                }
                self.mode = CalendarInputMode::NewCalendar {
                    draft: String::new(),
                };
                CalendarUiIntent::None
            }
            KeyCode::Char('j') | KeyCode::Down => {
                if self.focus == CalendarPaneFocus::Inspector {
                    self.inspector_scroll = self.inspector_scroll.saturating_add(1);
                    return CalendarUiIntent::None;
                }
                self.list_follow_selection = true;
                CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                    action: "move_selection".to_string(),
                    direction: Some("down".to_string()),
                    ..CalendarCommandRequest::default()
                }))
            }
            KeyCode::Char('k') | KeyCode::Up => {
                if self.focus == CalendarPaneFocus::Inspector {
                    self.inspector_scroll = self.inspector_scroll.saturating_sub(1);
                    return CalendarUiIntent::None;
                }
                self.list_follow_selection = true;
                CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                    action: "move_selection".to_string(),
                    direction: Some("up".to_string()),
                    ..CalendarCommandRequest::default()
                }))
            }
            KeyCode::Esc => {
                if self.focus == CalendarPaneFocus::Inspector {
                    self.focus = CalendarPaneFocus::Main;
                    return CalendarUiIntent::None;
                }
                if !snap.filters.query.is_empty()
                    || !snap.filters.calendar_ids.is_empty()
                    || !snap.filters.show_local
                    || !snap.filters.show_provider
                    || !snap.filters.show_scheduled
                    || !snap.filters.show_events
                    || !snap.filters.show_todos
                {
                    return CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                        action: "clear_filters".to_string(),
                        ..CalendarCommandRequest::default()
                    }));
                }
                CalendarUiIntent::None
            }
            // Sync-view strictly gated actions
            KeyCode::Char('b') if is_sync => {
                if snap.sync.bindings.is_empty() {
                    self.set_notice("No calendar binding available.", true, now);
                    return CalendarUiIntent::None;
                }
                if snap.sync.bindings.len() == 1 {
                    let only = &snap.sync.bindings[0];
                    if snap.sync.selected_binding_id == Some(only.binding_id) {
                        self.set_notice("No other calendar binding to select.", false, now);
                        return CalendarUiIntent::None;
                    }
                    return CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                        action: "sync_action".to_string(),
                        sync_op: Some("select_binding".to_string()),
                        binding_id: Some(only.binding_id),
                        ..CalendarCommandRequest::default()
                    }));
                }
                let cur_idx = snap
                    .sync
                    .selected_binding_id
                    .and_then(|bid| snap.sync.bindings.iter().position(|b| b.binding_id == bid))
                    .unwrap_or(0);
                let next_idx = (cur_idx + 1) % snap.sync.bindings.len();
                let next_bid = snap.sync.bindings[next_idx].binding_id;
                CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                    action: "sync_action".to_string(),
                    sync_op: Some("select_binding".to_string()),
                    binding_id: Some(next_bid),
                    ..CalendarCommandRequest::default()
                }))
            }
            KeyCode::Char('v') if is_sync => {
                if let Some(aid) = snap.sync.selected_account_id {
                    CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                        action: "sync_action".to_string(),
                        sync_op: Some("verify_account".to_string()),
                        account_id: Some(aid),
                        ..CalendarCommandRequest::default()
                    }))
                } else {
                    self.set_notice("No external account selected.", true, now);
                    CalendarUiIntent::None
                }
            }
            KeyCode::Char('w') if is_sync => {
                if let Some(aid) = snap.sync.selected_account_id {
                    CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                        action: "sync_action".to_string(),
                        sync_op: Some("discover_account".to_string()),
                        account_id: Some(aid),
                        ..CalendarCommandRequest::default()
                    }))
                } else {
                    self.set_notice("No external account selected.", true, now);
                    CalendarUiIntent::None
                }
            }
            KeyCode::Char('z') if is_sync => {
                if let Some(bid) = snap.sync.selected_binding_id {
                    CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                        action: "sync_action".to_string(),
                        sync_op: Some("trigger_sync".to_string()),
                        binding_id: Some(bid),
                        ..CalendarCommandRequest::default()
                    }))
                } else {
                    self.set_notice("No calendar binding selected.", true, now);
                    CalendarUiIntent::None
                }
            }
            KeyCode::Char('e') if is_sync => {
                if let Some(binding) = snap
                    .sync
                    .selected_binding_id
                    .and_then(|bid| snap.sync.bindings.iter().find(|b| b.binding_id == bid))
                {
                    let op = if binding.sync_enabled {
                        "disable_binding"
                    } else {
                        "enable_binding"
                    };
                    CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                        action: "sync_action".to_string(),
                        sync_op: Some(op.to_string()),
                        binding_id: Some(binding.binding_id),
                        ..CalendarCommandRequest::default()
                    }))
                } else {
                    self.set_notice("No calendar binding selected.", true, now);
                    CalendarUiIntent::None
                }
            }
            KeyCode::Char('a') if is_sync => {
                CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                    action: "sync_action".to_string(),
                    sync_op: Some("toggle_auto_sync".to_string()),
                    enabled: Some(!snap.capabilities.auto_sync_on_open),
                    ..CalendarCommandRequest::default()
                }))
            }
            KeyCode::Char('x') if is_sync => {
                if let Some(binding) = snap
                    .sync
                    .selected_binding_id
                    .and_then(|bid| snap.sync.bindings.iter().find(|b| b.binding_id == bid))
                {
                    let label = if binding.remote_display_name.is_empty() {
                        binding.remote_calendar_id.clone()
                    } else {
                        binding.remote_display_name.clone()
                    };
                    self.mode = CalendarInputMode::ConfirmDeleteBinding {
                        binding_id: binding.binding_id,
                        remote_label: label,
                    };
                } else {
                    self.set_notice("No calendar binding selected.", true, now);
                }
                CalendarUiIntent::None
            }
            // Temporal views strictly gated navigation & CRUD actions
            KeyCode::Char('/') if !is_sync => {
                self.filter_draft = snap.filters.query.clone();
                self.mode = CalendarInputMode::FilterEdit;
                CalendarUiIntent::None
            }
            KeyCode::Char('x') if !is_sync => {
                CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                    action: "clear_filters".to_string(),
                    ..CalendarCommandRequest::default()
                }))
            }
            KeyCode::Char('[') if !is_sync => {
                CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                    action: "step_window".to_string(),
                    delta: Some("prev".to_string()),
                    ..CalendarCommandRequest::default()
                }))
            }
            KeyCode::Char(']') if !is_sync => {
                CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                    action: "step_window".to_string(),
                    delta: Some("next".to_string()),
                    ..CalendarCommandRequest::default()
                }))
            }
            KeyCode::Char('h') | KeyCode::Left if !is_sync => {
                CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                    action: "step_day".to_string(),
                    delta: Some("prev".to_string()),
                    ..CalendarCommandRequest::default()
                }))
            }
            KeyCode::Char('l') | KeyCode::Right if !is_sync => {
                CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                    action: "step_day".to_string(),
                    delta: Some("next".to_string()),
                    ..CalendarCommandRequest::default()
                }))
            }
            KeyCode::Char('g') if !is_sync => {
                CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                    action: "jump_today".to_string(),
                    ..CalendarCommandRequest::default()
                }))
            }
            KeyCode::Enter if snap.view_mode == "month" => {
                CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                    action: "drill_into_day".to_string(),
                    day: Some(snap.anchor_date.clone()),
                    ..CalendarCommandRequest::default()
                }))
            }
            KeyCode::Char('n') if !is_sync => {
                if snap.route_disabled {
                    self.set_notice("Server Calendar route is disabled.", true, now);
                    return CalendarUiIntent::None;
                }
                self.mode = CalendarInputMode::NewItem {
                    kind_index: 0,
                    draft_title: String::new(),
                    anchor_date: snap.anchor_date.clone(),
                };
                CalendarUiIntent::None
            }
            KeyCode::Char('e') if !is_sync => {
                if let Some(det) = snap.selected_item.as_ref() {
                    if let Some(cal_item_id) = det.calendar_item_id {
                        if det.can_edit {
                            let occ_start = if !det.start_at.is_empty() {
                                det.start_at.clone()
                            } else {
                                det.due_at.clone()
                            };
                            self.mode = CalendarInputMode::EditItem {
                                item_id: det.item_id.clone(),
                                calendar_item_id: cal_item_id,
                                is_recurring: det.is_recurring && !occ_start.is_empty(),
                                supports_exceptions: snap
                                    .capabilities
                                    .supports_occurrence_exceptions,
                                occurrence_start: occ_start,
                                scope_index: 0,
                                draft_title: clip_utf8_bytes(&det.title, 500),
                            };
                        } else {
                            let msg = if det.read_only_reason.is_empty() {
                                "Selected item is read-only."
                            } else {
                                det.read_only_reason.as_str()
                            };
                            self.set_notice(msg, true, now);
                        }
                    } else {
                        let msg = if det.read_only_reason.is_empty() {
                            "Selected item is read-only."
                        } else {
                            det.read_only_reason.as_str()
                        };
                        self.set_notice(msg, true, now);
                    }
                } else {
                    self.set_notice("No calendar item selected.", true, now);
                }
                CalendarUiIntent::None
            }
            KeyCode::Char('d') if !is_sync => {
                if let Some(det) = snap.selected_item.as_ref() {
                    if let Some(cal_item_id) = det.calendar_item_id {
                        if det.can_delete {
                            let occ_start = if !det.start_at.is_empty() {
                                det.start_at.clone()
                            } else {
                                det.due_at.clone()
                            };
                            self.mode = CalendarInputMode::ConfirmDeleteItem {
                                item_id: det.item_id.clone(),
                                calendar_item_id: cal_item_id,
                                title: det.title.clone(),
                                is_recurring: det.is_recurring && !occ_start.is_empty(),
                                supports_exceptions: snap
                                    .capabilities
                                    .supports_occurrence_exceptions,
                                occurrence_start: occ_start,
                                scope_index: 0,
                            };
                        } else {
                            let msg = if det.read_only_reason.is_empty() {
                                "Selected item cannot be deleted."
                            } else {
                                det.read_only_reason.as_str()
                            };
                            self.set_notice(msg, true, now);
                        }
                    } else {
                        let msg = if det.read_only_reason.is_empty() {
                            "Selected item cannot be deleted."
                        } else {
                            det.read_only_reason.as_str()
                        };
                        self.set_notice(msg, true, now);
                    }
                } else {
                    self.set_notice("No calendar item selected.", true, now);
                }
                CalendarUiIntent::None
            }
            KeyCode::Char('y') if !is_sync => {
                if let Some(det) = snap.selected_item.as_ref() {
                    if let Some(cal_item_id) = det.calendar_item_id {
                        if det.can_copy_local {
                            return CalendarUiIntent::SendCommand(Box::new(
                                CalendarCommandRequest {
                                    action: "copy_item".to_string(),
                                    calendar_item_id: Some(cal_item_id),
                                    ..CalendarCommandRequest::default()
                                },
                            ));
                        }
                    }
                }
                self.set_notice("Selected item cannot be copied locally.", true, now);
                CalendarUiIntent::None
            }
            KeyCode::Char('a') if !is_sync => {
                if let Some(det) = snap.selected_item.as_ref() {
                    if let Some(cal_item_id) = det.calendar_item_id {
                        if det.can_annotate {
                            self.mode = CalendarInputMode::AddAnnotation {
                                item_id: det.item_id.clone(),
                                calendar_item_id: cal_item_id,
                                title: det.title.clone(),
                                draft_body: String::new(),
                            };
                            return CalendarUiIntent::None;
                        }
                    }
                }
                self.set_notice("Selected item cannot be annotated.", true, now);
                CalendarUiIntent::None
            }
            KeyCode::Char('t') if !is_sync => {
                if let Some(det) = snap.selected_item.as_ref() {
                    if let Some(cal_item_id) = det.calendar_item_id {
                        if det.can_edit_tags {
                            self.mode = CalendarInputMode::EditTags {
                                item_id: det.item_id.clone(),
                                calendar_item_id: cal_item_id,
                                title: det.title.clone(),
                                draft_tags: det.local_tags.join(", "),
                            };
                            return CalendarUiIntent::None;
                        }
                    }
                }
                self.set_notice("Selected item tags cannot be edited.", true, now);
                CalendarUiIntent::None
            }
            KeyCode::Char('u') if !is_sync => {
                if let Some(det) = snap.selected_item.as_ref() {
                    if let Some(cal_item_id) = det.calendar_item_id {
                        if det.can_manage_links {
                            self.mode = CalendarInputMode::AddLink {
                                item_id: det.item_id.clone(),
                                calendar_item_id: cal_item_id,
                                title: det.title.clone(),
                                target_type_index: 1, // "note" default
                                draft_target_id: String::new(),
                            };
                            return CalendarUiIntent::None;
                        }
                    }
                }
                self.set_notice("Selected item links cannot be modified.", true, now);
                CalendarUiIntent::None
            }
            KeyCode::Char('m') if !is_sync => {
                if let Some(det) = snap.selected_item.as_ref() {
                    if let Some(cal_item_id) = det.calendar_item_id {
                        if det.can_create_reminder {
                            let default_run = if !det.start_at.is_empty() {
                                if det.start_at.len() == 10 {
                                    format!("{}T09:00:00+00:00", det.start_at)
                                } else {
                                    det.start_at.clone()
                                }
                            } else if !det.due_at.is_empty() {
                                if det.due_at.len() == 10 {
                                    format!("{}T09:00:00+00:00", det.due_at)
                                } else {
                                    det.due_at.clone()
                                }
                            } else {
                                format!("{}T09:00:00+00:00", snap.anchor_date)
                            };
                            self.mode = CalendarInputMode::CreateReminder {
                                item_id: det.item_id.clone(),
                                calendar_item_id: cal_item_id,
                                default_run_at: default_run,
                                draft_title: clip_utf8_bytes(&det.title, 200),
                            };
                            return CalendarUiIntent::None;
                        }
                    }
                }
                self.set_notice("Selected item cannot schedule a reminder.", true, now);
                CalendarUiIntent::None
            }
            KeyCode::Char('o') if !is_sync => {
                if let Some(det) = snap.selected_item.as_ref() {
                    if det.can_open_link {
                        return CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                            action: "open_linked".to_string(),
                            item_id: Some(det.item_id.clone()),
                            ..CalendarCommandRequest::default()
                        }));
                    }
                }
                self.set_notice("Selected item has no safe internal link.", true, now);
                CalendarUiIntent::None
            }
            _ => CalendarUiIntent::None,
        }
    }

    fn handle_modal_key(&mut self, key: KeyEvent, now: Instant) -> CalendarUiIntent {
        let has_ctrl_or_alt = key
            .modifiers
            .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT);
        if matches!(key.code, KeyCode::Esc)
            || (key.modifiers.contains(KeyModifiers::CONTROL)
                && matches!(key.code, KeyCode::Char('c')))
        {
            self.mode = CalendarInputMode::Normal;
            return CalendarUiIntent::None;
        }
        if has_ctrl_or_alt {
            return CalendarUiIntent::None;
        }

        let current_mode = std::mem::take(&mut self.mode);
        match current_mode {
            CalendarInputMode::Normal => CalendarUiIntent::None,
            CalendarInputMode::FilterEdit => match key.code {
                KeyCode::Enter => {
                    let query = self.filter_draft.clone();
                    CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                        action: "set_filter".to_string(),
                        query: Some(query),
                        ..CalendarCommandRequest::default()
                    }))
                }
                KeyCode::Backspace => {
                    self.filter_draft.pop();
                    self.mode = CalendarInputMode::FilterEdit;
                    CalendarUiIntent::None
                }
                KeyCode::Char(ch) => {
                    if !ch.is_control()
                        && self.filter_draft.chars().count() < MAX_CALENDAR_QUERY_CHARS
                    {
                        self.filter_draft.push(ch);
                    }
                    self.mode = CalendarInputMode::FilterEdit;
                    CalendarUiIntent::None
                }
                _ => {
                    self.mode = CalendarInputMode::FilterEdit;
                    CalendarUiIntent::None
                }
            },
            CalendarInputMode::NewCalendar { mut draft } => match key.code {
                KeyCode::Enter => {
                    let name = draft.trim().to_string();
                    if name.is_empty() {
                        self.set_notice("Calendar name cannot be empty.", true, now);
                        self.mode = CalendarInputMode::NewCalendar { draft };
                        return CalendarUiIntent::None;
                    }
                    CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                        action: "create_calendar".to_string(),
                        name: Some(name),
                        ..CalendarCommandRequest::default()
                    }))
                }
                KeyCode::Backspace => {
                    draft.pop();
                    self.mode = CalendarInputMode::NewCalendar { draft };
                    CalendarUiIntent::None
                }
                KeyCode::Char(ch) => {
                    if !ch.is_control() && draft.len() + ch.len_utf8() <= 200 {
                        draft.push(ch);
                    }
                    self.mode = CalendarInputMode::NewCalendar { draft };
                    CalendarUiIntent::None
                }
                _ => {
                    self.mode = CalendarInputMode::NewCalendar { draft };
                    CalendarUiIntent::None
                }
            },
            CalendarInputMode::NewItem {
                mut kind_index,
                mut draft_title,
                anchor_date,
            } => match key.code {
                KeyCode::Tab => {
                    kind_index = (kind_index + 1) % 2;
                    self.mode = CalendarInputMode::NewItem {
                        kind_index,
                        draft_title,
                        anchor_date,
                    };
                    CalendarUiIntent::None
                }
                KeyCode::Enter => {
                    let title = draft_title.trim().to_string();
                    if title.is_empty() {
                        self.set_notice("Item title cannot be empty.", true, now);
                        self.mode = CalendarInputMode::NewItem {
                            kind_index,
                            draft_title,
                            anchor_date,
                        };
                        return CalendarUiIntent::None;
                    }
                    if kind_index == 0 {
                        CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                            action: "create_item".to_string(),
                            kind: Some("event".to_string()),
                            title: Some(title),
                            start_at: Some(format!("{anchor_date}T09:00:00+00:00")),
                            end_at: Some(format!("{anchor_date}T10:00:00+00:00")),
                            ..CalendarCommandRequest::default()
                        }))
                    } else {
                        CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                            action: "create_item".to_string(),
                            kind: Some("todo".to_string()),
                            title: Some(title),
                            due_at: Some(format!("{anchor_date}T17:00:00+00:00")),
                            ..CalendarCommandRequest::default()
                        }))
                    }
                }
                KeyCode::Backspace => {
                    draft_title.pop();
                    self.mode = CalendarInputMode::NewItem {
                        kind_index,
                        draft_title,
                        anchor_date,
                    };
                    CalendarUiIntent::None
                }
                KeyCode::Char(ch) => {
                    if !ch.is_control() && draft_title.len() + ch.len_utf8() <= 500 {
                        draft_title.push(ch);
                    }
                    self.mode = CalendarInputMode::NewItem {
                        kind_index,
                        draft_title,
                        anchor_date,
                    };
                    CalendarUiIntent::None
                }
                _ => {
                    self.mode = CalendarInputMode::NewItem {
                        kind_index,
                        draft_title,
                        anchor_date,
                    };
                    CalendarUiIntent::None
                }
            },
            CalendarInputMode::EditItem {
                item_id,
                calendar_item_id,
                is_recurring,
                supports_exceptions,
                occurrence_start,
                mut scope_index,
                mut draft_title,
            } => match key.code {
                KeyCode::Tab if is_recurring && supports_exceptions => {
                    scope_index = (scope_index + 1) % 3;
                    self.mode = CalendarInputMode::EditItem {
                        item_id,
                        calendar_item_id,
                        is_recurring,
                        supports_exceptions,
                        occurrence_start,
                        scope_index,
                        draft_title,
                    };
                    CalendarUiIntent::None
                }
                KeyCode::Enter => {
                    let title = draft_title.trim().to_string();
                    if title.is_empty() {
                        self.set_notice("Title cannot be empty.", true, now);
                        self.mode = CalendarInputMode::EditItem {
                            item_id,
                            calendar_item_id,
                            is_recurring,
                            supports_exceptions,
                            occurrence_start,
                            scope_index,
                            draft_title,
                        };
                        return CalendarUiIntent::None;
                    }
                    if title.len() > 500 {
                        self.set_notice("Title must be <= 500 UTF-8 bytes.", true, now);
                        self.mode = CalendarInputMode::EditItem {
                            item_id,
                            calendar_item_id,
                            is_recurring,
                            supports_exceptions,
                            occurrence_start,
                            scope_index,
                            draft_title,
                        };
                        return CalendarUiIntent::None;
                    }
                    let scope = if is_recurring && supports_exceptions {
                        match scope_index {
                            1 => "single",
                            2 => "following",
                            _ => "series",
                        }
                    } else {
                        "series"
                    };
                    let occ = if scope == "series" {
                        None
                    } else {
                        Some(occurrence_start)
                    };
                    CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                        action: "update_item".to_string(),
                        calendar_item_id: Some(calendar_item_id),
                        scope: Some(scope.to_string()),
                        occurrence_start: occ,
                        title: Some(title),
                        ..CalendarCommandRequest::default()
                    }))
                }
                KeyCode::Backspace => {
                    draft_title.pop();
                    self.mode = CalendarInputMode::EditItem {
                        item_id,
                        calendar_item_id,
                        is_recurring,
                        supports_exceptions,
                        occurrence_start,
                        scope_index,
                        draft_title,
                    };
                    CalendarUiIntent::None
                }
                KeyCode::Char(ch) => {
                    if !ch.is_control() && draft_title.len() + ch.len_utf8() <= 500 {
                        draft_title.push(ch);
                    }
                    self.mode = CalendarInputMode::EditItem {
                        item_id,
                        calendar_item_id,
                        is_recurring,
                        supports_exceptions,
                        occurrence_start,
                        scope_index,
                        draft_title,
                    };
                    CalendarUiIntent::None
                }
                _ => {
                    self.mode = CalendarInputMode::EditItem {
                        item_id,
                        calendar_item_id,
                        is_recurring,
                        supports_exceptions,
                        occurrence_start,
                        scope_index,
                        draft_title,
                    };
                    CalendarUiIntent::None
                }
            },
            CalendarInputMode::ConfirmDeleteItem {
                item_id,
                calendar_item_id,
                title,
                is_recurring,
                supports_exceptions,
                occurrence_start,
                mut scope_index,
            } => match key.code {
                KeyCode::Tab if is_recurring && supports_exceptions => {
                    scope_index = (scope_index + 1) % 2;
                    self.mode = CalendarInputMode::ConfirmDeleteItem {
                        item_id,
                        calendar_item_id,
                        title,
                        is_recurring,
                        supports_exceptions,
                        occurrence_start,
                        scope_index,
                    };
                    CalendarUiIntent::None
                }
                KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter => {
                    let scope = if is_recurring && supports_exceptions && scope_index == 1 {
                        "single"
                    } else {
                        "series"
                    };
                    let occ = if scope == "single" {
                        Some(occurrence_start)
                    } else {
                        None
                    };
                    CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                        action: "delete_item".to_string(),
                        calendar_item_id: Some(calendar_item_id),
                        scope: Some(scope.to_string()),
                        occurrence_start: occ,
                        ..CalendarCommandRequest::default()
                    }))
                }
                KeyCode::Char('n') | KeyCode::Char('N') => CalendarUiIntent::None,
                _ => {
                    self.mode = CalendarInputMode::ConfirmDeleteItem {
                        item_id,
                        calendar_item_id,
                        title,
                        is_recurring,
                        supports_exceptions,
                        occurrence_start,
                        scope_index,
                    };
                    CalendarUiIntent::None
                }
            },
            CalendarInputMode::AddAnnotation {
                item_id,
                calendar_item_id,
                title,
                mut draft_body,
            } => match key.code {
                KeyCode::Enter => {
                    let body = draft_body.trim().to_string();
                    if body.is_empty() {
                        self.set_notice("Annotation body cannot be empty.", true, now);
                        self.mode = CalendarInputMode::AddAnnotation {
                            item_id,
                            calendar_item_id,
                            title,
                            draft_body,
                        };
                        return CalendarUiIntent::None;
                    }
                    CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                        action: "add_annotation".to_string(),
                        calendar_item_id: Some(calendar_item_id),
                        body: Some(body),
                        ..CalendarCommandRequest::default()
                    }))
                }
                KeyCode::Backspace => {
                    draft_body.pop();
                    self.mode = CalendarInputMode::AddAnnotation {
                        item_id,
                        calendar_item_id,
                        title,
                        draft_body,
                    };
                    CalendarUiIntent::None
                }
                KeyCode::Char(ch) => {
                    if !ch.is_control()
                        && draft_body.len() + ch.len_utf8() <= MAX_CALENDAR_BODY_BYTES
                    {
                        draft_body.push(ch);
                    }
                    self.mode = CalendarInputMode::AddAnnotation {
                        item_id,
                        calendar_item_id,
                        title,
                        draft_body,
                    };
                    CalendarUiIntent::None
                }
                _ => {
                    self.mode = CalendarInputMode::AddAnnotation {
                        item_id,
                        calendar_item_id,
                        title,
                        draft_body,
                    };
                    CalendarUiIntent::None
                }
            },
            CalendarInputMode::EditTags {
                item_id,
                calendar_item_id,
                title,
                mut draft_tags,
            } => match key.code {
                KeyCode::Enter => {
                    let tags: Vec<String> = draft_tags
                        .split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect();
                    if tags.len() > 50 {
                        self.set_notice("At most 50 tags allowed.", true, now);
                        self.mode = CalendarInputMode::EditTags {
                            item_id,
                            calendar_item_id,
                            title,
                            draft_tags,
                        };
                        return CalendarUiIntent::None;
                    }
                    if tags.iter().any(|t| t.len() > 128) {
                        self.set_notice("Each tag must be <= 128 UTF-8 bytes.", true, now);
                        self.mode = CalendarInputMode::EditTags {
                            item_id,
                            calendar_item_id,
                            title,
                            draft_tags,
                        };
                        return CalendarUiIntent::None;
                    }
                    CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                        action: "update_tags".to_string(),
                        calendar_item_id: Some(calendar_item_id),
                        tags: Some(tags),
                        ..CalendarCommandRequest::default()
                    }))
                }
                KeyCode::Backspace => {
                    draft_tags.pop();
                    self.mode = CalendarInputMode::EditTags {
                        item_id,
                        calendar_item_id,
                        title,
                        draft_tags,
                    };
                    CalendarUiIntent::None
                }
                KeyCode::Char(ch) => {
                    if !ch.is_control() && draft_tags.len() + ch.len_utf8() <= 512 {
                        draft_tags.push(ch);
                    }
                    self.mode = CalendarInputMode::EditTags {
                        item_id,
                        calendar_item_id,
                        title,
                        draft_tags,
                    };
                    CalendarUiIntent::None
                }
                _ => {
                    self.mode = CalendarInputMode::EditTags {
                        item_id,
                        calendar_item_id,
                        title,
                        draft_tags,
                    };
                    CalendarUiIntent::None
                }
            },
            CalendarInputMode::AddLink {
                item_id,
                calendar_item_id,
                title,
                mut target_type_index,
                mut draft_target_id,
            } => match key.code {
                KeyCode::Tab => {
                    target_type_index = (target_type_index + 1) % CALENDAR_SAFE_LINK_TARGETS.len();
                    self.mode = CalendarInputMode::AddLink {
                        item_id,
                        calendar_item_id,
                        title,
                        target_type_index,
                        draft_target_id,
                    };
                    CalendarUiIntent::None
                }
                KeyCode::Enter => {
                    let tid = draft_target_id.trim().to_string();
                    if tid.is_empty() {
                        self.set_notice("Link target ID cannot be empty.", true, now);
                        self.mode = CalendarInputMode::AddLink {
                            item_id,
                            calendar_item_id,
                            title,
                            target_type_index,
                            draft_target_id,
                        };
                        return CalendarUiIntent::None;
                    }
                    let target_type = CALENDAR_SAFE_LINK_TARGETS
                        .get(target_type_index)
                        .copied()
                        .unwrap_or("note");
                    CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                        action: "create_link".to_string(),
                        calendar_item_id: Some(calendar_item_id),
                        target_type: Some(target_type.to_string()),
                        target_id: Some(tid),
                        ..CalendarCommandRequest::default()
                    }))
                }
                KeyCode::Backspace => {
                    draft_target_id.pop();
                    self.mode = CalendarInputMode::AddLink {
                        item_id,
                        calendar_item_id,
                        title,
                        target_type_index,
                        draft_target_id,
                    };
                    CalendarUiIntent::None
                }
                KeyCode::Char(ch) => {
                    if !ch.is_control() && draft_target_id.len() + ch.len_utf8() <= 300 {
                        draft_target_id.push(ch);
                    }
                    self.mode = CalendarInputMode::AddLink {
                        item_id,
                        calendar_item_id,
                        title,
                        target_type_index,
                        draft_target_id,
                    };
                    CalendarUiIntent::None
                }
                _ => {
                    self.mode = CalendarInputMode::AddLink {
                        item_id,
                        calendar_item_id,
                        title,
                        target_type_index,
                        draft_target_id,
                    };
                    CalendarUiIntent::None
                }
            },
            CalendarInputMode::CreateReminder {
                item_id,
                calendar_item_id,
                default_run_at,
                mut draft_title,
            } => match key.code {
                KeyCode::Enter => {
                    let title = draft_title.trim().to_string();
                    if title.is_empty() {
                        self.set_notice("Reminder title cannot be empty.", true, now);
                        self.mode = CalendarInputMode::CreateReminder {
                            item_id,
                            calendar_item_id,
                            default_run_at,
                            draft_title,
                        };
                        return CalendarUiIntent::None;
                    }
                    if title.len() > 200 {
                        self.set_notice("Reminder title must be <= 200 UTF-8 bytes.", true, now);
                        self.mode = CalendarInputMode::CreateReminder {
                            item_id,
                            calendar_item_id,
                            default_run_at,
                            draft_title,
                        };
                        return CalendarUiIntent::None;
                    }
                    CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                        action: "create_reminder".to_string(),
                        calendar_item_id: Some(calendar_item_id),
                        title: Some(title),
                        schedule_kind: Some("one_time".to_string()),
                        run_at: Some(default_run_at),
                        ..CalendarCommandRequest::default()
                    }))
                }
                KeyCode::Backspace => {
                    draft_title.pop();
                    self.mode = CalendarInputMode::CreateReminder {
                        item_id,
                        calendar_item_id,
                        default_run_at,
                        draft_title,
                    };
                    CalendarUiIntent::None
                }
                KeyCode::Char(ch) => {
                    if !ch.is_control() && draft_title.len() + ch.len_utf8() <= 200 {
                        draft_title.push(ch);
                    }
                    self.mode = CalendarInputMode::CreateReminder {
                        item_id,
                        calendar_item_id,
                        default_run_at,
                        draft_title,
                    };
                    CalendarUiIntent::None
                }
                _ => {
                    self.mode = CalendarInputMode::CreateReminder {
                        item_id,
                        calendar_item_id,
                        default_run_at,
                        draft_title,
                    };
                    CalendarUiIntent::None
                }
            },
            CalendarInputMode::ConfirmDeleteBinding {
                binding_id,
                remote_label,
            } => match key.code {
                KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter => {
                    CalendarUiIntent::SendCommand(Box::new(CalendarCommandRequest {
                        action: "sync_action".to_string(),
                        sync_op: Some("delete_binding".to_string()),
                        binding_id: Some(binding_id),
                        ..CalendarCommandRequest::default()
                    }))
                }
                KeyCode::Char('n') | KeyCode::Char('N') => CalendarUiIntent::None,
                _ => {
                    self.mode = CalendarInputMode::ConfirmDeleteBinding {
                        binding_id,
                        remote_label,
                    };
                    CalendarUiIntent::None
                }
            },
        }
    }
}

fn tail_window(text: &str, max_chars: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_chars {
        text.to_string()
    } else {
        let start = chars.len().saturating_sub(max_chars.saturating_sub(1));
        let mut out = String::from("…");
        for ch in &chars[start..] {
            out.push(*ch);
        }
        out
    }
}

/// Render the standalone Calendar view (no global attention badge).
pub fn render_calendar_view(
    state: &mut CalendarViewState,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
) {
    render_calendar_view_with_attention(state, None, contract, palette, frame);
}

/// Render the Calendar view with optional global attention badge.
pub fn render_calendar_view_with_attention(
    state: &mut CalendarViewState,
    attention_badge: Option<&str>,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
) {
    let area = frame.area();
    if area.width < 10 || area.height < 5 {
        return;
    }

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1), // Nav bar
            Constraint::Length(2), // Header + view chips
            Constraint::Min(3),    // Main + Inspector
            Constraint::Length(1), // Prompt / notice / status
            Constraint::Length(1), // Footer
        ])
        .split(area);

    render_shell_nav_bar(
        "calendar",
        attention_badge,
        contract,
        palette,
        frame,
        chunks[0],
    );
    render_header(frame, chunks[1], state, palette);

    if let Some(snap) = state.snapshot.clone() {
        let layout_mode = calendar_layout_mode(
            chunks[2].width,
            chunks[2].height,
            state.inspector_open && snap.view_mode != "sync",
        );
        state.last_layout_mode = layout_mode;
        if layout_mode == CalendarLayoutMode::MainOnly {
            state.focus = CalendarPaneFocus::Main;
        }

        match layout_mode {
            CalendarLayoutMode::Split => {
                let panes = Layout::default()
                    .direction(Direction::Horizontal)
                    .constraints([Constraint::Percentage(62), Constraint::Percentage(38)])
                    .split(chunks[2]);
                render_main_pane(frame, panes[0], state, &snap, palette);
                render_inspector_pane(frame, panes[1], state, &snap, palette);
            }
            CalendarLayoutMode::Stacked => {
                let panes = Layout::default()
                    .direction(Direction::Vertical)
                    .constraints([Constraint::Percentage(58), Constraint::Percentage(42)])
                    .split(chunks[2]);
                render_main_pane(frame, panes[0], state, &snap, palette);
                render_inspector_pane(frame, panes[1], state, &snap, palette);
            }
            CalendarLayoutMode::MainOnly => {
                render_main_pane(frame, chunks[2], state, &snap, palette);
            }
        }
    } else {
        state.last_layout_mode = CalendarLayoutMode::MainOnly;
        let loading = Paragraph::new("Loading Calendar…")
            .style(
                Style::default()
                    .fg(palette.text_muted)
                    .bg(palette.background),
            )
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(palette.border))
                    .title(" Calendar "),
            );
        frame.render_widget(loading, chunks[2]);
    }

    render_status_or_prompt(frame, chunks[3], state, palette);

    let hints = build_footer_hints(state);
    render_shell_footer(&hints, contract, palette, frame, chunks[4]);
}

fn render_header(
    frame: &mut Frame<'_>,
    area: Rect,
    state: &CalendarViewState,
    palette: &ResolvedPalette,
) {
    let Some(snap) = &state.snapshot else {
        let p = Paragraph::new("Calendar · Loading…").style(
            Style::default()
                .fg(palette.text_primary)
                .bg(palette.surface),
        );
        frame.render_widget(p, area);
        return;
    };

    let source_style = if snap.source_mode == "server" {
        Style::default()
            .fg(palette.status_warning_readable)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default()
            .fg(palette.status_ready_readable)
            .add_modifier(Modifier::BOLD)
    };
    let line1 = Line::from(vec![
        Span::styled(
            " Calendar ",
            Style::default()
                .fg(palette.focus_accent)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("[{}] ", sanitize_display_line(&snap.source_mode)),
            source_style,
        ),
        Span::styled(
            sanitize_display_line(&snap.header_line),
            Style::default().fg(palette.text_primary),
        ),
    ]);

    let chips: [(&str, &str, &str); 6] = [
        ("1", "Agenda", "agenda"),
        ("2", "Week", "week"),
        ("3", "Sync", "sync"),
        ("4", "Month", "month"),
        ("5", "Day", "day"),
        ("6", "Free", "free_busy"),
    ];
    let mut chip_spans: Vec<Span<'_>> = Vec::new();
    chip_spans.push(Span::raw(" "));
    for (key, label, id) in chips {
        let active = snap.view_mode == id;
        let style = if active {
            Style::default()
                .fg(palette.focus_fg)
                .bg(palette.focus_bg)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(palette.text_muted)
        };
        chip_spans.push(Span::styled(format!(" {key}:{label} "), style));
        chip_spans.push(Span::raw(" "));
    }
    if !snap.filters.query.is_empty() {
        chip_spans.push(Span::styled(
            format!(" /{} ", sanitize_display_line(&snap.filters.query)),
            Style::default().fg(palette.value_fg),
        ));
    }
    if snap.route_disabled {
        chip_spans.push(Span::styled(
            " [404 disabled] ",
            Style::default()
                .fg(palette.status_error_readable)
                .add_modifier(Modifier::BOLD),
        ));
    } else if snap.partial {
        chip_spans.push(Span::styled(
            " [partial] ",
            Style::default().fg(palette.status_warning_readable),
        ));
    }

    let p = Paragraph::new(vec![line1, Line::from(chip_spans)])
        .style(Style::default().bg(palette.surface));
    frame.render_widget(p, area);
}

fn render_main_pane(
    frame: &mut Frame<'_>,
    area: Rect,
    state: &mut CalendarViewState,
    snap: &CalendarSnapshotResponse,
    palette: &ResolvedPalette,
) {
    let focused = state.focus == CalendarPaneFocus::Main;
    let border_color = if focused {
        palette.focus_accent
    } else {
        palette.border
    };
    let title = format!(
        " {} ({}) ",
        snap.view_mode.replace('_', "-").to_uppercase(),
        sanitize_display_line(&snap.anchor_date)
    );
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(border_color))
        .title(title)
        .style(Style::default().bg(palette.panel));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let (mut lines, mut selected_line_idx) = match snap.view_mode.as_str() {
        "sync" => build_sync_lines(snap, palette),
        "month" => build_month_lines(snap, palette),
        "day" => build_day_lines(snap, palette),
        "free_busy" => build_free_busy_lines(snap, palette),
        "week" => build_week_lines(snap, palette),
        _ => build_agenda_lines(snap, palette),
    };
    if !snap.error_message.is_empty() {
        lines.insert(
            0,
            Line::from(Span::styled(
                format!("! {}", sanitize_display_line(&snap.error_message)),
                Style::default().fg(palette.status_error_readable),
            )),
        );
        if let Some(idx) = selected_line_idx.as_mut() {
            *idx += 1;
        }
    }

    let viewport = inner.height.max(1) as usize;
    let max_scroll = lines.len().saturating_sub(viewport);
    if state.list_follow_selection {
        if let Some(sel_idx) = selected_line_idx {
            if sel_idx < state.list_scroll {
                state.list_scroll = sel_idx;
            } else if sel_idx >= state.list_scroll.saturating_add(viewport) {
                state.list_scroll = sel_idx.saturating_add(1).saturating_sub(viewport);
            }
        }
    }
    if state.list_scroll > max_scroll {
        state.list_scroll = max_scroll;
    }

    let visible: Vec<Line<'_>> = lines
        .into_iter()
        .skip(state.list_scroll)
        .take(viewport)
        .collect();
    let para = Paragraph::new(visible).style(Style::default().bg(palette.panel));
    frame.render_widget(para, inner);
}

fn format_item_line<'a>(
    row: &crate::calendar_protocol::CalendarItemRowPayload,
    selected: bool,
    palette: &ResolvedPalette,
) -> Line<'a> {
    let prefix = if selected { "▸ " } else { "  " };
    let time_lbl = if row.time_label.is_empty() {
        "     ".to_string()
    } else {
        sanitize_display_line(&row.time_label)
    };
    let mut badges = format!("[{}]", sanitize_display_line(&row.ownership_label));
    if row.kind == "todo" {
        badges.push_str(" [todo]");
    }
    if row.is_recurring {
        badges.push_str(" [rec]");
    }
    if row.has_internal_link {
        badges.push_str(" [link]");
    }
    let title = sanitize_display_line(&row.title);
    let loc = if row.location.is_empty() {
        String::new()
    } else {
        format!(" @ {}", sanitize_display_line(&row.location))
    };
    let text = format!("{prefix}{time_lbl:<11} {title}{loc} {badges}");
    let style = if selected {
        Style::default()
            .fg(palette.focus_fg)
            .bg(palette.focus_bg)
            .add_modifier(Modifier::BOLD)
    } else if row.status.eq_ignore_ascii_case("cancelled")
        || row.status.eq_ignore_ascii_case("canceled")
    {
        Style::default().fg(palette.text_disabled)
    } else {
        Style::default().fg(palette.text_primary)
    };
    Line::from(Span::styled(text, style))
}

fn build_agenda_lines<'a>(
    snap: &CalendarSnapshotResponse,
    palette: &ResolvedPalette,
) -> (Vec<Line<'a>>, Option<usize>) {
    let mut lines: Vec<Line<'a>> = Vec::new();
    let mut selected_idx: Option<usize> = None;

    if snap.items.is_empty() {
        lines.push(Line::from(Span::styled(
            "  No calendar items in this window. Press 'n' to create one.",
            Style::default().fg(palette.text_muted),
        )));
        return (lines, None);
    }

    let mut current_day = String::new();
    for row in &snap.items {
        if row.day_key != current_day {
            current_day = row.day_key.clone();
            let marker = if current_day == snap.anchor_date {
                " *"
            } else {
                ""
            };
            lines.push(Line::from(Span::styled(
                format!(
                    "── {}{marker} ──",
                    if current_day.is_empty() {
                        "(unscheduled)".to_string()
                    } else {
                        sanitize_display_line(&current_day)
                    }
                ),
                Style::default()
                    .fg(palette.focus_accent)
                    .add_modifier(Modifier::BOLD),
            )));
        }
        let is_sel = row.item_id == snap.selected_item_id;
        if is_sel {
            selected_idx = Some(lines.len());
        }
        lines.push(format_item_line(row, is_sel, palette));
    }
    (lines, selected_idx)
}

fn build_week_lines<'a>(
    snap: &CalendarSnapshotResponse,
    palette: &ResolvedPalette,
) -> (Vec<Line<'a>>, Option<usize>) {
    let mut lines: Vec<Line<'a>> = Vec::new();
    let mut selected_idx: Option<usize> = None;

    for bucket in &snap.day_buckets {
        let mut flags = String::new();
        if bucket.is_today {
            flags.push_str(" [Today]");
        }
        if bucket.is_anchor {
            flags.push_str(" *");
        }
        lines.push(Line::from(Span::styled(
            format!(
                "── {}{flags} ({} items) ──",
                sanitize_display_line(&bucket.day),
                bucket.item_ids.len()
            ),
            Style::default()
                .fg(if bucket.is_anchor {
                    palette.focus_accent
                } else {
                    palette.text_muted
                })
                .add_modifier(Modifier::BOLD),
        )));
        if bucket.item_ids.is_empty() {
            lines.push(Line::from(Span::styled(
                "    (no items)",
                Style::default().fg(palette.text_disabled),
            )));
        } else {
            for iid in &bucket.item_ids {
                if let Some(row) = snap.items.iter().find(|r| &r.item_id == iid) {
                    let is_sel = row.item_id == snap.selected_item_id;
                    if is_sel {
                        selected_idx = Some(lines.len());
                    }
                    lines.push(format_item_line(row, is_sel, palette));
                }
            }
        }
    }
    (lines, selected_idx)
}

fn build_month_lines<'a>(
    snap: &CalendarSnapshotResponse,
    palette: &ResolvedPalette,
) -> (Vec<Line<'a>>, Option<usize>) {
    let mut lines: Vec<Line<'a>> = Vec::new();
    let mut selected_idx: Option<usize> = None;

    lines.push(Line::from(Span::styled(
        "  Mo       Tu       We       Th       Fr       Sa       Su",
        Style::default()
            .fg(palette.text_muted)
            .add_modifier(Modifier::BOLD),
    )));

    for week in snap.day_buckets.chunks(7) {
        let mut spans: Vec<Span<'a>> = vec![Span::raw("  ")];
        for cell in week {
            let day_num = cell.day.get(8..10).unwrap_or("??");
            let count_tag = if cell.item_ids.is_empty() {
                "    ".to_string()
            } else {
                format!("({:>2})", cell.item_ids.len())
            };
            let cell_txt = format!("{day_num}{count_tag}   ");
            let style = if cell.is_anchor {
                Style::default()
                    .fg(palette.focus_fg)
                    .bg(palette.focus_bg)
                    .add_modifier(Modifier::BOLD)
            } else if cell.is_today {
                Style::default()
                    .fg(palette.status_ready_readable)
                    .add_modifier(Modifier::BOLD)
            } else if !cell.in_month {
                Style::default().fg(palette.text_disabled)
            } else {
                Style::default().fg(palette.text_primary)
            };
            spans.push(Span::styled(cell_txt, style));
        }
        lines.push(Line::from(spans));
    }

    lines.push(Line::from(Span::styled(
        format!(
            "── Focused day {} (Enter to drill into Day view) ──",
            sanitize_display_line(&snap.anchor_date)
        ),
        Style::default()
            .fg(palette.focus_accent)
            .add_modifier(Modifier::BOLD),
    )));
    if let Some(bucket) = snap.day_buckets.iter().find(|b| b.day == snap.anchor_date) {
        if bucket.item_ids.is_empty() {
            lines.push(Line::from(Span::styled(
                "  No items on focused day.",
                Style::default().fg(palette.text_muted),
            )));
        } else {
            for iid in &bucket.item_ids {
                if let Some(row) = snap.items.iter().find(|r| &r.item_id == iid) {
                    let is_sel = row.item_id == snap.selected_item_id;
                    if is_sel {
                        selected_idx = Some(lines.len());
                    }
                    lines.push(format_item_line(row, is_sel, palette));
                }
            }
        }
    }
    (lines, selected_idx)
}

fn build_day_lines<'a>(
    snap: &CalendarSnapshotResponse,
    palette: &ResolvedPalette,
) -> (Vec<Line<'a>>, Option<usize>) {
    let mut lines: Vec<Line<'a>> = Vec::new();
    let mut selected_idx: Option<usize> = None;

    if let Some(bucket) = snap.day_buckets.first() {
        lines.push(Line::from(Span::styled(
            format!(
                "  Day {} · Busy: {}m · Free: {}m · All-day: {}",
                sanitize_display_line(&bucket.day),
                bucket.busy_minutes,
                bucket.free_minutes,
                bucket.all_day_count
            ),
            Style::default()
                .fg(palette.focus_accent)
                .add_modifier(Modifier::BOLD),
        )));
        for row in &snap.items {
            let is_sel = row.item_id == snap.selected_item_id;
            if is_sel {
                selected_idx = Some(lines.len());
            }
            lines.push(format_item_line(row, is_sel, palette));
        }
        if !bucket.free_slots.is_empty() {
            lines.push(Line::from(Span::styled(
                "── Free Windows (08:00-20:00) ──",
                Style::default().fg(palette.status_ready_readable),
            )));
            for slot in &bucket.free_slots {
                lines.push(Line::from(Span::styled(
                    format!("  ○ Free {}", sanitize_display_line(slot)),
                    Style::default().fg(palette.status_ready_readable),
                )));
            }
        }
    } else {
        lines.push(Line::from(Span::styled(
            "  No schedule data for this day.",
            Style::default().fg(palette.text_muted),
        )));
    }
    (lines, selected_idx)
}

fn build_free_busy_lines<'a>(
    snap: &CalendarSnapshotResponse,
    palette: &ResolvedPalette,
) -> (Vec<Line<'a>>, Option<usize>) {
    let mut lines: Vec<Line<'a>> = Vec::new();
    let mut selected_idx: Option<usize> = None;

    for bucket in &snap.day_buckets {
        let filled = ((bucket.busy_minutes.min(720) as usize) * 12) / 720;
        let bar = format!("{}{}", "█".repeat(filled), "░".repeat(12 - filled));
        let marker = if bucket.is_anchor { "▸ " } else { "  " };
        let slots = if bucket.free_slots.is_empty() {
            "No free slots".to_string()
        } else {
            bucket
                .free_slots
                .iter()
                .take(2)
                .map(|s| sanitize_display_line(s))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let style = if bucket.is_anchor {
            Style::default()
                .fg(palette.focus_accent)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(palette.text_primary)
        };
        lines.push(Line::from(Span::styled(
            format!(
                "{marker}{} [{bar}] busy {:>3}m free {:>3}m · {slots}",
                sanitize_display_line(&bucket.day),
                bucket.busy_minutes,
                bucket.free_minutes
            ),
            style,
        )));
    }

    if !snap.items.is_empty() {
        lines.push(Line::from(Span::styled(
            "── Busy Items ──",
            Style::default().fg(palette.text_muted),
        )));
        for row in &snap.items {
            let is_sel = row.item_id == snap.selected_item_id;
            if is_sel {
                selected_idx = Some(lines.len());
            }
            lines.push(format_item_line(row, is_sel, palette));
        }
    }
    (lines, selected_idx)
}

fn build_sync_lines<'a>(
    snap: &CalendarSnapshotResponse,
    palette: &ResolvedPalette,
) -> (Vec<Line<'a>>, Option<usize>) {
    let mut lines: Vec<Line<'a>> = Vec::new();
    let mut selected_idx: Option<usize> = None;

    lines.push(Line::from(Span::styled(
        format!(
            "  Auto-sync overdue bindings on open: {} (press 'a' to toggle)",
            if snap.capabilities.auto_sync_on_open {
                "ON"
            } else {
                "OFF"
            }
        ),
        Style::default().fg(palette.value_fg),
    )));

    lines.push(Line::from(Span::styled(
        format!("── External Accounts ({}) ──", snap.sync.accounts.len()),
        Style::default()
            .fg(palette.focus_accent)
            .add_modifier(Modifier::BOLD),
    )));
    if snap.sync.accounts.is_empty() {
        lines.push(Line::from(Span::styled(
            "  No external CalDAV accounts configured.",
            Style::default().fg(palette.text_muted),
        )));
    } else {
        for acct in &snap.sync.accounts {
            let is_sel = snap.sync.selected_account_id == Some(acct.account_id);
            if is_sel {
                selected_idx = Some(lines.len());
            }
            let prefix = if is_sel { "▸ " } else { "  " };
            let style = if is_sel {
                Style::default()
                    .fg(palette.focus_fg)
                    .bg(palette.focus_bg)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(palette.text_primary)
            };
            lines.push(Line::from(Span::styled(
                format!(
                    "{prefix}#{} {} [{}] {}",
                    acct.account_id,
                    sanitize_display_line(&acct.display_name),
                    sanitize_display_line(&acct.status),
                    sanitize_display_line(&acct.server_url)
                ),
                style,
            )));
        }
    }

    lines.push(Line::from(Span::styled(
        format!("── Bindings ({}) ──", snap.sync.bindings.len()),
        Style::default()
            .fg(palette.focus_accent)
            .add_modifier(Modifier::BOLD),
    )));
    for b in &snap.sync.bindings {
        let is_sel = snap.sync.selected_binding_id == Some(b.binding_id);
        let label = if b.remote_display_name.is_empty() {
            &b.remote_calendar_id
        } else {
            &b.remote_display_name
        };
        let state_lbl = if b.sync_enabled {
            "enabled"
        } else {
            "disabled"
        };
        let err = if b.last_error.is_empty() {
            String::new()
        } else {
            format!(" ! {}", sanitize_display_line(&b.last_error))
        };
        lines.push(Line::from(Span::styled(
            format!(
                "{}#{} {} -> cal#{} [{}]{err}",
                if is_sel { "▸ " } else { "  " },
                b.binding_id,
                sanitize_display_line(label),
                b.calendar_id,
                state_lbl
            ),
            Style::default().fg(if b.sync_enabled {
                palette.text_primary
            } else {
                palette.text_muted
            }),
        )));
    }

    if !snap.sync.discovered_calendars.is_empty() {
        lines.push(Line::from(Span::styled(
            format!(
                "── Discovered Remote Calendars ({}) ──",
                snap.sync.discovered_calendars.len()
            ),
            Style::default().fg(palette.status_ready_readable),
        )));
        for d in &snap.sync.discovered_calendars {
            lines.push(Line::from(Span::styled(
                format!(
                    "  acct#{} {} ({})",
                    d.account_id,
                    sanitize_display_line(&d.remote_display_name),
                    sanitize_display_line(&d.remote_calendar_id)
                ),
                Style::default().fg(palette.text_primary),
            )));
        }
    }

    if !snap.sync.sync_events.is_empty() {
        lines.push(Line::from(Span::styled(
            format!("── Recent Sync Events ({}) ──", snap.sync.sync_events.len()),
            Style::default().fg(palette.text_muted),
        )));
        for ev in snap.sync.sync_events.iter().take(10) {
            lines.push(Line::from(Span::styled(
                format!(
                    "  {} [{}] seen={} upserted={} tombstoned={}",
                    sanitize_display_line(&ev.event_type),
                    sanitize_display_line(&ev.status),
                    ev.items_seen,
                    ev.items_upserted,
                    ev.items_tombstoned
                ),
                Style::default().fg(palette.text_muted),
            )));
        }
    }
    (lines, selected_idx)
}

fn render_inspector_pane(
    frame: &mut Frame<'_>,
    area: Rect,
    state: &mut CalendarViewState,
    snap: &CalendarSnapshotResponse,
    palette: &ResolvedPalette,
) {
    let focused = state.focus == CalendarPaneFocus::Inspector;
    let border_color = if focused {
        palette.focus_accent
    } else {
        palette.border
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(border_color))
        .title(" Inspector ")
        .style(Style::default().bg(palette.panel));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let Some(det) = &snap.selected_item else {
        let empty = Paragraph::new("Select an item to inspect details, tags, annotations & links.")
            .wrap(Wrap { trim: true })
            .style(Style::default().fg(palette.text_muted).bg(palette.panel));
        frame.render_widget(empty, inner);
        return;
    };

    let lines = build_inspector_lines(det, snap, palette);
    let viewport = inner.height.max(1) as usize;
    let inner_width = inner.width.max(1) as usize;
    let visual_rows: usize = lines
        .iter()
        .map(|l| {
            let w = l.width();
            if w == 0 {
                1
            } else {
                w.div_ceil(inner_width)
            }
        })
        .sum();
    let max_scroll = visual_rows.saturating_sub(viewport);
    if state.inspector_scroll > max_scroll {
        state.inspector_scroll = max_scroll;
    }
    let scroll_y = state.inspector_scroll.min(u16::MAX as usize) as u16;
    let para = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .scroll((scroll_y, 0))
        .style(Style::default().bg(palette.panel));
    frame.render_widget(para, inner);
}

fn build_inspector_lines<'a>(
    det: &CalendarItemDetailPayload,
    snap: &CalendarSnapshotResponse,
    palette: &ResolvedPalette,
) -> Vec<Line<'a>> {
    let mut lines: Vec<Line<'a>> = vec![
        Line::from(Span::styled(
            sanitize_display_line(&det.title),
            Style::default()
                .fg(palette.focus_accent)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(
            format!(
                "{} · {} · {}",
                sanitize_display_line(&det.kind),
                sanitize_display_line(&det.ownership_label),
                sanitize_display_line(&det.status)
            ),
            Style::default().fg(palette.text_muted),
        )),
    ];
    if !det.calendar_name.is_empty() {
        lines.push(Line::from(Span::styled(
            format!("Calendar: {}", sanitize_display_line(&det.calendar_name)),
            Style::default().fg(palette.text_primary),
        )));
    }
    if !det.time_label.is_empty() {
        lines.push(Line::from(Span::styled(
            format!(
                "Time: {} ({})",
                sanitize_display_line(&det.time_label),
                sanitize_display_line(&det.timezone)
            ),
            Style::default().fg(palette.value_fg),
        )));
    }
    if !det.location.is_empty() {
        lines.push(Line::from(Span::styled(
            format!("Location: {}", sanitize_display_line(&det.location)),
            Style::default().fg(palette.text_primary),
        )));
    }
    if det.is_recurring {
        let occ_note = if snap.capabilities.supports_occurrence_exceptions {
            "Recurring (single/following/series edits)"
        } else {
            "Recurring (series-level edits only)"
        };
        lines.push(Line::from(Span::styled(
            occ_note,
            Style::default().fg(palette.status_warning_readable),
        )));
    }
    if !det.local_tags.is_empty() {
        let tags = det
            .local_tags
            .iter()
            .map(|t| format!("#{}", sanitize_display_line(t)))
            .collect::<Vec<_>>()
            .join(" ");
        lines.push(Line::from(Span::styled(
            format!("Tags: {tags}"),
            Style::default().fg(palette.value_fg),
        )));
    }
    if !det.description.is_empty() {
        lines.push(Line::from(Span::styled(
            "── Description ──",
            Style::default().fg(palette.text_muted),
        )));
        for raw_line in det.description.lines() {
            lines.push(Line::from(Span::styled(
                sanitize_display_line(raw_line),
                Style::default().fg(palette.text_primary),
            )));
        }
    }
    if !det.links.is_empty() {
        lines.push(Line::from(Span::styled(
            format!("── Links ({}) ──", det.links.len()),
            Style::default().fg(palette.text_muted),
        )));
        for lnk in &det.links {
            let safe_tag = if lnk.safe_internal {
                "[o:open]"
            } else {
                "[ext]"
            };
            lines.push(Line::from(Span::styled(
                format!(
                    "  {} {}:{} {safe_tag}",
                    sanitize_display_line(&lnk.label),
                    sanitize_display_line(&lnk.target_type),
                    sanitize_display_line(&lnk.target_id)
                ),
                Style::default().fg(palette.text_primary),
            )));
        }
    }
    if !det.annotations.is_empty() {
        lines.push(Line::from(Span::styled(
            format!("── Annotations ({}) ──", det.annotations.len()),
            Style::default().fg(palette.text_muted),
        )));
        for ann in &det.annotations {
            let mut body_lines = ann.body.lines();
            if let Some(first) = body_lines.next() {
                lines.push(Line::from(Span::styled(
                    format!("  • {}", sanitize_display_line(first)),
                    Style::default().fg(palette.text_primary),
                )));
                for cont in body_lines {
                    lines.push(Line::from(Span::styled(
                        format!("    {}", sanitize_display_line(cont)),
                        Style::default().fg(palette.text_primary),
                    )));
                }
            }
        }
    }
    lines
}

fn render_status_or_prompt(
    frame: &mut Frame<'_>,
    area: Rect,
    state: &CalendarViewState,
    palette: &ResolvedPalette,
) {
    let max_prompt_chars = area.width.saturating_sub(28).max(12) as usize;
    let (text, style) = match &state.mode {
        CalendarInputMode::FilterEdit => (
            format!(
                " Filter: {}▏ (Enter apply, Esc cancel)",
                tail_window(
                    &sanitize_display_line(&state.filter_draft),
                    max_prompt_chars
                )
            ),
            Style::default()
                .fg(palette.focus_fg)
                .bg(palette.focus_bg)
                .add_modifier(Modifier::BOLD),
        ),
        CalendarInputMode::NewCalendar { draft } => (
            format!(
                " New calendar: {}▏ (Enter create, Esc cancel)",
                tail_window(&sanitize_display_line(draft), max_prompt_chars)
            ),
            Style::default()
                .fg(palette.focus_fg)
                .bg(palette.focus_bg)
                .add_modifier(Modifier::BOLD),
        ),
        CalendarInputMode::NewItem {
            kind_index,
            draft_title,
            anchor_date,
        } => {
            let kind = if *kind_index == 0 { "event" } else { "todo" };
            (
                format!(
                    " New {kind} ({}) [Tab kind]: {}▏",
                    sanitize_display_line(anchor_date),
                    tail_window(&sanitize_display_line(draft_title), max_prompt_chars)
                ),
                Style::default()
                    .fg(palette.focus_fg)
                    .bg(palette.focus_bg)
                    .add_modifier(Modifier::BOLD),
            )
        }
        CalendarInputMode::EditItem {
            is_recurring,
            supports_exceptions,
            scope_index,
            draft_title,
            ..
        } => {
            let scope_tag = if *is_recurring && *supports_exceptions {
                let s = match scope_index {
                    1 => "single",
                    2 => "following",
                    _ => "series",
                };
                format!(" [Tab scope:{s}]")
            } else {
                String::new()
            };
            (
                format!(
                    " Edit title{scope_tag}: {}▏",
                    tail_window(&sanitize_display_line(draft_title), max_prompt_chars)
                ),
                Style::default()
                    .fg(palette.focus_fg)
                    .bg(palette.focus_bg)
                    .add_modifier(Modifier::BOLD),
            )
        }
        CalendarInputMode::ConfirmDeleteItem {
            title,
            is_recurring,
            supports_exceptions,
            scope_index,
            ..
        } => {
            let scope_tag = if *is_recurring && *supports_exceptions {
                let s = if *scope_index == 1 {
                    "single occurrence"
                } else {
                    "entire series"
                };
                format!(" [Tab:{s}]")
            } else {
                String::new()
            };
            (
                format!(
                    " Delete '{}'{}? (y/Enter confirm, n/Esc cancel)",
                    sanitize_display_line(title),
                    scope_tag
                ),
                Style::default()
                    .fg(palette.status_error_readable)
                    .bg(palette.surface_raised)
                    .add_modifier(Modifier::BOLD),
            )
        }
        CalendarInputMode::AddAnnotation { draft_body, .. } => (
            format!(
                " Annotation: {}▏ (Enter save, Esc cancel)",
                tail_window(&sanitize_display_line(draft_body), max_prompt_chars)
            ),
            Style::default()
                .fg(palette.focus_fg)
                .bg(palette.focus_bg)
                .add_modifier(Modifier::BOLD),
        ),
        CalendarInputMode::EditTags { draft_tags, .. } => (
            format!(
                " Tags (comma-sep): {}▏ (Enter save, Esc cancel)",
                tail_window(&sanitize_display_line(draft_tags), max_prompt_chars)
            ),
            Style::default()
                .fg(palette.focus_fg)
                .bg(palette.focus_bg)
                .add_modifier(Modifier::BOLD),
        ),
        CalendarInputMode::AddLink {
            target_type_index,
            draft_target_id,
            ..
        } => {
            let t = CALENDAR_SAFE_LINK_TARGETS
                .get(*target_type_index)
                .copied()
                .unwrap_or("note");
            (
                format!(
                    " Add link [Tab type:{t}] id: {}▏",
                    tail_window(&sanitize_display_line(draft_target_id), max_prompt_chars)
                ),
                Style::default()
                    .fg(palette.focus_fg)
                    .bg(palette.focus_bg)
                    .add_modifier(Modifier::BOLD),
            )
        }
        CalendarInputMode::CreateReminder { draft_title, .. } => (
            format!(
                " Reminder title: {}▏ (Enter schedule, Esc cancel)",
                tail_window(&sanitize_display_line(draft_title), max_prompt_chars)
            ),
            Style::default()
                .fg(palette.focus_fg)
                .bg(palette.focus_bg)
                .add_modifier(Modifier::BOLD),
        ),
        CalendarInputMode::ConfirmDeleteBinding {
            binding_id,
            remote_label,
        } => (
            format!(
                " Delete binding #{binding_id} '{}'? (y/Enter confirm, n/Esc cancel)",
                sanitize_display_line(remote_label)
            ),
            Style::default()
                .fg(palette.status_error_readable)
                .bg(palette.surface_raised)
                .add_modifier(Modifier::BOLD),
        ),
        CalendarInputMode::Normal => {
            if let Some(notice) = &state.notice {
                (
                    format!(" {}", sanitize_display_line(&notice.text)),
                    Style::default()
                        .fg(if notice.is_error {
                            palette.status_error_readable
                        } else {
                            palette.status_ready_readable
                        })
                        .bg(palette.surface),
                )
            } else if let Some(snap) = &state.snapshot {
                (
                    format!(" {}", sanitize_display_line(&snap.status_line)),
                    Style::default().fg(palette.text_muted).bg(palette.surface),
                )
            } else {
                (
                    " Loading Calendar…".to_string(),
                    Style::default().fg(palette.text_muted).bg(palette.surface),
                )
            }
        }
    };
    let para = Paragraph::new(text).style(style);
    frame.render_widget(para, area);
}

fn clip_utf8_bytes(input: &str, max_bytes: usize) -> String {
    if input.len() <= max_bytes {
        return input.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    input[..end].to_string()
}

fn build_footer_hints(state: &CalendarViewState) -> Vec<(&'static str, &'static str)> {
    match &state.mode {
        CalendarInputMode::Normal => {}
        CalendarInputMode::NewItem { .. } => {
            return vec![("Enter", "create"), ("Tab", "kind"), ("Esc", "cancel")];
        }
        CalendarInputMode::AddLink { .. } => {
            return vec![("Enter", "add"), ("Tab", "type"), ("Esc", "cancel")];
        }
        CalendarInputMode::EditItem {
            is_recurring,
            supports_exceptions,
            ..
        } => {
            let mut hints = vec![("Enter", "save")];
            if *is_recurring && *supports_exceptions {
                hints.push(("Tab", "scope"));
            }
            hints.push(("Esc", "cancel"));
            return hints;
        }
        CalendarInputMode::ConfirmDeleteItem {
            is_recurring,
            supports_exceptions,
            ..
        } => {
            let mut hints = vec![("y", "delete")];
            if *is_recurring && *supports_exceptions {
                hints.push(("Tab", "scope"));
            }
            hints.push(("n/Esc", "cancel"));
            return hints;
        }
        CalendarInputMode::ConfirmDeleteBinding { .. } => {
            return vec![("y", "delete"), ("n/Esc", "cancel")];
        }
        CalendarInputMode::FilterEdit
        | CalendarInputMode::NewCalendar { .. }
        | CalendarInputMode::AddAnnotation { .. }
        | CalendarInputMode::EditTags { .. }
        | CalendarInputMode::CreateReminder { .. } => {
            return vec![("Enter", "confirm"), ("Esc", "cancel")];
        }
    }
    let Some(snap) = &state.snapshot else {
        return vec![("r", "refresh")];
    };
    if snap.view_mode == "sync" {
        return vec![
            ("1-6", "view"),
            ("j/k", "acct"),
            ("b", "bind"),
            ("v", "verify"),
            ("w", "discover"),
            ("z", "sync"),
            ("e", "toggle"),
            ("a", "auto"),
            ("r", "refresh"),
        ];
    }
    let mut hints = vec![
        ("1-6", "view"),
        ("j/k", "item"),
        ("h/l", "day"),
        ("[/]", "win"),
        ("g", "today"),
        ("n", "new"),
        ("e", "edit"),
        ("d", "del"),
        ("/", "find"),
    ];
    if snap.view_mode == "month" {
        hints.push(("Enter", "day"));
    }
    if snap.selected_item.as_ref().is_some_and(|d| d.can_open_link) {
        hints.push(("o", "open"));
    }
    hints
}
