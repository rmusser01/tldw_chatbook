//! Pure Ratatui Watchlists destination view (`Ctrl+5`, ADR-385 Rule 5 Step 3).
//!
//! Renders all seven Watchlists sections (`items`, `sources`, `runs`, `rules`,
//! `notifications`, `artifacts`, `overview`) strictly from
//! `WatchlistsSnapshotResponse` using generated `ShellContract` `$ds-*` tokens
//! and shared chrome. Owns only transient UI state (pane focus, wrapped
//! inspector scroll, inspector toggle, inline filter/CRUD/delete prompts, and
//! notices); all durable state lives in Python's `WatchlistsViewService`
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
use crate::watchlists_protocol::{
    WatchlistsChangedEvent, WatchlistsCommandRequest, WatchlistsCommandResponse,
    WatchlistsSnapshotResponse, MAX_WATCHLISTS_QUERY_BYTES, WATCHLISTS_ITEM_STATUS_FILTERS,
    WATCHLISTS_RULE_CONDITIONS, WATCHLISTS_RULE_SEVERITIES, WATCHLISTS_SECTIONS,
};

const SPLIT_MIN_WIDTH: u16 = 96;
const SPLIT_MIN_HEIGHT: u16 = 14;
const STACKED_MIN_HEIGHT: u16 = 16;

const MAX_SOURCE_NAME_BYTES: usize = 256;
const MAX_SOURCE_URL_BYTES: usize = 1024;
const MAX_WATCHLIST_NAME_BYTES: usize = 200;
const MAX_RULE_NAME_BYTES: usize = 200;

const QUICK_SCOPES: &[&str] = &["all", "today", "starred", "unassigned"];

/// Active pane focus within the Watchlists workbench.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WatchlistsPaneFocus {
    #[default]
    Main,
    Inspector,
}

/// Responsive layout mode chosen from content area dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatchlistsLayoutMode {
    Split,
    Stacked,
    MainOnly,
}

/// Compute the responsive Watchlists layout mode for the given content area.
pub fn watchlists_layout_mode(
    width: u16,
    height: u16,
    inspector_open: bool,
) -> WatchlistsLayoutMode {
    if !inspector_open {
        return WatchlistsLayoutMode::MainOnly;
    }
    if width >= SPLIT_MIN_WIDTH && height >= SPLIT_MIN_HEIGHT {
        WatchlistsLayoutMode::Split
    } else if height >= STACKED_MIN_HEIGHT {
        WatchlistsLayoutMode::Stacked
    } else {
        WatchlistsLayoutMode::MainOnly
    }
}

/// Transient inline interaction mode on the Watchlists view.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum WatchlistsInputMode {
    #[default]
    Normal,
    FilterEdit {
        draft: String,
    },
    NewSource {
        field_index: usize, // 0 = name, 1 = url
        type_index: usize,
        draft_name: String,
        draft_url: String,
    },
    EditSource {
        source_id: String,
        field_index: usize, // 0 = name, 1 = url
        draft_name: String,
        draft_url: String,
    },
    ConfirmDeleteSource {
        source_id: String,
        name: String,
    },
    NewWatchlist {
        draft_name: String,
    },
    NewRule {
        cond_index: usize,
        sev_index: usize,
        draft_name: String,
    },
    ConfirmDeleteRule {
        rule_id: String,
        name: String,
    },
    ConfirmDismissNotification {
        notification_id: i64,
        title: String,
    },
}

/// Intent emitted by `WatchlistsViewState::handle_key_event`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WatchlistsUiIntent {
    None,
    Quit,
    SwitchDestination(String),
    RequestSnapshot { refresh: bool },
    SendCommand(Box<WatchlistsCommandRequest>),
}

/// Transient client-side state for the Ratatui Watchlists destination.
#[derive(Debug, Clone)]
pub struct WatchlistsViewState {
    pub snapshot: Option<WatchlistsSnapshotResponse>,
    pub last_applied_revision: u64,
    pub latest_known_revision: u64,
    pub pending_reconcile: bool,
    pub needs_host_refresh: bool,
    pub pane_focus: WatchlistsPaneFocus,
    pub inspector_open: bool,
    pub inspector_scroll: u16,
    pub rendered_inspector_max_scroll: u16,
    pub last_layout_mode: WatchlistsLayoutMode,
    pub input_mode: WatchlistsInputMode,
    pub notice: Option<TransientNotice>,
}

impl Default for WatchlistsViewState {
    fn default() -> Self {
        Self::new()
    }
}

impl WatchlistsViewState {
    pub fn new() -> Self {
        Self {
            snapshot: None,
            last_applied_revision: 0,
            latest_known_revision: 0,
            pending_reconcile: false,
            needs_host_refresh: false,
            pane_focus: WatchlistsPaneFocus::Main,
            inspector_open: true,
            inspector_scroll: 0,
            rendered_inspector_max_scroll: 0,
            last_layout_mode: WatchlistsLayoutMode::Split,
            input_mode: WatchlistsInputMode::Normal,
            notice: None,
        }
    }

    /// Clear transient inline modals when leaving Watchlists for another destination.
    pub fn reset_transient_modals(&mut self) {
        self.input_mode = WatchlistsInputMode::Normal;
    }

    pub fn expire_notice_if_needed(&mut self, now: Instant) {
        if let Some(ref notice) = self.notice {
            if notice.expires_at.is_some_and(|exp| now >= exp) {
                self.notice = None;
            }
        }
    }

    pub fn apply_snapshot(&mut self, snap: WatchlistsSnapshotResponse) -> bool {
        self.apply_snapshot_with_refresh(snap, false)
    }

    pub fn apply_snapshot_with_refresh(
        &mut self,
        snap: WatchlistsSnapshotResponse,
        was_explicit_refresh: bool,
    ) -> bool {
        if snap.revision < self.last_applied_revision && !was_explicit_refresh {
            return false;
        }
        let prev_backend = self.snapshot.as_ref().map(|prev| prev.backend.clone());
        let selection_changed = self.snapshot.as_ref().is_none_or(|prev| {
            prev.section != snap.section
                || prev.backend != snap.backend
                || prev.selected_item_id != snap.selected_item_id
                || prev.selected_source_id != snap.selected_source_id
                || prev.selected_run_id != snap.selected_run_id
                || prev.selected_rule_id != snap.selected_rule_id
                || prev.selected_notification_id != snap.selected_notification_id
                || prev.selected_briefing_id != snap.selected_briefing_id
        });
        if selection_changed {
            self.inspector_scroll = 0;
        }
        self.last_applied_revision = snap.revision;
        if was_explicit_refresh {
            self.latest_known_revision = snap.revision;
            self.pending_reconcile = false;
        } else {
            self.latest_known_revision = self.latest_known_revision.max(snap.revision);
            self.pending_reconcile = self.latest_known_revision > snap.revision;
        }
        self.needs_host_refresh = false;
        self.reconcile_modal_against_snapshot(&snap, prev_backend.as_deref());
        self.snapshot = Some(snap);
        true
    }

    fn reconcile_modal_against_snapshot(
        &mut self,
        snap: &WatchlistsSnapshotResponse,
        prev_backend: Option<&str>,
    ) {
        match &self.input_mode {
            WatchlistsInputMode::NewSource { .. } => {
                if snap.section != "sources" || prev_backend.is_some_and(|b| b != snap.backend) {
                    self.input_mode = WatchlistsInputMode::Normal;
                    self.notice = Some(TransientNotice::info(
                        "Closed new-source prompt: section or backend changed.",
                    ));
                }
            }
            WatchlistsInputMode::EditSource { source_id, .. }
            | WatchlistsInputMode::ConfirmDeleteSource { source_id, .. } => {
                if snap.section != "sources"
                    || !snap.sources.iter().any(|s| s.item_id == *source_id)
                {
                    self.input_mode = WatchlistsInputMode::Normal;
                    self.notice = Some(TransientNotice::info(
                        "Closed source prompt: target source is no longer active.",
                    ));
                }
            }
            WatchlistsInputMode::NewRule { .. } => {
                if snap.section != "rules" {
                    self.input_mode = WatchlistsInputMode::Normal;
                    self.notice = Some(TransientNotice::info(
                        "Closed new-rule prompt: section changed.",
                    ));
                }
            }
            WatchlistsInputMode::ConfirmDeleteRule { rule_id, .. } => {
                if snap.section != "rules" || !snap.rules.iter().any(|r| r.item_id == *rule_id) {
                    self.input_mode = WatchlistsInputMode::Normal;
                    self.notice = Some(TransientNotice::info(
                        "Closed rule prompt: target rule is no longer active.",
                    ));
                }
            }
            WatchlistsInputMode::NewWatchlist { .. } => {
                if !snap.capabilities.supports_bundles
                    || (snap.section != "sources" && snap.section != "overview")
                {
                    self.input_mode = WatchlistsInputMode::Normal;
                    self.notice = Some(TransientNotice::info(
                        "Closed watchlist prompt: bundles unavailable in current view.",
                    ));
                }
            }
            WatchlistsInputMode::ConfirmDismissNotification {
                notification_id, ..
            } if snap.section != "notifications"
                || !snap
                    .notifications
                    .iter()
                    .any(|n| n.notification_id == *notification_id) =>
            {
                self.input_mode = WatchlistsInputMode::Normal;
                self.notice = Some(TransientNotice::info(
                    "Closed notification prompt: target notification is no longer active.",
                ));
            }
            _ => {}
        }
    }

    pub fn note_changed(&mut self, evt: &WatchlistsChangedEvent) -> bool {
        if evt.revision > self.latest_known_revision {
            self.latest_known_revision = evt.revision;
        }
        if evt.revision > self.last_applied_revision {
            self.pending_reconcile = true;
            true
        } else {
            false
        }
    }

    pub fn apply_command_response(&mut self, resp: WatchlistsCommandResponse) {
        let rev = resp.revision;
        self.latest_known_revision = self.latest_known_revision.max(rev);
        let is_refresh = resp.action == "refresh" || resp.action == "apply_nav_context";
        let has_inline_snap = resp.snapshot.is_some();
        if let Some(snap) = resp.snapshot {
            self.apply_snapshot_with_refresh(snap, is_refresh);
        } else if rev > self.last_applied_revision {
            self.pending_reconcile = true;
        }
        let msg = sanitize_display_line(&resp.message);
        if !resp.accepted {
            let reason = resp
                .reason
                .as_deref()
                .map(sanitize_display_line)
                .filter(|r| !r.is_empty());
            let text = match reason {
                Some(r) if r != msg && !msg.is_empty() => format!("{msg} ({r})"),
                Some(r) => r,
                None if !msg.is_empty() => msg,
                None => format!("Command '{}' declined.", resp.action),
            };
            self.notice = Some(TransientNotice::error(text));
        } else if !msg.is_empty() {
            if resp.severity == "error" || resp.severity == "warning" {
                self.notice = Some(TransientNotice::error(msg));
            } else if !has_inline_snap
                || !matches!(
                    resp.action.as_str(),
                    "move_selection" | "select_row" | "set_section"
                )
            {
                self.notice = Some(TransientNotice::info(msg));
            }
        }
    }

    pub fn handle_key_event(
        &mut self,
        key: KeyEvent,
        contract: &ShellContract,
        _now: Instant,
    ) -> WatchlistsUiIntent {
        if key.kind == KeyEventKind::Release {
            return WatchlistsUiIntent::None;
        }

        // ADR-299: global quit and destination shortcuts work even while a modal is open.
        let quit_key = contract
            .keybindings
            .global
            .iter()
            .find(|b| b.action == "quit")
            .map_or("ctrl+q", |b| b.key.as_str());
        if matches_binding_key(&key, quit_key) {
            self.input_mode = WatchlistsInputMode::Normal;
            return WatchlistsUiIntent::Quit;
        }

        if let Some(dest) = resolve_destination_shortcut(key, contract) {
            self.input_mode = WatchlistsInputMode::Normal;
            if dest == "watchlists_collections" {
                return WatchlistsUiIntent::None;
            }
            return WatchlistsUiIntent::SwitchDestination(dest.to_string());
        }

        // Ctrl+C cancels active modals or quits in Normal mode (raw-mode parity with other views).
        if matches!(key.code, KeyCode::Char('c') | KeyCode::Char('C'))
            && key.modifiers.contains(KeyModifiers::CONTROL)
            && !key.modifiers.contains(KeyModifiers::ALT)
        {
            if !matches!(self.input_mode, WatchlistsInputMode::Normal) {
                self.input_mode = WatchlistsInputMode::Normal;
                return WatchlistsUiIntent::None;
            }
            return WatchlistsUiIntent::Quit;
        }

        if !matches!(self.input_mode, WatchlistsInputMode::Normal) {
            return self.handle_modal_key(key);
        }

        let no_ctrl_alt = !key.modifiers.contains(KeyModifiers::CONTROL)
            && !key.modifiers.contains(KeyModifiers::ALT);

        match key.code {
            KeyCode::Char('q') if no_ctrl_alt => return WatchlistsUiIntent::Quit,
            KeyCode::Tab | KeyCode::F(6) if no_ctrl_alt => {
                if self.last_layout_mode != WatchlistsLayoutMode::MainOnly && self.inspector_open {
                    self.pane_focus = match self.pane_focus {
                        WatchlistsPaneFocus::Main => WatchlistsPaneFocus::Inspector,
                        WatchlistsPaneFocus::Inspector => WatchlistsPaneFocus::Main,
                    };
                }
                return WatchlistsUiIntent::None;
            }
            KeyCode::Char('i') if no_ctrl_alt => {
                self.inspector_open = !self.inspector_open;
                if !self.inspector_open {
                    self.pane_focus = WatchlistsPaneFocus::Main;
                }
                return WatchlistsUiIntent::None;
            }
            KeyCode::PageDown if no_ctrl_alt => {
                self.inspector_scroll = self
                    .inspector_scroll
                    .saturating_add(8)
                    .min(self.rendered_inspector_max_scroll);
                return WatchlistsUiIntent::None;
            }
            KeyCode::PageUp if no_ctrl_alt => {
                self.inspector_scroll = self.inspector_scroll.saturating_sub(8);
                return WatchlistsUiIntent::None;
            }
            KeyCode::Up if no_ctrl_alt => return self.handle_vertical_nav(-1),
            KeyCode::Down if no_ctrl_alt => return self.handle_vertical_nav(1),
            KeyCode::Char('k') if no_ctrl_alt => return self.handle_vertical_nav(-1),
            KeyCode::Char('j') if no_ctrl_alt => return self.handle_vertical_nav(1),
            KeyCode::Char('r') if no_ctrl_alt => {
                self.needs_host_refresh = true;
                return WatchlistsUiIntent::RequestSnapshot { refresh: true };
            }
            KeyCode::Char('/') if no_ctrl_alt => {
                let current_q = self
                    .snapshot
                    .as_ref()
                    .map(|s| s.filters.query.clone())
                    .unwrap_or_default();
                self.input_mode = WatchlistsInputMode::FilterEdit { draft: current_q };
                return WatchlistsUiIntent::None;
            }
            KeyCode::Char('c') if no_ctrl_alt => {
                return WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
                    action: "clear_filters".into(),
                    ..Default::default()
                }));
            }
            KeyCode::Char('1') if no_ctrl_alt => return Self::set_section_intent("items"),
            KeyCode::Char('2') if no_ctrl_alt => return Self::set_section_intent("sources"),
            KeyCode::Char('3') if no_ctrl_alt => return Self::set_section_intent("runs"),
            KeyCode::Char('4') if no_ctrl_alt => return Self::set_section_intent("rules"),
            KeyCode::Char('5') if no_ctrl_alt => return Self::set_section_intent("notifications"),
            KeyCode::Char('6') if no_ctrl_alt => return Self::set_section_intent("artifacts"),
            KeyCode::Char('7') if no_ctrl_alt => return Self::set_section_intent("overview"),
            KeyCode::Char('[') if no_ctrl_alt => return self.cycle_section(-1),
            KeyCode::Char(']') if no_ctrl_alt => return self.cycle_section(1),
            KeyCode::Char('b') if no_ctrl_alt => return self.handle_switch_backend(),
            _ => {}
        }

        if !no_ctrl_alt {
            return WatchlistsUiIntent::None;
        }

        let Some(snap) = self.snapshot.clone() else {
            return WatchlistsUiIntent::None;
        };

        match snap.section.as_str() {
            "items" => self.handle_items_key(key.code, &snap),
            "sources" => self.handle_sources_key(key.code, &snap),
            "runs" => self.handle_runs_key(key.code, &snap),
            "rules" => self.handle_rules_key(key.code, &snap),
            "notifications" => self.handle_notifications_key(key.code, &snap),
            "artifacts" => self.handle_artifacts_key(key.code),
            "overview" => self.handle_overview_key(key.code, &snap),
            _ => WatchlistsUiIntent::None,
        }
    }

    fn set_section_intent(section: &str) -> WatchlistsUiIntent {
        WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
            action: "set_section".into(),
            section: Some(section.to_string()),
            ..Default::default()
        }))
    }

    fn cycle_section(&self, delta: isize) -> WatchlistsUiIntent {
        let cur = self
            .snapshot
            .as_ref()
            .and_then(|s| WATCHLISTS_SECTIONS.iter().position(|&x| x == s.section))
            .unwrap_or(0) as isize;
        let len = WATCHLISTS_SECTIONS.len() as isize;
        let next = ((cur + delta).rem_euclid(len)) as usize;
        Self::set_section_intent(WATCHLISTS_SECTIONS[next])
    }

    fn handle_vertical_nav(&mut self, delta: i16) -> WatchlistsUiIntent {
        if self.pane_focus == WatchlistsPaneFocus::Inspector
            && self.last_layout_mode != WatchlistsLayoutMode::MainOnly
            && self.inspector_open
        {
            if delta < 0 {
                self.inspector_scroll = self.inspector_scroll.saturating_sub(delta.unsigned_abs());
            } else {
                self.inspector_scroll = self
                    .inspector_scroll
                    .saturating_add(delta as u16)
                    .min(self.rendered_inspector_max_scroll);
            }
            return WatchlistsUiIntent::None;
        }
        let Some(snap) = &self.snapshot else {
            return WatchlistsUiIntent::None;
        };
        if snap.section == "overview" {
            return WatchlistsUiIntent::None;
        }
        let direction = if delta < 0 { "up" } else { "down" };
        WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
            action: "move_selection".into(),
            direction: Some(direction.to_string()),
            ..Default::default()
        }))
    }

    fn handle_switch_backend(&mut self) -> WatchlistsUiIntent {
        let Some(snap) = &self.snapshot else {
            return WatchlistsUiIntent::None;
        };
        if !snap.capabilities.can_switch_backend {
            self.notice = Some(TransientNotice::info(
                "Alternate Watchlists backend is unavailable or not configured.",
            ));
            return WatchlistsUiIntent::None;
        }
        let target = if snap.backend == "local" {
            "server"
        } else {
            "local"
        };
        WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
            action: "switch_backend".into(),
            backend: Some(target.to_string()),
            ..Default::default()
        }))
    }

    fn handle_items_key(
        &mut self,
        code: KeyCode,
        snap: &WatchlistsSnapshotResponse,
    ) -> WatchlistsUiIntent {
        match code {
            KeyCode::Char('v') => {
                let idx = WATCHLISTS_ITEM_STATUS_FILTERS
                    .iter()
                    .position(|&st| st == snap.filters.item_status)
                    .unwrap_or(0);
                let next = WATCHLISTS_ITEM_STATUS_FILTERS
                    [(idx + 1) % WATCHLISTS_ITEM_STATUS_FILTERS.len()];
                WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
                    action: "set_filter".into(),
                    item_status: Some(next.to_string()),
                    ..Default::default()
                }))
            }
            KeyCode::Char('o') => {
                let idx = QUICK_SCOPES
                    .iter()
                    .position(|&sk| sk == snap.filters.scope_kind)
                    .unwrap_or(0);
                let next = QUICK_SCOPES[(idx + 1) % QUICK_SCOPES.len()];
                WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
                    action: "select_scope".into(),
                    scope_kind: Some(next.to_string()),
                    ..Default::default()
                }))
            }
            KeyCode::Char('s') => {
                let Some(item) = snap
                    .items
                    .iter()
                    .find(|it| it.item_id == snap.selected_item_id)
                else {
                    self.notice = Some(TransientNotice::info("No item selected."));
                    return WatchlistsUiIntent::None;
                };
                if snap
                    .selected_item
                    .as_ref()
                    .is_some_and(|d| !d.can_toggle_star)
                {
                    self.notice = Some(TransientNotice::info(
                        "Starring is disabled for the selected item.",
                    ));
                    return WatchlistsUiIntent::None;
                }
                WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
                    action: "toggle_item_star".into(),
                    item_id: Some(item.item_id.clone()),
                    flagged: Some(!item.is_flagged),
                    ..Default::default()
                }))
            }
            KeyCode::Char('m') => {
                let Some(item) = snap
                    .items
                    .iter()
                    .find(|it| it.item_id == snap.selected_item_id)
                else {
                    self.notice = Some(TransientNotice::info("No item selected."));
                    return WatchlistsUiIntent::None;
                };
                if snap
                    .selected_item
                    .as_ref()
                    .is_some_and(|d| !d.can_update_status)
                {
                    self.notice = Some(TransientNotice::info(
                        "Status updates are disabled for the selected item.",
                    ));
                    return WatchlistsUiIntent::None;
                }
                let next_status = match item.status.as_str() {
                    "new" => "reviewed",
                    "reviewed" => "ingested",
                    _ => "new",
                };
                WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
                    action: "set_item_status".into(),
                    item_id: Some(item.item_id.clone()),
                    status: Some(next_status.to_string()),
                    ..Default::default()
                }))
            }
            KeyCode::Char('x') => {
                let Some(item) = snap
                    .items
                    .iter()
                    .find(|it| it.item_id == snap.selected_item_id)
                else {
                    self.notice = Some(TransientNotice::info("No item selected."));
                    return WatchlistsUiIntent::None;
                };
                if snap
                    .selected_item
                    .as_ref()
                    .is_some_and(|d| !d.can_update_status)
                {
                    self.notice = Some(TransientNotice::info(
                        "Status updates are disabled for the selected item.",
                    ));
                    return WatchlistsUiIntent::None;
                }
                WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
                    action: "set_item_status".into(),
                    item_id: Some(item.item_id.clone()),
                    status: Some("ignored".to_string()),
                    ..Default::default()
                }))
            }
            KeyCode::Char('a') => {
                if snap.overview.unread_items == 0 {
                    self.notice = Some(TransientNotice::info("No unread items to mark read."));
                    return WatchlistsUiIntent::None;
                }
                WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
                    action: "mark_all_read".into(),
                    ..Default::default()
                }))
            }
            KeyCode::Char('u') => {
                if !snap.overview.can_undo_mark_all_read {
                    self.notice = Some(TransientNotice::info(
                        "No recent mark-all-read batch to undo.",
                    ));
                    return WatchlistsUiIntent::None;
                }
                WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
                    action: "undo_mark_all_read".into(),
                    ..Default::default()
                }))
            }
            _ => WatchlistsUiIntent::None,
        }
    }

    fn handle_sources_key(
        &mut self,
        code: KeyCode,
        snap: &WatchlistsSnapshotResponse,
    ) -> WatchlistsUiIntent {
        match code {
            KeyCode::Char('n') => {
                self.input_mode = WatchlistsInputMode::NewSource {
                    field_index: 0,
                    type_index: 0,
                    draft_name: String::new(),
                    draft_url: String::new(),
                };
                WatchlistsUiIntent::None
            }
            KeyCode::Char('e') => {
                let Some(src) = snap
                    .sources
                    .iter()
                    .find(|s| s.item_id == snap.selected_source_id)
                else {
                    self.notice = Some(TransientNotice::info("No source selected."));
                    return WatchlistsUiIntent::None;
                };
                self.input_mode = WatchlistsInputMode::EditSource {
                    source_id: src.item_id.clone(),
                    field_index: 0,
                    draft_name: src.name.clone(),
                    draft_url: src.url.clone(),
                };
                WatchlistsUiIntent::None
            }
            KeyCode::Char('p') => {
                let Some(src) = snap
                    .sources
                    .iter()
                    .find(|s| s.item_id == snap.selected_source_id)
                else {
                    self.notice = Some(TransientNotice::info("No source selected."));
                    return WatchlistsUiIntent::None;
                };
                WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
                    action: "update_source".into(),
                    source_id: Some(src.item_id.clone()),
                    active: Some(!src.active),
                    ..Default::default()
                }))
            }
            KeyCode::Char('t') => {
                let Some(src) = snap
                    .sources
                    .iter()
                    .find(|s| s.item_id == snap.selected_source_id)
                else {
                    self.notice = Some(TransientNotice::info("No source selected."));
                    return WatchlistsUiIntent::None;
                };
                if snap.backend == "server" {
                    self.notice = Some(TransientNotice::info(
                        "Server backend does not support source-level Check Now.",
                    ));
                    return WatchlistsUiIntent::None;
                }
                WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
                    action: "check_source_now".into(),
                    source_id: Some(src.item_id.clone()),
                    ..Default::default()
                }))
            }
            KeyCode::Char('w') => {
                if !snap.capabilities.supports_bundles {
                    self.notice = Some(TransientNotice::info(
                        "Watchlist bundles are only available on the local backend.",
                    ));
                    return WatchlistsUiIntent::None;
                }
                self.input_mode = WatchlistsInputMode::NewWatchlist {
                    draft_name: String::new(),
                };
                WatchlistsUiIntent::None
            }
            KeyCode::Char('d') => {
                let Some(src) = snap
                    .sources
                    .iter()
                    .find(|s| s.item_id == snap.selected_source_id)
                else {
                    self.notice = Some(TransientNotice::info("No source selected."));
                    return WatchlistsUiIntent::None;
                };
                self.input_mode = WatchlistsInputMode::ConfirmDeleteSource {
                    source_id: src.item_id.clone(),
                    name: src.name.clone(),
                };
                WatchlistsUiIntent::None
            }
            _ => WatchlistsUiIntent::None,
        }
    }

    fn handle_runs_key(
        &mut self,
        code: KeyCode,
        snap: &WatchlistsSnapshotResponse,
    ) -> WatchlistsUiIntent {
        match code {
            KeyCode::Char('x') => {
                let Some(run) = snap.runs.iter().find(|r| r.item_id == snap.selected_run_id) else {
                    self.notice = Some(TransientNotice::info("No run selected."));
                    return WatchlistsUiIntent::None;
                };
                if !run.can_cancel {
                    self.notice = Some(TransientNotice::info("Selected run cannot be cancelled."));
                    return WatchlistsUiIntent::None;
                }
                WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
                    action: "cancel_run".into(),
                    run_id: Some(run.item_id.clone()),
                    ..Default::default()
                }))
            }
            _ => WatchlistsUiIntent::None,
        }
    }

    fn handle_rules_key(
        &mut self,
        code: KeyCode,
        snap: &WatchlistsSnapshotResponse,
    ) -> WatchlistsUiIntent {
        match code {
            KeyCode::Char('n') => {
                self.input_mode = WatchlistsInputMode::NewRule {
                    cond_index: 0,
                    sev_index: 1, // "warning"
                    draft_name: String::new(),
                };
                WatchlistsUiIntent::None
            }
            KeyCode::Char('t') => {
                let Some(rule) = snap
                    .rules
                    .iter()
                    .find(|r| r.item_id == snap.selected_rule_id)
                else {
                    self.notice = Some(TransientNotice::info("No alert rule selected."));
                    return WatchlistsUiIntent::None;
                };
                WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
                    action: "toggle_rule".into(),
                    rule_id: Some(rule.item_id.clone()),
                    enabled: Some(!rule.enabled),
                    ..Default::default()
                }))
            }
            KeyCode::Char('d') => {
                let Some(rule) = snap
                    .rules
                    .iter()
                    .find(|r| r.item_id == snap.selected_rule_id)
                else {
                    self.notice = Some(TransientNotice::info("No alert rule selected."));
                    return WatchlistsUiIntent::None;
                };
                self.input_mode = WatchlistsInputMode::ConfirmDeleteRule {
                    rule_id: rule.item_id.clone(),
                    name: rule.name.clone(),
                };
                WatchlistsUiIntent::None
            }
            _ => WatchlistsUiIntent::None,
        }
    }

    fn handle_notifications_key(
        &mut self,
        code: KeyCode,
        snap: &WatchlistsSnapshotResponse,
    ) -> WatchlistsUiIntent {
        match code {
            KeyCode::Char('u') => {
                WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
                    action: "set_filter".into(),
                    unread_notifications_only: Some(!snap.filters.unread_notifications_only),
                    ..Default::default()
                }))
            }
            KeyCode::Char('m') => {
                let Some(nid) = snap.selected_notification_id else {
                    self.notice = Some(TransientNotice::info("No notification selected."));
                    return WatchlistsUiIntent::None;
                };
                let Some(notif) = snap.notifications.iter().find(|n| n.notification_id == nid)
                else {
                    return WatchlistsUiIntent::None;
                };
                WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
                    action: "mark_notification_read".into(),
                    notification_id: Some(nid),
                    is_read: Some(!notif.is_read),
                    ..Default::default()
                }))
            }
            KeyCode::Char('d') => {
                let Some(nid) = snap.selected_notification_id else {
                    self.notice = Some(TransientNotice::info("No notification selected."));
                    return WatchlistsUiIntent::None;
                };
                let title = snap
                    .notifications
                    .iter()
                    .find(|n| n.notification_id == nid)
                    .map(|n| n.title.clone())
                    .unwrap_or_else(|| format!("Notification #{nid}"));
                self.input_mode = WatchlistsInputMode::ConfirmDismissNotification {
                    notification_id: nid,
                    title,
                };
                WatchlistsUiIntent::None
            }
            _ => WatchlistsUiIntent::None,
        }
    }

    fn handle_artifacts_key(&mut self, code: KeyCode) -> WatchlistsUiIntent {
        if code == KeyCode::Enter
            && self.inspector_open
            && self.last_layout_mode != WatchlistsLayoutMode::MainOnly
        {
            self.pane_focus = WatchlistsPaneFocus::Inspector;
        }
        WatchlistsUiIntent::None
    }

    fn handle_overview_key(
        &mut self,
        code: KeyCode,
        snap: &WatchlistsSnapshotResponse,
    ) -> WatchlistsUiIntent {
        if code == KeyCode::Char('w') && snap.capabilities.supports_bundles {
            self.input_mode = WatchlistsInputMode::NewWatchlist {
                draft_name: String::new(),
            };
        }
        WatchlistsUiIntent::None
    }

    fn available_source_types(&self) -> Vec<String> {
        let from_snap = self
            .snapshot
            .as_ref()
            .map(|s| s.capabilities.create_source_types.clone())
            .unwrap_or_default();
        if from_snap.is_empty() {
            vec!["rss".into(), "atom".into(), "url".into()]
        } else {
            from_snap
        }
    }

    fn push_bounded_char(buf: &mut String, ch: char, max_bytes: usize) {
        if ch.is_control() {
            return;
        }
        if buf.len() + ch.len_utf8() <= max_bytes {
            buf.push(ch);
        }
    }

    fn handle_modal_key(&mut self, key: KeyEvent) -> WatchlistsUiIntent {
        let no_ctrl_alt = !key.modifiers.contains(KeyModifiers::CONTROL)
            && !key.modifiers.contains(KeyModifiers::ALT);

        if key.code == KeyCode::Esc {
            self.input_mode = WatchlistsInputMode::Normal;
            return WatchlistsUiIntent::None;
        }

        let mode = std::mem::take(&mut self.input_mode);
        match mode {
            WatchlistsInputMode::Normal => WatchlistsUiIntent::None,
            WatchlistsInputMode::FilterEdit { mut draft } => match key.code {
                KeyCode::Enter if no_ctrl_alt => {
                    let query = draft.trim().to_string();
                    WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
                        action: "set_filter".into(),
                        query: Some(query),
                        ..Default::default()
                    }))
                }
                KeyCode::Backspace if no_ctrl_alt => {
                    draft.pop();
                    self.input_mode = WatchlistsInputMode::FilterEdit { draft };
                    WatchlistsUiIntent::None
                }
                KeyCode::Char(ch) if no_ctrl_alt => {
                    Self::push_bounded_char(&mut draft, ch, MAX_WATCHLISTS_QUERY_BYTES);
                    self.input_mode = WatchlistsInputMode::FilterEdit { draft };
                    WatchlistsUiIntent::None
                }
                _ => {
                    self.input_mode = WatchlistsInputMode::FilterEdit { draft };
                    WatchlistsUiIntent::None
                }
            },
            WatchlistsInputMode::NewSource {
                mut field_index,
                mut type_index,
                mut draft_name,
                mut draft_url,
            } => {
                let types = self.available_source_types();
                match key.code {
                    KeyCode::Tab if no_ctrl_alt => {
                        field_index = (field_index + 1) % 2;
                        self.input_mode = WatchlistsInputMode::NewSource {
                            field_index,
                            type_index,
                            draft_name,
                            draft_url,
                        };
                        WatchlistsUiIntent::None
                    }
                    KeyCode::Left | KeyCode::Right if no_ctrl_alt => {
                        if !types.is_empty() {
                            type_index = if key.code == KeyCode::Right {
                                (type_index + 1) % types.len()
                            } else {
                                (type_index + types.len() - 1) % types.len()
                            };
                        }
                        self.input_mode = WatchlistsInputMode::NewSource {
                            field_index,
                            type_index,
                            draft_name,
                            draft_url,
                        };
                        WatchlistsUiIntent::None
                    }
                    KeyCode::Backspace if no_ctrl_alt => {
                        if field_index == 0 {
                            draft_name.pop();
                        } else {
                            draft_url.pop();
                        }
                        self.input_mode = WatchlistsInputMode::NewSource {
                            field_index,
                            type_index,
                            draft_name,
                            draft_url,
                        };
                        WatchlistsUiIntent::None
                    }
                    KeyCode::Char(ch) if no_ctrl_alt => {
                        if field_index == 0 {
                            Self::push_bounded_char(&mut draft_name, ch, MAX_SOURCE_NAME_BYTES);
                        } else {
                            Self::push_bounded_char(&mut draft_url, ch, MAX_SOURCE_URL_BYTES);
                        }
                        self.input_mode = WatchlistsInputMode::NewSource {
                            field_index,
                            type_index,
                            draft_name,
                            draft_url,
                        };
                        WatchlistsUiIntent::None
                    }
                    KeyCode::Enter if no_ctrl_alt => {
                        let name = draft_name.trim().to_string();
                        let url = draft_url.trim().to_string();
                        if name.is_empty() || url.is_empty() {
                            self.notice = Some(TransientNotice::error(
                                "Source name and URL are both required.",
                            ));
                            self.input_mode = WatchlistsInputMode::NewSource {
                                field_index: if name.is_empty() { 0 } else { 1 },
                                type_index,
                                draft_name,
                                draft_url,
                            };
                            return WatchlistsUiIntent::None;
                        }
                        let stype = types
                            .get(type_index % types.len().max(1))
                            .cloned()
                            .unwrap_or_else(|| "rss".into());
                        WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
                            action: "create_source".into(),
                            name: Some(name),
                            url: Some(url),
                            source_type: Some(stype),
                            ..Default::default()
                        }))
                    }
                    _ => {
                        self.input_mode = WatchlistsInputMode::NewSource {
                            field_index,
                            type_index,
                            draft_name,
                            draft_url,
                        };
                        WatchlistsUiIntent::None
                    }
                }
            }
            WatchlistsInputMode::EditSource {
                source_id,
                mut field_index,
                mut draft_name,
                mut draft_url,
            } => match key.code {
                KeyCode::Tab if no_ctrl_alt => {
                    field_index = (field_index + 1) % 2;
                    self.input_mode = WatchlistsInputMode::EditSource {
                        source_id,
                        field_index,
                        draft_name,
                        draft_url,
                    };
                    WatchlistsUiIntent::None
                }
                KeyCode::Backspace if no_ctrl_alt => {
                    if field_index == 0 {
                        draft_name.pop();
                    } else {
                        draft_url.pop();
                    }
                    self.input_mode = WatchlistsInputMode::EditSource {
                        source_id,
                        field_index,
                        draft_name,
                        draft_url,
                    };
                    WatchlistsUiIntent::None
                }
                KeyCode::Char(ch) if no_ctrl_alt => {
                    if field_index == 0 {
                        Self::push_bounded_char(&mut draft_name, ch, MAX_SOURCE_NAME_BYTES);
                    } else {
                        Self::push_bounded_char(&mut draft_url, ch, MAX_SOURCE_URL_BYTES);
                    }
                    self.input_mode = WatchlistsInputMode::EditSource {
                        source_id,
                        field_index,
                        draft_name,
                        draft_url,
                    };
                    WatchlistsUiIntent::None
                }
                KeyCode::Enter if no_ctrl_alt => {
                    let name = draft_name.trim().to_string();
                    let url = draft_url.trim().to_string();
                    if name.is_empty() || url.is_empty() {
                        self.notice = Some(TransientNotice::error(
                            "Source name and URL cannot be empty.",
                        ));
                        self.input_mode = WatchlistsInputMode::EditSource {
                            source_id,
                            field_index: if name.is_empty() { 0 } else { 1 },
                            draft_name,
                            draft_url,
                        };
                        return WatchlistsUiIntent::None;
                    }
                    WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
                        action: "update_source".into(),
                        source_id: Some(source_id),
                        name: Some(name),
                        url: Some(url),
                        ..Default::default()
                    }))
                }
                _ => {
                    self.input_mode = WatchlistsInputMode::EditSource {
                        source_id,
                        field_index,
                        draft_name,
                        draft_url,
                    };
                    WatchlistsUiIntent::None
                }
            },
            WatchlistsInputMode::ConfirmDeleteSource { source_id, name } => match key.code {
                KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter if no_ctrl_alt => {
                    WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
                        action: "delete_source".into(),
                        source_id: Some(source_id),
                        ..Default::default()
                    }))
                }
                KeyCode::Char('n') | KeyCode::Char('N') if no_ctrl_alt => WatchlistsUiIntent::None,
                _ => {
                    self.input_mode = WatchlistsInputMode::ConfirmDeleteSource { source_id, name };
                    WatchlistsUiIntent::None
                }
            },
            WatchlistsInputMode::NewWatchlist { mut draft_name } => match key.code {
                KeyCode::Backspace if no_ctrl_alt => {
                    draft_name.pop();
                    self.input_mode = WatchlistsInputMode::NewWatchlist { draft_name };
                    WatchlistsUiIntent::None
                }
                KeyCode::Char(ch) if no_ctrl_alt => {
                    Self::push_bounded_char(&mut draft_name, ch, MAX_WATCHLIST_NAME_BYTES);
                    self.input_mode = WatchlistsInputMode::NewWatchlist { draft_name };
                    WatchlistsUiIntent::None
                }
                KeyCode::Enter if no_ctrl_alt => {
                    let name = draft_name.trim().to_string();
                    if name.is_empty() {
                        self.notice = Some(TransientNotice::error("Watchlist name is required."));
                        self.input_mode = WatchlistsInputMode::NewWatchlist { draft_name };
                        return WatchlistsUiIntent::None;
                    }
                    WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
                        action: "create_watchlist".into(),
                        name: Some(name),
                        ..Default::default()
                    }))
                }
                _ => {
                    self.input_mode = WatchlistsInputMode::NewWatchlist { draft_name };
                    WatchlistsUiIntent::None
                }
            },
            WatchlistsInputMode::NewRule {
                mut cond_index,
                mut sev_index,
                mut draft_name,
            } => match key.code {
                KeyCode::Tab if no_ctrl_alt => {
                    cond_index = (cond_index + 1) % WATCHLISTS_RULE_CONDITIONS.len();
                    self.input_mode = WatchlistsInputMode::NewRule {
                        cond_index,
                        sev_index,
                        draft_name,
                    };
                    WatchlistsUiIntent::None
                }
                KeyCode::Left | KeyCode::Right if no_ctrl_alt => {
                    let len = WATCHLISTS_RULE_SEVERITIES.len();
                    sev_index = if key.code == KeyCode::Right {
                        (sev_index + 1) % len
                    } else {
                        (sev_index + len - 1) % len
                    };
                    self.input_mode = WatchlistsInputMode::NewRule {
                        cond_index,
                        sev_index,
                        draft_name,
                    };
                    WatchlistsUiIntent::None
                }
                KeyCode::Backspace if no_ctrl_alt => {
                    draft_name.pop();
                    self.input_mode = WatchlistsInputMode::NewRule {
                        cond_index,
                        sev_index,
                        draft_name,
                    };
                    WatchlistsUiIntent::None
                }
                KeyCode::Char(ch) if no_ctrl_alt => {
                    Self::push_bounded_char(&mut draft_name, ch, MAX_RULE_NAME_BYTES);
                    self.input_mode = WatchlistsInputMode::NewRule {
                        cond_index,
                        sev_index,
                        draft_name,
                    };
                    WatchlistsUiIntent::None
                }
                KeyCode::Enter if no_ctrl_alt => {
                    let name = draft_name.trim().to_string();
                    if name.is_empty() {
                        self.notice = Some(TransientNotice::error("Alert rule name is required."));
                        self.input_mode = WatchlistsInputMode::NewRule {
                            cond_index,
                            sev_index,
                            draft_name,
                        };
                        return WatchlistsUiIntent::None;
                    }
                    WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
                        action: "create_rule".into(),
                        name: Some(name),
                        condition_type: Some(
                            WATCHLISTS_RULE_CONDITIONS
                                [cond_index % WATCHLISTS_RULE_CONDITIONS.len()]
                            .to_string(),
                        ),
                        severity: Some(
                            WATCHLISTS_RULE_SEVERITIES
                                [sev_index % WATCHLISTS_RULE_SEVERITIES.len()]
                            .to_string(),
                        ),
                        ..Default::default()
                    }))
                }
                _ => {
                    self.input_mode = WatchlistsInputMode::NewRule {
                        cond_index,
                        sev_index,
                        draft_name,
                    };
                    WatchlistsUiIntent::None
                }
            },
            WatchlistsInputMode::ConfirmDeleteRule { rule_id, name } => match key.code {
                KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter if no_ctrl_alt => {
                    WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
                        action: "delete_rule".into(),
                        rule_id: Some(rule_id),
                        ..Default::default()
                    }))
                }
                KeyCode::Char('n') | KeyCode::Char('N') if no_ctrl_alt => WatchlistsUiIntent::None,
                _ => {
                    self.input_mode = WatchlistsInputMode::ConfirmDeleteRule { rule_id, name };
                    WatchlistsUiIntent::None
                }
            },
            WatchlistsInputMode::ConfirmDismissNotification {
                notification_id,
                title,
            } => match key.code {
                KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter if no_ctrl_alt => {
                    WatchlistsUiIntent::SendCommand(Box::new(WatchlistsCommandRequest {
                        action: "dismiss_notification".into(),
                        notification_id: Some(notification_id),
                        ..Default::default()
                    }))
                }
                KeyCode::Char('n') | KeyCode::Char('N') if no_ctrl_alt => WatchlistsUiIntent::None,
                _ => {
                    self.input_mode = WatchlistsInputMode::ConfirmDismissNotification {
                        notification_id,
                        title,
                    };
                    WatchlistsUiIntent::None
                }
            },
        }
    }
}

fn sanitize_multiline_lines(text: &str) -> Vec<String> {
    text.split('\n').map(sanitize_display_line).collect()
}

fn has_active_filters(snap: &WatchlistsSnapshotResponse) -> bool {
    !snap.filters.query.is_empty()
        || snap.filters.scope_kind != "all"
        || snap.filters.item_status != "all"
        || snap.filters.unread_notifications_only
}

/// Tail-window a single-line draft so the trailing cursor stays visible inside narrow modals.
fn tail_window_display(text: &str, max_cols: usize) -> String {
    let clean = sanitize_display_line(text);
    if max_cols == 0 {
        return String::new();
    }
    if Span::raw(&clean).width() <= max_cols {
        return clean;
    }
    let mut rev_chars: Vec<char> = Vec::new();
    let mut used = 1usize; // reserve 1 col for leading ellipsis '…'
    for ch in clean.chars().rev() {
        let mut buf = [0u8; 4];
        let w = Span::raw(&*ch.encode_utf8(&mut buf)).width();
        if used + w > max_cols {
            break;
        }
        used += w;
        rev_chars.push(ch);
    }
    rev_chars.reverse();
    let mut out = String::from("…");
    for ch in rev_chars {
        out.push(ch);
    }
    out
}

/// Estimate rendered visual rows under `Wrap { trim: false }` respecting word boundaries
/// and wide Unicode display cells so scrolling can always reach the final line.
fn wrapped_line_count(lines: &[Line<'_>], inner_width: usize) -> usize {
    if inner_width == 0 {
        return 0;
    }
    let mut total = 0usize;
    for line in lines {
        let text: String = line.spans.iter().map(|s| s.content.as_ref()).collect();
        if text.is_empty() {
            total += 1;
            continue;
        }
        let mut rows = 1usize;
        let mut col = 0usize;
        let mut chars = text.chars().peekable();
        while let Some(&first) = chars.peek() {
            let is_ws = first.is_whitespace();
            let mut token = String::new();
            while let Some(&ch) = chars.peek() {
                if ch.is_whitespace() != is_ws {
                    break;
                }
                token.push(ch);
                chars.next();
            }
            let tok_w = Span::raw(&token).width();
            if tok_w == 0 {
                continue;
            }
            if col == 0 && tok_w <= inner_width {
                col = tok_w;
            } else if col + tok_w <= inner_width {
                col += tok_w;
            } else if !is_ws && tok_w <= inner_width {
                rows += 1;
                col = tok_w;
            } else {
                for ch in token.chars() {
                    let mut buf = [0u8; 4];
                    let cw = Span::raw(&*ch.encode_utf8(&mut buf)).width().max(1);
                    if col > 0 && col + cw > inner_width {
                        rows += 1;
                        col = 0;
                    }
                    col = col.saturating_add(cw).min(inner_width);
                }
            }
        }
        total += rows;
    }
    total
}

/// Render Watchlists standalone (no global attention badge).
pub fn render_watchlists_view(
    state: &mut WatchlistsViewState,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
) {
    render_watchlists_view_with_attention(state, None, contract, palette, frame);
}

/// Render Watchlists with an optional global shell attention badge.
pub fn render_watchlists_view_with_attention(
    state: &mut WatchlistsViewState,
    attention_badge: Option<&str>,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
) {
    let area = frame.area();
    if area.width < 4 || area.height < 4 {
        return;
    }

    let modal_height: u16 = match state.input_mode {
        WatchlistsInputMode::Normal => 0,
        WatchlistsInputMode::NewSource { .. } | WatchlistsInputMode::EditSource { .. } => 4,
        _ => 3,
    };
    let notice_height: u16 = if state.notice.is_some() { 1 } else { 0 };

    let main_min = if modal_height > 0 { 0 } else { 3 };
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(2),
            Constraint::Min(main_min),
            Constraint::Length(modal_height),
            Constraint::Length(notice_height),
            Constraint::Length(1),
        ])
        .split(area);

    render_shell_nav_bar(
        "watchlists_collections",
        attention_badge,
        contract,
        palette,
        frame,
        chunks[0],
    );
    render_header_strip(state, palette, frame, chunks[1]);
    render_main_content(state, palette, frame, chunks[2]);
    if modal_height > 0 {
        render_modal_strip(state, palette, frame, chunks[3]);
    }
    if let Some(ref notice) = state.notice {
        let style = if notice.is_error {
            Style::default().fg(palette.status_error_readable)
        } else {
            Style::default().fg(palette.focus_accent)
        };
        let line = Line::from(Span::styled(sanitize_display_line(&notice.text), style));
        frame.render_widget(Paragraph::new(line), chunks[4]);
    }
    let hints = build_footer_hints(state);
    render_shell_footer(&hints, contract, palette, frame, chunks[5]);
}

fn render_header_strip(
    state: &WatchlistsViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame,
    area: Rect,
) {
    let Some(snap) = &state.snapshot else {
        let loading = Paragraph::new(Line::from(Span::styled(
            "Watchlists · waiting for host snapshot...",
            Style::default().fg(palette.text_muted),
        )));
        frame.render_widget(loading, area);
        return;
    };

    let section_tabs: Vec<Span> = WATCHLISTS_SECTIONS
        .iter()
        .enumerate()
        .flat_map(|(idx, sec)| {
            let active = snap.section == *sec;
            let label = match *sec {
                "items" => "1:Items",
                "sources" => "2:Sources",
                "runs" => "3:Runs",
                "rules" => "4:Rules",
                "notifications" => "5:Alerts",
                "artifacts" => "6:Reports",
                "overview" => "7:Overview",
                other => other,
            };
            let style = if active {
                Style::default()
                    .fg(palette.focus_accent)
                    .add_modifier(Modifier::BOLD | Modifier::UNDERLINED)
            } else {
                Style::default().fg(palette.text_muted)
            };
            let mut spans = vec![Span::styled(label, style)];
            if idx + 1 < WATCHLISTS_SECTIONS.len() {
                spans.push(Span::styled("  ", Style::default().fg(palette.text_muted)));
            }
            spans
        })
        .collect();

    let mut line1 = vec![
        Span::styled(
            sanitize_display_line(&snap.header_line),
            Style::default()
                .fg(palette.text_primary)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled("  ", Style::default()),
    ];
    if snap.partial {
        line1.push(Span::styled(
            "[PARTIAL] ",
            Style::default().fg(palette.status_warning_readable),
        ));
    }
    if snap.truncated {
        line1.push(Span::styled(
            "[TRUNCATED] ",
            Style::default().fg(palette.status_warning_readable),
        ));
    }
    if !snap.error_message.is_empty() {
        line1.push(Span::styled(
            format!("[ERR: {}] ", sanitize_display_line(&snap.error_message)),
            Style::default().fg(palette.status_error_readable),
        ));
    }
    if has_active_filters(snap) {
        let unread_tag = if snap.filters.unread_notifications_only {
            " unread:only"
        } else {
            ""
        };
        line1.push(Span::styled(
            format!(
                "[scope:{} status:{} q:{}{unread_tag}]",
                sanitize_display_line(&snap.filters.scope_kind),
                sanitize_display_line(&snap.filters.item_status),
                sanitize_display_line(&snap.filters.query)
            ),
            Style::default().fg(palette.focus_accent),
        ));
    }

    let p = Paragraph::new(vec![Line::from(line1), Line::from(section_tabs)]);
    frame.render_widget(p, area);
}

fn render_main_content(
    state: &mut WatchlistsViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame,
    area: Rect,
) {
    let mode = watchlists_layout_mode(area.width, area.height, state.inspector_open);
    state.last_layout_mode = mode;
    if mode == WatchlistsLayoutMode::MainOnly {
        state.pane_focus = WatchlistsPaneFocus::Main;
    }

    let Some(snap) = state.snapshot.clone() else {
        let block = Block::default()
            .borders(Borders::ALL)
            .title(" Watchlists ")
            .border_style(Style::default().fg(palette.border));
        frame.render_widget(
            Paragraph::new("Connecting to Watchlists host service...").block(block),
            area,
        );
        return;
    };

    match mode {
        WatchlistsLayoutMode::MainOnly => {
            render_section_list(
                &snap,
                state.pane_focus == WatchlistsPaneFocus::Main,
                palette,
                frame,
                area,
            );
            state.rendered_inspector_max_scroll = 0;
        }
        WatchlistsLayoutMode::Split => {
            let cols = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
                .split(area);
            render_section_list(
                &snap,
                state.pane_focus == WatchlistsPaneFocus::Main,
                palette,
                frame,
                cols[0],
            );
            render_inspector_pane(&snap, state, palette, frame, cols[1]);
        }
        WatchlistsLayoutMode::Stacked => {
            let rows = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
                .split(area);
            render_section_list(
                &snap,
                state.pane_focus == WatchlistsPaneFocus::Main,
                palette,
                frame,
                rows[0],
            );
            render_inspector_pane(&snap, state, palette, frame, rows[1]);
        }
    }
}

fn render_section_list(
    snap: &WatchlistsSnapshotResponse,
    focused: bool,
    palette: &ResolvedPalette,
    frame: &mut Frame,
    area: Rect,
) {
    let border_style = if focused {
        Style::default().fg(palette.focus_accent)
    } else {
        Style::default().fg(palette.border)
    };
    let title = format!(
        " {} ({}) ",
        match snap.section.as_str() {
            "items" => "Items",
            "sources" => "Sources",
            "runs" => "Runs",
            "rules" => "Alert Rules",
            "notifications" => "Notifications",
            "artifacts" => "Briefings / Reports",
            "overview" => "Overview",
            other => other,
        },
        sanitize_display_line(&snap.backend)
    );
    let block = Block::default()
        .borders(Borders::ALL)
        .title(title)
        .border_style(border_style);

    let mut lines: Vec<Line> = Vec::new();
    let mut selected_idx: usize = 0;

    match snap.section.as_str() {
        "items" => {
            if snap.items.is_empty() {
                lines.push(Line::from(Span::styled(
                    "No items match the current scope/filter.",
                    Style::default().fg(palette.text_muted),
                )));
            } else {
                for (i, item) in snap.items.iter().enumerate() {
                    let is_sel = item.item_id == snap.selected_item_id;
                    if is_sel {
                        selected_idx = i;
                    }
                    let star = if item.is_flagged { "★" } else { " " };
                    let marker = if is_sel { "▸" } else { " " };
                    let row = format!(
                        "{marker} {star} [{}] {} — {}",
                        sanitize_display_line(&item.status),
                        sanitize_display_line(&item.title),
                        sanitize_display_line(&item.source_name),
                    );
                    let style = if is_sel {
                        Style::default()
                            .fg(palette.focus_accent)
                            .add_modifier(Modifier::BOLD)
                    } else if item.status == "new" {
                        Style::default().fg(palette.text_primary)
                    } else {
                        Style::default().fg(palette.text_muted)
                    };
                    lines.push(Line::from(Span::styled(row, style)));
                }
            }
        }
        "sources" => {
            if snap.sources.is_empty() {
                lines.push(Line::from(Span::styled(
                    "No monitored sources configured. Press 'n' to add one.",
                    Style::default().fg(palette.text_muted),
                )));
            } else {
                for (i, src) in snap.sources.iter().enumerate() {
                    let is_sel = src.item_id == snap.selected_source_id;
                    if is_sel {
                        selected_idx = i;
                    }
                    let marker = if is_sel { "▸" } else { " " };
                    let state_tag = if src.paused || !src.active {
                        "paused"
                    } else {
                        "active"
                    };
                    let row = format!(
                        "{marker} [{state_tag}] {} ({}) · {} unread",
                        sanitize_display_line(&src.name),
                        sanitize_display_line(&src.source_type),
                        src.unread_count,
                    );
                    let style = if is_sel {
                        Style::default()
                            .fg(palette.focus_accent)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default().fg(palette.text_primary)
                    };
                    lines.push(Line::from(Span::styled(row, style)));
                }
            }
        }
        "runs" => {
            if snap.runs.is_empty() {
                lines.push(Line::from(Span::styled(
                    "No check runs recorded yet.",
                    Style::default().fg(palette.text_muted),
                )));
            } else {
                for (i, run) in snap.runs.iter().enumerate() {
                    let is_sel = run.item_id == snap.selected_run_id;
                    if is_sel {
                        selected_idx = i;
                    }
                    let marker = if is_sel { "▸" } else { " " };
                    let row = format!(
                        "{marker} [{}] #{} {} · +{} err:{} {}",
                        sanitize_display_line(&run.status),
                        sanitize_display_line(&run.run_id),
                        sanitize_display_line(&run.source_name),
                        run.processed_count,
                        run.error_count,
                        sanitize_display_line(&run.duration),
                    );
                    let style = if is_sel {
                        Style::default()
                            .fg(palette.focus_accent)
                            .add_modifier(Modifier::BOLD)
                    } else if run.error_count > 0 {
                        Style::default().fg(palette.status_error_readable)
                    } else {
                        Style::default().fg(palette.text_primary)
                    };
                    lines.push(Line::from(Span::styled(row, style)));
                }
            }
        }
        "rules" => {
            if snap.rules.is_empty() {
                lines.push(Line::from(Span::styled(
                    "No alert rules configured. Press 'n' to create one.",
                    Style::default().fg(palette.text_muted),
                )));
            } else {
                for (i, rule) in snap.rules.iter().enumerate() {
                    let is_sel = rule.item_id == snap.selected_rule_id;
                    if is_sel {
                        selected_idx = i;
                    }
                    let marker = if is_sel { "▸" } else { " " };
                    let on = if rule.enabled { "ON " } else { "OFF" };
                    let row = format!(
                        "{marker} [{on}] {} ({} / {})",
                        sanitize_display_line(&rule.name),
                        sanitize_display_line(&rule.condition_type),
                        sanitize_display_line(&rule.severity),
                    );
                    let style = if is_sel {
                        Style::default()
                            .fg(palette.focus_accent)
                            .add_modifier(Modifier::BOLD)
                    } else if rule.enabled {
                        Style::default().fg(palette.text_primary)
                    } else {
                        Style::default().fg(palette.text_muted)
                    };
                    lines.push(Line::from(Span::styled(row, style)));
                }
            }
        }
        "notifications" => {
            if snap.notifications.is_empty() {
                lines.push(Line::from(Span::styled(
                    "No notifications in inbox.",
                    Style::default().fg(palette.text_muted),
                )));
            } else {
                for (i, n) in snap.notifications.iter().enumerate() {
                    let is_sel = snap.selected_notification_id == Some(n.notification_id);
                    if is_sel {
                        selected_idx = i;
                    }
                    let marker = if is_sel { "▸" } else { " " };
                    let dot = if n.is_read { " " } else { "●" };
                    let row = format!(
                        "{marker} {dot} [{}] {}",
                        sanitize_display_line(&n.severity),
                        sanitize_display_line(&n.title),
                    );
                    let style = if is_sel {
                        Style::default()
                            .fg(palette.focus_accent)
                            .add_modifier(Modifier::BOLD)
                    } else if !n.is_read {
                        Style::default().fg(palette.text_primary)
                    } else {
                        Style::default().fg(palette.text_muted)
                    };
                    lines.push(Line::from(Span::styled(row, style)));
                }
            }
        }
        "artifacts" => {
            if snap.briefings.is_empty() {
                lines.push(Line::from(Span::styled(
                    "No briefings or reports available.",
                    Style::default().fg(palette.text_muted),
                )));
            } else {
                for (i, b) in snap.briefings.iter().enumerate() {
                    let is_sel = snap.selected_briefing_id == Some(b.briefing_id);
                    if is_sel {
                        selected_idx = i;
                    }
                    let marker = if is_sel { "▸" } else { " " };
                    let row = format!(
                        "{marker} [{}] {} ({})",
                        sanitize_display_line(&b.status),
                        sanitize_display_line(&b.title),
                        sanitize_display_line(&b.watchlist_name),
                    );
                    let style = if is_sel {
                        Style::default()
                            .fg(palette.focus_accent)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default().fg(palette.text_primary)
                    };
                    lines.push(Line::from(Span::styled(row, style)));
                }
            }
        }
        _ => {
            let ov = &snap.overview;
            lines.push(Line::from(format!(
                "Watchlists: {}   Sources: {} ({} active, {} paused)",
                ov.total_watchlists, ov.total_sources, ov.active_sources, ov.paused_sources
            )));
            lines.push(Line::from(format!(
                "Items: {} unread, {} starred   Runs: {} ({} failed)",
                ov.unread_items, ov.starred_items, ov.total_runs, ov.failed_runs
            )));
            lines.push(Line::from(format!(
                "Rules: {} active   Notifications: {} unread   Briefings: {}",
                ov.active_rules, ov.unread_notifications, ov.total_briefings
            )));
            lines.push(Line::from(""));
            lines.push(Line::from(format!(
                "Backend: {} (switchable: {})",
                sanitize_display_line(&snap.backend),
                if snap.capabilities.can_switch_backend {
                    "yes"
                } else {
                    "no"
                }
            )));
            if !snap.watchlists.is_empty() {
                lines.push(Line::from(""));
                lines.push(Line::from(Span::styled(
                    "Named Watchlists:",
                    Style::default().add_modifier(Modifier::BOLD),
                )));
                for wl in &snap.watchlists {
                    lines.push(Line::from(format!(
                        "  • {} ({} sources, {} unread)",
                        sanitize_display_line(&wl.name),
                        wl.source_count,
                        wl.unread_count
                    )));
                }
            }
        }
    }

    let inner_height = area.height.saturating_sub(2) as usize;
    let scroll_y = if inner_height > 0 && selected_idx >= inner_height {
        (selected_idx + 1 - inner_height).min(u16::MAX as usize) as u16
    } else {
        0
    };

    let paragraph = Paragraph::new(lines).block(block).scroll((scroll_y, 0));
    frame.render_widget(paragraph, area);
}

fn render_inspector_pane(
    snap: &WatchlistsSnapshotResponse,
    state: &mut WatchlistsViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame,
    area: Rect,
) {
    let focused = state.pane_focus == WatchlistsPaneFocus::Inspector;
    let border_style = if focused {
        Style::default().fg(palette.focus_accent)
    } else {
        Style::default().fg(palette.border)
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .title(" Inspector ")
        .border_style(border_style);

    let mut lines: Vec<Line> = Vec::new();
    match snap.section.as_str() {
        "items" => {
            if let Some(det) = &snap.selected_item {
                lines.push(Line::from(Span::styled(
                    sanitize_display_line(&det.title),
                    Style::default()
                        .fg(palette.text_primary)
                        .add_modifier(Modifier::BOLD),
                )));
                lines.push(Line::from(format!(
                    "Source: {}  Status: {}  Starred: {}",
                    sanitize_display_line(&det.source_name),
                    sanitize_display_line(&det.status),
                    if det.is_flagged { "yes" } else { "no" }
                )));
                if !det.url.is_empty() {
                    lines.push(Line::from(format!(
                        "URL: {}",
                        sanitize_display_line(&det.url)
                    )));
                }
                if !det.author.is_empty() || !det.published_at.is_empty() {
                    lines.push(Line::from(format!(
                        "By: {}  Published: {}",
                        sanitize_display_line(&det.author),
                        sanitize_display_line(&det.published_at)
                    )));
                }
                if !det.diff_summary.is_empty() {
                    lines.push(Line::from(""));
                    lines.push(Line::from(Span::styled(
                        "Diff Summary:",
                        Style::default().fg(palette.focus_accent),
                    )));
                    for ln in sanitize_multiline_lines(&det.diff_summary) {
                        lines.push(Line::from(ln));
                    }
                }
                lines.push(Line::from(""));
                for ln in sanitize_multiline_lines(&det.content) {
                    lines.push(Line::from(ln));
                }
            } else {
                lines.push(Line::from("No item selected."));
            }
        }
        "sources" => {
            if let Some(src) = snap
                .sources
                .iter()
                .find(|s| s.item_id == snap.selected_source_id)
            {
                lines.push(Line::from(Span::styled(
                    sanitize_display_line(&src.name),
                    Style::default()
                        .fg(palette.text_primary)
                        .add_modifier(Modifier::BOLD),
                )));
                lines.push(Line::from(format!(
                    "Type: {}  Status: {}  Unread: {}",
                    sanitize_display_line(&src.source_type),
                    sanitize_display_line(&src.status_summary),
                    src.unread_count
                )));
                lines.push(Line::from(format!(
                    "URL: {}",
                    sanitize_display_line(&src.url)
                )));
                if !src.tags.is_empty() {
                    let tags: Vec<String> =
                        src.tags.iter().map(|t| sanitize_display_line(t)).collect();
                    lines.push(Line::from(format!("Tags: {}", tags.join(", "))));
                }
                if !src.last_checked_at.is_empty() {
                    lines.push(Line::from(format!(
                        "Last Checked: {}",
                        sanitize_display_line(&src.last_checked_at)
                    )));
                }
                if !src.description.is_empty() {
                    lines.push(Line::from(""));
                    lines.push(Line::from(sanitize_display_line(&src.description)));
                }
            } else {
                lines.push(Line::from("No source selected."));
            }
        }
        "runs" => {
            if let Some(det) = &snap.selected_run_detail {
                lines.push(Line::from(Span::styled(
                    format!(
                        "Run #{} — {}",
                        sanitize_display_line(&det.run_id),
                        sanitize_display_line(&det.source_name)
                    ),
                    Style::default()
                        .fg(palette.text_primary)
                        .add_modifier(Modifier::BOLD),
                )));
                lines.push(Line::from(format!(
                    "Status: {}  Duration: {}",
                    sanitize_display_line(&det.status),
                    sanitize_display_line(&det.duration)
                )));
                if !det.error_msg.is_empty() {
                    lines.push(Line::from(Span::styled(
                        format!("Error: {}", sanitize_display_line(&det.error_msg)),
                        Style::default().fg(palette.status_error_readable),
                    )));
                }
                if !det.next_action.is_empty() {
                    lines.push(Line::from(format!(
                        "Next Action: {}",
                        sanitize_display_line(&det.next_action)
                    )));
                }
                if !det.log_text.is_empty() {
                    lines.push(Line::from(""));
                    lines.push(Line::from(Span::styled(
                        if det.truncated {
                            "Log (truncated):"
                        } else {
                            "Log:"
                        },
                        Style::default().fg(palette.focus_accent),
                    )));
                    for ln in sanitize_multiline_lines(&det.log_text) {
                        lines.push(Line::from(ln));
                    }
                }
            } else {
                lines.push(Line::from("No run selected."));
            }
        }
        "rules" => {
            if let Some(rule) = snap
                .rules
                .iter()
                .find(|r| r.item_id == snap.selected_rule_id)
            {
                lines.push(Line::from(Span::styled(
                    sanitize_display_line(&rule.name),
                    Style::default()
                        .fg(palette.text_primary)
                        .add_modifier(Modifier::BOLD),
                )));
                lines.push(Line::from(format!(
                    "Condition: {}  Severity: {}  Enabled: {}",
                    sanitize_display_line(&rule.condition_type),
                    sanitize_display_line(&rule.severity),
                    if rule.enabled { "yes" } else { "no" }
                )));
                if let Some(jid) = rule.job_id {
                    lines.push(Line::from(format!("Job / Source ID: {jid}")));
                }
                if !rule.updated_at.is_empty() {
                    lines.push(Line::from(format!(
                        "Updated: {}",
                        sanitize_display_line(&rule.updated_at)
                    )));
                }
            } else {
                lines.push(Line::from("No alert rule selected."));
            }
        }
        "notifications" => {
            if let Some(nid) = snap.selected_notification_id {
                if let Some(n) = snap.notifications.iter().find(|x| x.notification_id == nid) {
                    lines.push(Line::from(Span::styled(
                        sanitize_display_line(&n.title),
                        Style::default()
                            .fg(palette.text_primary)
                            .add_modifier(Modifier::BOLD),
                    )));
                    lines.push(Line::from(format!(
                        "Severity: {}  Category: {}  Read: {}",
                        sanitize_display_line(&n.severity),
                        sanitize_display_line(&n.category),
                        if n.is_read { "yes" } else { "no" }
                    )));
                    if !n.created_at.is_empty() {
                        lines.push(Line::from(format!(
                            "At: {}  Backend: {}",
                            sanitize_display_line(&n.created_at),
                            sanitize_display_line(&n.source_backend)
                        )));
                    }
                    lines.push(Line::from(""));
                    lines.push(Line::from(sanitize_display_line(&n.message)));
                }
            } else {
                lines.push(Line::from("No notification selected."));
            }
        }
        "artifacts" => {
            if let Some(bid) = snap.selected_briefing_id {
                if let Some(b) = snap.briefings.iter().find(|x| x.briefing_id == bid) {
                    lines.push(Line::from(Span::styled(
                        sanitize_display_line(&b.title),
                        Style::default()
                            .fg(palette.text_primary)
                            .add_modifier(Modifier::BOLD),
                    )));
                    lines.push(Line::from(format!(
                        "Watchlist: {}  Status: {}  Created: {}",
                        sanitize_display_line(&b.watchlist_name),
                        sanitize_display_line(&b.status),
                        sanitize_display_line(&b.created_at)
                    )));
                    lines.push(Line::from(""));
                    if snap.selected_briefing_body.is_empty() {
                        lines.push(Line::from(sanitize_display_line(&b.summary)));
                    } else {
                        for ln in sanitize_multiline_lines(&snap.selected_briefing_body) {
                            lines.push(Line::from(ln));
                        }
                    }
                }
            } else {
                lines.push(Line::from("No briefing selected."));
            }
        }
        _ => {
            if !snap.error_message.is_empty() {
                lines.push(Line::from(Span::styled(
                    format!("Error: {}", sanitize_display_line(&snap.error_message)),
                    Style::default().fg(palette.status_error_readable),
                )));
                lines.push(Line::from(""));
            }
            if !snap.warnings.is_empty() {
                lines.push(Line::from(Span::styled(
                    "Warnings:",
                    Style::default().fg(palette.status_warning_readable),
                )));
                for w in &snap.warnings {
                    lines.push(Line::from(format!("  • {}", sanitize_display_line(w))));
                }
                lines.push(Line::from(""));
            }
            if !snap.capabilities.notices.is_empty() {
                lines.push(Line::from(Span::styled(
                    "Capability Notices:",
                    Style::default().fg(palette.focus_accent),
                )));
                for n in &snap.capabilities.notices {
                    lines.push(Line::from(format!(
                        "  • [{}] {}",
                        sanitize_display_line(&n.operation_id),
                        sanitize_display_line(&n.user_message)
                    )));
                }
            } else if snap.warnings.is_empty() && snap.error_message.is_empty() {
                lines.push(Line::from(sanitize_display_line(&snap.status_line)));
            }
        }
    }

    let inner_width = area.width.saturating_sub(2) as usize;
    let inner_height = area.height.saturating_sub(2) as usize;
    let wrapped_lines = wrapped_line_count(&lines, inner_width);
    let max_scroll = if inner_height == 0 {
        0
    } else {
        wrapped_lines
            .saturating_sub(inner_height)
            .min(u16::MAX as usize) as u16
    };
    state.rendered_inspector_max_scroll = max_scroll;
    state.inspector_scroll = state.inspector_scroll.min(max_scroll);

    let paragraph = Paragraph::new(lines).wrap(Wrap { trim: false });
    frame.render_widget(
        paragraph.block(block).scroll((state.inspector_scroll, 0)),
        area,
    );
}

fn render_modal_strip(
    state: &WatchlistsViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame,
    area: Rect,
) {
    let inner_cols = area.width.saturating_sub(2) as usize;
    let budget_for = |prefix: &str, cursor_cols: usize| -> usize {
        inner_cols
            .saturating_sub(Span::raw(prefix).width().saturating_add(cursor_cols))
            .max(1)
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(palette.focus_accent));
    let lines: Vec<Line> = match &state.input_mode {
        WatchlistsInputMode::Normal => return,
        WatchlistsInputMode::FilterEdit { draft } => {
            let prefix = "Filter query: ";
            vec![Line::from(format!(
                "{prefix}{}▌  (Enter apply · Esc cancel)",
                tail_window_display(draft, budget_for(prefix, 1))
            ))]
        }
        WatchlistsInputMode::NewSource {
            field_index,
            type_index,
            draft_name,
            draft_url,
        } => {
            let types = state.available_source_types();
            let stype = types
                .get(type_index % types.len().max(1))
                .map(String::as_str)
                .unwrap_or("rss");
            let n_cur = if *field_index == 0 { "▌" } else { "" };
            let u_cur = if *field_index == 1 { "▌" } else { "" };
            let name_prefix = format!("New Source [type:{stype} ←/→]  Name: ");
            let url_prefix = "URL: ";
            vec![
                Line::from(format!(
                    "{name_prefix}{}{n_cur}",
                    tail_window_display(
                        draft_name,
                        budget_for(&name_prefix, usize::from(*field_index == 0))
                    )
                )),
                Line::from(format!(
                    "{url_prefix}{}{u_cur}  (Tab switch · Enter create · Esc cancel)",
                    tail_window_display(
                        draft_url,
                        budget_for(url_prefix, usize::from(*field_index == 1))
                    )
                )),
            ]
        }
        WatchlistsInputMode::EditSource {
            field_index,
            draft_name,
            draft_url,
            ..
        } => {
            let n_cur = if *field_index == 0 { "▌" } else { "" };
            let u_cur = if *field_index == 1 { "▌" } else { "" };
            let name_prefix = "Edit Source  Name: ";
            let url_prefix = "URL: ";
            vec![
                Line::from(format!(
                    "{name_prefix}{}{n_cur}",
                    tail_window_display(
                        draft_name,
                        budget_for(name_prefix, usize::from(*field_index == 0))
                    )
                )),
                Line::from(format!(
                    "{url_prefix}{}{u_cur}  (Tab switch · Enter save · Esc cancel)",
                    tail_window_display(
                        draft_url,
                        budget_for(url_prefix, usize::from(*field_index == 1))
                    )
                )),
            ]
        }
        WatchlistsInputMode::ConfirmDeleteSource { name, .. } => vec![Line::from(format!(
            "Delete source '{}'?  (y/Enter confirm · n/Esc cancel)",
            sanitize_display_line(name)
        ))],
        WatchlistsInputMode::NewWatchlist { draft_name } => {
            let prefix = "New Watchlist name: ";
            vec![Line::from(format!(
                "{prefix}{}▌  (Enter create · Esc cancel)",
                tail_window_display(draft_name, budget_for(prefix, 1))
            ))]
        }
        WatchlistsInputMode::NewRule {
            cond_index,
            sev_index,
            draft_name,
        } => {
            let cond = WATCHLISTS_RULE_CONDITIONS[cond_index % WATCHLISTS_RULE_CONDITIONS.len()];
            let sev = WATCHLISTS_RULE_SEVERITIES[sev_index % WATCHLISTS_RULE_SEVERITIES.len()];
            let prefix = format!("New Rule [{cond} Tab · {sev} ←/→] Name: ");
            vec![Line::from(format!(
                "{prefix}{}▌  (Enter create · Esc cancel)",
                tail_window_display(draft_name, budget_for(&prefix, 1))
            ))]
        }
        WatchlistsInputMode::ConfirmDeleteRule { name, .. } => vec![Line::from(format!(
            "Delete alert rule '{}'?  (y/Enter confirm · n/Esc cancel)",
            sanitize_display_line(name)
        ))],
        WatchlistsInputMode::ConfirmDismissNotification { title, .. } => vec![Line::from(format!(
            "Dismiss notification '{}'?  (y/Enter confirm · n/Esc cancel)",
            sanitize_display_line(title)
        ))],
    };
    frame.render_widget(Paragraph::new(lines).block(block), area);
}

fn build_footer_hints(state: &WatchlistsViewState) -> Vec<(&'static str, &'static str)> {
    if !matches!(state.input_mode, WatchlistsInputMode::Normal) {
        return vec![("Enter", "confirm"), ("Esc", "cancel")];
    }
    let mut hints: Vec<(&'static str, &'static str)> = vec![("1-7", "section"), ("/", "filter")];
    if let Some(snap) = &state.snapshot {
        if has_active_filters(snap) {
            hints.push(("c", "clear"));
        }
        match snap.section.as_str() {
            "items" => {
                hints.push(("v", "status"));
                hints.push(("o", "scope"));
                if !snap.selected_item_id.is_empty() {
                    if snap
                        .selected_item
                        .as_ref()
                        .is_none_or(|d| d.can_toggle_star)
                    {
                        hints.push(("s", "star"));
                    }
                    if snap
                        .selected_item
                        .as_ref()
                        .is_none_or(|d| d.can_update_status)
                    {
                        hints.push(("m", "mark"));
                        hints.push(("x", "ignore"));
                    }
                }
                if snap.overview.unread_items > 0 {
                    hints.push(("a", "all read"));
                }
                if snap.overview.can_undo_mark_all_read {
                    hints.push(("u", "undo"));
                }
            }
            "sources" => {
                hints.push(("n", "new"));
                if let Some(src) = snap
                    .sources
                    .iter()
                    .find(|s| s.item_id == snap.selected_source_id)
                {
                    hints.push(("e", "edit"));
                    hints.push((
                        "p",
                        if src.active && !src.paused {
                            "pause"
                        } else {
                            "resume"
                        },
                    ));
                    if snap.backend == "local" {
                        hints.push(("t", "check"));
                    }
                    hints.push(("d", "del"));
                }
                if snap.capabilities.supports_bundles {
                    hints.push(("w", "list"));
                }
            }
            "runs" => {
                if snap
                    .runs
                    .iter()
                    .find(|r| r.item_id == snap.selected_run_id)
                    .is_some_and(|r| r.can_cancel)
                {
                    hints.push(("x", "cancel"));
                }
            }
            "rules" => {
                hints.push(("n", "new"));
                if !snap.selected_rule_id.is_empty() {
                    hints.push(("t", "toggle"));
                    hints.push(("d", "del"));
                }
            }
            "notifications" => {
                hints.push(("u", "unread"));
                if snap.selected_notification_id.is_some() {
                    hints.push(("m", "read"));
                    hints.push(("d", "dismiss"));
                }
            }
            "artifacts"
                if !snap.briefings.is_empty()
                    && state.pane_focus == WatchlistsPaneFocus::Main
                    && state.inspector_open
                    && state.last_layout_mode != WatchlistsLayoutMode::MainOnly =>
            {
                hints.push(("Enter", "read"));
            }
            "overview" if snap.capabilities.supports_bundles => {
                hints.push(("w", "list"));
            }
            _ => {}
        }
        if snap.capabilities.can_switch_backend {
            hints.push(("b", "backend"));
        }
    }
    hints.push(("r", "refresh"));
    hints
}
