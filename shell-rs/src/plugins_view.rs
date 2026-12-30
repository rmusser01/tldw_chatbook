//! Ratatui Plugins destination view (ADR-385 Rule 5 Step 3).
//!
//! Pure UI state + rendering for the Plugins (`F8`) workbench: owns only transient
//! client-side state (active focus pane, list cursor, search edit draft, detail scroll
//! offset, and expiring status notice). All plugin authority, workspace scope, catalog
//! caching, source refresh, and retained README reads stay in Python's
//! `PluginsViewService` (ADR-250 / ADR-385 Rule 1).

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
use crate::plugins_protocol::{
    PluginsChangedEvent, PluginsCommandRequest, PluginsCommandResponse, PluginsSnapshotResponse,
    MAX_PLUGINS_PAGE, MAX_PLUGINS_QUERY_CHARS,
};

/// Honest ADR-299 footer hints advertising only implemented Plugins actions.
/// Compact so all hints + `ctrl+q quit` fit strictly within 80 columns.
pub const PLUGINS_FOOTER_HINTS: &[(&str, &str)] = &[
    ("1-3", "view"),
    ("/", "find"),
    ("j/k", "move"),
    ("Enter", "open"),
    ("m", "doc"),
    ("u", "src"),
    ("r", "sync"),
];

/// Which pane currently owns keyboard focus inside the Plugins destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PluginsFocusPane {
    List,
    Detail,
}

/// Currently rendered pane topology so Tab/BackTab only cycle visible panes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PluginsLayoutMode {
    TwoPane,
    Stacked,
    ListOnly,
}

impl PluginsLayoutMode {
    pub fn panes(self) -> &'static [PluginsFocusPane] {
        match self {
            Self::TwoPane | Self::Stacked => &[PluginsFocusPane::List, PluginsFocusPane::Detail],
            Self::ListOnly => &[PluginsFocusPane::List],
        }
    }

    pub fn contains(self, pane: PluginsFocusPane) -> bool {
        self.panes().contains(&pane)
    }

    pub fn next_pane(self, current: PluginsFocusPane) -> PluginsFocusPane {
        let panes = self.panes();
        let idx = panes.iter().position(|&p| p == current).unwrap_or(0);
        panes[(idx + 1) % panes.len()]
    }

    pub fn prev_pane(self, current: PluginsFocusPane) -> PluginsFocusPane {
        let panes = self.panes();
        let idx = panes.iter().position(|&p| p == current).unwrap_or(0);
        panes[(idx + panes.len() - 1) % panes.len()]
    }
}

/// Action the Plugins view asks the router / transport layer to execute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PluginsUiIntent {
    None,
    RequestSnapshot { refresh: bool },
    SendCommand(PluginsCommandRequest),
    SwitchDestination(String),
    Quit,
}

/// Client-side transient state for the Ratatui Plugins view.
#[derive(Debug, Clone)]
pub struct PluginsViewState {
    pub snapshot: Option<PluginsSnapshotResponse>,
    pub focus: PluginsFocusPane,
    pub layout_mode: PluginsLayoutMode,
    pub highlighted_row_index: usize,
    pub list_scroll: usize,
    pub detail_scroll: usize,
    pub detail_viewport_height: usize,
    pub search_editing: bool,
    pub search_draft: String,
    pub latest_known_revision: u64,
    pub latest_authority_status: String,
    pub pending_reconcile: bool,
    /// When `true`, the next reconcile snapshot must send `refresh: true` so the
    /// host re-reads live plugin/source state (e.g. after handoff return).
    pub needs_host_refresh: bool,
    pub notice: Option<TransientNotice>,
}

impl Default for PluginsViewState {
    fn default() -> Self {
        Self {
            snapshot: None,
            focus: PluginsFocusPane::List,
            layout_mode: PluginsLayoutMode::TwoPane,
            highlighted_row_index: 0,
            list_scroll: 0,
            detail_scroll: 0,
            detail_viewport_height: 16,
            search_editing: false,
            search_draft: String::new(),
            latest_known_revision: 0,
            latest_authority_status: "unknown".to_string(),
            pending_reconcile: false,
            needs_host_refresh: false,
            notice: None,
        }
    }
}

impl PluginsViewState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn expire_notice_if_needed(&mut self, now: Instant) {
        if let Some(notice) = &self.notice {
            if notice.expires_at.is_some_and(|exp| now >= exp) {
                self.notice = None;
            }
        }
    }

    /// Apply a host `plugins.snapshot.response` with revision-monotonic protection.
    pub fn apply_snapshot(&mut self, snapshot: PluginsSnapshotResponse) {
        self.apply_snapshot_with_refresh(snapshot, false);
    }

    /// Apply a host `plugins.snapshot.response`, clearing `needs_host_refresh` when
    /// `was_refresh` is `true` and the snapshot is at or above `latest_known_revision`.
    pub fn apply_snapshot_with_refresh(
        &mut self,
        snapshot: PluginsSnapshotResponse,
        was_refresh: bool,
    ) {
        if let Some(current) = &self.snapshot {
            if snapshot.revision < current.revision {
                return;
            }
        }
        let rev = snapshot.revision;
        if rev >= self.latest_known_revision {
            self.latest_known_revision = rev;
            self.latest_authority_status = snapshot.authority_status.clone();
            if was_refresh {
                self.needs_host_refresh = false;
            }
            if !self.needs_host_refresh {
                self.pending_reconcile = false;
            }
        }
        if !self.search_editing {
            self.search_draft = snapshot.query.clone();
        }
        let prev_selected = self
            .snapshot
            .as_ref()
            .and_then(|s| s.selected_item_id.clone());
        let prev_view = self.snapshot.as_ref().map(|s| s.view.clone());
        let prev_page = self.snapshot.as_ref().map(|s| s.page);
        let prev_query = self.snapshot.as_ref().map(|s| s.query.clone());
        let row_count = snapshot.plugin_rows.len();
        if row_count == 0 {
            self.highlighted_row_index = 0;
            self.list_scroll = 0;
        } else if let Some(sel_id) = &snapshot.selected_item_id {
            if let Some(idx) = snapshot
                .plugin_rows
                .iter()
                .position(|r| r.item_id == *sel_id)
            {
                self.highlighted_row_index = idx;
            } else if self.highlighted_row_index >= row_count {
                self.highlighted_row_index = row_count - 1;
            }
        } else if self.highlighted_row_index >= row_count {
            self.highlighted_row_index = row_count - 1;
        }
        let view_changed = prev_view.as_deref() != Some(snapshot.view.as_str());
        let page_or_query_changed = prev_page != Some(snapshot.page)
            || prev_query.as_deref() != Some(snapshot.query.as_str());
        if view_changed || page_or_query_changed {
            self.list_scroll = 0;
        }
        if view_changed || prev_selected != snapshot.selected_item_id {
            self.detail_scroll = 0;
        }
        self.snapshot = Some(snapshot);
    }

    /// Record a coalesced `plugins.changed` push event. Returns `true` if visible
    /// state or reconcile flags changed.
    pub fn note_changed_event(&mut self, event: &PluginsChangedEvent) -> bool {
        if event.revision < self.latest_known_revision {
            return false;
        }
        let authority_changed = self.latest_authority_status != event.authority_status;
        self.latest_authority_status = event.authority_status.clone();

        let needs_snapshot = event.revision > self.latest_known_revision
            || self
                .snapshot
                .as_ref()
                .is_none_or(|snap| snap.revision < event.revision);
        if event.revision > self.latest_known_revision {
            self.latest_known_revision = event.revision;
        }
        if needs_snapshot {
            self.pending_reconcile = true;
            return true;
        }
        authority_changed
    }

    /// Apply a `plugins.command.response`, updating snapshot and transient notice.
    pub fn apply_command_response(&mut self, response: PluginsCommandResponse) {
        if response.revision > self.latest_known_revision {
            self.latest_known_revision = response.revision;
            if response.snapshot.is_none() {
                self.pending_reconcile = true;
            }
        }
        if let Some(snap) = response.snapshot {
            self.apply_snapshot_with_refresh(snap, response.action == "refresh");
        }
        let clean_msg = sanitize_display_line(&response.message);
        if !response.accepted {
            let fallback = response
                .reason
                .as_deref()
                .map(sanitize_display_line)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "declined".to_string());
            let text = if clean_msg.is_empty() {
                format!(
                    "Plugins '{}' failed: {fallback}",
                    sanitize_display_line(&response.action)
                )
            } else {
                clean_msg
            };
            self.notice = Some(TransientNotice::error(text));
            return;
        }
        if !clean_msg.is_empty() {
            self.notice = Some(if response.severity == "information" {
                TransientNotice::info(clean_msg)
            } else {
                TransientNotice::error(clean_msg)
            });
        }
    }

    fn cmd(action: &str) -> PluginsCommandRequest {
        PluginsCommandRequest {
            action: action.to_string(),
            view: None,
            query: None,
            page: None,
            item_id: None,
            source_id: None,
            installation_id: None,
        }
    }

    /// Translate one keyboard event into a `PluginsUiIntent`.
    pub fn handle_key_event(&mut self, key: KeyEvent, contract: &ShellContract) -> PluginsUiIntent {
        if key.kind == KeyEventKind::Release {
            return PluginsUiIntent::None;
        }

        // 1. Global quit binding from contract + Ctrl+C.
        let quit_key = contract
            .keybindings
            .global
            .iter()
            .find(|b| b.action == "quit")
            .map_or("ctrl+q", |b| b.key.as_str());
        if matches_binding_key(&key, quit_key)
            || (key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL))
        {
            return PluginsUiIntent::Quit;
        }

        // 2. Destination switching via ShellContract shortcuts (ADR-299: Ctrl+digit / F2..F8
        // must never be shadowed by local search-input mode).
        if let Some(dest_id) = resolve_destination_shortcut(key, contract) {
            if dest_id != "plugins" {
                return PluginsUiIntent::SwitchDestination(dest_id.to_string());
            }
            return PluginsUiIntent::None;
        }

        // 3. Active `/` search draft editing consumes plain text keys.
        if self.search_editing {
            return self.handle_search_key(key);
        }

        // 4. Pane cycling (Tab / BackTab, ignoring Ctrl/Alt-modified chords).
        let plain_tab_mods = !key.modifiers.contains(KeyModifiers::CONTROL)
            && !key.modifiers.contains(KeyModifiers::ALT);
        if key.code == KeyCode::Tab && plain_tab_mods {
            self.focus = self.layout_mode.next_pane(self.focus);
            return PluginsUiIntent::None;
        }
        if key.code == KeyCode::BackTab && plain_tab_mods {
            self.focus = self.layout_mode.prev_pane(self.focus);
            return PluginsUiIntent::None;
        }

        // 5. Single-letter htop-style Plugins bindings (ADR-299).
        if key.modifiers == KeyModifiers::NONE || key.modifiers == KeyModifiers::SHIFT {
            match key.code {
                KeyCode::Char('1') => {
                    let mut req = Self::cmd("set_view");
                    req.view = Some("installed".to_string());
                    return PluginsUiIntent::SendCommand(req);
                }
                KeyCode::Char('2') => {
                    let mut req = Self::cmd("set_view");
                    req.view = Some("browse".to_string());
                    return PluginsUiIntent::SendCommand(req);
                }
                KeyCode::Char('3') => {
                    let mut req = Self::cmd("set_view");
                    req.view = Some("marketplaces".to_string());
                    return PluginsUiIntent::SendCommand(req);
                }
                KeyCode::Char('/') => {
                    self.search_editing = true;
                    self.search_draft = self
                        .snapshot
                        .as_ref()
                        .map(|s| s.query.clone())
                        .unwrap_or_default();
                    return PluginsUiIntent::None;
                }
                KeyCode::Char('r') => {
                    return PluginsUiIntent::RequestSnapshot { refresh: true };
                }
                KeyCode::Char('m') => {
                    return self.trigger_read_readme();
                }
                KeyCode::Char('u') => {
                    return self.trigger_refresh_source();
                }
                KeyCode::Char('n') => {
                    if let Some(snap) = &self.snapshot {
                        if snap.has_next && snap.page < MAX_PLUGINS_PAGE {
                            let mut req = Self::cmd("set_page");
                            req.page = Some(snap.page.saturating_add(1));
                            return PluginsUiIntent::SendCommand(req);
                        }
                        self.notice = Some(TransientNotice::info("Already on the last page."));
                    }
                    return PluginsUiIntent::None;
                }
                KeyCode::Char('p') => {
                    if let Some(snap) = &self.snapshot {
                        if snap.has_previous && snap.page > 0 {
                            let mut req = Self::cmd("set_page");
                            req.page = Some(snap.page - 1);
                            return PluginsUiIntent::SendCommand(req);
                        }
                        self.notice = Some(TransientNotice::info("Already on page 1."));
                    }
                    return PluginsUiIntent::None;
                }
                KeyCode::Char('j') | KeyCode::Down => {
                    self.move_down();
                    return PluginsUiIntent::None;
                }
                KeyCode::Char('k') | KeyCode::Up => {
                    self.move_up();
                    return PluginsUiIntent::None;
                }
                KeyCode::PageDown => {
                    let step = self.detail_viewport_height.saturating_sub(2).max(1);
                    self.detail_scroll = self.detail_scroll.saturating_add(step);
                    return PluginsUiIntent::None;
                }
                KeyCode::PageUp => {
                    let step = self.detail_viewport_height.saturating_sub(2).max(1);
                    self.detail_scroll = self.detail_scroll.saturating_sub(step);
                    return PluginsUiIntent::None;
                }
                KeyCode::Enter => {
                    return self.activate_focused();
                }
                KeyCode::Esc => {
                    if self.snapshot.as_ref().is_some_and(|s| !s.query.is_empty()) {
                        let mut req = Self::cmd("set_query");
                        req.query = Some(String::new());
                        return PluginsUiIntent::SendCommand(req);
                    }
                    if self.focus == PluginsFocusPane::Detail {
                        self.focus = PluginsFocusPane::List;
                    }
                    return PluginsUiIntent::None;
                }
                _ => {}
            }
        }

        PluginsUiIntent::None
    }

    fn handle_search_key(&mut self, key: KeyEvent) -> PluginsUiIntent {
        match key.code {
            KeyCode::Esc => {
                self.search_editing = false;
                self.search_draft = self
                    .snapshot
                    .as_ref()
                    .map(|s| s.query.clone())
                    .unwrap_or_default();
                PluginsUiIntent::None
            }
            KeyCode::Enter => {
                self.search_editing = false;
                let mut req = Self::cmd("set_query");
                req.query = Some(self.search_draft.clone());
                PluginsUiIntent::SendCommand(req)
            }
            KeyCode::Backspace => {
                self.search_draft.pop();
                PluginsUiIntent::None
            }
            KeyCode::Char(ch)
                if (key.modifiers == KeyModifiers::NONE
                    || key.modifiers == KeyModifiers::SHIFT)
                    && !ch.is_control() =>
            {
                if self.search_draft.chars().count() < MAX_PLUGINS_QUERY_CHARS {
                    self.search_draft.push(ch);
                }
                PluginsUiIntent::None
            }
            _ => PluginsUiIntent::None,
        }
    }

    fn move_down(&mut self) {
        match self.focus {
            PluginsFocusPane::List => {
                let count = self.snapshot.as_ref().map_or(0, |s| s.plugin_rows.len());
                if count > 0 {
                    self.highlighted_row_index = (self.highlighted_row_index + 1) % count;
                }
            }
            PluginsFocusPane::Detail => {
                self.detail_scroll = self.detail_scroll.saturating_add(1);
            }
        }
    }

    fn move_up(&mut self) {
        match self.focus {
            PluginsFocusPane::List => {
                let count = self.snapshot.as_ref().map_or(0, |s| s.plugin_rows.len());
                if count > 0 {
                    self.highlighted_row_index = (self.highlighted_row_index + count - 1) % count;
                }
            }
            PluginsFocusPane::Detail => {
                self.detail_scroll = self.detail_scroll.saturating_sub(1);
            }
        }
    }

    fn activate_focused(&mut self) -> PluginsUiIntent {
        match self.focus {
            PluginsFocusPane::List => {
                let Some(snap) = &self.snapshot else {
                    return PluginsUiIntent::None;
                };
                let Some(row) = snap.plugin_rows.get(self.highlighted_row_index) else {
                    self.notice = Some(TransientNotice::info("No plugin or source row to select."));
                    return PluginsUiIntent::None;
                };
                let mut req = Self::cmd("select_item");
                req.item_id = Some(row.item_id.clone());
                PluginsUiIntent::SendCommand(req)
            }
            PluginsFocusPane::Detail => {
                let Some(snap) = &self.snapshot else {
                    return PluginsUiIntent::None;
                };
                match snap.view.as_str() {
                    "installed" => self.trigger_read_readme(),
                    "marketplaces" => self.trigger_refresh_source(),
                    _ => {
                        self.notice = Some(TransientNotice::info(
                            "Preview/install actions stay in Textual modal review.",
                        ));
                        PluginsUiIntent::None
                    }
                }
            }
        }
    }

    fn trigger_read_readme(&mut self) -> PluginsUiIntent {
        let Some(snap) = &self.snapshot else {
            return PluginsUiIntent::None;
        };
        if snap.view != "installed" {
            self.notice = Some(TransientNotice::info(
                "Switch to Installed view (1) and select a plugin to read its README.",
            ));
            return PluginsUiIntent::None;
        }
        let target_id = snap.selected_item_id.clone().or_else(|| {
            snap.plugin_rows
                .get(self.highlighted_row_index)
                .map(|r| r.item_id.clone())
        });
        let Some(inst_id) = target_id else {
            self.notice = Some(TransientNotice::info(
                "Select an installed plugin before reading its README.",
            ));
            return PluginsUiIntent::None;
        };
        let mut req = Self::cmd("read_readme");
        req.installation_id = Some(inst_id);
        PluginsUiIntent::SendCommand(req)
    }

    fn trigger_refresh_source(&mut self) -> PluginsUiIntent {
        let Some(snap) = &self.snapshot else {
            return PluginsUiIntent::None;
        };
        if snap.view != "marketplaces" {
            self.notice = Some(TransientNotice::info(
                "Switch to Marketplaces view (3) and select a source to refresh.",
            ));
            return PluginsUiIntent::None;
        }
        let target_id = snap.selected_item_id.clone().or_else(|| {
            snap.plugin_rows
                .get(self.highlighted_row_index)
                .map(|r| r.item_id.clone())
        });
        let Some(source_id) = target_id else {
            self.notice = Some(TransientNotice::info(
                "Select a marketplace source before refreshing.",
            ));
            return PluginsUiIntent::None;
        };
        let mut req = Self::cmd("refresh_source");
        req.source_id = Some(source_id);
        PluginsUiIntent::SendCommand(req)
    }
}

/// Render the Plugins destination standalone (without cross-destination badge override).
pub fn render_plugins_view(
    state: &mut PluginsViewState,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
) {
    render_plugins_view_with_attention(state, None, contract, palette, frame);
}

/// Render the Plugins destination with an optional unified shell attention badge.
pub fn render_plugins_view_with_attention(
    state: &mut PluginsViewState,
    attention_badge: Option<&str>,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
) {
    let area = frame.area();
    if area.width == 0 || area.height == 0 {
        return;
    }

    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1), // shared nav bar
            Constraint::Length(1), // scope + authority banner
            Constraint::Length(1), // mode tabs + search bar
            Constraint::Min(3),    // workbench panes
            Constraint::Length(1), // notice / footer
        ])
        .split(area);

    render_shell_nav_bar(
        "plugins",
        attention_badge,
        contract,
        palette,
        frame,
        outer[0],
    );
    render_plugins_header(state, palette, frame, outer[1]);
    render_plugins_toolbar(state, palette, frame, outer[2]);
    render_plugins_workbench(state, palette, frame, outer[3]);

    if let Some(notice) = &state.notice {
        let style = if notice.is_error {
            Style::default()
                .fg(palette.status_error_readable)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(palette.focus_accent)
        };
        let line = Line::from(Span::styled(sanitize_display_line(&notice.text), style));
        frame.render_widget(Paragraph::new(line), outer[4]);
    } else {
        render_shell_footer(PLUGINS_FOOTER_HINTS, contract, palette, frame, outer[4]);
    }
}

fn render_plugins_header(
    state: &PluginsViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let (scope, auth) = state
        .snapshot
        .as_ref()
        .map_or(("Connecting to Plugins host service...", "unknown"), |s| {
            (s.scope_line.as_str(), s.authority_status.as_str())
        });
    let header_text = format!(
        "Plugins | {} | Authority: {}",
        sanitize_display_line(scope),
        sanitize_display_line(auth),
    );
    let line = Line::from(Span::styled(
        header_text,
        Style::default()
            .fg(palette.focus_accent)
            .add_modifier(Modifier::BOLD),
    ));
    frame.render_widget(
        Paragraph::new(line).style(Style::default().bg(palette.surface_raised)),
        area,
    );
}

fn render_plugins_toolbar(
    state: &PluginsViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let active_view = state
        .snapshot
        .as_ref()
        .map_or("installed", |s| s.view.as_str());
    let mut spans = Vec::with_capacity(8);
    for (key, id, label) in [
        ("1", "installed", "Installed"),
        ("2", "browse", "Browse"),
        ("3", "marketplaces", "Marketplaces"),
    ] {
        let is_active = active_view == id;
        let style = if is_active {
            Style::default()
                .fg(palette.focus_fg)
                .bg(palette.focus_bg)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(palette.text_muted)
        };
        spans.push(Span::styled(format!(" {key} {label} "), style));
        spans.push(Span::raw(" "));
    }
    let active_query = state.snapshot.as_ref().map_or("", |s| s.query.as_str());
    let search_label = if state.search_editing {
        format!("Find: {}_", sanitize_display_line(&state.search_draft))
    } else if !active_query.is_empty() {
        format!("Find: {}", sanitize_display_line(active_query))
    } else {
        "Find: / to search".to_string()
    };
    let search_style = if state.search_editing {
        Style::default()
            .fg(palette.focus_accent)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(palette.value_fg)
    };
    spans.push(Span::styled(search_label, search_style));
    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}

fn pane_border_style(focused: bool, palette: &ResolvedPalette) -> Style {
    if focused {
        Style::default()
            .fg(palette.focus_accent)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(palette.border)
    }
}

fn render_plugins_workbench(
    state: &mut PluginsViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let Some(snap) = state.snapshot.clone() else {
        let loading = Paragraph::new(Line::from(Span::styled(
            "Loading cached plugin metadata...",
            Style::default().fg(palette.text_muted),
        )))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title("Plugins")
                .border_style(Style::default().fg(palette.border)),
        );
        frame.render_widget(loading, area);
        return;
    };

    if area.width >= 80 {
        state.layout_mode = PluginsLayoutMode::TwoPane;
        let panes = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(42), Constraint::Percentage(58)])
            .split(area);
        render_list_pane(state, &snap, palette, frame, panes[0]);
        render_detail_pane(state, &snap, palette, frame, panes[1]);
    } else if area.height >= 14 {
        state.layout_mode = PluginsLayoutMode::Stacked;
        let panes = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Percentage(45), Constraint::Percentage(55)])
            .split(area);
        render_list_pane(state, &snap, palette, frame, panes[0]);
        render_detail_pane(state, &snap, palette, frame, panes[1]);
    } else {
        state.layout_mode = PluginsLayoutMode::ListOnly;
        if !state.layout_mode.contains(state.focus) {
            state.focus = PluginsFocusPane::List;
        }
        render_list_pane(state, &snap, palette, frame, area);
    }
}

fn render_list_pane(
    state: &mut PluginsViewState,
    snap: &PluginsSnapshotResponse,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let inner_height = usize::from(area.height.saturating_sub(2)).max(1);
    let inner_width = usize::from(area.width.saturating_sub(2)).max(1);
    let mut lines: Vec<Line<'_>> = Vec::new();
    let status_style = if snap.stale_cache {
        Style::default().fg(palette.status_warning_readable)
    } else {
        Style::default().fg(palette.text_muted)
    };
    lines.push(Line::from(Span::styled(
        sanitize_display_line(&snap.status_line),
        status_style,
    )));

    let list_focused = state.focus == PluginsFocusPane::List;
    let mut highlighted_visual_span: Option<(usize, usize)> = None;
    let mut visual_cursor = wrapped_visual_line_count(&lines, inner_width);

    if snap.plugin_rows.is_empty() {
        lines.push(Line::from(Span::styled(
            "(no items on this page)",
            Style::default().fg(palette.text_disabled),
        )));
    } else {
        for (idx, row) in snap.plugin_rows.iter().enumerate() {
            let highlighted = idx == state.highlighted_row_index;
            let selected = snap.selected_item_id.as_deref() == Some(row.item_id.as_str());
            let marker = if highlighted && list_focused {
                ">"
            } else if selected {
                "*"
            } else {
                " "
            };
            let style = if highlighted && list_focused {
                Style::default()
                    .fg(palette.focus_accent)
                    .bg(palette.surface_raised)
                    .add_modifier(Modifier::BOLD)
            } else if selected {
                Style::default()
                    .fg(palette.active_fg)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(palette.text_primary)
            };
            let label = sanitize_display_line(&row.label);
            let badge = sanitize_display_line(&row.badge);
            let text = if badge.is_empty() {
                format!("{marker} {label}")
            } else {
                format!("{marker} {label} [{badge}]")
            };
            let row_line = Line::from(Span::styled(text, style));
            let row_height =
                wrapped_visual_line_count(std::slice::from_ref(&row_line), inner_width);
            if highlighted {
                highlighted_visual_span = Some((visual_cursor, visual_cursor + row_height));
            }
            visual_cursor += row_height;
            lines.push(row_line);
        }
    }

    let total_visual_lines = wrapped_visual_line_count(&lines, inner_width);
    let max_scroll = total_visual_lines.saturating_sub(inner_height);
    if let Some((row_start, row_end)) = highlighted_visual_span {
        if row_start < state.list_scroll {
            state.list_scroll = row_start;
        } else if row_end > state.list_scroll + inner_height {
            state.list_scroll = row_end.saturating_sub(inner_height);
        }
    }
    if state.list_scroll > max_scroll {
        state.list_scroll = max_scroll;
    }

    let prev_tag = if snap.has_previous { "p:Prev" } else { "Prev" };
    let next_tag = if snap.has_next { "n:Next" } else { "Next" };
    let title = format!("Items (Page {} | {prev_tag} / {next_tag})", snap.page + 1);
    let block = Block::default()
        .borders(Borders::ALL)
        .title(title)
        .border_style(pane_border_style(list_focused, palette));
    frame.render_widget(
        Paragraph::new(lines)
            .block(block)
            .scroll((u16::try_from(state.list_scroll).unwrap_or(u16::MAX), 0))
            .wrap(Wrap { trim: false }),
        area,
    );
}

fn render_detail_pane(
    state: &mut PluginsViewState,
    snap: &PluginsSnapshotResponse,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let inner_height = usize::from(area.height.saturating_sub(2)).max(1);
    let inner_width = usize::from(area.width.saturating_sub(2)).max(1);
    state.detail_viewport_height = inner_height;

    let mut lines: Vec<Line<'_>> = Vec::new();
    // Show visible action badges at the top of the detail pane so controls never clip.
    let visible_actions: Vec<String> = snap
        .plugin_actions
        .iter()
        .filter(|a| a.visible)
        .map(|a| {
            let tag = if a.enabled { "" } else { " [disabled]" };
            format!("[{}]{tag}", sanitize_display_line(&a.label))
        })
        .collect();
    if !visible_actions.is_empty() {
        lines.push(Line::from(Span::styled(
            format!("Actions: {}", visible_actions.join("  ")),
            Style::default()
                .fg(palette.focus_accent)
                .add_modifier(Modifier::BOLD),
        )));
        lines.push(Line::from(""));
    }

    for raw_line in snap.detail_text.lines() {
        lines.push(Line::from(Span::styled(
            sanitize_display_line(raw_line),
            Style::default().fg(palette.text_primary),
        )));
    }
    if !snap.readme_text.is_empty() {
        lines.push(Line::from(""));
        for raw_line in snap.readme_text.lines() {
            lines.push(Line::from(Span::styled(
                sanitize_display_line(raw_line),
                Style::default().fg(palette.value_fg),
            )));
        }
    }

    let visual_lines = wrapped_visual_line_count(&lines, inner_width);
    let max_scroll = visual_lines.saturating_sub(inner_height);
    if state.detail_scroll > max_scroll {
        state.detail_scroll = max_scroll;
    }

    let block = Block::default()
        .borders(Borders::ALL)
        .title("Details / README (literal)")
        .border_style(pane_border_style(
            state.focus == PluginsFocusPane::Detail,
            palette,
        ));
    frame.render_widget(
        Paragraph::new(lines)
            .block(block)
            .scroll((u16::try_from(state.detail_scroll).unwrap_or(u16::MAX), 0))
            .wrap(Wrap { trim: false }),
        area,
    );
}

fn wrapped_visual_line_count(lines: &[Line<'_>], max_width: usize) -> usize {
    let width = max_width.max(1);
    lines
        .iter()
        .map(|line| {
            let text: String = line.spans.iter().map(|s| s.content.as_ref()).collect();
            if text.is_empty() {
                return 1;
            }
            let mut rows = 1usize;
            let mut col = 0usize;
            for token in text.split_inclusive(char::is_whitespace) {
                let token_w = token.chars().count();
                if col > 0 && col + token_w > width {
                    rows += 1;
                    col = 0;
                }
                if token_w > width {
                    rows += (token_w - 1) / width;
                    col = token_w % width;
                    if col == 0 {
                        col = width;
                    }
                } else {
                    col += token_w;
                }
            }
            rows
        })
        .sum()
}
