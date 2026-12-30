//! Ratatui Home destination view (ADR-385 Rule 5 Step 3).
//!
//! Pure UI state + rendering for the Home triage rail and focus canvas:
//! owns only transient client-side state (active focus pane, canvas action
//! cursor, rail/canvas scroll offsets, pending navigation intent, and
//! expiring status notice). All dashboard aggregation, rail preferences,
//! control dispatch, and deep-link context resolution stay in Python's
//! `HomeViewService` (ADR-250 / ADR-385 Rule 1).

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
use crate::home_protocol::{
    HomeChangedEvent, HomeCommandRequest, HomeCommandResponse, HomeNavigationPayload,
    HomeRailRowPayload, HomeSnapshotResponse,
};
use crate::logs_view::{matches_binding_key, sanitize_display_line, TransientNotice};

/// Honest ADR-299 footer hints advertising only implemented Home actions.
/// Compact so all hints + `ctrl+q quit` fit cleanly inside 80 columns.
pub const HOME_FOOTER_HINTS: &[(&str, &str)] = &[
    ("Tab", "pane"),
    ("j/k", "move"),
    ("1-4", "sec"),
    ("Enter", "run"),
    ("p", "next"),
    ("r", "refresh"),
];

/// Which pane currently owns keyboard focus inside the Home destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HomeFocusPane {
    Rail,
    Canvas,
}

/// Action the Home view asks the router / transport layer to execute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HomeUiIntent {
    None,
    RequestSnapshot { refresh: bool },
    SendCommand(HomeCommandRequest),
    SwitchDestination(String),
    Quit,
}

/// Client-side transient state for the Ratatui Home view.
#[derive(Debug, Clone)]
pub struct HomeViewState {
    pub snapshot: Option<HomeSnapshotResponse>,
    pub focus: HomeFocusPane,
    pub selected_action_index: usize,
    pub rail_scroll: usize,
    pub canvas_scroll: usize,
    pub rail_follow_selection: bool,
    pub canvas_follow_action: bool,
    pub rail_viewport_height: usize,
    pub canvas_viewport_height: usize,
    pub latest_known_revision: u64,
    pub latest_pending_approvals: usize,
    pub latest_active_work_count: usize,
    pub pending_reconcile: bool,
    /// When `true`, the next reconcile snapshot must send `refresh: true` so the
    /// host re-reads live dashboard state (e.g. after handoff return or control activation).
    pub needs_host_refresh: bool,
    pub notice: Option<TransientNotice>,
    pub pending_navigation: Option<HomeNavigationPayload>,
}

impl Default for HomeViewState {
    fn default() -> Self {
        Self {
            snapshot: None,
            focus: HomeFocusPane::Rail,
            selected_action_index: 0,
            rail_scroll: 0,
            canvas_scroll: 0,
            rail_follow_selection: true,
            canvas_follow_action: false,
            rail_viewport_height: 16,
            canvas_viewport_height: 16,
            latest_known_revision: 0,
            latest_pending_approvals: 0,
            latest_active_work_count: 0,
            pending_reconcile: false,
            needs_host_refresh: false,
            notice: None,
            pending_navigation: None,
        }
    }
}

impl HomeViewState {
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

    pub fn take_pending_navigation(&mut self) -> Option<HomeNavigationPayload> {
        self.pending_navigation.take()
    }

    /// Return rows belonging to currently expanded rail sections, in section order.
    pub fn visible_rail_rows(&self) -> Vec<&HomeRailRowPayload> {
        let Some(snap) = &self.snapshot else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for section in &snap.rail_sections {
            if section_is_open(snap, &section.section_id) {
                out.extend(section.rows.iter());
            }
        }
        out
    }

    /// Apply a host `home.snapshot.response` with revision-monotonic protection.
    pub fn apply_snapshot(&mut self, snapshot: HomeSnapshotResponse) {
        self.apply_snapshot_with_refresh(snapshot, false);
    }

    /// Apply a host `home.snapshot.response`, clearing `needs_host_refresh` when
    /// `was_refresh` is `true` and the snapshot is at or above `latest_known_revision`.
    pub fn apply_snapshot_with_refresh(
        &mut self,
        snapshot: HomeSnapshotResponse,
        was_refresh: bool,
    ) {
        if let Some(current) = &self.snapshot {
            if snapshot.revision < current.revision {
                return;
            }
        }
        let prev_selected = self
            .snapshot
            .as_ref()
            .map(|s| s.selected_row_id.clone())
            .unwrap_or_default();
        let rev = snapshot.revision;
        if rev >= self.latest_known_revision {
            self.latest_known_revision = rev;
            self.latest_pending_approvals = snapshot.pending_approvals;
            self.latest_active_work_count = snapshot.active_work_count;
            if was_refresh {
                self.needs_host_refresh = false;
            }
            if !self.needs_host_refresh {
                self.pending_reconcile = false;
            }
        }

        let action_count = snapshot.canvas.actions.len();
        if action_count == 0 {
            self.selected_action_index = 0;
        } else if snapshot.selected_row_id != prev_selected
            || self.selected_action_index >= action_count
        {
            self.selected_action_index = snapshot
                .canvas
                .actions
                .iter()
                .position(|c| c.control_id == snapshot.canvas.primary_control_id)
                .unwrap_or(0);
        }

        if snapshot.selected_row_id != prev_selected {
            self.rail_follow_selection = true;
            self.canvas_scroll = 0;
            self.canvas_follow_action = false;
        }
        self.snapshot = Some(snapshot);
    }

    /// Record a coalesced `home.changed` push event. Returns `true` if visible state
    /// or reconcile flags changed.
    pub fn note_changed_event(&mut self, event: &HomeChangedEvent) -> bool {
        if event.revision < self.latest_known_revision {
            return false;
        }
        let counts_changed = self.latest_pending_approvals != event.pending_approvals
            || self.latest_active_work_count != event.active_work_count;
        self.latest_pending_approvals = event.pending_approvals;
        self.latest_active_work_count = event.active_work_count;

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
        counts_changed
    }

    /// Apply a `home.command.response`, updating snapshot/notice and returning any
    /// host navigation intent (also staged in `pending_navigation`).
    pub fn apply_command_response(
        &mut self,
        response: HomeCommandResponse,
    ) -> Option<HomeNavigationPayload> {
        if response.revision > self.latest_known_revision {
            self.latest_known_revision = response.revision;
            if response.snapshot.is_none() {
                self.pending_reconcile = true;
            }
        }
        if let Some(snap) = response.snapshot {
            self.apply_snapshot(snap);
        }
        if !response.accepted {
            let reason = response
                .reason
                .as_deref()
                .map(sanitize_display_line)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "declined".to_string());
            self.notice = Some(TransientNotice::error(format!(
                "Home '{}' failed: {reason}",
                sanitize_display_line(&response.action)
            )));
            return None;
        }
        if let Some(nav) = response.navigation {
            self.pending_navigation = Some(nav.clone());
            return Some(nav);
        }
        if matches!(
            response.action.as_str(),
            "activate_control" | "activate_primary"
        ) {
            self.needs_host_refresh = true;
            self.pending_reconcile = true;
            self.notice = Some(TransientNotice::info(format!(
                "Home '{}' completed",
                sanitize_display_line(&response.action)
            )));
        }
        None
    }

    /// Handle a keyboard event in the Home destination.
    pub fn handle_key_event(&mut self, key: KeyEvent, contract: &ShellContract) -> HomeUiIntent {
        if key.kind == KeyEventKind::Release {
            return HomeUiIntent::None;
        }
        if matches_binding_key(&key, quit_shortcut(contract))
            || (key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL))
        {
            return HomeUiIntent::Quit;
        }
        if let Some(dest) = resolve_destination_shortcut(key, contract) {
            return HomeUiIntent::SwitchDestination(dest.to_string());
        }

        let no_mod = !key.modifiers.contains(KeyModifiers::CONTROL)
            && !key.modifiers.contains(KeyModifiers::ALT);

        match key.code {
            KeyCode::Tab | KeyCode::BackTab if no_mod => {
                self.focus = match self.focus {
                    HomeFocusPane::Rail => HomeFocusPane::Canvas,
                    HomeFocusPane::Canvas => HomeFocusPane::Rail,
                };
                return HomeUiIntent::None;
            }
            KeyCode::Left if no_mod => {
                self.focus = HomeFocusPane::Rail;
                return HomeUiIntent::None;
            }
            KeyCode::Right if no_mod => {
                self.focus = HomeFocusPane::Canvas;
                return HomeUiIntent::None;
            }
            KeyCode::Char('r') if no_mod => {
                return HomeUiIntent::RequestSnapshot { refresh: true };
            }
            KeyCode::Char('p') if no_mod => {
                return HomeUiIntent::SendCommand(HomeCommandRequest {
                    action: "activate_primary".to_string(),
                    row_id: None,
                    section_id: None,
                    open: None,
                    control_id: None,
                    persist: None,
                });
            }
            KeyCode::Char(ch @ ('1' | '2' | '3' | '4')) if no_mod => {
                let sec = match ch {
                    '1' => "attention",
                    '2' => "running",
                    '3' => "recent",
                    '4' => "details",
                    _ => unreachable!(),
                };
                return HomeUiIntent::SendCommand(HomeCommandRequest {
                    action: "toggle_rail_section".to_string(),
                    row_id: None,
                    section_id: Some(sec.to_string()),
                    open: None,
                    control_id: None,
                    persist: Some(true),
                });
            }
            _ => {}
        }

        match self.focus {
            HomeFocusPane::Rail => self.handle_rail_key(key, no_mod),
            HomeFocusPane::Canvas => self.handle_canvas_key(key, no_mod),
        }
    }

    fn handle_rail_key(&mut self, key: KeyEvent, no_mod: bool) -> HomeUiIntent {
        match key.code {
            KeyCode::Down if no_mod => self.step_rail_selection(1),
            KeyCode::Char('j') if no_mod => self.step_rail_selection(1),
            KeyCode::Up if no_mod => self.step_rail_selection(-1),
            KeyCode::Char('k') if no_mod => self.step_rail_selection(-1),
            KeyCode::PageDown if no_mod => {
                self.rail_follow_selection = false;
                self.rail_scroll = self
                    .rail_scroll
                    .saturating_add(self.rail_viewport_height.max(1) / 2);
                HomeUiIntent::None
            }
            KeyCode::PageUp if no_mod => {
                self.rail_follow_selection = false;
                self.rail_scroll = self
                    .rail_scroll
                    .saturating_sub(self.rail_viewport_height.max(1) / 2);
                HomeUiIntent::None
            }
            KeyCode::Enter if no_mod => {
                if let Some(snap) = &self.snapshot {
                    if !snap.canvas.primary_control_id.is_empty() {
                        return HomeUiIntent::SendCommand(HomeCommandRequest {
                            action: "activate_control".to_string(),
                            row_id: None,
                            section_id: None,
                            open: None,
                            control_id: Some(snap.canvas.primary_control_id.clone()),
                            persist: None,
                        });
                    }
                }
                HomeUiIntent::SendCommand(HomeCommandRequest {
                    action: "activate_primary".to_string(),
                    row_id: None,
                    section_id: None,
                    open: None,
                    control_id: None,
                    persist: None,
                })
            }
            _ => HomeUiIntent::None,
        }
    }

    fn step_rail_selection(&self, delta: isize) -> HomeUiIntent {
        let Some(snap) = &self.snapshot else {
            return HomeUiIntent::None;
        };
        let rows = self.visible_rail_rows();
        if rows.is_empty() {
            return HomeUiIntent::None;
        }
        let current_idx = rows
            .iter()
            .position(|row| row.row_id == snap.selected_row_id);
        let next_idx = match current_idx {
            Some(idx) => {
                if delta >= 0 {
                    idx.saturating_add(delta as usize).min(rows.len() - 1)
                } else {
                    idx.saturating_sub(delta.unsigned_abs())
                }
            }
            None => 0,
        };
        let target_id = &rows[next_idx].row_id;
        if target_id == &snap.selected_row_id {
            return HomeUiIntent::None;
        }
        HomeUiIntent::SendCommand(HomeCommandRequest {
            action: "select_row".to_string(),
            row_id: Some(target_id.clone()),
            section_id: None,
            open: None,
            control_id: None,
            persist: None,
        })
    }

    fn handle_canvas_key(&mut self, key: KeyEvent, no_mod: bool) -> HomeUiIntent {
        let action_count = self
            .snapshot
            .as_ref()
            .map_or(0, |snap| snap.canvas.actions.len());
        match key.code {
            KeyCode::Down if no_mod => {
                if action_count > 0 {
                    self.selected_action_index =
                        (self.selected_action_index + 1).min(action_count - 1);
                    self.canvas_follow_action = true;
                }
                HomeUiIntent::None
            }
            KeyCode::Char('j') if no_mod => {
                if action_count > 0 {
                    self.selected_action_index =
                        (self.selected_action_index + 1).min(action_count - 1);
                    self.canvas_follow_action = true;
                }
                HomeUiIntent::None
            }
            KeyCode::Up if no_mod => {
                self.selected_action_index = self.selected_action_index.saturating_sub(1);
                self.canvas_follow_action = true;
                HomeUiIntent::None
            }
            KeyCode::Char('k') if no_mod => {
                self.selected_action_index = self.selected_action_index.saturating_sub(1);
                self.canvas_follow_action = true;
                HomeUiIntent::None
            }
            KeyCode::PageDown if no_mod => {
                self.canvas_follow_action = false;
                self.canvas_scroll = self
                    .canvas_scroll
                    .saturating_add(self.canvas_viewport_height.max(1) / 2);
                HomeUiIntent::None
            }
            KeyCode::PageUp if no_mod => {
                self.canvas_follow_action = false;
                self.canvas_scroll = self
                    .canvas_scroll
                    .saturating_sub(self.canvas_viewport_height.max(1) / 2);
                HomeUiIntent::None
            }
            KeyCode::Enter if no_mod => {
                if let Some(ctrl) = self
                    .snapshot
                    .as_ref()
                    .and_then(|snap| snap.canvas.actions.get(self.selected_action_index))
                {
                    return HomeUiIntent::SendCommand(HomeCommandRequest {
                        action: "activate_control".to_string(),
                        row_id: None,
                        section_id: None,
                        open: None,
                        control_id: Some(ctrl.control_id.clone()),
                        persist: None,
                    });
                }
                HomeUiIntent::SendCommand(HomeCommandRequest {
                    action: "activate_primary".to_string(),
                    row_id: None,
                    section_id: None,
                    open: None,
                    control_id: None,
                    persist: None,
                })
            }
            _ => HomeUiIntent::None,
        }
    }
}

fn section_is_open(snap: &HomeSnapshotResponse, section_id: &str) -> bool {
    match section_id {
        "attention" => snap.rail_preferences.attention_open,
        "running" => snap.rail_preferences.running_open,
        "recent" => snap.rail_preferences.recent_open,
        "details" => snap.rail_preferences.details_open,
        _ => true,
    }
}

fn section_shortcut_digit(section_id: &str) -> &'static str {
    match section_id {
        "attention" => "1",
        "running" => "2",
        "recent" => "3",
        "details" => "4",
        _ => "?",
    }
}

fn quit_shortcut(contract: &ShellContract) -> &str {
    contract
        .keybindings
        .global
        .iter()
        .find(|b| b.action == "quit")
        .map_or("ctrl+q", |b| b.key.as_str())
}

/// Render the Home destination view using tokens from `contract`.
pub fn render_home_view(
    state: &mut HomeViewState,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
) {
    render_home_view_with_attention(state, None, contract, palette, frame);
}

/// Render the Home destination view with an optional shell-wide attention badge override.
pub fn render_home_view_with_attention(
    state: &mut HomeViewState,
    global_attention: Option<&str>,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
) {
    let area = frame.area();
    let root_bg = Style::default()
        .bg(palette.background)
        .fg(palette.text_primary);
    frame.render_widget(Block::default().style(root_bg), area);

    let show_nav = area.height >= 12;
    let body_area = if show_nav {
        let outer = Layout::vertical([Constraint::Length(1), Constraint::Min(8)]).split(area);
        let local_badge = if state.latest_pending_approvals > 0 {
            Some(format!("{} attn", state.latest_pending_approvals))
        } else {
            None
        };
        let badge = global_attention.or(local_badge.as_deref());
        render_shell_nav_bar("home", badge, contract, palette, frame, outer[0]);
        outer[1]
    } else {
        area
    };

    let chunks = Layout::vertical([
        Constraint::Length(3), // Home header
        Constraint::Min(5),    // Triage rail + focus canvas
        Constraint::Length(1), // Status / notice bar
        Constraint::Length(1), // Footer hints
    ])
    .split(body_area);

    render_header(state, palette, frame, chunks[0]);
    render_main_panes(state, palette, frame, chunks[1]);
    render_status_bar(state, palette, frame, chunks[2]);
    render_shell_footer(HOME_FOOTER_HINTS, contract, palette, frame, chunks[3]);
}

fn render_header(
    state: &HomeViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let header_text = state
        .snapshot
        .as_ref()
        .map(|s| sanitize_display_line(&s.header_line))
        .unwrap_or_else(|| "Home | Connecting to host...".to_string());
    let summary = format!(
        "  Active: {}  ·  Approvals: {}",
        state.latest_active_work_count, state.latest_pending_approvals
    );
    let approval_color = if state.latest_pending_approvals > 0 {
        palette.status_warning_readable
    } else {
        palette.text_muted
    };
    let line = Line::from(vec![
        Span::styled(
            format!(" {header_text}"),
            Style::default()
                .fg(palette.text_primary)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(summary, Style::default().fg(approval_color)),
    ]);
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(palette.border))
        .style(Style::default().bg(palette.panel).fg(palette.text_primary));
    frame.render_widget(Paragraph::new(line).block(block), area);
}

fn render_main_panes(
    state: &mut HomeViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    if area.height == 0 || area.width == 0 {
        return;
    }
    let split = if area.width >= 60 {
        Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(40), Constraint::Percentage(60)])
            .split(area)
    } else {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
            .split(area)
    };
    render_rail(state, palette, frame, split[0]);
    render_canvas(state, palette, frame, split[1]);
}

fn render_rail(
    state: &mut HomeViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let focused = state.focus == HomeFocusPane::Rail;
    let border_color = if focused {
        palette.focus_accent
    } else {
        palette.border
    };
    let block = Block::default()
        .title(" Triage Rail ")
        .borders(Borders::ALL)
        .border_style(Style::default().fg(border_color))
        .style(
            Style::default()
                .bg(palette.surface)
                .fg(palette.text_primary),
        );

    let inner_h = area.height.saturating_sub(2).max(1) as usize;
    state.rail_viewport_height = inner_h;

    let Some(snap) = &state.snapshot else {
        let placeholder = Paragraph::new(Line::from(Span::styled(
            " Connecting to Home service...",
            Style::default().fg(palette.text_muted),
        )))
        .block(block);
        frame.render_widget(placeholder, area);
        return;
    };

    let mut lines: Vec<Line<'_>> = Vec::new();
    let mut selected_line_idx: Option<usize> = None;

    for section in &snap.rail_sections {
        let is_open = section_is_open(snap, &section.section_id);
        let arrow = if is_open { "▾" } else { "▸" };
        let digit = section_shortcut_digit(&section.section_id);
        let sec_title = sanitize_display_line(&section.title);
        let count_color = if section.section_id == "attention" && section.count > 0 {
            palette.status_warning_readable
        } else {
            palette.text_muted
        };
        lines.push(Line::from(vec![
            Span::styled(
                format!("[{digit}] "),
                Style::default()
                    .fg(palette.footer_key)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("{arrow} {sec_title} "),
                Style::default()
                    .fg(palette.text_primary)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("({})", section.count),
                Style::default().fg(count_color),
            ),
        ]));

        if is_open {
            if section.rows.is_empty() {
                lines.push(Line::from(Span::styled(
                    format!("   {}", sanitize_display_line(&section.empty_copy)),
                    Style::default().fg(palette.text_muted),
                )));
            } else {
                for row in &section.rows {
                    let is_selected = row.row_id == snap.selected_row_id;
                    if is_selected {
                        selected_line_idx = Some(lines.len());
                    }
                    let glyph = sanitize_display_line(&row.glyph);
                    let title = sanitize_display_line(&row.title);
                    let source = sanitize_display_line(&row.source);
                    let age = sanitize_display_line(&row.age_label);
                    let status_color = match row.status_category.as_str() {
                        "approval" | "warning" => palette.status_warning_readable,
                        "failed" | "error" => palette.status_error_readable,
                        "running" | "active" => palette.status_ready_readable,
                        _ => palette.text_muted,
                    };
                    let row_style = if is_selected {
                        Style::default()
                            .bg(palette.focus_bg)
                            .fg(palette.focus_fg)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default().fg(palette.text_primary)
                    };
                    let meta_style = if is_selected {
                        row_style
                    } else {
                        Style::default().fg(palette.text_muted)
                    };
                    let glyph_style = if is_selected {
                        row_style
                    } else {
                        Style::default().fg(status_color)
                    };
                    let marker = if is_selected { "▶ " } else { "  " };
                    let mut spans = vec![
                        Span::styled(marker, row_style),
                        Span::styled(format!("{glyph} "), glyph_style),
                        Span::styled(title, row_style),
                    ];
                    if !source.is_empty() || !age.is_empty() {
                        let meta = match (source.is_empty(), age.is_empty()) {
                            (false, false) => format!("  · {source} · {age}"),
                            (false, true) => format!("  · {source}"),
                            (true, false) => format!("  · {age}"),
                            (true, true) => String::new(),
                        };
                        spans.push(Span::styled(meta, meta_style));
                    }
                    lines.push(Line::from(spans));
                }
            }
        }
    }

    // Collapsible System Details section ([4]).
    let details_open = snap.rail_preferences.details_open;
    let details_arrow = if details_open { "▾" } else { "▸" };
    lines.push(Line::from(vec![
        Span::styled(
            "[4] ",
            Style::default()
                .fg(palette.footer_key)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("{details_arrow} System Details "),
            Style::default()
                .fg(palette.text_primary)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("({})", snap.details_lines.len()),
            Style::default().fg(palette.text_muted),
        ),
    ]));
    if details_open {
        for detail in &snap.details_lines {
            lines.push(Line::from(Span::styled(
                format!("   {}", sanitize_display_line(detail)),
                Style::default().fg(palette.text_muted),
            )));
        }
    }

    let max_scroll = lines.len().saturating_sub(inner_h);
    if state.rail_follow_selection {
        if let Some(sel_idx) = selected_line_idx {
            if sel_idx < state.rail_scroll {
                state.rail_scroll = sel_idx;
            } else if sel_idx >= state.rail_scroll + inner_h {
                state.rail_scroll = sel_idx + 1 - inner_h;
            }
        }
        state.rail_follow_selection = false;
    }
    if state.rail_scroll > max_scroll {
        state.rail_scroll = max_scroll;
    }

    let visible: Vec<Line<'_>> = lines
        .into_iter()
        .skip(state.rail_scroll)
        .take(inner_h)
        .collect();
    frame.render_widget(Paragraph::new(visible).block(block), area);
}

fn wrapped_line_rows(line: &Line<'_>, width: usize) -> usize {
    let w = width.max(1);
    let mut text = String::new();
    for span in &line.spans {
        text.push_str(span.content.as_ref());
    }
    if text.is_empty() {
        return 1;
    }
    let mut rows = 1usize;
    let mut col = 0usize;
    for token in text.split_inclusive(char::is_whitespace) {
        let tw = Span::raw(token).width();
        if tw == 0 {
            continue;
        }
        if col > 0 && col + tw > w {
            rows += 1;
            col = 0;
        }
        if tw > w {
            rows += (tw - 1) / w;
            col = ((tw - 1) % w) + 1;
        } else {
            col += tw;
        }
    }
    rows
}

fn wrapped_visual_rows(lines: &[Line<'_>], width: usize) -> usize {
    lines
        .iter()
        .map(|line| wrapped_line_rows(line, width))
        .sum()
}

fn render_canvas(
    state: &mut HomeViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let focused = state.focus == HomeFocusPane::Canvas;
    let border_color = if focused {
        palette.focus_accent
    } else {
        palette.border
    };
    let block = Block::default()
        .title(" Focus Canvas ")
        .borders(Borders::ALL)
        .border_style(Style::default().fg(border_color))
        .style(
            Style::default()
                .bg(palette.surface)
                .fg(palette.text_primary),
        );

    let inner_h = area.height.saturating_sub(2).max(1) as usize;
    state.canvas_viewport_height = inner_h;

    let Some(snap) = &state.snapshot else {
        let placeholder = Paragraph::new(Line::from(Span::styled(
            " Waiting for Home snapshot...",
            Style::default().fg(palette.text_muted),
        )))
        .block(block);
        frame.render_widget(placeholder, area);
        return;
    };

    let inner_w = area.width.saturating_sub(2).max(1);
    let mut selected_action_line_idx: Option<usize> = None;
    let canvas = &snap.canvas;
    let mut lines: Vec<Line<'_>> = Vec::new();
    lines.push(Line::from(Span::styled(
        format!(" {}", sanitize_display_line(&canvas.title)),
        Style::default()
            .fg(palette.text_primary)
            .add_modifier(Modifier::BOLD),
    )));

    for body_line in &canvas.lines {
        lines.push(Line::from(Span::styled(
            format!(" {}", sanitize_display_line(body_line)),
            Style::default().fg(palette.text_muted),
        )));
    }

    if !canvas.actions.is_empty() {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            " Actions:",
            Style::default()
                .fg(palette.text_primary)
                .add_modifier(Modifier::BOLD),
        )));
        for (idx, ctrl) in canvas.actions.iter().enumerate() {
            let is_primary = ctrl.control_id == canvas.primary_control_id;
            let is_selected = idx == state.selected_action_index;
            if is_selected {
                selected_action_line_idx = Some(lines.len());
            }
            let label = sanitize_display_line(&ctrl.label);
            let route = sanitize_display_line(&ctrl.target_route);
            let marker = if is_selected && focused {
                " ▶ "
            } else if is_primary {
                " ★ "
            } else {
                "   "
            };
            let style = if is_selected && focused {
                Style::default()
                    .bg(palette.focus_bg)
                    .fg(palette.focus_fg)
                    .add_modifier(Modifier::BOLD)
            } else if is_primary {
                Style::default()
                    .fg(palette.focus_accent)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(palette.text_primary)
            };
            let mut spans = vec![
                Span::styled(marker, style),
                Span::styled(format!("[{label}]"), style),
            ];
            if !route.is_empty() {
                let route_style = if is_selected && focused {
                    style
                } else {
                    Style::default().fg(palette.text_muted)
                };
                spans.push(Span::styled(format!("  -> {route}"), route_style));
            }
            lines.push(Line::from(spans));
        }
    }

    let next_label = sanitize_display_line(&canvas.next_action.label);
    let next_reason = sanitize_display_line(&canvas.next_action.reason);
    let next_route = sanitize_display_line(&canvas.next_action.target_route);
    if !next_label.is_empty() || !next_reason.is_empty() {
        lines.push(Line::from(""));
        lines.push(Line::from(vec![
            Span::styled(
                " Next [p]: ",
                Style::default()
                    .fg(palette.footer_key)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                next_label,
                Style::default()
                    .fg(palette.focus_accent)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                if next_route.is_empty() {
                    String::new()
                } else {
                    format!("  ({next_route})")
                },
                Style::default().fg(palette.text_muted),
            ),
        ]));
        if !next_reason.is_empty() {
            lines.push(Line::from(Span::styled(
                format!("   {next_reason}"),
                Style::default().fg(palette.text_muted),
            )));
        }
    }

    let wrapped_line_count = wrapped_visual_rows(&lines, inner_w as usize);
    if state.canvas_follow_action {
        if let Some(action_idx) = selected_action_line_idx {
            let visual_row = wrapped_visual_rows(&lines[..action_idx], inner_w as usize);
            if visual_row < state.canvas_scroll {
                state.canvas_scroll = visual_row;
            } else if visual_row >= state.canvas_scroll + inner_h {
                state.canvas_scroll = visual_row + 1 - inner_h;
            }
        }
        state.canvas_follow_action = false;
    }
    let max_scroll = wrapped_line_count.saturating_sub(inner_h);
    if state.canvas_scroll > max_scroll {
        state.canvas_scroll = max_scroll;
    }
    let scroll_u16 = u16::try_from(state.canvas_scroll).unwrap_or(u16::MAX);
    let widget = Paragraph::new(lines)
        .block(block)
        .wrap(Wrap { trim: false })
        .scroll((scroll_u16, 0));
    frame.render_widget(widget, area);
}

fn render_status_bar(
    state: &HomeViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let base = match &state.snapshot {
        Some(snap) => {
            let focus_label = match state.focus {
                HomeFocusPane::Rail => "Rail",
                HomeFocusPane::Canvas => "Canvas",
            };
            format!("rev {} · Focus: {focus_label}", snap.revision)
        }
        None => "Waiting for host".to_string(),
    };
    let mut spans = vec![Span::styled(
        format!(" {base}"),
        Style::default().fg(palette.text_muted),
    )];
    if state.pending_reconcile {
        spans.push(Span::styled(
            "  [updating...]",
            Style::default().fg(palette.value_fg),
        ));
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
