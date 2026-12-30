//! Ratatui ACP destination view (ADR-385 Rule 5 Step 3).
//!
//! Pure UI state + rendering for the Agent Client Protocol (`Ctrl+0`) workbench:
//! owns only transient client-side state (active focus pane, inspector action
//! cursor, detail scroll offset, pending Console follow intent, and expiring
//! status notice). All runtime/session truth and subprocess lifecycle control
//! stay in Python's `ACPViewService` (ADR-250 / ADR-385 Rule 1).

use std::time::Instant;

use ratatui::{
    crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers},
    layout::{Constraint, Direction, Layout, Rect},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph, Wrap},
    Frame,
};

use crate::acp_protocol::{
    AcpChangedEvent, AcpCommandRequest, AcpCommandResponse, AcpConsoleFollowIntentPayload,
    AcpSnapshotResponse,
};
use crate::chrome::{render_shell_footer, render_shell_nav_bar, resolve_destination_shortcut};
use crate::contract::{ResolvedPalette, ShellContract};
use crate::logs_view::{matches_binding_key, sanitize_display_line, TransientNotice};

/// Honest ADR-299 footer hints advertising only implemented ACP actions.
/// Compact so all hints + `ctrl+q quit` fit cleanly inside 80 columns.
pub const ACP_FOOTER_HINTS: &[(&str, &str)] = &[
    ("Tab", "pane"),
    ("j/k", "move"),
    ("Enter", "run"),
    ("l", "start"),
    ("s", "stop"),
    ("f", "follow"),
    ("r", "sync"),
];

/// Which pane currently owns keyboard focus inside the ACP destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcpFocusPane {
    SessionList,
    Detail,
    Inspector,
}

/// Currently rendered pane topology, used so Tab/BackTab only cycle visible panes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcpLayoutMode {
    ThreePane,
    DetailAndInspector,
    InspectorOnly,
}

impl AcpLayoutMode {
    pub fn panes(self) -> &'static [AcpFocusPane] {
        match self {
            Self::ThreePane => &[
                AcpFocusPane::SessionList,
                AcpFocusPane::Detail,
                AcpFocusPane::Inspector,
            ],
            Self::DetailAndInspector => &[AcpFocusPane::Detail, AcpFocusPane::Inspector],
            Self::InspectorOnly => &[AcpFocusPane::Inspector],
        }
    }

    pub fn contains(self, pane: AcpFocusPane) -> bool {
        self.panes().contains(&pane)
    }

    pub fn next_pane(self, current: AcpFocusPane) -> AcpFocusPane {
        let panes = self.panes();
        let idx = panes
            .iter()
            .position(|&p| p == current)
            .unwrap_or(panes.len().saturating_sub(1));
        panes[(idx + 1) % panes.len()]
    }

    pub fn prev_pane(self, current: AcpFocusPane) -> AcpFocusPane {
        let panes = self.panes();
        let idx = panes
            .iter()
            .position(|&p| p == current)
            .unwrap_or(panes.len().saturating_sub(1));
        panes[(idx + panes.len() - 1) % panes.len()]
    }
}

impl AcpFocusPane {
    pub fn next(self) -> Self {
        AcpLayoutMode::ThreePane.next_pane(self)
    }

    pub fn prev(self) -> Self {
        AcpLayoutMode::ThreePane.prev_pane(self)
    }
}

/// Interactive inspector action entry rendered in the Compatibility / Actions pane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AcpActionItem {
    pub action: &'static str,
    pub label: String,
    pub enabled: bool,
}

/// Action the ACP view asks the router / transport layer to execute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AcpUiIntent {
    None,
    RequestSnapshot { refresh: bool },
    SendCommand(AcpCommandRequest),
    SwitchDestination(String),
    Quit,
}

/// Client-side transient state for the Ratatui ACP view.
#[derive(Debug, Clone)]
pub struct AcpViewState {
    pub snapshot: Option<AcpSnapshotResponse>,
    pub focus: AcpFocusPane,
    pub layout_mode: AcpLayoutMode,
    pub selected_action_index: usize,
    pub detail_scroll: usize,
    pub detail_viewport_height: usize,
    pub latest_known_revision: u64,
    pub latest_process_status: String,
    pub pending_reconcile: bool,
    /// When `true`, the next reconcile snapshot must send `refresh: true` so the
    /// host re-reads live runtime/process state (e.g. after handoff return).
    pub needs_host_refresh: bool,
    pub notice: Option<TransientNotice>,
    pub pending_follow_intent: Option<AcpConsoleFollowIntentPayload>,
}

impl Default for AcpViewState {
    fn default() -> Self {
        Self {
            snapshot: None,
            focus: AcpFocusPane::Inspector,
            layout_mode: AcpLayoutMode::ThreePane,
            selected_action_index: 0,
            detail_scroll: 0,
            detail_viewport_height: 16,
            latest_known_revision: 0,
            latest_process_status: "not_configured".to_string(),
            pending_reconcile: false,
            needs_host_refresh: false,
            notice: None,
            pending_follow_intent: None,
        }
    }
}

impl AcpViewState {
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

    pub fn take_pending_follow_intent(&mut self) -> Option<AcpConsoleFollowIntentPayload> {
        self.pending_follow_intent.take()
    }

    /// Return inspector actions matching Textual `ACPScreen`'s exact button hierarchy.
    pub fn available_actions(&self) -> Vec<AcpActionItem> {
        let Some(snap) = &self.snapshot else {
            return Vec::new();
        };
        let mut items = Vec::with_capacity(4);
        items.push(AcpActionItem {
            action: "follow_in_console",
            label: sanitize_display_line(&snap.follow_label),
            enabled: snap.has_session_payload,
        });
        if snap.process_status != "running" {
            items.push(AcpActionItem {
                action: "launch",
                label: "Launch ACP Agent".to_string(),
                enabled: snap.launch_available,
            });
            items.push(AcpActionItem {
                action: "restart",
                label: "Restart Runtime".to_string(),
                enabled: snap.launch_available,
            });
        }
        items.push(AcpActionItem {
            action: "stop",
            label: "Stop Runtime".to_string(),
            enabled: snap.stop_available,
        });
        items
    }

    /// Apply a host `acp.snapshot.response` with revision-monotonic protection.
    pub fn apply_snapshot(&mut self, snapshot: AcpSnapshotResponse) {
        self.apply_snapshot_with_refresh(snapshot, false);
    }

    /// Apply a host `acp.snapshot.response`, clearing `needs_host_refresh` when
    /// `was_refresh` is `true` and the snapshot is at or above `latest_known_revision`.
    pub fn apply_snapshot_with_refresh(
        &mut self,
        snapshot: AcpSnapshotResponse,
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
            self.latest_process_status = snapshot.process_status.clone();
            if was_refresh {
                self.needs_host_refresh = false;
            }
            if !self.needs_host_refresh {
                self.pending_reconcile = false;
            }
        }
        let prev_status = self
            .snapshot
            .as_ref()
            .map(|s| s.process_status.clone())
            .unwrap_or_default();
        self.snapshot = Some(snapshot);

        let actions = self.available_actions();
        if actions.is_empty() {
            self.selected_action_index = 0;
        } else if self.selected_action_index >= actions.len()
            || self
                .snapshot
                .as_ref()
                .is_some_and(|s| s.process_status != prev_status)
        {
            self.selected_action_index = actions.iter().position(|a| a.enabled).unwrap_or(0);
        }
    }

    /// Record a coalesced `acp.changed` push event. Returns `true` if visible state
    /// or reconcile flags changed.
    pub fn note_changed_event(&mut self, event: &AcpChangedEvent) -> bool {
        if event.revision < self.latest_known_revision {
            return false;
        }
        let status_changed = self.latest_process_status != event.process_status;
        self.latest_process_status = event.process_status.clone();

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
        status_changed
    }

    /// Apply an `acp.command.response`, updating snapshot/notice and returning any
    /// accepted Console follow intent (also staged in `pending_follow_intent`).
    pub fn apply_command_response(
        &mut self,
        response: AcpCommandResponse,
    ) -> Option<AcpConsoleFollowIntentPayload> {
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
                    "ACP '{}' failed: {fallback}",
                    sanitize_display_line(&response.action)
                )
            } else {
                clean_msg
            };
            self.notice = Some(TransientNotice::error(text));
            return None;
        }

        if let Some(intent) = response.follow_intent {
            self.pending_follow_intent = Some(intent.clone());
            if !clean_msg.is_empty() {
                self.notice = Some(TransientNotice::info(clean_msg));
            }
            return Some(intent);
        }

        if !clean_msg.is_empty() {
            self.notice = Some(if response.severity == "information" {
                TransientNotice::info(clean_msg)
            } else {
                TransientNotice::error(clean_msg)
            });
        }
        None
    }

    /// Translate one keyboard event into an `AcpUiIntent`.
    pub fn handle_key_event(&mut self, key: KeyEvent, contract: &ShellContract) -> AcpUiIntent {
        if key.kind == KeyEventKind::Release {
            return AcpUiIntent::None;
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
            return AcpUiIntent::Quit;
        }

        // 2. Destination switching via ShellContract shortcuts.
        if let Some(dest_id) = resolve_destination_shortcut(key, contract) {
            if dest_id != "acp" {
                return AcpUiIntent::SwitchDestination(dest_id.to_string());
            }
            return AcpUiIntent::None;
        }

        // 3. Pane cycling (Tab / BackTab, ignoring Ctrl/Alt-modified chords).
        let plain_tab_mods = !key.modifiers.contains(KeyModifiers::CONTROL)
            && !key.modifiers.contains(KeyModifiers::ALT);
        if key.code == KeyCode::Tab && plain_tab_mods {
            self.focus = self.layout_mode.next_pane(self.focus);
            return AcpUiIntent::None;
        }
        if key.code == KeyCode::BackTab && plain_tab_mods {
            self.focus = self.layout_mode.prev_pane(self.focus);
            return AcpUiIntent::None;
        }

        // 4. Single-letter htop-style ACP bindings (ADR-299).
        if key.modifiers == KeyModifiers::NONE || key.modifiers == KeyModifiers::SHIFT {
            match key.code {
                KeyCode::Char('r') => {
                    return AcpUiIntent::RequestSnapshot { refresh: true };
                }
                KeyCode::Char('l') => {
                    let action = if self
                        .snapshot
                        .as_ref()
                        .is_some_and(|s| s.process_status == "failed")
                    {
                        "restart"
                    } else {
                        "launch"
                    };
                    return AcpUiIntent::SendCommand(AcpCommandRequest {
                        action: action.to_string(),
                        title: None,
                    });
                }
                KeyCode::Char('s') => {
                    return AcpUiIntent::SendCommand(AcpCommandRequest {
                        action: "stop".to_string(),
                        title: None,
                    });
                }
                KeyCode::Char('f') => {
                    return AcpUiIntent::SendCommand(AcpCommandRequest {
                        action: "follow_in_console".to_string(),
                        title: None,
                    });
                }
                KeyCode::Char('j') | KeyCode::Down => {
                    self.move_down();
                    return AcpUiIntent::None;
                }
                KeyCode::Char('k') | KeyCode::Up => {
                    self.move_up();
                    return AcpUiIntent::None;
                }
                KeyCode::PageDown => {
                    let step = self.detail_viewport_height.saturating_sub(2).max(1);
                    self.detail_scroll = self.detail_scroll.saturating_add(step);
                    return AcpUiIntent::None;
                }
                KeyCode::PageUp => {
                    let step = self.detail_viewport_height.saturating_sub(2).max(1);
                    self.detail_scroll = self.detail_scroll.saturating_sub(step);
                    return AcpUiIntent::None;
                }
                KeyCode::Enter => {
                    if self.focus == AcpFocusPane::Inspector {
                        return self.activate_selected_action();
                    }
                    return AcpUiIntent::None;
                }
                _ => {}
            }
        }

        AcpUiIntent::None
    }

    fn move_down(&mut self) {
        match self.focus {
            AcpFocusPane::Inspector => {
                let count = self.available_actions().len();
                if count > 0 {
                    self.selected_action_index = (self.selected_action_index + 1) % count;
                }
            }
            AcpFocusPane::Detail => {
                self.detail_scroll = self.detail_scroll.saturating_add(1);
            }
            AcpFocusPane::SessionList => {}
        }
    }

    fn move_up(&mut self) {
        match self.focus {
            AcpFocusPane::Inspector => {
                let count = self.available_actions().len();
                if count > 0 {
                    self.selected_action_index = (self.selected_action_index + count - 1) % count;
                }
            }
            AcpFocusPane::Detail => {
                self.detail_scroll = self.detail_scroll.saturating_sub(1);
            }
            AcpFocusPane::SessionList => {}
        }
    }

    fn activate_selected_action(&mut self) -> AcpUiIntent {
        let actions = self.available_actions();
        let Some(selected) = actions.get(self.selected_action_index) else {
            return AcpUiIntent::None;
        };
        if !selected.enabled {
            let reason = self.disabled_action_reason(selected.action);
            self.notice = Some(TransientNotice::info(reason));
            return AcpUiIntent::None;
        }
        AcpUiIntent::SendCommand(AcpCommandRequest {
            action: selected.action.to_string(),
            title: None,
        })
    }

    fn disabled_action_reason(&self, action: &str) -> String {
        let Some(snap) = &self.snapshot else {
            return "ACP snapshot not loaded yet.".to_string();
        };
        let raw = match action {
            "follow_in_console" => snap.follow_disabled_reason.as_str(),
            "launch" | "restart" => snap.launch_reason.as_str(),
            "stop" => "No running ACP runtime to stop.",
            _ => "Selected ACP action is currently disabled.",
        };
        let clean = sanitize_display_line(raw);
        if clean.is_empty() {
            match action {
                "follow_in_console" => "No ACP session payload available to follow.".to_string(),
                "launch" | "restart" => "ACP runtime is not available to launch.".to_string(),
                "stop" => "No running ACP runtime to stop.".to_string(),
                _ => "Selected ACP action is currently disabled.".to_string(),
            }
        } else {
            clean
        }
    }
}

/// Render the ACP destination standalone (without cross-destination badge override).
pub fn render_acp_view(
    state: &mut AcpViewState,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
) {
    render_acp_view_with_attention(state, None, contract, palette, frame);
}

/// Render the ACP destination with an optional unified shell attention badge.
pub fn render_acp_view_with_attention(
    state: &mut AcpViewState,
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
            Constraint::Length(1), // ACP destination header
            Constraint::Min(3),    // workbench panes
            Constraint::Length(1), // notice / footer
        ])
        .split(area);

    render_shell_nav_bar("acp", attention_badge, contract, palette, frame, outer[0]);
    render_acp_header(state, palette, frame, outer[1]);
    render_acp_workbench(state, palette, frame, outer[2]);

    if let Some(notice) = &state.notice {
        let style = if notice.is_error {
            Style::default()
                .fg(palette.status_error_readable)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(palette.focus_accent)
        };
        let line = Line::from(Span::styled(sanitize_display_line(&notice.text), style));
        frame.render_widget(Paragraph::new(line), outer[3]);
    } else {
        render_shell_footer(ACP_FOOTER_HINTS, contract, palette, frame, outer[3]);
    }
}

fn render_acp_header(
    state: &AcpViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let title_state = state
        .snapshot
        .as_ref()
        .map_or("Connecting...", |s| s.title_state.as_str());
    let header_text = format!(
        "ACP | Agent protocol sessions and runtimes | {} | Local/Remote",
        sanitize_display_line(title_state)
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

fn pane_border_style(focused: bool, palette: &ResolvedPalette) -> Style {
    if focused {
        Style::default()
            .fg(palette.focus_accent)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(palette.border)
    }
}

fn render_acp_workbench(
    state: &mut AcpViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let Some(snap) = state.snapshot.clone() else {
        let loading = Paragraph::new(Line::from(Span::styled(
            "Connecting to ACP host service...",
            Style::default().fg(palette.text_muted),
        )))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title("ACP")
                .border_style(Style::default().fg(palette.border)),
        );
        frame.render_widget(loading, area);
        return;
    };

    if area.width >= 80 {
        state.layout_mode = AcpLayoutMode::ThreePane;
        let panes = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([
                Constraint::Percentage(30),
                Constraint::Percentage(38),
                Constraint::Percentage(32),
            ])
            .split(area);
        render_list_pane(state, &snap, palette, frame, panes[0]);
        render_detail_pane(state, &snap, palette, frame, panes[1]);
        render_inspector_pane(state, &snap, palette, frame, panes[2]);
    } else if area.height >= 12 {
        state.layout_mode = AcpLayoutMode::DetailAndInspector;
        if !state.layout_mode.contains(state.focus) {
            state.focus = AcpFocusPane::Inspector;
        }
        // Narrow terminal graceful fallback: vertical stack of Detail + Inspector.
        let panes = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
            .split(area);
        render_detail_pane(state, &snap, palette, frame, panes[0]);
        render_inspector_pane(state, &snap, palette, frame, panes[1]);
    } else {
        state.layout_mode = AcpLayoutMode::InspectorOnly;
        if !state.layout_mode.contains(state.focus) {
            state.focus = AcpFocusPane::Inspector;
        }
        render_inspector_pane(state, &snap, palette, frame, area);
    }
}

fn render_list_pane(
    state: &AcpViewState,
    snap: &AcpSnapshotResponse,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let row_line = format!(
        "> {} {}",
        sanitize_display_line(&snap.list_row_label),
        sanitize_display_line(&snap.list_row_badges)
    );
    let lines = vec![
        Line::from(Span::styled(
            row_line,
            Style::default()
                .fg(palette.focus_accent)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(
            format!(
                "  Runtime: {}",
                sanitize_display_line(&snap.runtime_display_name)
            ),
            Style::default().fg(palette.text_primary),
        )),
        Line::from(Span::styled(
            sanitize_display_line(&snap.session_line),
            Style::default().fg(palette.value_fg),
        )),
        Line::from(Span::styled(
            sanitize_display_line(&snap.runtime_line),
            Style::default().fg(palette.value_fg),
        )),
        Line::from(Span::styled(
            "  Diffs: not supported by current runtime payload",
            Style::default().fg(palette.text_muted),
        )),
        Line::from(Span::styled(
            "  Terminal: no terminal stream attached",
            Style::default().fg(palette.text_muted),
        )),
    ];

    let block = Block::default()
        .borders(Borders::ALL)
        .title("Agents / Sessions")
        .border_style(pane_border_style(
            state.focus == AcpFocusPane::SessionList,
            palette,
        ));
    frame.render_widget(
        Paragraph::new(lines)
            .block(block)
            .wrap(Wrap { trim: false }),
        area,
    );
}

fn render_detail_pane(
    state: &mut AcpViewState,
    snap: &AcpSnapshotResponse,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let inner_height = usize::from(area.height.saturating_sub(2)).max(1);
    state.detail_viewport_height = inner_height;

    let mut lines: Vec<Line<'_>> = Vec::new();
    if snap.runtime_configured {
        lines.push(Line::from(Span::styled(
            sanitize_display_line(&snap.state_summary),
            Style::default()
                .fg(palette.focus_accent)
                .add_modifier(Modifier::BOLD),
        )));
        lines.push(Line::from(Span::styled(
            "Runtime configured",
            Style::default().fg(palette.status_ready_readable),
        )));
        lines.push(Line::from(Span::styled(
            format!(
                "Runtime: {}",
                sanitize_display_line(&snap.runtime_display_name)
            ),
            Style::default().fg(palette.text_primary),
        )));
        lines.push(Line::from(Span::styled(
            format!(
                "Session: {}",
                sanitize_display_line(&snap.session_display_name)
            ),
            Style::default().fg(palette.text_primary),
        )));
        if snap.has_session_payload {
            lines.push(Line::from(Span::styled(
                format!(
                    "Session ready: {}",
                    sanitize_display_line(&snap.session_display_name)
                ),
                Style::default().fg(palette.status_ready_readable),
            )));
            lines.push(Line::from(Span::styled(
                "Console follow ready: session payload available",
                Style::default().fg(palette.value_fg),
            )));
            if let Some(pid) = snap.process_id {
                lines.push(Line::from(Span::styled(
                    format!("Process: pid {pid}"),
                    Style::default().fg(palette.value_fg),
                )));
            }
            if let Some(started_at) = &snap.started_at {
                lines.push(Line::from(Span::styled(
                    format!("Started: {}", sanitize_display_line(started_at)),
                    Style::default().fg(palette.value_fg),
                )));
            }
            lines.push(Line::from(Span::styled(
                format!("Handoff ID: {}", sanitize_display_line(&snap.session_id)),
                Style::default().fg(palette.text_muted),
            )));
        } else {
            lines.push(Line::from(Span::styled(
                "No ACP session payload: Start or resume an ACP session in ACP before following it in Console.",
                Style::default().fg(palette.status_warning_readable),
            )));
        }
    } else {
        lines.push(Line::from(Span::styled(
            "Runtime not configured: no ACP-compatible runtime is configured.",
            Style::default()
                .fg(palette.status_warning_readable)
                .add_modifier(Modifier::BOLD),
        )));
        lines.push(Line::from(Span::styled(
            "Configure ACP runtime setup in ACP before launch.",
            Style::default().fg(palette.text_primary),
        )));
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "Setup steps:",
            Style::default()
                .fg(palette.focus_accent)
                .add_modifier(Modifier::BOLD),
        )));
        lines.push(Line::from(Span::styled(
            "1. Add an ACP-compatible runtime.",
            Style::default().fg(palette.value_fg),
        )));
        lines.push(Line::from(Span::styled(
            "2. Start or resume an ACP session.",
            Style::default().fg(palette.value_fg),
        )));
        lines.push(Line::from(Span::styled(
            "3. Follow live work in Console.",
            Style::default().fg(palette.value_fg),
        )));
    }

    let inner_width = usize::from(area.width.saturating_sub(2)).max(1);
    let title = sanitize_display_line(&snap.session_detail_title);
    let block = Block::default()
        .borders(Borders::ALL)
        .title(title)
        .border_style(pane_border_style(
            state.focus == AcpFocusPane::Detail,
            palette,
        ));
    let visual_lines = wrapped_visual_line_count(&lines, inner_width);
    let max_scroll = visual_lines.saturating_sub(inner_height);
    if state.detail_scroll > max_scroll {
        state.detail_scroll = max_scroll;
    }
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

fn render_inspector_pane(
    state: &AcpViewState,
    snap: &AcpSnapshotResponse,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let status_color = match snap.process_status.as_str() {
        "running" => palette.status_ready_readable,
        "configured" | "starting" => palette.focus_accent,
        "failed" => palette.status_error_readable,
        _ => palette.status_warning_readable,
    };

    // Place interactive Actions above Compatibility so primary controls remain
    // visible on compact/narrow terminals (e.g. 60x20 and 80x24) without clipping.
    let mut lines: Vec<Line<'_>> = vec![Line::from(Span::styled(
        "Actions",
        Style::default()
            .fg(palette.focus_accent)
            .add_modifier(Modifier::BOLD),
    ))];

    let actions = state.available_actions();
    let inspector_focused = state.focus == AcpFocusPane::Inspector;
    for (idx, item) in actions.iter().enumerate() {
        let selected = idx == state.selected_action_index;
        let marker = if selected && inspector_focused {
            ">"
        } else if selected {
            "*"
        } else {
            " "
        };
        let state_tag = if item.enabled { "" } else { " [disabled]" };
        let style = if selected && inspector_focused {
            Style::default()
                .fg(if item.enabled {
                    palette.focus_accent
                } else {
                    palette.text_muted
                })
                .bg(palette.surface_raised)
                .add_modifier(Modifier::BOLD)
        } else if item.enabled {
            Style::default().fg(palette.text_primary)
        } else {
            Style::default().fg(palette.text_muted)
        };
        lines.push(Line::from(Span::styled(
            format!("{marker} [{}]{state_tag}", item.label),
            style,
        )));
    }

    let follow_reason = sanitize_display_line(&snap.follow_disabled_reason);
    if !follow_reason.is_empty() {
        lines.push(Line::from(Span::styled(
            follow_reason,
            Style::default().fg(palette.text_muted),
        )));
    }
    let launch_note = if snap.process_status == "running" {
        "Launch/restart hidden: runtime is already running.".to_string()
    } else {
        sanitize_display_line(&snap.launch_reason)
    };
    if !launch_note.is_empty() {
        lines.push(Line::from(Span::styled(
            launch_note,
            Style::default().fg(palette.text_muted),
        )));
    }

    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "Compatibility",
        Style::default()
            .fg(palette.focus_accent)
            .add_modifier(Modifier::BOLD),
    )));
    lines.push(Line::from(Span::styled(
        format!(
            "ACP version: {}",
            sanitize_display_line(&snap.runtime_version)
        ),
        Style::default().fg(palette.text_primary),
    )));
    lines.push(Line::from(Span::styled(
        "Runtime owner: ACP",
        Style::default().fg(palette.value_fg),
    )));
    lines.push(Line::from(Span::styled(
        format!(
            "Runtime state: {}",
            sanitize_display_line(&snap.process_status)
        ),
        Style::default().fg(status_color),
    )));
    lines.push(Line::from(Span::styled(
        format!(
            "Runtime recovery: {}",
            sanitize_display_line(&snap.process_recovery)
        ),
        Style::default().fg(palette.text_muted),
    )));

    let block = Block::default()
        .borders(Borders::ALL)
        .title("Compatibility / Actions")
        .border_style(pane_border_style(inspector_focused, palette));
    frame.render_widget(
        Paragraph::new(lines)
            .block(block)
            .wrap(Wrap { trim: false }),
        area,
    );
}
