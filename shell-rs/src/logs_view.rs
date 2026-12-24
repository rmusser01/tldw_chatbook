//! Ratatui Logs destination view (ADR-385 Rule 5 Step 3).
//!
//! Pure UI state + rendering: owns only transient client-side state (focus,
//! scroll position, follow-tail, error-jump cursor, filter input draft, and
//! transient notice banner) per ADR-385 Rule 4 ("Where state lives"). All
//! colors, destination metadata, level chips, and key bindings come from the
//! generated `ShellContract` (Rule 7).

use ratatui::{
    crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers},
    layout::{Constraint, Layout, Rect},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph},
    Frame,
};

use crate::contract::{ResolvedPalette, ShellContract};
use crate::protocol::{
    LogsChangedEvent, LogsCommandRequest, LogsCommandResponse, LogsSnapshotResponse,
    MAX_LOGS_FILTER_TEXT_CHARS,
};

/// Action the Logs view asks the event loop / transport layer to execute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LogsUiIntent {
    None,
    SendCommand(LogsCommandRequest),
    RequestSnapshot { reseed: bool },
    Quit,
}

/// Transient notice displayed in the status bar after copy or host feedback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransientNotice {
    pub text: String,
    pub is_error: bool,
}

/// Client-side state for the ratatui Logs view.
#[derive(Debug, Clone)]
pub struct LogsViewState {
    pub snapshot: Option<LogsSnapshotResponse>,
    pub filter_focused: bool,
    pub filter_draft: String,
    pub scroll_offset: usize,
    pub follow_tail: bool,
    pub selected_error_pos: Option<usize>,
    pub latest_known_revision: u64,
    pub pending_reconcile: bool,
    pub notice: Option<TransientNotice>,
    pub last_copied_text: Option<String>,
}

impl Default for LogsViewState {
    fn default() -> Self {
        Self {
            snapshot: None,
            filter_focused: false,
            filter_draft: String::new(),
            scroll_offset: 0,
            follow_tail: true,
            selected_error_pos: None,
            latest_known_revision: 0,
            pending_reconcile: false,
            notice: None,
            last_copied_text: None,
        }
    }
}

impl LogsViewState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Apply a fresh authoritative snapshot from the host.
    pub fn apply_snapshot(&mut self, snapshot: LogsSnapshotResponse) {
        if !self.filter_focused {
            self.filter_draft = snapshot.filter_text.clone();
        }
        self.latest_known_revision = self.latest_known_revision.max(snapshot.revision);
        self.pending_reconcile = self.latest_known_revision > snapshot.revision;

        if snapshot.error_row_indices.is_empty() {
            self.selected_error_pos = None;
        } else if let Some(pos) = self.selected_error_pos {
            if pos >= snapshot.error_row_indices.len() {
                self.selected_error_pos = Some(snapshot.error_row_indices.len() - 1);
            }
        }

        let total_rows = snapshot.rendered.len();
        if self.follow_tail {
            self.scroll_offset = total_rows.saturating_sub(1);
        } else if total_rows == 0 {
            self.scroll_offset = 0;
        } else if self.scroll_offset >= total_rows {
            self.scroll_offset = total_rows - 1;
        }

        self.snapshot = Some(snapshot);
    }

    /// Apply a command reply from the host (updating snapshot, copy notice, or refusal).
    pub fn apply_command_response(&mut self, response: LogsCommandResponse) {
        self.latest_known_revision = self.latest_known_revision.max(response.revision);
        if let Some(snapshot) = response.snapshot {
            self.apply_snapshot(snapshot);
        }
        if let Some(copy) = response.copy {
            if copy.ok {
                self.last_copied_text = Some(copy.text);
            }
            self.notice = Some(TransientNotice {
                text: copy.notice,
                is_error: !copy.ok,
            });
        } else if !response.accepted {
            let reason = response
                .reason
                .unwrap_or_else(|| format!("{} refused by host", response.action));
            self.notice = Some(TransientNotice {
                text: reason,
                is_error: true,
            });
        } else if response.action == "report_bug" {
            self.notice = Some(TransientNotice {
                text: "Bug report dialog requested".to_string(),
                is_error: false,
            });
        }
    }

    /// Record a content-free `logs.changed` push event from the host.
    ///
    /// Returns `true` when the client should fetch a reconciling snapshot.
    pub fn note_changed_event(&mut self, event: &LogsChangedEvent) -> bool {
        let current_rev = self.snapshot.as_ref().map_or(0, |s| s.revision);
        if event.revision > self.latest_known_revision {
            self.latest_known_revision = event.revision;
        }
        if event.revision > current_rev {
            self.pending_reconcile = true;
            true
        } else {
            false
        }
    }

    /// Jump to the next (`forward=true`) or previous (`forward=false`) error row.
    pub fn jump_error(&mut self, forward: bool) {
        let Some(snap) = &self.snapshot else {
            return;
        };
        let errors = &snap.error_row_indices;
        if errors.is_empty() {
            self.selected_error_pos = None;
            self.notice = Some(TransientNotice {
                text: "No error lines in current view".to_string(),
                is_error: false,
            });
            return;
        }
        let next_pos = match self.selected_error_pos {
            None => {
                if forward {
                    0
                } else {
                    errors.len() - 1
                }
            }
            Some(pos) => {
                if forward {
                    (pos + 1) % errors.len()
                } else {
                    (pos + errors.len() - 1) % errors.len()
                }
            }
        };
        self.selected_error_pos = Some(next_pos);
        self.follow_tail = false;
        self.scroll_offset = errors[next_pos];
        self.notice = Some(TransientNotice {
            text: format!("Error {} of {}", next_pos + 1, errors.len()),
            is_error: false,
        });
    }

    /// Scroll vertically by `delta` rows (negative scrolls up, positive scrolls down).
    pub fn scroll_by(&mut self, delta: isize) {
        let total = self.snapshot.as_ref().map_or(0, |s| s.rendered.len());
        if total == 0 {
            self.scroll_offset = 0;
            return;
        }
        let max_idx = total - 1;
        let next = if delta < 0 {
            self.scroll_offset.saturating_sub(delta.unsigned_abs())
        } else {
            self.scroll_offset
                .saturating_add(delta as usize)
                .min(max_idx)
        };
        self.scroll_offset = next;
        self.follow_tail = next == max_idx;
    }

    /// Handle one keyboard event using bindings from `ShellContract`.
    pub fn handle_key_event(&mut self, key: KeyEvent, contract: &ShellContract) -> LogsUiIntent {
        if key.kind == KeyEventKind::Release {
            return LogsUiIntent::None;
        }

        // Global quit shortcut (from shell_contract.keybindings.global, e.g. ctrl+q).
        if matches_binding_key(&key, quit_shortcut(contract)) {
            return LogsUiIntent::Quit;
        }

        // Filter editing mode consumes printable text first (matching LogsWindow.BINDINGS note).
        if self.filter_focused {
            return self.handle_filter_key(key);
        }

        // Match generated LogsWindow.BINDINGS actions from shell_contract.json.
        for binding in &contract.keybindings.logs.bindings {
            if matches_binding_key(&key, &binding.key) {
                return self.dispatch_logs_action(&binding.action);
            }
        }

        // Secondary client navigation & convenience keys.
        match (key.code, key.modifiers) {
            (KeyCode::Char('q'), KeyModifiers::NONE) => LogsUiIntent::Quit,
            (KeyCode::Char('Y'), KeyModifiers::SHIFT | KeyModifiers::NONE) => {
                LogsUiIntent::SendCommand(LogsCommandRequest::simple("copy_all"))
            }
            (KeyCode::Char('b'), KeyModifiers::NONE) => {
                LogsUiIntent::SendCommand(LogsCommandRequest::simple("report_bug"))
            }
            (KeyCode::Char('r'), KeyModifiers::NONE) => {
                LogsUiIntent::RequestSnapshot { reseed: false }
            }
            (KeyCode::Up | KeyCode::Char('k'), KeyModifiers::NONE) => {
                self.scroll_by(-1);
                LogsUiIntent::None
            }
            (KeyCode::Down | KeyCode::Char('j'), KeyModifiers::NONE) => {
                self.scroll_by(1);
                LogsUiIntent::None
            }
            (KeyCode::PageUp, _) => {
                self.scroll_by(-10);
                LogsUiIntent::None
            }
            (KeyCode::PageDown, _) => {
                self.scroll_by(10);
                LogsUiIntent::None
            }
            (KeyCode::Home | KeyCode::Char('g'), KeyModifiers::NONE) => {
                self.follow_tail = false;
                self.scroll_offset = 0;
                LogsUiIntent::None
            }
            (KeyCode::End | KeyCode::Char('G'), _) => {
                let total = self.snapshot.as_ref().map_or(0, |s| s.rendered.len());
                self.follow_tail = true;
                self.scroll_offset = total.saturating_sub(1);
                LogsUiIntent::None
            }
            _ => LogsUiIntent::None,
        }
    }

    fn handle_filter_key(&mut self, key: KeyEvent) -> LogsUiIntent {
        match key.code {
            KeyCode::Esc | KeyCode::Enter => {
                self.filter_focused = false;
                LogsUiIntent::SendCommand(LogsCommandRequest::simple("flush_filter"))
            }
            KeyCode::Backspace => {
                if self.filter_draft.pop().is_some() {
                    LogsUiIntent::SendCommand(LogsCommandRequest::set_filter(
                        self.filter_draft.clone(),
                        Some(false),
                    ))
                } else {
                    LogsUiIntent::None
                }
            }
            KeyCode::Char(ch) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                if ch == '\0' {
                    return LogsUiIntent::None;
                }
                if self.filter_draft.chars().count() >= MAX_LOGS_FILTER_TEXT_CHARS {
                    self.notice = Some(TransientNotice {
                        text: format!("Filter capped at {MAX_LOGS_FILTER_TEXT_CHARS} characters"),
                        is_error: true,
                    });
                    return LogsUiIntent::None;
                }
                self.filter_draft.push(ch);
                LogsUiIntent::SendCommand(LogsCommandRequest::set_filter(
                    self.filter_draft.clone(),
                    Some(false),
                ))
            }
            _ => LogsUiIntent::None,
        }
    }

    fn dispatch_logs_action(&mut self, action: &str) -> LogsUiIntent {
        match action {
            "focus_filter" => {
                self.filter_focused = true;
                LogsUiIntent::None
            }
            "toggle_pause" => LogsUiIntent::SendCommand(LogsCommandRequest::simple("toggle_pause")),
            "next_error" => {
                self.jump_error(true);
                LogsUiIntent::None
            }
            "prev_error" => {
                self.jump_error(false);
                LogsUiIntent::None
            }
            "copy_visible" => LogsUiIntent::SendCommand(LogsCommandRequest::simple("copy_visible")),
            other => {
                if let Some(chip) = parse_level_action(other) {
                    LogsUiIntent::SendCommand(LogsCommandRequest::set_level(chip, None))
                } else {
                    LogsUiIntent::None
                }
            }
        }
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

fn parse_level_action(action: &str) -> Option<&str> {
    let inner = action.strip_prefix("level('")?.strip_suffix("')")?;
    Some(inner)
}

/// Match a `crossterm::event::KeyEvent` against Textual's binding syntax from `shell_contract.json`.
pub fn matches_binding_key(event: &KeyEvent, spec: &str) -> bool {
    let parts: Vec<&str> = spec.split('+').collect();
    if parts.is_empty() {
        return false;
    }
    let key_part = parts[parts.len() - 1];
    let mut need_ctrl = false;
    let mut need_alt = false;
    let mut need_shift = false;
    for &modifier in &parts[..parts.len() - 1] {
        match modifier {
            "ctrl" => need_ctrl = true,
            "alt" => need_alt = true,
            "shift" => need_shift = true,
            _ => return false,
        }
    }

    let has_ctrl = event.modifiers.contains(KeyModifiers::CONTROL);
    let has_alt = event.modifiers.contains(KeyModifiers::ALT);
    let has_shift = event.modifiers.contains(KeyModifiers::SHIFT);
    if has_ctrl != need_ctrl || has_alt != need_alt {
        return false;
    }

    if let Some(fnum_str) = key_part.strip_prefix('f') {
        if let Ok(num) = fnum_str.parse::<u8>() {
            return event.code == KeyCode::F(num) && has_shift == need_shift;
        }
    }

    let mut chars = key_part.chars();
    if let (Some(ch), None) = (chars.next(), chars.next()) {
        if let KeyCode::Char(actual) = event.code {
            if need_ctrl || need_alt {
                return actual.eq_ignore_ascii_case(&ch) && has_shift == need_shift;
            }
            // For bare uppercase letters like "N" (Shift+n), crossterm reports Char('N')
            // with SHIFT set (or NONE on some terminals); accept both while distinguishing
            // lowercase 'n' from uppercase 'N'.
            if ch.is_ascii_uppercase() {
                return actual == ch;
            }
            return actual == ch && (!has_shift || !ch.is_ascii_alphabetic());
        }
    }
    false
}

/// Render the Logs destination view into `frame` using tokens from `contract`.
pub fn render_logs_view(
    state: &LogsViewState,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
) {
    let area = frame.area();
    let root_bg = Style::default()
        .bg(palette.background)
        .fg(palette.text_primary);
    frame.render_widget(Block::default().style(root_bg), area);

    let chunks = Layout::vertical([
        Constraint::Length(3), // Destination header
        Constraint::Length(3), // Level chips + filter bar
        Constraint::Min(3),    // Log viewport
        Constraint::Length(1), // Status + notice line
        Constraint::Length(1), // Footer shortcuts
    ])
    .split(area);

    render_header(state, contract, palette, frame, chunks[0]);
    render_filter_bar(state, contract, palette, frame, chunks[1]);
    render_viewport(state, palette, frame, chunks[2]);
    render_status_line(state, palette, frame, chunks[3]);
    render_footer(state, contract, palette, frame, chunks[4]);
}

fn render_header(
    state: &LogsViewState,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let dest = contract.destination("logs");
    let title = dest.map_or("Logs", |d| d.label.as_str());
    let subtitle = dest.map_or("Application logs and diagnostics.", |d| d.purpose.as_str());

    let (badge_text, badge_color) = match &state.snapshot {
        Some(snap) if snap.header_status == "error" => {
            (snap.header_label.as_str(), palette.status_error_readable)
        }
        Some(snap) => (snap.header_label.as_str(), palette.status_ready_readable),
        None => ("Connecting...", palette.text_muted),
    };

    let line = Line::from(vec![
        Span::styled(
            format!(" {title} "),
            Style::default()
                .fg(palette.active_fg)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!("— {subtitle}  "),
            Style::default().fg(palette.text_muted),
        ),
        Span::styled(
            format!("[{badge_text}]"),
            Style::default()
                .fg(badge_color)
                .add_modifier(Modifier::BOLD),
        ),
    ]);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(palette.border))
        .style(Style::default().bg(palette.panel).fg(palette.text_primary));
    frame.render_widget(Paragraph::new(line).block(block), area);
}

fn render_filter_bar(
    state: &LogsViewState,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let active_chip = state
        .snapshot
        .as_ref()
        .map_or("all", |s| s.level_chip.as_str());
    let paused = state.snapshot.as_ref().is_some_and(|s| s.paused);

    let mut spans: Vec<Span<'_>> = vec![Span::raw(" ")];
    for (idx, chip) in contract.keybindings.logs.level_filters.iter().enumerate() {
        let count = state
            .snapshot
            .as_ref()
            .and_then(|s| s.chip_counts.get(&chip.chip_id))
            .copied()
            .unwrap_or(0);
        let is_active = chip.chip_id == active_chip;
        let label = format!(" {}:{} ({count}) ", idx + 1, chip.label);
        let style = if is_active {
            Style::default()
                .bg(palette.focus_bg)
                .fg(palette.focus_fg)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default()
                .bg(palette.surface_sunken)
                .fg(palette.text_muted)
        };
        spans.push(Span::styled(label, style));
        spans.push(Span::raw(" "));
    }

    if paused {
        let pending = state
            .snapshot
            .as_ref()
            .map_or(0, |s| s.pending_while_paused);
        let pause_label = if pending > 0 {
            format!(" PAUSED (+{pending}) ")
        } else {
            " PAUSED ".to_string()
        };
        spans.push(Span::styled(
            pause_label,
            Style::default()
                .fg(palette.status_paused)
                .add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::raw(" "));
    }

    let filter_style = if state.filter_focused {
        Style::default()
            .bg(palette.focus_bg)
            .fg(palette.focus_fg)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(palette.text_muted)
    };
    let cursor = if state.filter_focused { "_" } else { "" };
    let filter_display = if state.filter_draft.is_empty() && !state.filter_focused {
        "Filter (/): <none>".to_string()
    } else {
        format!("Filter (/): {}{}", state.filter_draft, cursor)
    };
    spans.push(Span::styled(filter_display, filter_style));

    let border_color = if state.filter_focused {
        palette.focus_accent
    } else {
        palette.border
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(border_color))
        .style(
            Style::default()
                .bg(palette.surface)
                .fg(palette.text_primary),
        );
    frame.render_widget(Paragraph::new(Line::from(spans)).block(block), area);
}

fn render_viewport(
    state: &LogsViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(palette.border))
        .style(
            Style::default()
                .bg(palette.surface)
                .fg(palette.text_primary),
        );
    let inner_height = area.height.saturating_sub(2) as usize;

    let Some(snap) = &state.snapshot else {
        let waiting = Paragraph::new(Line::from(Span::styled(
            " Waiting for initial Logs snapshot from host...",
            Style::default().fg(palette.text_muted),
        )))
        .block(block);
        frame.render_widget(waiting, area);
        return;
    };

    if snap.is_empty {
        let empty = Paragraph::new(Line::from(Span::styled(
            " No log records buffered yet.",
            Style::default().fg(palette.text_muted),
        )))
        .block(block);
        frame.render_widget(empty, area);
        return;
    }

    if snap.rendered.is_empty() {
        let no_match = Paragraph::new(Line::from(Span::styled(
            " No log lines match the active level and text filter.",
            Style::default().fg(palette.text_muted),
        )))
        .block(block);
        frame.render_widget(no_match, area);
        return;
    }

    let focused_error_row = state
        .selected_error_pos
        .and_then(|pos| snap.error_row_indices.get(pos).copied());

    let total = snap.rendered.len();
    let visible_rows = inner_height.max(1);
    let start = if state.follow_tail {
        total.saturating_sub(visible_rows)
    } else {
        state
            .scroll_offset
            .min(total.saturating_sub(1))
            .min(total.saturating_sub(visible_rows))
    };
    let end = (start + visible_rows).min(total);

    let mut lines: Vec<Line<'_>> = Vec::with_capacity(end - start);
    for (row_idx, item) in snap.rendered.iter().enumerate().take(end).skip(start) {
        let mut style = match item.level.as_str() {
            "ERROR" | "CRITICAL" => Style::default()
                .fg(palette.status_error_readable)
                .add_modifier(Modifier::BOLD),
            "WARNING" => Style::default().fg(palette.status_warning_readable),
            "DEBUG" => Style::default().fg(palette.text_muted),
            _ => Style::default().fg(palette.text_primary),
        };
        if focused_error_row == Some(row_idx) {
            style = style.bg(palette.focus_bg);
        }
        lines.push(Line::from(Span::styled(item.display.as_str(), style)));
    }

    frame.render_widget(Paragraph::new(lines).block(block), area);
}

fn render_status_line(
    state: &LogsViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let base = state
        .snapshot
        .as_ref()
        .map_or("Waiting for host", |s| s.status_line.as_str());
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
            format!("  |  {}", notice.text),
            Style::default().fg(color).add_modifier(Modifier::BOLD),
        ));
    }

    let line = Paragraph::new(Line::from(spans))
        .style(Style::default().bg(palette.panel).fg(palette.text_primary));
    frame.render_widget(line, area);
}

fn render_footer(
    state: &LogsViewState,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let mut spans: Vec<Span<'_>> = vec![Span::raw(" ")];
    if state.filter_focused {
        spans.push(Span::styled(
            "Enter/Esc",
            Style::default()
                .fg(palette.footer_key)
                .add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::styled(
            " save & exit filter   ",
            Style::default().fg(palette.text_muted),
        ));
    } else {
        for hint in &contract.keybindings.logs.footer_hints {
            spans.push(Span::styled(
                hint.key.as_str(),
                Style::default()
                    .fg(palette.footer_key)
                    .add_modifier(Modifier::BOLD),
            ));
            spans.push(Span::styled(
                format!(" {}   ", hint.label),
                Style::default().fg(palette.text_muted),
            ));
        }
        spans.push(Span::styled(
            "Y",
            Style::default()
                .fg(palette.footer_key)
                .add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::styled(
            " copy all   ",
            Style::default().fg(palette.text_muted),
        ));
        spans.push(Span::styled(
            "b",
            Style::default()
                .fg(palette.footer_key)
                .add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::styled(
            " bug report   ",
            Style::default().fg(palette.text_muted),
        ));
        spans.push(Span::styled(
            quit_shortcut(contract),
            Style::default()
                .fg(palette.footer_key)
                .add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::styled(
            " quit",
            Style::default().fg(palette.text_muted),
        ));
    }

    let footer = Paragraph::new(Line::from(spans)).style(
        Style::default()
            .bg(palette.surface_sunken)
            .fg(palette.text_muted),
    );
    frame.render_widget(footer, area);
}
