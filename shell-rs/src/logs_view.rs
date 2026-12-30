//! Ratatui Logs destination view (ADR-385 Rule 5 Step 3).
//!
//! Pure UI state + rendering: owns only transient client-side state (focus,
//! scroll position, viewport height, follow-tail, error-jump cursor, filter
//! input draft, pending clipboard text, and expiring notice banner) per
//! ADR-385 Rule 4 ("Where state lives"). All colors, destination metadata,
//! level chips, and key bindings come from the generated `ShellContract`
//! (Rule 7).

use std::time::{Duration, Instant};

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
};

/// Default lifetime for transient status notices.
pub const DEFAULT_NOTICE_TTL: Duration = Duration::from_secs(5);

/// Maximum UTF-8 bytes sent via terminal OSC 52 clipboard sequence (~74 KiB
/// raw => ~99 KiB base64, safely below the 100 KiB limit of common terminals).
pub const MAX_OSC52_CLIPBOARD_BYTES: usize = 74 * 1024;

/// Action the Logs view asks the event loop / transport layer to execute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LogsUiIntent {
    None,
    SendCommand(LogsCommandRequest),
    RequestSnapshot { reseed: bool },
    SwitchDestination(String),
    Quit,
}

/// Transient notice displayed in the status bar after copy or host feedback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransientNotice {
    pub text: String,
    pub is_error: bool,
    pub expires_at: Option<Instant>,
}

impl TransientNotice {
    pub fn info(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            is_error: false,
            expires_at: Some(Instant::now() + DEFAULT_NOTICE_TTL),
        }
    }

    pub fn error(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            is_error: true,
            expires_at: Some(Instant::now() + DEFAULT_NOTICE_TTL),
        }
    }

    pub fn sticky(text: impl Into<String>, is_error: bool) -> Self {
        Self {
            text: text.into(),
            is_error,
            expires_at: None,
        }
    }
}

/// Client-side state for the ratatui Logs view.
#[derive(Debug, Clone)]
pub struct LogsViewState {
    pub snapshot: Option<LogsSnapshotResponse>,
    pub filter_focused: bool,
    pub filter_draft: String,
    pub viewport_height: usize,
    pub scroll_offset: usize,
    pub follow_tail: bool,
    pub selected_error_pos: Option<usize>,
    pub latest_known_revision: u64,
    /// Latest known error count from snapshots or `logs.changed` pushes (keeps global badge live).
    pub latest_error_count: usize,
    pub pending_reconcile: bool,
    pub notice: Option<TransientNotice>,
    pub pending_clipboard_text: Option<String>,
}

impl Default for LogsViewState {
    fn default() -> Self {
        Self {
            snapshot: None,
            filter_focused: false,
            filter_draft: String::new(),
            viewport_height: 20,
            scroll_offset: 0,
            follow_tail: true,
            selected_error_pos: None,
            latest_known_revision: 0,
            latest_error_count: 0,
            pending_reconcile: false,
            notice: None,
            pending_clipboard_text: None,
        }
    }
}

impl LogsViewState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Maximum top-row scroll offset for the current snapshot and viewport height.
    pub fn max_scroll_offset(&self) -> usize {
        let total = self.snapshot.as_ref().map_or(0, |s| s.rendered.len());
        total.saturating_sub(self.viewport_height.max(1))
    }

    /// Update viewport height (in log rows) prior to or during rendering so
    /// scroll bounds match the visible screen with zero dead zone.
    pub fn set_viewport_height(&mut self, rows: usize) {
        self.viewport_height = rows.max(1);
        let max_scroll = self.max_scroll_offset();
        if self.follow_tail || self.scroll_offset > max_scroll {
            self.scroll_offset = max_scroll;
        }
    }

    /// Expire the transient notice once its deadline has elapsed.
    pub fn expire_notice_if_needed(&mut self, now: Instant) {
        if let Some(notice) = &self.notice {
            if notice.expires_at.is_some_and(|exp| now >= exp) {
                self.notice = None;
            }
        }
    }

    /// Take pending clipboard text (if any) so the terminal loop can emit OSC 52.
    pub fn take_pending_clipboard(&mut self) -> Option<String> {
        self.pending_clipboard_text.take()
    }

    /// Apply a fresh authoritative snapshot from the host, ignoring stale revisions.
    pub fn apply_snapshot(&mut self, snapshot: LogsSnapshotResponse) {
        self.latest_known_revision = self.latest_known_revision.max(snapshot.revision);
        if let Some(current) = &self.snapshot {
            if snapshot.revision < current.revision {
                self.pending_reconcile = self.latest_known_revision > current.revision;
                return;
            }
        }
        if snapshot.revision >= self.latest_known_revision {
            self.latest_error_count = snapshot.error_count;
        }
        if !self.filter_focused {
            self.filter_draft = snapshot.filter_text.clone();
        }
        self.pending_reconcile = self.latest_known_revision > snapshot.revision;

        if snapshot.error_row_indices.is_empty() {
            self.selected_error_pos = None;
        } else if let Some(pos) = self.selected_error_pos {
            if pos >= snapshot.error_row_indices.len() {
                self.selected_error_pos = Some(snapshot.error_row_indices.len() - 1);
            }
        }

        let max_scroll = snapshot
            .rendered
            .len()
            .saturating_sub(self.viewport_height.max(1));
        if self.follow_tail || self.scroll_offset > max_scroll {
            self.scroll_offset = max_scroll;
        }

        self.snapshot = Some(snapshot);
    }

    /// Apply a command reply from the host (updating snapshot, copy payload, or refusal).
    pub fn apply_command_response(&mut self, response: LogsCommandResponse) {
        self.latest_known_revision = self.latest_known_revision.max(response.revision);
        if let Some(snapshot) = response.snapshot {
            self.apply_snapshot(snapshot);
        }
        if let Some(copy) = response.copy {
            if copy.ok {
                let (clipped, was_clipped) =
                    clip_utf8_to_bytes(&copy.text, MAX_OSC52_CLIPBOARD_BYTES);
                self.pending_clipboard_text = Some(clipped.to_string());
                let notice_text = if was_clipped {
                    format!(
                        "{} (OSC 52 clipboard capped at {} KiB)",
                        copy.notice,
                        MAX_OSC52_CLIPBOARD_BYTES / 1024
                    )
                } else {
                    copy.notice
                };
                self.notice = Some(TransientNotice::info(notice_text));
            } else {
                self.notice = Some(TransientNotice::error(copy.notice));
            }
        } else if !response.accepted {
            let reason = response
                .reason
                .unwrap_or_else(|| format!("{} refused by host", response.action));
            self.notice = Some(TransientNotice::error(reason));
        } else if response.action == "report_bug" {
            self.notice = Some(TransientNotice::info("Bug report dialog requested"));
        }
    }

    /// Record a content-free `logs.changed` push event from the host.
    ///
    /// Returns `true` when the client should fetch a reconciling snapshot.
    pub fn note_changed_event(&mut self, event: &LogsChangedEvent) -> bool {
        let current_rev = self.snapshot.as_ref().map_or(0, |s| s.revision);
        if event.revision >= self.latest_known_revision {
            self.latest_known_revision = event.revision;
            self.latest_error_count = event.error_count;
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
            self.notice = Some(TransientNotice::info("No error lines in current view"));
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
        let row_idx = errors[next_pos];
        let max_scroll = self.max_scroll_offset();
        // Keep the jumped error row visible inside the viewport.
        let view = self.viewport_height.max(1);
        if row_idx < self.scroll_offset {
            self.scroll_offset = row_idx;
        } else if row_idx >= self.scroll_offset + view {
            self.scroll_offset = row_idx.saturating_sub(view - 1).min(max_scroll);
        }
        self.follow_tail = self.scroll_offset >= max_scroll;
        self.notice = Some(TransientNotice::info(format!(
            "Error {} of {}",
            next_pos + 1,
            errors.len()
        )));
    }

    /// Scroll vertically by `delta` rows (negative scrolls up, positive scrolls down).
    pub fn scroll_by(&mut self, delta: isize) {
        let max_scroll = self.max_scroll_offset();
        let next = if delta < 0 {
            self.scroll_offset.saturating_sub(delta.unsigned_abs())
        } else {
            self.scroll_offset
                .saturating_add(delta as usize)
                .min(max_scroll)
        };
        self.scroll_offset = next;
        self.follow_tail = next >= max_scroll;
    }

    /// Handle one keyboard event using generated bindings from `ShellContract`,
    /// plus client-local viewport navigation keys (`Up`/`Down`/`j`/`k`/`PageUp`/`PageDown`/`g`/`G`,
    /// `Y` copy all, `b` report bug, `r` refresh, `q`/`Ctrl+C` quit in Step 3 standalone mode).
    pub fn handle_key_event(&mut self, key: KeyEvent, contract: &ShellContract) -> LogsUiIntent {
        if key.kind == KeyEventKind::Release {
            return LogsUiIntent::None;
        }

        // Global quit shortcut (from shell_contract.keybindings.global, e.g. ctrl+q)
        // plus Ctrl+C in standalone raw mode.
        if matches_binding_key(&key, quit_shortcut(contract))
            || (key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL))
        {
            return LogsUiIntent::Quit;
        }

        // Global destination shortcuts (e.g. Ctrl+2 Console, F3 Logs) switch destinations
        // even when filter input is focused (matching Console view behavior).
        if let Some(dest_id) = crate::chrome::resolve_destination_shortcut(key, contract) {
            if dest_id != "logs" {
                return LogsUiIntent::SwitchDestination(dest_id.to_string());
            }
            return LogsUiIntent::None;
        }

        // Filter editing mode consumes printable text first (matching LogsWindow.BINDINGS note).
        if self.filter_focused {
            return self.handle_filter_key(key, contract);
        }

        // Match generated LogsWindow.BINDINGS actions from shell_contract.json.
        for binding in &contract.keybindings.logs.bindings {
            if matches_binding_key(&key, &binding.key) {
                return self.dispatch_logs_action(&binding.action);
            }
        }

        // Client-local viewport navigation & Step 3 convenience keys (not part of LogsWindow.BINDINGS).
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
                let page = isize::try_from(self.viewport_height.max(1)).unwrap_or(isize::MAX);
                self.scroll_by(-page);
                LogsUiIntent::None
            }
            (KeyCode::PageDown, _) => {
                let page = isize::try_from(self.viewport_height.max(1)).unwrap_or(isize::MAX);
                self.scroll_by(page);
                LogsUiIntent::None
            }
            (KeyCode::Home | KeyCode::Char('g'), KeyModifiers::NONE) => {
                self.scroll_offset = 0;
                self.follow_tail = self.max_scroll_offset() == 0;
                LogsUiIntent::None
            }
            (KeyCode::End, _) | (KeyCode::Char('G'), KeyModifiers::SHIFT | KeyModifiers::NONE) => {
                self.scroll_offset = self.max_scroll_offset();
                self.follow_tail = true;
                LogsUiIntent::None
            }
            _ => LogsUiIntent::None,
        }
    }

    fn handle_filter_key(&mut self, key: KeyEvent, contract: &ShellContract) -> LogsUiIntent {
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
            KeyCode::Char(ch)
                if !key.modifiers.intersects(
                    KeyModifiers::CONTROL
                        | KeyModifiers::ALT
                        | KeyModifiers::SUPER
                        | KeyModifiers::META,
                ) =>
            {
                if ch == '\0' {
                    return LogsUiIntent::None;
                }
                let max_chars = contract.protocol.max_logs_filter_text_chars;
                if self.filter_draft.chars().count() >= max_chars {
                    self.notice = Some(TransientNotice::error(format!(
                        "Filter capped at {max_chars} characters"
                    )));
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

/// Strip ANSI/OSC escape sequences and C0/C1 control characters from untrusted
/// log display lines so log content can never inject terminal commands.
pub fn sanitize_display_line(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    // CSI sequence: ESC [ ... final byte 0x40..=0x7E
                    chars.next();
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                Some(']' | 'P' | '_' | '^' | 'X') => {
                    // String-terminated sequences (OSC, DCS, APC, PM, SOS):
                    // consume through BEL (\x07) or ST (ESC \).
                    chars.next();
                    while let Some(c) = chars.next() {
                        if c == '\x07' {
                            break;
                        }
                        if c == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                Some(_) => {
                    chars.next();
                }
                None => {}
            }
            continue;
        }
        if ch == '\t' {
            out.push(' ');
            continue;
        }
        if ch.is_control() {
            continue;
        }
        out.push(ch);
    }
    out
}

/// Encode `text` into a terminal OSC 52 clipboard escape sequence (`\x1b]52;c;<base64>\x07`).
pub fn encode_osc52_clipboard(text: &str) -> String {
    let (clipped, _) = clip_utf8_to_bytes(text, MAX_OSC52_CLIPBOARD_BYTES);
    let encoded = base64_encode(clipped.as_bytes());
    format!("\x1b]52;c;{encoded}\x07")
}

fn clip_utf8_to_bytes(text: &str, max_bytes: usize) -> (&str, bool) {
    if text.len() <= max_bytes {
        return (text, false);
    }
    // Preserve the MOST RECENT (tail) log lines on a UTF-8 char boundary,
    // matching Python LogsCopyView.from_copy_payload.
    let mut start = text.len().saturating_sub(max_bytes);
    while start < text.len() && !text.is_char_boundary(start) {
        start += 1;
    }
    if start > 0 {
        if let Some(rel_nl) = text[start..].find('\n') {
            if start + rel_nl + 1 < text.len() {
                start += rel_nl + 1;
            }
        }
    }
    (&text[start..], true)
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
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
            if ch.is_ascii_uppercase() {
                return actual == ch;
            }
            return actual == ch && (!has_shift || !ch.is_ascii_alphabetic());
        }
    }
    false
}

/// Render the Logs destination view into `frame` using tokens from `contract`,
/// updating `state.viewport_height` to match the drawn viewport rows.
pub fn render_logs_view(
    state: &mut LogsViewState,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
) {
    render_logs_view_with_attention(state, None, contract, palette, frame);
}

/// Render the Logs destination view with an optional shell-wide attention badge
/// override (for example pending Console approval decisions raised while viewing Logs).
pub fn render_logs_view_with_attention(
    state: &mut LogsViewState,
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
        let local_attention = state
            .snapshot
            .as_ref()
            .filter(|s| s.error_count > 0)
            .map(|s| format!("{} err", s.error_count));
        let badge = global_attention.or(local_attention.as_deref());
        crate::chrome::render_shell_nav_bar("logs", badge, contract, palette, frame, outer[0]);
        outer[1]
    } else {
        area
    };

    let chunks = Layout::vertical([
        Constraint::Length(3), // Destination header
        Constraint::Length(3), // Level chips + filter bar
        Constraint::Min(3),    // Log viewport
        Constraint::Length(1), // Status + notice line
        Constraint::Length(1), // Footer shortcuts
    ])
    .split(body_area);

    let inner_viewport_rows = chunks[2].height.saturating_sub(2).max(1) as usize;
    state.set_viewport_height(inner_viewport_rows);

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
    let visible_rows = state.viewport_height.max(1);
    let max_scroll = total.saturating_sub(visible_rows);
    let start = if state.follow_tail {
        max_scroll
    } else {
        state.scroll_offset.min(max_scroll)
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
        lines.push(Line::from(Span::styled(
            sanitize_display_line(&item.display),
            style,
        )));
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
            format!("  |  {}", sanitize_display_line(&notice.text)),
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
    if state.filter_focused {
        let spans = vec![
            Span::raw(" "),
            Span::styled(
                "Enter/Esc",
                Style::default()
                    .fg(palette.footer_key)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                " save & exit filter   ",
                Style::default().fg(palette.text_muted),
            ),
        ];
        let footer = Paragraph::new(Line::from(spans)).style(
            Style::default()
                .bg(palette.surface_sunken)
                .fg(palette.text_muted),
        );
        frame.render_widget(footer, area);
        return;
    }

    let hints: Vec<(&str, &str)> = contract
        .keybindings
        .logs
        .footer_hints
        .iter()
        .map(|h| (h.key.as_str(), h.label.as_str()))
        .collect();
    crate::chrome::render_shell_footer(&hints, contract, palette, frame, area);
}
