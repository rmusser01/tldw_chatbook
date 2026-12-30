//! Pure Ratatui Kanban destination view (`F9`, ADR-385 Rule 5 Step 3).
//!
//! Renders the multi-column Kanban board and card detail inspector strictly from
//! `KanbanSnapshotResponse` using generated `ShellContract` `$ds-*` tokens and
//! shared chrome. Owns only transient UI state (focus, scroll offsets, inline
//! filter/create/switcher/confirm drafts); all durable board state and
//! mutations live in Python's `KanbanViewService` (ADR-385 Rule 1).

use std::collections::HashMap;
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
use crate::kanban_protocol::{
    KanbanCardDetailPayload, KanbanChangedEvent, KanbanColumnPayload, KanbanCommandRequest,
    KanbanCommandResponse, KanbanSnapshotResponse, MAX_KANBAN_QUERY_CHARS,
};
use crate::logs_view::{matches_binding_key, sanitize_display_line, TransientNotice};

/// Minimum terminal width to show side-by-side Board + Inspector.
const WIDE_BOARD_MIN_WIDTH: u16 = 100;
/// Minimum terminal height for side-by-side layout.
const WIDE_BOARD_MIN_HEIGHT: u16 = 14;
/// Minimum terminal height for stacked Board-over-Inspector layout.
const STACKED_BOARD_MIN_HEIGHT: u16 = 16;
/// Minimum comfortable width per visible Kanban column.
const MIN_COLUMN_WIDTH: u16 = 22;
/// Maximum card title length accepted in inline quick-create prompt.
const MAX_QUICK_CREATE_TITLE_CHARS: usize = 256;

/// Active pane focus within the Kanban workbench.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KanbanPaneFocus {
    #[default]
    Board,
    Inspector,
}

/// Responsive layout mode chosen from terminal dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KanbanLayoutMode {
    BoardAndInspector,
    Stacked,
    BoardOnly,
}

/// Compute the responsive Kanban layout mode for the given content area.
pub fn kanban_layout_mode(width: u16, height: u16) -> KanbanLayoutMode {
    if width >= WIDE_BOARD_MIN_WIDTH && height >= WIDE_BOARD_MIN_HEIGHT {
        KanbanLayoutMode::BoardAndInspector
    } else if height >= STACKED_BOARD_MIN_HEIGHT {
        KanbanLayoutMode::Stacked
    } else {
        KanbanLayoutMode::BoardOnly
    }
}

/// Transient inline interaction mode on the Kanban view.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum KanbanInputMode {
    #[default]
    Normal,
    FilterEdit,
    BoardSwitch {
        selected_index: usize,
    },
    NewCard {
        draft: String,
    },
    ConfirmArchive {
        card_id: String,
        display_id: String,
    },
    ConfirmDelete {
        card_id: String,
        display_id: String,
    },
}

/// Action emitted by `KanbanViewState::handle_key_event`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KanbanUiIntent {
    None,
    RequestSnapshot { refresh: bool },
    SendCommand(Box<KanbanCommandRequest>),
    SwitchDestination(String),
    Quit,
}

/// Transient client-side state for the Ratatui Kanban view.
#[derive(Debug, Clone)]
pub struct KanbanViewState {
    pub snapshot: Option<KanbanSnapshotResponse>,
    pub latest_known_revision: u64,
    pub pending_reconcile: bool,
    pub needs_host_refresh: bool,
    pub focus: KanbanPaneFocus,
    pub last_layout_mode: KanbanLayoutMode,
    pub mode: KanbanInputMode,
    pub filter_draft: String,
    pub column_window_offset: usize,
    pub column_scroll: HashMap<String, usize>,
    pub inspector_scroll: usize,
    pub selected_checklist_index: usize,
    pub notice: Option<TransientNotice>,
}

impl Default for KanbanViewState {
    fn default() -> Self {
        Self::new()
    }
}

impl KanbanViewState {
    pub fn new() -> Self {
        Self {
            snapshot: None,
            latest_known_revision: 0,
            pending_reconcile: false,
            needs_host_refresh: false,
            focus: KanbanPaneFocus::Board,
            last_layout_mode: KanbanLayoutMode::BoardAndInspector,
            mode: KanbanInputMode::Normal,
            filter_draft: String::new(),
            column_window_offset: 0,
            column_scroll: HashMap::new(),
            inspector_scroll: 0,
            selected_checklist_index: 0,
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

    /// Record a content-free `kanban.changed` push event.
    pub fn note_changed_event(&mut self, event: &KanbanChangedEvent) -> bool {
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

    pub fn apply_snapshot(&mut self, snapshot: KanbanSnapshotResponse) {
        self.apply_snapshot_with_refresh(snapshot, false);
    }

    pub fn apply_snapshot_with_refresh(
        &mut self,
        snapshot: KanbanSnapshotResponse,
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
        let (prev_board, prev_card, prev_filter) = match &self.snapshot {
            Some(prev) => (
                prev.active_board_key.clone(),
                prev.selected_card_id.clone(),
                (
                    prev.filter_text.clone(),
                    prev.filter_priority.clone(),
                    prev.filter_label.clone(),
                ),
            ),
            None => (
                String::new(),
                String::new(),
                (String::new(), String::new(), String::new()),
            ),
        };
        let board_changed = prev_board != snapshot.active_board_key;
        let card_changed = prev_card != snapshot.selected_card_id;
        let filter_changed = prev_filter
            != (
                snapshot.filter_text.clone(),
                snapshot.filter_priority.clone(),
                snapshot.filter_label.clone(),
            );

        if board_changed {
            self.column_window_offset = 0;
            self.column_scroll.clear();
            self.inspector_scroll = 0;
            self.selected_checklist_index = 0;
            if !matches!(self.mode, KanbanInputMode::Normal) {
                self.mode = KanbanInputMode::Normal;
            }
        } else {
            if filter_changed {
                self.column_scroll.clear();
            }
            if card_changed {
                self.inspector_scroll = 0;
                self.selected_checklist_index = 0;
            }
            // Reconcile active inline modes against background snapshot changes.
            match &self.mode {
                KanbanInputMode::BoardSwitch { selected_index } => {
                    if snapshot.boards.is_empty() {
                        self.mode = KanbanInputMode::Normal;
                    } else {
                        let clamped = (*selected_index).min(snapshot.boards.len() - 1);
                        self.mode = KanbanInputMode::BoardSwitch {
                            selected_index: clamped,
                        };
                    }
                }
                KanbanInputMode::NewCard { .. } => {
                    if !snapshot.has_board
                        || snapshot.capabilities.read_only
                        || snapshot.columns.is_empty()
                    {
                        self.mode = KanbanInputMode::Normal;
                    }
                }
                KanbanInputMode::ConfirmArchive { card_id, .. } => {
                    if !snapshot.has_board
                        || snapshot.capabilities.read_only
                        || !snapshot_contains_card(&snapshot, card_id)
                    {
                        self.mode = KanbanInputMode::Normal;
                    }
                }
                KanbanInputMode::ConfirmDelete { card_id, .. } => {
                    if !snapshot.has_board
                        || snapshot.capabilities.read_only
                        || !snapshot.capabilities.can_delete_cards
                        || !snapshot_contains_card(&snapshot, card_id)
                    {
                        self.mode = KanbanInputMode::Normal;
                    }
                }
                KanbanInputMode::Normal | KanbanInputMode::FilterEdit => {}
            }
        }

        if let Some(detail) = &snapshot.selected_card {
            if detail.checklists.is_empty() {
                self.selected_checklist_index = 0;
            } else if self.selected_checklist_index >= detail.checklists.len() {
                self.selected_checklist_index = detail.checklists.len() - 1;
            }
        } else {
            self.selected_checklist_index = 0;
        }

        if !matches!(self.mode, KanbanInputMode::FilterEdit) {
            self.filter_draft = snapshot.filter_text.clone();
        }

        if was_refresh {
            self.needs_host_refresh = false;
        }
        let applied_rev = snapshot.revision;
        self.snapshot = Some(snapshot);
        self.pending_reconcile =
            self.latest_known_revision > applied_rev || self.needs_host_refresh;
    }

    pub fn apply_command_response(&mut self, response: KanbanCommandResponse) {
        self.latest_known_revision = self.latest_known_revision.max(response.revision);
        let satisfies_refresh =
            response.action == "refresh" || response.action == "apply_nav_context";
        if let Some(snap) = response.snapshot {
            self.apply_snapshot_with_refresh(snap, satisfies_refresh);
        } else if self
            .snapshot
            .as_ref()
            .is_none_or(|s| self.latest_known_revision > s.revision)
        {
            self.pending_reconcile = true;
        }
        let clean = sanitize_display_line(&response.message);
        if !clean.is_empty() {
            let is_err = !response.accepted || response.severity != "information";
            self.notice = Some(if is_err {
                TransientNotice::error(clean)
            } else {
                TransientNotice::info(clean)
            });
        } else if !response.accepted {
            let fallback = response
                .reason
                .as_deref()
                .map(sanitize_display_line)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("{} refused by host.", response.action));
            self.notice = Some(TransientNotice::error(fallback));
        }
    }

    /// Snap pane focus when terminal shrinks into `BoardOnly` so focus never stays hidden.
    pub fn snap_focus_for_layout(&mut self, mode: KanbanLayoutMode) {
        self.last_layout_mode = mode;
        if mode == KanbanLayoutMode::BoardOnly && self.focus == KanbanPaneFocus::Inspector {
            self.focus = KanbanPaneFocus::Board;
        }
    }

    fn visible_panes(&self) -> &'static [KanbanPaneFocus] {
        match self.last_layout_mode {
            KanbanLayoutMode::BoardOnly => &[KanbanPaneFocus::Board],
            KanbanLayoutMode::BoardAndInspector | KanbanLayoutMode::Stacked => {
                &[KanbanPaneFocus::Board, KanbanPaneFocus::Inspector]
            }
        }
    }

    fn cycle_focus(&mut self, reverse: bool) {
        let panes = self.visible_panes();
        if panes.len() <= 1 {
            self.focus = panes[0];
            return;
        }
        let idx = panes.iter().position(|&p| p == self.focus).unwrap_or(0);
        let next = if reverse {
            (idx + panes.len() - 1) % panes.len()
        } else {
            (idx + 1) % panes.len()
        };
        self.focus = panes[next];
    }

    pub fn handle_key_event(&mut self, key: KeyEvent, contract: &ShellContract) -> KanbanUiIntent {
        if key.kind == KeyEventKind::Release {
            return KanbanUiIntent::None;
        }

        // 1. Global quit binding from contract + Ctrl+C.
        let quit_key = contract
            .keybindings
            .global
            .iter()
            .find(|b| b.action == "quit")
            .map_or("ctrl+q", |b| b.key.as_str());
        if matches_binding_key(&key, quit_key)
            || (matches!(key.code, KeyCode::Char('c') | KeyCode::Char('C'))
                && key.modifiers.contains(KeyModifiers::CONTROL)
                && !key.modifiers.contains(KeyModifiers::ALT))
        {
            return KanbanUiIntent::Quit;
        }

        // 2. ADR-299: global shell destination shortcuts ALWAYS win — even during
        // inline `/` filter editing or `n` quick-create — matching Logs & Plugins.
        if let Some(dest) = resolve_destination_shortcut(key, contract) {
            self.mode = KanbanInputMode::Normal;
            if dest == "kanban" {
                return KanbanUiIntent::None;
            }
            return KanbanUiIntent::SwitchDestination(dest.to_string());
        }

        // Dispatch inline input modes first.
        match self.mode.clone() {
            KanbanInputMode::FilterEdit => return self.handle_filter_edit_key(key),
            KanbanInputMode::BoardSwitch { selected_index } => {
                return self.handle_board_switch_key(key, selected_index);
            }
            KanbanInputMode::NewCard { draft } => return self.handle_new_card_key(key, draft),
            KanbanInputMode::ConfirmArchive { card_id, .. } => {
                return self.handle_confirm_key(key, card_id, false);
            }
            KanbanInputMode::ConfirmDelete { card_id, .. } => {
                return self.handle_confirm_key(key, card_id, true);
            }
            KanbanInputMode::Normal => {}
        }

        let no_ctrl_alt = !key.modifiers.contains(KeyModifiers::CONTROL)
            && !key.modifiers.contains(KeyModifiers::ALT);

        // Normal-mode bindings.
        match key.code {
            KeyCode::Char('q') if key.modifiers.is_empty() => KanbanUiIntent::Quit,
            KeyCode::Tab if no_ctrl_alt => {
                self.cycle_focus(false);
                KanbanUiIntent::None
            }
            KeyCode::BackTab if no_ctrl_alt => {
                self.cycle_focus(true);
                KanbanUiIntent::None
            }
            KeyCode::Enter if no_ctrl_alt => {
                if self.focus == KanbanPaneFocus::Board
                    && self.last_layout_mode != KanbanLayoutMode::BoardOnly
                {
                    self.focus = KanbanPaneFocus::Inspector;
                }
                KanbanUiIntent::None
            }
            KeyCode::Esc if no_ctrl_alt => {
                if self.focus == KanbanPaneFocus::Inspector {
                    self.focus = KanbanPaneFocus::Board;
                }
                KanbanUiIntent::None
            }
            KeyCode::Char('r') if key.modifiers.is_empty() => {
                KanbanUiIntent::RequestSnapshot { refresh: true }
            }
            KeyCode::Char('/') if key.modifiers.is_empty() => {
                self.filter_draft = self
                    .snapshot
                    .as_ref()
                    .map(|s| s.filter_text.clone())
                    .unwrap_or_default();
                self.mode = KanbanInputMode::FilterEdit;
                KanbanUiIntent::None
            }
            KeyCode::Char('c') if key.modifiers.is_empty() => {
                let has_filter = self.snapshot.as_ref().is_some_and(|s| {
                    !s.filter_text.is_empty()
                        || !s.filter_priority.is_empty()
                        || !s.filter_label.is_empty()
                });
                if has_filter {
                    KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::clear_filters()))
                } else {
                    self.notice = Some(TransientNotice::info("No active filter to clear."));
                    KanbanUiIntent::None
                }
            }
            KeyCode::Char('b') if key.modifiers.is_empty() => self.open_board_switcher(),
            KeyCode::Char('n') if key.modifiers.is_empty() => self.start_new_card_or_bootstrap(),
            KeyCode::Char('a') if key.modifiers.is_empty() => self.prompt_archive(),
            KeyCode::Char('d') if key.modifiers.is_empty() => self.prompt_delete(),
            KeyCode::Char('x') | KeyCode::Char(' ') if key.modifiers.is_empty() => {
                self.toggle_selected_checklist_item()
            }
            // Column / row navigation (`h`/`l`/`k`/`j` and arrow keys)
            KeyCode::Left | KeyCode::Char('h') if key.modifiers.is_empty() => {
                if self.focus == KanbanPaneFocus::Board {
                    KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::move_selection(
                        "left",
                    )))
                } else {
                    self.focus = KanbanPaneFocus::Board;
                    KanbanUiIntent::None
                }
            }
            KeyCode::Right | KeyCode::Char('l') if key.modifiers.is_empty() => {
                if self.focus == KanbanPaneFocus::Board {
                    KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::move_selection(
                        "right",
                    )))
                } else {
                    KanbanUiIntent::None
                }
            }
            KeyCode::Up | KeyCode::Char('k') if key.modifiers.is_empty() => {
                if self.focus == KanbanPaneFocus::Inspector {
                    self.scroll_inspector_or_checklist(-1);
                    KanbanUiIntent::None
                } else {
                    KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::move_selection(
                        "up",
                    )))
                }
            }
            KeyCode::Down | KeyCode::Char('j') if key.modifiers.is_empty() => {
                if self.focus == KanbanPaneFocus::Inspector {
                    self.scroll_inspector_or_checklist(1);
                    KanbanUiIntent::None
                } else {
                    KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::move_selection(
                        "down",
                    )))
                }
            }
            KeyCode::PageUp if no_ctrl_alt => {
                if self.focus == KanbanPaneFocus::Inspector {
                    self.inspector_scroll = self.inspector_scroll.saturating_sub(8);
                }
                KanbanUiIntent::None
            }
            KeyCode::PageDown if no_ctrl_alt => {
                if self.focus == KanbanPaneFocus::Inspector {
                    self.inspector_scroll = self.inspector_scroll.saturating_add(8);
                }
                KanbanUiIntent::None
            }
            // Card column move (`Shift+H` / `Shift+L`) and in-column reorder (`Shift+K` / `Shift+J`)
            KeyCode::Char('H') if no_ctrl_alt => self.move_selected_card_relative(-1),
            KeyCode::Char('L') if no_ctrl_alt => self.move_selected_card_relative(1),
            KeyCode::Char('K') if no_ctrl_alt => self.reorder_selected_card(-1),
            KeyCode::Char('J') if no_ctrl_alt => self.reorder_selected_card(1),
            _ => KanbanUiIntent::None,
        }
    }

    fn handle_filter_edit_key(&mut self, key: KeyEvent) -> KanbanUiIntent {
        let no_ctrl_alt = !key.modifiers.contains(KeyModifiers::CONTROL)
            && !key.modifiers.contains(KeyModifiers::ALT);
        match key.code {
            KeyCode::Esc if no_ctrl_alt => {
                self.mode = KanbanInputMode::Normal;
                self.filter_draft = self
                    .snapshot
                    .as_ref()
                    .map(|s| s.filter_text.clone())
                    .unwrap_or_default();
                KanbanUiIntent::None
            }
            KeyCode::Enter if no_ctrl_alt => {
                let text = self.filter_draft.clone();
                self.mode = KanbanInputMode::Normal;
                KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::set_filter(
                    Some(text),
                    None,
                    None,
                )))
            }
            KeyCode::Backspace if no_ctrl_alt => {
                self.filter_draft.pop();
                KanbanUiIntent::None
            }
            KeyCode::Char(ch) if no_ctrl_alt && !ch.is_control() => {
                if self.filter_draft.chars().count() < MAX_KANBAN_QUERY_CHARS {
                    self.filter_draft.push(ch);
                }
                KanbanUiIntent::None
            }
            _ => KanbanUiIntent::None,
        }
    }

    fn handle_board_switch_key(&mut self, key: KeyEvent, selected_index: usize) -> KanbanUiIntent {
        let board_count = self.snapshot.as_ref().map_or(0, |s| s.boards.len());
        if board_count == 0 {
            self.mode = KanbanInputMode::Normal;
            return KanbanUiIntent::None;
        }
        let selected_index = selected_index.min(board_count - 1);
        let no_ctrl_alt = !key.modifiers.contains(KeyModifiers::CONTROL)
            && !key.modifiers.contains(KeyModifiers::ALT);
        if !no_ctrl_alt {
            return KanbanUiIntent::None;
        }
        match key.code {
            KeyCode::Esc => {
                self.mode = KanbanInputMode::Normal;
                KanbanUiIntent::None
            }
            KeyCode::Up | KeyCode::Char('k') => {
                let next = if selected_index == 0 {
                    board_count - 1
                } else {
                    selected_index - 1
                };
                self.mode = KanbanInputMode::BoardSwitch {
                    selected_index: next,
                };
                KanbanUiIntent::None
            }
            KeyCode::Down | KeyCode::Char('j') => {
                let next = (selected_index + 1) % board_count;
                self.mode = KanbanInputMode::BoardSwitch {
                    selected_index: next,
                };
                KanbanUiIntent::None
            }
            KeyCode::Enter => {
                let target_key = self
                    .snapshot
                    .as_ref()
                    .and_then(|s| s.boards.get(selected_index))
                    .map(|b| b.board_key.clone());
                self.mode = KanbanInputMode::Normal;
                if let Some(board_key) = target_key {
                    KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::select_board(
                        board_key,
                    )))
                } else {
                    KanbanUiIntent::None
                }
            }
            _ => KanbanUiIntent::None,
        }
    }

    fn handle_new_card_key(&mut self, key: KeyEvent, mut draft: String) -> KanbanUiIntent {
        let no_ctrl_alt = !key.modifiers.contains(KeyModifiers::CONTROL)
            && !key.modifiers.contains(KeyModifiers::ALT);
        match key.code {
            KeyCode::Esc if no_ctrl_alt => {
                self.mode = KanbanInputMode::Normal;
                KanbanUiIntent::None
            }
            KeyCode::Enter if no_ctrl_alt => {
                let trimmed = draft.trim().to_string();
                self.mode = KanbanInputMode::Normal;
                if trimmed.is_empty() {
                    self.notice = Some(TransientNotice::info("Card title cannot be empty."));
                    return KanbanUiIntent::None;
                }
                let status = self.snapshot.as_ref().and_then(|s| {
                    if !s.selected_column.is_empty() {
                        Some(s.selected_column.clone())
                    } else {
                        s.columns.first().map(|c| c.status.clone())
                    }
                });
                KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::create_card(
                    trimmed, status,
                )))
            }
            KeyCode::Backspace if no_ctrl_alt => {
                draft.pop();
                self.mode = KanbanInputMode::NewCard { draft };
                KanbanUiIntent::None
            }
            KeyCode::Char(ch) if no_ctrl_alt && !ch.is_control() => {
                if draft.chars().count() < MAX_QUICK_CREATE_TITLE_CHARS {
                    draft.push(ch);
                }
                self.mode = KanbanInputMode::NewCard { draft };
                KanbanUiIntent::None
            }
            _ => KanbanUiIntent::None,
        }
    }

    fn handle_confirm_key(
        &mut self,
        key: KeyEvent,
        card_id: String,
        is_delete: bool,
    ) -> KanbanUiIntent {
        let no_ctrl_alt = !key.modifiers.contains(KeyModifiers::CONTROL)
            && !key.modifiers.contains(KeyModifiers::ALT);
        self.mode = KanbanInputMode::Normal;
        if no_ctrl_alt
            && matches!(
                key.code,
                KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter
            )
        {
            if is_delete {
                KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::delete_card(card_id)))
            } else {
                KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::archive_card(card_id)))
            }
        } else {
            self.notice = Some(TransientNotice::info("Cancelled."));
            KanbanUiIntent::None
        }
    }

    fn open_board_switcher(&mut self) -> KanbanUiIntent {
        let Some(snap) = &self.snapshot else {
            return KanbanUiIntent::None;
        };
        if snap.boards.is_empty() {
            self.notice = Some(TransientNotice::info("No boards available to switch."));
            return KanbanUiIntent::None;
        }
        let current_idx = snap
            .boards
            .iter()
            .position(|b| b.board_key == snap.active_board_key)
            .unwrap_or(0);
        self.mode = KanbanInputMode::BoardSwitch {
            selected_index: current_idx,
        };
        KanbanUiIntent::None
    }

    fn start_new_card_or_bootstrap(&mut self) -> KanbanUiIntent {
        let Some(snap) = &self.snapshot else {
            return KanbanUiIntent::None;
        };
        if !snap.has_board {
            return KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::bootstrap_board()));
        }
        if snap.capabilities.read_only {
            self.notice = Some(TransientNotice::info("Board is read-only."));
            return KanbanUiIntent::None;
        }
        if snap.columns.is_empty() {
            self.notice = Some(TransientNotice::info("Board has no columns configured."));
            return KanbanUiIntent::None;
        }
        self.mode = KanbanInputMode::NewCard {
            draft: String::new(),
        };
        KanbanUiIntent::None
    }

    fn move_selected_card_relative(&mut self, delta: i64) -> KanbanUiIntent {
        let Some(snap) = &self.snapshot else {
            return KanbanUiIntent::None;
        };
        if snap.capabilities.read_only {
            self.notice = Some(TransientNotice::info("Board is read-only."));
            return KanbanUiIntent::None;
        }
        if snap.selected_card_id.is_empty() {
            self.notice = Some(TransientNotice::info("Select a card first."));
            return KanbanUiIntent::None;
        }
        let col_idx = snap
            .columns
            .iter()
            .position(|c| c.status == snap.selected_column);
        if let Some(idx) = col_idx {
            if (delta < 0 && idx == 0) || (delta > 0 && idx + 1 >= snap.columns.len()) {
                self.notice = Some(TransientNotice::info(
                    "No adjacent column in that direction.",
                ));
                return KanbanUiIntent::None;
            }
        }
        KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::move_card_relative(
            snap.selected_card_id.clone(),
            delta,
        )))
    }

    fn reorder_selected_card(&mut self, delta: i64) -> KanbanUiIntent {
        let Some(snap) = &self.snapshot else {
            return KanbanUiIntent::None;
        };
        if snap.capabilities.read_only {
            self.notice = Some(TransientNotice::info("Board is read-only."));
            return KanbanUiIntent::None;
        }
        if !snap.capabilities.can_reorder_cards {
            self.notice = Some(TransientNotice::info(
                "Reordering cards is unsupported on this board.",
            ));
            return KanbanUiIntent::None;
        }
        if snap.selected_card_id.is_empty() {
            self.notice = Some(TransientNotice::info("Select a card first."));
            return KanbanUiIntent::None;
        }
        KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::reorder_card(
            snap.selected_card_id.clone(),
            delta,
        )))
    }

    fn prompt_archive(&mut self) -> KanbanUiIntent {
        let Some(snap) = &self.snapshot else {
            return KanbanUiIntent::None;
        };
        if snap.capabilities.read_only {
            self.notice = Some(TransientNotice::info("Board is read-only."));
            return KanbanUiIntent::None;
        }
        let Some(detail) = &snap.selected_card else {
            self.notice = Some(TransientNotice::info("Select a card first."));
            return KanbanUiIntent::None;
        };
        self.mode = KanbanInputMode::ConfirmArchive {
            card_id: detail.card_id.clone(),
            display_id: detail.display_id.clone(),
        };
        KanbanUiIntent::None
    }

    fn prompt_delete(&mut self) -> KanbanUiIntent {
        let Some(snap) = &self.snapshot else {
            return KanbanUiIntent::None;
        };
        if snap.capabilities.read_only {
            self.notice = Some(TransientNotice::info("Board is read-only."));
            return KanbanUiIntent::None;
        }
        if !snap.capabilities.can_delete_cards {
            self.notice = Some(TransientNotice::info(
                "Deleting cards is unsupported on this board.",
            ));
            return KanbanUiIntent::None;
        }
        let Some(detail) = &snap.selected_card else {
            self.notice = Some(TransientNotice::info("Select a card first."));
            return KanbanUiIntent::None;
        };
        self.mode = KanbanInputMode::ConfirmDelete {
            card_id: detail.card_id.clone(),
            display_id: detail.display_id.clone(),
        };
        KanbanUiIntent::None
    }

    fn toggle_selected_checklist_item(&mut self) -> KanbanUiIntent {
        let Some(snap) = &self.snapshot else {
            return KanbanUiIntent::None;
        };
        if snap.capabilities.read_only {
            self.notice = Some(TransientNotice::info("Board is read-only."));
            return KanbanUiIntent::None;
        }
        let Some(detail) = &snap.selected_card else {
            self.notice = Some(TransientNotice::info("Select a card first."));
            return KanbanUiIntent::None;
        };
        let Some(item) = detail.checklists.get(self.selected_checklist_index) else {
            self.notice = Some(TransientNotice::info(
                "Selected card has no checklist items.",
            ));
            return KanbanUiIntent::None;
        };
        KanbanUiIntent::SendCommand(Box::new(KanbanCommandRequest::toggle_checklist_item(
            detail.card_id.clone(),
            item.checklist_id.clone(),
            item.item_id.clone(),
            !item.checked,
        )))
    }

    fn scroll_inspector_or_checklist(&mut self, delta: isize) {
        let checklist_len = self
            .snapshot
            .as_ref()
            .and_then(|s| s.selected_card.as_ref())
            .map_or(0, |d| d.checklists.len());
        if checklist_len > 0 {
            if delta < 0 {
                if self.selected_checklist_index > 0 {
                    self.selected_checklist_index -= 1;
                } else {
                    self.inspector_scroll = self.inspector_scroll.saturating_sub(1);
                }
            } else if self.selected_checklist_index + 1 < checklist_len {
                self.selected_checklist_index += 1;
            } else {
                self.inspector_scroll = self.inspector_scroll.saturating_add(1);
            }
        } else if delta < 0 {
            self.inspector_scroll = self.inspector_scroll.saturating_sub(1);
        } else {
            self.inspector_scroll = self.inspector_scroll.saturating_add(1);
        }
    }
}

/// Render the Kanban view with its own view-local attention badge (standalone/demo).
pub fn render_kanban_view(
    state: &mut KanbanViewState,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
) {
    render_kanban_view_with_attention(state, None, contract, palette, frame);
}

/// Render the Kanban view with a unified global attention badge (ADR-385 Rule 3).
pub fn render_kanban_view_with_attention(
    state: &mut KanbanViewState,
    attention_badge: Option<&str>,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
) {
    let area = frame.area();
    if area.width < 12 || area.height < 5 {
        let tiny = Paragraph::new("Kanban").style(Style::default().fg(palette.text_primary));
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
        "kanban",
        attention_badge,
        contract,
        palette,
        frame,
        chunks[0],
    );
    render_kanban_toolbar(state, palette, frame, chunks[1]);

    let layout_mode = kanban_layout_mode(chunks[2].width, chunks[2].height);
    state.snap_focus_for_layout(layout_mode);

    match layout_mode {
        KanbanLayoutMode::BoardAndInspector => {
            let body = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(68), Constraint::Percentage(32)])
                .split(chunks[2]);
            render_board_pane(state, palette, frame, body[0]);
            render_inspector_pane(state, palette, frame, body[1]);
        }
        KanbanLayoutMode::Stacked => {
            let body = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Percentage(60), Constraint::Percentage(40)])
                .split(chunks[2]);
            render_board_pane(state, palette, frame, body[0]);
            render_inspector_pane(state, palette, frame, body[1]);
        }
        KanbanLayoutMode::BoardOnly => {
            render_board_pane(state, palette, frame, chunks[2]);
        }
    }

    let footer_actions = build_footer_actions(state);
    render_shell_footer(&footer_actions, contract, palette, frame, chunks[3]);
}

fn render_kanban_toolbar(
    state: &KanbanViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let mut lines: Vec<Line<'static>> = Vec::with_capacity(2);
    if let Some(snap) = &state.snapshot {
        let board_label = sanitize_display_line(&snap.board_name);
        let status_line = sanitize_display_line(&snap.status_line);
        let ro_tag = if snap.capabilities.read_only {
            " [RO]"
        } else {
            ""
        };
        let mut header_spans = vec![
            Span::styled(
                format!(" {board_label}{ro_tag} "),
                Style::default()
                    .fg(palette.focus_accent)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("| {status_line}"),
                Style::default().fg(palette.text_muted),
            ),
        ];
        if !snap.parse_warnings.is_empty() {
            header_spans.push(Span::styled(
                format!(" | {} warn", snap.parse_warnings.len()),
                Style::default().fg(palette.status_warning_readable),
            ));
        }
        lines.push(Line::from(header_spans));

        // Second toolbar line: active prompt / filter bar / notice.
        let second_line = match &state.mode {
            KanbanInputMode::FilterEdit => Line::from(vec![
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
            KanbanInputMode::NewCard { draft } => Line::from(vec![
                Span::styled(
                    " New card: ",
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
            KanbanInputMode::BoardSwitch { selected_index } => {
                let total = snap.boards.len();
                let clamped = (*selected_index).min(total.saturating_sub(1));
                let prefix = Span::styled(
                    format!(" Boards ({}/{}): ", clamped + 1, total.max(1)),
                    Style::default()
                        .fg(palette.focus_accent)
                        .add_modifier(Modifier::BOLD),
                );
                let mut spans = vec![prefix];
                let budget = area.width as usize;
                let mut used = spans[0].width();
                // Window starting from the selected board so active selection never clips.
                let start = if total <= 1 {
                    0
                } else {
                    let selected_width = snap.boards.get(clamped).map_or(0, |b| {
                        Span::raw(format!(" {} ", sanitize_display_line(&b.name))).width() + 1
                    });
                    let mut s = clamped;
                    let mut acc = used + selected_width;
                    while s > 0 {
                        let w = Span::raw(format!(
                            " {} ",
                            sanitize_display_line(&snap.boards[s - 1].name)
                        ))
                        .width()
                            + 1;
                        if acc + w + 2 > budget {
                            break;
                        }
                        acc += w;
                        s -= 1;
                    }
                    s
                };
                if start > 0 {
                    let left = Span::styled("◀ ", Style::default().fg(palette.text_muted));
                    used += left.width();
                    spans.push(left);
                }
                for (idx, b) in snap.boards.iter().enumerate().skip(start) {
                    let style = if idx == clamped {
                        Style::default()
                            .fg(palette.focus_fg)
                            .bg(palette.focus_bg)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default().fg(palette.text_muted)
                    };
                    let item = Span::styled(format!(" {} ", sanitize_display_line(&b.name)), style);
                    let item_w = item.width() + 1;
                    if idx > clamped && used + item_w + 2 > budget {
                        spans.push(Span::styled("▶", Style::default().fg(palette.text_muted)));
                        break;
                    }
                    used += item_w;
                    spans.push(item);
                    spans.push(Span::raw(" "));
                }
                Line::from(spans)
            }
            KanbanInputMode::ConfirmArchive { display_id, .. } => Line::from(vec![Span::styled(
                format!(
                    " Archive {}? [y/Enter confirm, Esc cancel]",
                    sanitize_display_line(display_id)
                ),
                Style::default()
                    .fg(palette.status_warning_readable)
                    .add_modifier(Modifier::BOLD),
            )]),
            KanbanInputMode::ConfirmDelete { display_id, .. } => Line::from(vec![Span::styled(
                format!(
                    " Delete {} permanently? [y/Enter confirm, Esc cancel]",
                    sanitize_display_line(display_id)
                ),
                Style::default()
                    .fg(palette.status_error_readable)
                    .add_modifier(Modifier::BOLD),
            )]),
            KanbanInputMode::Normal => {
                if let Some(notice) = &state.notice {
                    let color = if notice.is_error {
                        palette.status_error_readable
                    } else {
                        palette.value_fg
                    };
                    Line::from(Span::styled(
                        format!(" {}", sanitize_display_line(&notice.text)),
                        Style::default().fg(color),
                    ))
                } else {
                    // Display authoritative snapshot filter when not actively editing.
                    let q = sanitize_display_line(&snap.filter_text);
                    let mut filter_desc = if q.is_empty() {
                        " Filter: (none — press / to search)".to_string()
                    } else {
                        format!(" Filter: /{q}")
                    };
                    if !snap.filter_priority.is_empty() {
                        filter_desc.push_str(&format!(
                            "  prio:{}",
                            sanitize_display_line(&snap.filter_priority)
                        ));
                    }
                    if !snap.filter_label.is_empty() {
                        filter_desc.push_str(&format!(
                            "  label:{}",
                            sanitize_display_line(&snap.filter_label)
                        ));
                    }
                    Line::from(Span::styled(
                        filter_desc,
                        Style::default().fg(palette.text_muted),
                    ))
                }
            }
        };
        lines.push(second_line);
    } else {
        lines.push(Line::from(Span::styled(
            " Kanban · Loading board...",
            Style::default().fg(palette.text_muted),
        )));
    }

    frame.render_widget(Paragraph::new(lines), area);
}

fn render_board_pane(
    state: &mut KanbanViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let focused = state.focus == KanbanPaneFocus::Board;
    let border_color = if focused {
        palette.focus_accent
    } else {
        palette.border
    };

    let Some(snap) = state.snapshot.clone() else {
        let block = Block::default()
            .title(" Board ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(border_color));
        let loading = Paragraph::new("Loading Kanban board...")
            .block(block)
            .style(Style::default().fg(palette.text_muted));
        frame.render_widget(loading, area);
        return;
    };

    if !snap.has_board || snap.columns.is_empty() {
        let msg = if !snap.has_board {
            sanitize_display_line(&snap.status_line)
        } else {
            "No columns configured on this board.".to_string()
        };
        let block = Block::default()
            .title(" Board ")
            .borders(Borders::ALL)
            .border_style(Style::default().fg(border_color));
        let empty = Paragraph::new(msg)
            .block(block)
            .wrap(Wrap { trim: false })
            .style(Style::default().fg(palette.text_muted));
        frame.render_widget(empty, area);
        return;
    }

    let col_count = snap.columns.len();
    let max_visible_cols = ((area.width / MIN_COLUMN_WIDTH) as usize)
        .max(1)
        .min(col_count);

    // Keep selected_column inside the visible horizontal window.
    let selected_col_idx = snap
        .columns
        .iter()
        .position(|c| c.status == snap.selected_column)
        .unwrap_or(0);
    if selected_col_idx < state.column_window_offset {
        state.column_window_offset = selected_col_idx;
    } else if selected_col_idx >= state.column_window_offset + max_visible_cols {
        state.column_window_offset = selected_col_idx + 1 - max_visible_cols;
    }
    let max_offset = col_count.saturating_sub(max_visible_cols);
    state.column_window_offset = state.column_window_offset.min(max_offset);

    let visible_slice =
        &snap.columns[state.column_window_offset..state.column_window_offset + max_visible_cols];
    let constraints: Vec<Constraint> = (0..visible_slice.len())
        .map(|_| Constraint::Ratio(1, visible_slice.len() as u32))
        .collect();
    let col_areas = Layout::default()
        .direction(Direction::Horizontal)
        .constraints(constraints)
        .split(area);

    for (idx, (col, col_area)) in visible_slice.iter().zip(col_areas.iter()).enumerate() {
        let is_selected_col = col.status == snap.selected_column;
        let show_left_arrow = idx == 0 && state.column_window_offset > 0;
        let show_right_arrow = idx + 1 == visible_slice.len()
            && state.column_window_offset + max_visible_cols < col_count;
        render_single_column(
            col,
            &snap.selected_card_id,
            is_selected_col,
            focused,
            show_left_arrow,
            show_right_arrow,
            &mut state.column_scroll,
            palette,
            frame,
            *col_area,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn render_single_column(
    col: &KanbanColumnPayload,
    selected_card_id: &str,
    is_selected_col: bool,
    board_focused: bool,
    show_left_arrow: bool,
    show_right_arrow: bool,
    column_scroll: &mut HashMap<String, usize>,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let count_badge = if col.visible_count != col.total_count {
        format!("{}/{}", col.visible_count, col.total_count)
    } else {
        format!("{}", col.total_count)
    };
    let left_prefix = if show_left_arrow { "◀ " } else { "" };
    let right_suffix = if show_right_arrow { " ▶" } else { "" };
    let title = format!(
        " {left_prefix}{} ({count_badge}){right_suffix} ",
        sanitize_display_line(&col.status)
    );
    let border_style = if is_selected_col && board_focused {
        Style::default()
            .fg(palette.focus_accent)
            .add_modifier(Modifier::BOLD)
    } else if is_selected_col {
        Style::default().fg(palette.value_fg)
    } else {
        Style::default().fg(palette.border)
    };
    let block = Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_style(border_style);
    let inner = block.inner(area);

    if col.cards.is_empty() {
        let empty = Paragraph::new("(empty)")
            .block(block)
            .style(Style::default().fg(palette.text_muted));
        frame.render_widget(empty, area);
        return;
    }

    let inner_width = inner.width.max(1) as usize;
    let inner_height = inner.height.max(1) as usize;
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut selected_span: Option<(usize, usize)> = None;
    let mut running_visual_lines = 0usize;

    for card in &col.cards {
        let is_selected = !selected_card_id.is_empty() && card.card_id == selected_card_id;
        let marker = if is_selected { "▸ " } else { "  " };
        let prio_tag = if card.priority.is_empty() {
            String::new()
        } else {
            format!("[{}] ", sanitize_display_line(&card.priority))
        };
        let title_style = if is_selected {
            Style::default()
                .fg(palette.focus_fg)
                .bg(palette.focus_bg)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(palette.text_primary)
        };
        let card_line_1 = Line::from(Span::styled(
            format!(
                "{marker}{} {prio_tag}{}",
                sanitize_display_line(&card.display_id),
                sanitize_display_line(&card.title)
            ),
            title_style,
        ));
        let start_visual = running_visual_lines;
        let mut card_lines = vec![card_line_1];

        // Compact metadata second line (checklist progress / labels / due date)
        let mut meta_parts: Vec<String> = Vec::new();
        if card.checklist_total > 0 {
            meta_parts.push(format!(
                "[{}/{}]",
                card.checklist_done, card.checklist_total
            ));
        }
        if !card.due_date.is_empty() {
            meta_parts.push(format!("due:{}", sanitize_display_line(&card.due_date)));
        }
        if !card.labels.is_empty() {
            let lbls: Vec<String> = card
                .labels
                .iter()
                .take(2)
                .map(|l| format!("#{}", sanitize_display_line(l)))
                .collect();
            meta_parts.push(lbls.join(" "));
        }
        if !meta_parts.is_empty() {
            card_lines.push(Line::from(Span::styled(
                format!("    {}", meta_parts.join("  ")),
                Style::default().fg(palette.text_muted),
            )));
        }

        let card_visual_height = wrapped_visual_line_count(&card_lines, inner_width);
        running_visual_lines = running_visual_lines.saturating_add(card_visual_height);
        if is_selected {
            selected_span = Some((start_visual, running_visual_lines));
        }
        lines.extend(card_lines);
    }

    let max_scroll = running_visual_lines.saturating_sub(inner_height);
    let scroll_entry = column_scroll.entry(col.status.clone()).or_insert(0);
    if let Some((sel_start, sel_end)) = selected_span {
        if sel_end.saturating_sub(sel_start) >= inner_height || sel_start < *scroll_entry {
            *scroll_entry = sel_start;
        } else if sel_end > *scroll_entry + inner_height {
            *scroll_entry = sel_end.saturating_sub(inner_height);
        }
    }
    *scroll_entry = (*scroll_entry).min(max_scroll);
    let scroll_u16 = (*scroll_entry).min(u16::MAX as usize) as u16;

    let paragraph = Paragraph::new(lines)
        .block(block)
        .wrap(Wrap { trim: false })
        .scroll((scroll_u16, 0));
    frame.render_widget(paragraph, area);
}

fn render_inspector_pane(
    state: &mut KanbanViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let focused = state.focus == KanbanPaneFocus::Inspector;
    let border_style = if focused {
        Style::default()
            .fg(palette.focus_accent)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(palette.border)
    };
    let block = Block::default()
        .title(" Card Detail ")
        .borders(Borders::ALL)
        .border_style(border_style);
    let inner = block.inner(area);

    let Some(detail) = state
        .snapshot
        .as_ref()
        .and_then(|s| s.selected_card.as_ref())
        .cloned()
    else {
        let empty = Paragraph::new("Select a card to inspect details.")
            .block(block)
            .style(Style::default().fg(palette.text_muted));
        frame.render_widget(empty, area);
        return;
    };

    let (lines, selected_checklist_line_idx) =
        build_inspector_lines(&detail, state.selected_checklist_index, focused, palette);
    let inner_width = inner.width.max(1) as usize;
    let inner_height = inner.height.max(1) as usize;
    let mut total_visual = 0usize;
    let mut checklist_span: Option<(usize, usize)> = None;
    for (idx, line) in lines.iter().enumerate() {
        let start = total_visual;
        let rows = wrapped_line_rows(line, inner_width);
        total_visual = total_visual.saturating_add(rows);
        if selected_checklist_line_idx == Some(idx) {
            checklist_span = Some((start, total_visual));
        }
    }
    let max_scroll = total_visual.saturating_sub(inner_height);
    if focused {
        if let Some((sel_start, sel_end)) = checklist_span {
            if sel_end.saturating_sub(sel_start) >= inner_height
                || sel_start < state.inspector_scroll
            {
                state.inspector_scroll = sel_start;
            } else if sel_end > state.inspector_scroll + inner_height {
                state.inspector_scroll = sel_end.saturating_sub(inner_height);
            }
        }
    }
    state.inspector_scroll = state.inspector_scroll.min(max_scroll);
    let scroll_u16 = state.inspector_scroll.min(u16::MAX as usize) as u16;

    let paragraph = Paragraph::new(lines)
        .block(block)
        .wrap(Wrap { trim: false })
        .scroll((scroll_u16, 0));
    frame.render_widget(paragraph, area);
}

fn build_inspector_lines(
    detail: &KanbanCardDetailPayload,
    selected_checklist_index: usize,
    focused: bool,
    palette: &ResolvedPalette,
) -> (Vec<Line<'static>>, Option<usize>) {
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut selected_checklist_line_idx: Option<usize> = None;
    lines.push(Line::from(vec![
        Span::styled(
            format!("{} ", sanitize_display_line(&detail.display_id)),
            Style::default()
                .fg(palette.focus_accent)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            sanitize_display_line(&detail.title),
            Style::default()
                .fg(palette.text_primary)
                .add_modifier(Modifier::BOLD),
        ),
    ]));

    let mut meta = vec![format!("Status: {}", sanitize_display_line(&detail.status))];
    if !detail.priority.is_empty() {
        meta.push(format!(
            "Priority: {}",
            sanitize_display_line(&detail.priority)
        ));
    }
    if !detail.due_date.is_empty() {
        meta.push(format!("Due: {}", sanitize_display_line(&detail.due_date)));
    }
    lines.push(Line::from(Span::styled(
        meta.join(" · "),
        Style::default().fg(palette.text_muted),
    )));

    if !detail.labels.is_empty() {
        let lbls: Vec<String> = detail
            .labels
            .iter()
            .map(|l| format!("#{}", sanitize_display_line(l)))
            .collect();
        lines.push(Line::from(Span::styled(
            format!("Labels: {}", lbls.join(" ")),
            Style::default().fg(palette.value_fg),
        )));
    }
    if !detail.assignees.is_empty() {
        let people: Vec<String> = detail
            .assignees
            .iter()
            .map(|a| sanitize_display_line(a))
            .collect();
        lines.push(Line::from(Span::styled(
            format!("Assignees: {}", people.join(", ")),
            Style::default().fg(palette.text_muted),
        )));
    }
    if !detail.milestone.is_empty() {
        lines.push(Line::from(Span::styled(
            format!("Milestone: {}", sanitize_display_line(&detail.milestone)),
            Style::default().fg(palette.text_muted),
        )));
    }

    lines.push(Line::from(""));
    if detail.description.trim().is_empty() {
        lines.push(Line::from(Span::styled(
            "(No description)",
            Style::default().fg(palette.text_muted),
        )));
    } else {
        for raw_line in detail.description.lines() {
            lines.push(Line::from(Span::styled(
                sanitize_display_line(raw_line),
                Style::default().fg(palette.text_primary),
            )));
        }
    }

    if !detail.checklists.is_empty() {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            format!(
                "Checklist ({}/{} — x toggle):",
                detail.checklist_done, detail.checklist_total
            ),
            Style::default()
                .fg(palette.focus_accent)
                .add_modifier(Modifier::BOLD),
        )));
        for (idx, item) in detail.checklists.iter().enumerate() {
            let box_glyph = if item.checked { "[x]" } else { "[ ]" };
            let is_sel = idx == selected_checklist_index;
            let marker = if is_sel && focused { "▸ " } else { "  " };
            let style = if is_sel && focused {
                Style::default()
                    .fg(palette.focus_fg)
                    .bg(palette.focus_bg)
                    .add_modifier(Modifier::BOLD)
            } else if item.checked {
                Style::default().fg(palette.status_ready_readable)
            } else {
                Style::default().fg(palette.text_primary)
            };
            if is_sel {
                selected_checklist_line_idx = Some(lines.len());
            }
            lines.push(Line::from(Span::styled(
                format!("{marker}{box_glyph} {}", sanitize_display_line(&item.text)),
                style,
            )));
        }
    }

    (lines, selected_checklist_line_idx)
}

fn snapshot_contains_card(snapshot: &KanbanSnapshotResponse, card_id: &str) -> bool {
    snapshot
        .columns
        .iter()
        .any(|col| col.cards.iter().any(|card| card.card_id == card_id))
}

fn build_footer_actions(state: &KanbanViewState) -> Vec<(&'static str, &'static str)> {
    match &state.mode {
        KanbanInputMode::FilterEdit => vec![("Enter", "Apply"), ("Esc", "Cancel")],
        KanbanInputMode::BoardSwitch { .. } => {
            vec![("j/k", "Select"), ("Enter", "Switch"), ("Esc", "Cancel")]
        }
        KanbanInputMode::NewCard { .. } => vec![("Enter", "Create"), ("Esc", "Cancel")],
        KanbanInputMode::ConfirmArchive { .. } | KanbanInputMode::ConfirmDelete { .. } => {
            vec![("y/Enter", "Confirm"), ("Esc", "Cancel")]
        }
        KanbanInputMode::Normal => {
            let has_board = state.snapshot.as_ref().is_some_and(|s| s.has_board);
            let read_only = state
                .snapshot
                .as_ref()
                .is_some_and(|s| s.capabilities.read_only);
            let can_reorder = state
                .snapshot
                .as_ref()
                .is_some_and(|s| s.capabilities.can_reorder_cards);
            let has_checklist = state
                .snapshot
                .as_ref()
                .and_then(|s| s.selected_card.as_ref())
                .is_some_and(|d| !d.checklists.is_empty());

            if state.focus == KanbanPaneFocus::Inspector {
                let mut hints = vec![("j/k", "Scroll")];
                if !read_only && has_checklist {
                    hints.push(("x", "Toggle AC"));
                }
                hints.push(("Esc", "Board"));
                hints.push(("r", "Refresh"));
                hints
            } else if !has_board {
                vec![("n", "Bootstrap"), ("b", "Board"), ("r", "Refresh")]
            } else if read_only {
                vec![
                    ("h/l/j/k", "Nav"),
                    ("/", "Filter"),
                    ("b", "Board"),
                    ("r", "Refresh"),
                ]
            } else {
                let mut hints = vec![("h/l/j/k", "Nav"), ("H/L", "Move")];
                if can_reorder {
                    hints.push(("K/J", "Order"));
                }
                hints.push(("n", "New"));
                hints.push(("/", "Filter"));
                hints.push(("b", "Board"));
                hints
            }
        }
    }
}

/// Word-aware wrapped row count matching `Paragraph::wrap(Wrap { trim: false })`.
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

/// Compute wrapped visual line count for `Paragraph::wrap(Wrap { trim: false })`.
fn wrapped_visual_line_count(lines: &[Line<'_>], width: usize) -> usize {
    lines
        .iter()
        .map(|line| wrapped_line_rows(line, width))
        .sum()
}
