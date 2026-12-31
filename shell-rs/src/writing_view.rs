//! Pure Ratatui Writing (`F10`, route `writing`) destination view (ADR-385 Rule 5 Step 3).
//!
//! Renders Quiet (`ProseOnly`) and Workbench (`Split`/`Stacked`/`MainOnly`) modes across
//! all 4 Writing sections (`outline`, `story_bible`, `versions`, `trash`) strictly from
//! `WritingSnapshotResponse` using `ShellContract` `$ds-*` tokens and shared chrome.
//! Owns zero durable state (ADR-385 Rule 1).

use std::time::{Duration, Instant};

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
use crate::logs_view::{matches_binding_key, TransientNotice};
use crate::writing_protocol::{
    WritingChangedEvent, WritingCommandRequest, WritingCommandResponse, WritingSnapshotResponse,
    MAX_WRITING_BODY_BYTES, MAX_WRITING_QUERY_BYTES, MAX_WRITING_TEXT_BYTES, WRITING_BIBLE_KINDS,
    WRITING_MUTABLE_STATUSES, WRITING_SECTIONS, WRITING_STATUS_FILTERS,
};

const SPLIT_MIN_WIDTH: u16 = 100;
const SPLIT_MIN_HEIGHT: u16 = 16;
const STACKED_MIN_HEIGHT: u16 = 16;
const NOTICE_TTL: Duration = Duration::from_secs(5);
const MAX_TITLE_BYTES: usize = 256;
const MAX_LABEL_BYTES: usize = 160;
const MAX_SUMMARY_BYTES: usize = 512;

/// Focused pane inside the Writing Workbench layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WritingPaneFocus {
    #[default]
    Main,
    Prose,
}

/// Responsive layout mode for the Writing destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WritingLayoutMode {
    ProseOnly,
    Split,
    Stacked,
    MainOnly,
}

/// Compute the responsive Writing layout mode from content area dimensions and Writing mode.
pub fn writing_layout_mode(
    width: u16,
    height: u16,
    writing_mode: &str,
    prose_open: bool,
) -> WritingLayoutMode {
    if writing_mode == "quiet" {
        return WritingLayoutMode::ProseOnly;
    }
    if !prose_open {
        return WritingLayoutMode::MainOnly;
    }
    if width >= SPLIT_MIN_WIDTH && height >= SPLIT_MIN_HEIGHT {
        WritingLayoutMode::Split
    } else if height >= STACKED_MIN_HEIGHT {
        WritingLayoutMode::Stacked
    } else {
        WritingLayoutMode::MainOnly
    }
}

/// Transient inline modal state on the Writing view.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum WritingInputMode {
    #[default]
    Normal,
    FilterEdit {
        draft: String,
    },
    NewProject {
        draft_title: String,
    },
    NewManuscript {
        draft_title: String,
    },
    NewChapter {
        draft_title: String,
    },
    NewScene {
        draft_title: String,
    },
    RenameEntity {
        entity_kind: String,
        entity_id: String,
        expected_version: u64,
        draft_title: String,
    },
    EditScene {
        scene_id: String,
        expected_version: u64,
        draft_body: String,
    },
    NewVersion {
        scene_id: String,
        draft_label: String,
    },
    NewBibleEntry {
        bible_kind: String,
        field_index: usize, // 0 = name, 1 = summary
        draft_name: String,
        draft_summary: String,
    },
    ConfirmDeleteEntity {
        entity_kind: String,
        entity_id: String,
        expected_version: u64,
        title: String,
    },
    ConfirmDeleteBible {
        bible_kind: String,
        entry_id: String,
        expected_version: u64,
        name: String,
    },
    ConfirmRestoreVersion {
        scene_id: String,
        version_number: u64,
        expected_version: u64,
        label: String,
    },
    ConfirmRestoreTrash {
        trash_id: String,
        title: String,
    },
}

/// Outbound UI intent produced by `WritingViewState::handle_key_event`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WritingUiIntent {
    None,
    Quit,
    SwitchDestination(String),
    RequestSnapshot { refresh: bool },
    SendCommand(Box<WritingCommandRequest>),
}

/// Pure client-side state for the Ratatui Writing destination.
#[derive(Debug, Clone)]
pub struct WritingViewState {
    pub snapshot: Option<WritingSnapshotResponse>,
    pub pane_focus: WritingPaneFocus,
    pub last_layout_mode: WritingLayoutMode,
    pub prose_open: bool,
    pub prose_scroll: u16,
    pub rendered_prose_max_scroll: u16,
    pub input_mode: WritingInputMode,
    pub notice: Option<TransientNotice>,
    pub last_applied_revision: u64,
    pub latest_known_revision: u64,
    pub pending_reconcile: bool,
    pub needs_host_refresh: bool,
}

impl Default for WritingViewState {
    fn default() -> Self {
        Self::new()
    }
}

impl WritingViewState {
    pub fn new() -> Self {
        Self {
            snapshot: None,
            pane_focus: WritingPaneFocus::Main,
            last_layout_mode: WritingLayoutMode::Split,
            prose_open: true,
            prose_scroll: 0,
            rendered_prose_max_scroll: 0,
            input_mode: WritingInputMode::Normal,
            notice: None,
            last_applied_revision: 0,
            latest_known_revision: 0,
            pending_reconcile: false,
            needs_host_refresh: false,
        }
    }

    pub fn reset_transient_modals(&mut self) {
        self.input_mode = WritingInputMode::Normal;
    }

    pub fn set_notice(&mut self, notice: TransientNotice, now: Instant) {
        self.notice = Some(TransientNotice {
            expires_at: Some(now + NOTICE_TTL),
            ..notice
        });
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

    pub fn note_changed(&mut self, evt: &WritingChangedEvent) -> bool {
        if evt.revision > self.latest_known_revision {
            self.latest_known_revision = evt.revision;
        }
        if evt.revision > self.last_applied_revision {
            self.pending_reconcile = true;
            return true;
        }
        false
    }

    pub fn apply_snapshot(&mut self, snap: WritingSnapshotResponse) {
        self.apply_snapshot_with_refresh(snap, true);
    }

    pub fn apply_snapshot_with_refresh(&mut self, snap: WritingSnapshotResponse, is_refresh: bool) {
        if snap.revision < self.last_applied_revision {
            return;
        }
        if snap.revision > self.latest_known_revision {
            self.latest_known_revision = snap.revision;
        }
        let scene_changed = self
            .snapshot
            .as_ref()
            .map(|prev| {
                prev.selected_scene_id != snap.selected_scene_id
                    || prev.section != snap.section
                    || prev.backend != snap.backend
            })
            .unwrap_or(true);
        if scene_changed {
            self.prose_scroll = 0;
        }
        if snap.mode == "quiet" {
            self.pane_focus = WritingPaneFocus::Prose;
        }
        self.last_applied_revision = snap.revision;
        if is_refresh {
            self.needs_host_refresh = false;
        }
        self.pending_reconcile = self.latest_known_revision > snap.revision;
        self.reconcile_modal_against_snapshot(&snap);
        self.snapshot = Some(snap);
    }

    pub fn apply_command_response(&mut self, resp: WritingCommandResponse) {
        if resp.revision > self.latest_known_revision {
            self.latest_known_revision = resp.revision;
        }
        let is_refresh = resp.action == "refresh" || resp.action == "apply_nav_context";
        if let Some(snap) = resp.snapshot {
            self.apply_snapshot_with_refresh(snap, is_refresh);
        } else if resp.revision > self.last_applied_revision {
            self.pending_reconcile = true;
        }
        if !resp.accepted {
            let reason = resp
                .reason
                .unwrap_or_else(|| format!("Writing action '{}' was rejected.", resp.action));
            self.notice = Some(TransientNotice::error(sanitize_display_line(&reason)));
        }
    }

    fn reconcile_modal_against_snapshot(&mut self, snap: &WritingSnapshotResponse) {
        let prev_backend = self.snapshot.as_ref().map(|s| s.backend.as_str());
        let backend_changed = prev_backend.is_some_and(|b| b != snap.backend);
        if backend_changed && !matches!(self.input_mode, WritingInputMode::Normal) {
            self.input_mode = WritingInputMode::Normal;
            self.notice = Some(TransientNotice::info("Closed prompt: backend changed."));
            return;
        }
        let prev_project = self
            .snapshot
            .as_ref()
            .map(|s| s.selected_project_id.as_str());
        let project_changed = prev_project.is_some_and(|p| p != snap.selected_project_id);

        match &self.input_mode {
            WritingInputMode::Normal | WritingInputMode::FilterEdit { .. } => {}
            WritingInputMode::NewProject { .. } => {}
            WritingInputMode::NewManuscript { .. }
            | WritingInputMode::NewChapter { .. }
            | WritingInputMode::NewScene { .. }
                if snap.selected_project_id.is_empty()
                    || project_changed
                    || snap.section != "outline" =>
            {
                self.input_mode = WritingInputMode::Normal;
                self.notice = Some(TransientNotice::info(
                    "Closed outline prompt: project or section changed.",
                ));
            }
            WritingInputMode::RenameEntity {
                entity_kind,
                entity_id,
                ..
            } if snap.section != "outline"
                || !entity_exists_in_snapshot(snap, entity_kind, entity_id) =>
            {
                self.input_mode = WritingInputMode::Normal;
                self.notice = Some(TransientNotice::info(
                    "Closed rename prompt: target item is no longer active.",
                ));
            }
            WritingInputMode::EditScene { scene_id, .. }
                if snap.active_scene.as_ref().map(|s| s.scene_id.as_str())
                    != Some(scene_id.as_str()) =>
            {
                self.input_mode = WritingInputMode::Normal;
                self.notice = Some(TransientNotice::info(
                    "Closed scene editor: active scene changed.",
                ));
            }
            WritingInputMode::NewVersion { scene_id, .. }
                if !snap.capabilities.supports_versions || snap.selected_scene_id != *scene_id =>
            {
                self.input_mode = WritingInputMode::Normal;
                self.notice = Some(TransientNotice::info(
                    "Closed version prompt: target scene or capability changed.",
                ));
            }
            WritingInputMode::NewBibleEntry { .. }
                if !snap.capabilities.supports_story_bible
                    || snap.section != "story_bible"
                    || snap.selected_project_id.is_empty()
                    || project_changed =>
            {
                self.input_mode = WritingInputMode::Normal;
                self.notice = Some(TransientNotice::info(
                    "Closed Story Bible prompt: project, section, or capability changed.",
                ));
            }
            WritingInputMode::ConfirmDeleteEntity {
                entity_kind,
                entity_id,
                ..
            } if snap.section != "outline"
                || !entity_exists_in_snapshot(snap, entity_kind, entity_id) =>
            {
                self.input_mode = WritingInputMode::Normal;
                self.notice = Some(TransientNotice::info(
                    "Closed delete prompt: target item is no longer active.",
                ));
            }
            WritingInputMode::ConfirmDeleteBible {
                bible_kind,
                entry_id,
                ..
            } if !snap.capabilities.supports_story_bible
                || snap.section != "story_bible"
                || !snap
                    .bible_entries
                    .iter()
                    .any(|b| b.entry_id == *entry_id && b.kind == *bible_kind) =>
            {
                self.input_mode = WritingInputMode::Normal;
                self.notice = Some(TransientNotice::info(
                    "Closed delete prompt: Story Bible entry is no longer active.",
                ));
            }
            WritingInputMode::ConfirmRestoreVersion {
                scene_id,
                version_number,
                ..
            } if !snap.capabilities.supports_versions
                || snap.section != "versions"
                || snap.selected_scene_id != *scene_id
                || !snap
                    .versions
                    .iter()
                    .any(|v| v.version_number == *version_number) =>
            {
                self.input_mode = WritingInputMode::Normal;
                self.notice = Some(TransientNotice::info(
                    "Closed restore prompt: version is no longer active.",
                ));
            }
            WritingInputMode::ConfirmRestoreTrash { trash_id, .. }
                if !snap.capabilities.supports_trash_restore
                    || snap.section != "trash"
                    || !snap.trash.iter().any(|t| t.trash_id == *trash_id) =>
            {
                self.input_mode = WritingInputMode::Normal;
                self.notice = Some(TransientNotice::info(
                    "Closed restore prompt: trash item is no longer active.",
                ));
            }
            _ => {}
        }
    }

    pub fn handle_key_event(
        &mut self,
        event: KeyEvent,
        contract: &ShellContract,
        now: Instant,
    ) -> WritingUiIntent {
        if event.kind == KeyEventKind::Release {
            return WritingUiIntent::None;
        }
        self.expire_notice_if_needed(now);

        // Global quit & destination shortcuts always take precedence over open modals.
        let quit_key = contract
            .keybindings
            .global
            .iter()
            .find(|b| b.action == "quit")
            .map_or("ctrl+q", |b| b.key.as_str());
        if matches_binding_key(&event, quit_key) {
            self.input_mode = WritingInputMode::Normal;
            return WritingUiIntent::Quit;
        }
        if let Some(dest) = resolve_destination_shortcut(event, contract) {
            self.input_mode = WritingInputMode::Normal;
            if dest == "writing" {
                return WritingUiIntent::None;
            }
            return WritingUiIntent::SwitchDestination(dest.to_string());
        }
        if matches!(event.code, KeyCode::Char('c') | KeyCode::Char('C'))
            && event.modifiers.contains(KeyModifiers::CONTROL)
            && !event.modifiers.contains(KeyModifiers::ALT)
        {
            if !matches!(self.input_mode, WritingInputMode::Normal) {
                self.input_mode = WritingInputMode::Normal;
                self.set_notice(TransientNotice::info("Cancelled."), now);
                return WritingUiIntent::None;
            }
            return WritingUiIntent::Quit;
        }

        if !matches!(self.input_mode, WritingInputMode::Normal) {
            return self.handle_modal_key(event, now);
        }

        let no_ctrl_alt = !event
            .modifiers
            .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT);

        // Focus switching (Tab / F6) only when both panes are actually visible.
        if (event.code == KeyCode::Tab || event.code == KeyCode::F(6)) && no_ctrl_alt {
            if let Some(snap) = &self.snapshot {
                let both_panes_visible = snap.mode != "quiet"
                    && self.prose_open
                    && matches!(
                        self.last_layout_mode,
                        WritingLayoutMode::Split | WritingLayoutMode::Stacked
                    );
                if both_panes_visible {
                    self.pane_focus = match self.pane_focus {
                        WritingPaneFocus::Main => WritingPaneFocus::Prose,
                        WritingPaneFocus::Prose => WritingPaneFocus::Main,
                    };
                }
            }
            return WritingUiIntent::None;
        }

        // Scroll in Prose pane (or Quiet mode) — never trap keys on an unrendered prose pane.
        let prose_focused = self.snapshot.as_ref().is_some_and(|s| s.mode == "quiet")
            || (self.pane_focus == WritingPaneFocus::Prose
                && self.prose_open
                && matches!(
                    self.last_layout_mode,
                    WritingLayoutMode::Split | WritingLayoutMode::Stacked
                ));

        if prose_focused {
            match event.code {
                KeyCode::Down | KeyCode::Char('j') if no_ctrl_alt => {
                    self.prose_scroll = self
                        .prose_scroll
                        .saturating_add(1)
                        .min(self.rendered_prose_max_scroll);
                    return WritingUiIntent::None;
                }
                KeyCode::Up | KeyCode::Char('k') if no_ctrl_alt => {
                    self.prose_scroll = self.prose_scroll.saturating_sub(1);
                    return WritingUiIntent::None;
                }
                KeyCode::PageDown if no_ctrl_alt => {
                    self.prose_scroll = self
                        .prose_scroll
                        .saturating_add(8)
                        .min(self.rendered_prose_max_scroll);
                    return WritingUiIntent::None;
                }
                KeyCode::PageUp if no_ctrl_alt => {
                    self.prose_scroll = self.prose_scroll.saturating_sub(8);
                    return WritingUiIntent::None;
                }
                KeyCode::Home | KeyCode::Char('g') if no_ctrl_alt => {
                    self.prose_scroll = 0;
                    return WritingUiIntent::None;
                }
                KeyCode::End | KeyCode::Char('G') if no_ctrl_alt => {
                    self.prose_scroll = self.rendered_prose_max_scroll;
                    return WritingUiIntent::None;
                }
                _ => {}
            }
        }

        let Some(snap) = self.snapshot.clone() else {
            if matches!(event.code, KeyCode::Char('R')) && no_ctrl_alt {
                return WritingUiIntent::RequestSnapshot { refresh: true };
            }
            return WritingUiIntent::None;
        };

        // Main-list navigation when Main is focused in Workbench mode
        if !prose_focused && no_ctrl_alt {
            match event.code {
                KeyCode::Down | KeyCode::Char('j') => {
                    return WritingUiIntent::SendCommand(Box::new(WritingCommandRequest {
                        action: "move_selection".into(),
                        delta: Some(1),
                        ..WritingCommandRequest::default()
                    }));
                }
                KeyCode::Up | KeyCode::Char('k') => {
                    return WritingUiIntent::SendCommand(Box::new(WritingCommandRequest {
                        action: "move_selection".into(),
                        delta: Some(-1),
                        ..WritingCommandRequest::default()
                    }));
                }
                KeyCode::PageDown => {
                    return WritingUiIntent::SendCommand(Box::new(WritingCommandRequest {
                        action: "move_selection".into(),
                        delta: Some(8),
                        ..WritingCommandRequest::default()
                    }));
                }
                KeyCode::PageUp => {
                    return WritingUiIntent::SendCommand(Box::new(WritingCommandRequest {
                        action: "move_selection".into(),
                        delta: Some(-8),
                        ..WritingCommandRequest::default()
                    }));
                }
                _ => {}
            }
        }

        if !no_ctrl_alt {
            return WritingUiIntent::None;
        }

        match event.code {
            KeyCode::Char('1') => set_section_cmd("outline"),
            KeyCode::Char('2') => set_section_cmd("story_bible"),
            KeyCode::Char('3') => set_section_cmd("versions"),
            KeyCode::Char('4') => set_section_cmd("trash"),
            KeyCode::Char('q') => {
                let next_mode = if snap.mode == "quiet" {
                    "workbench"
                } else {
                    "quiet"
                };
                if next_mode == "workbench" {
                    self.pane_focus = WritingPaneFocus::Main;
                }
                WritingUiIntent::SendCommand(Box::new(WritingCommandRequest {
                    action: "set_mode".into(),
                    mode: Some(next_mode.into()),
                    ..WritingCommandRequest::default()
                }))
            }
            KeyCode::Char('i') => {
                if snap.mode != "quiet" {
                    self.prose_open = !self.prose_open;
                    if !self.prose_open {
                        self.pane_focus = WritingPaneFocus::Main;
                    }
                }
                WritingUiIntent::None
            }
            KeyCode::Char('b') => {
                if !snap.capabilities.can_switch_backend {
                    self.set_notice(
                        TransientNotice::info("Server writing backend is not configured."),
                        now,
                    );
                    return WritingUiIntent::None;
                }
                let next_backend = if snap.backend == "local" {
                    "server"
                } else {
                    "local"
                };
                WritingUiIntent::SendCommand(Box::new(WritingCommandRequest {
                    action: "switch_backend".into(),
                    backend: Some(next_backend.into()),
                    ..WritingCommandRequest::default()
                }))
            }
            KeyCode::Char('R') => WritingUiIntent::RequestSnapshot { refresh: true },
            KeyCode::Char('/') => {
                self.input_mode = WritingInputMode::FilterEdit {
                    draft: snap.filter_query.clone(),
                };
                WritingUiIntent::None
            }
            KeyCode::Char('c') => {
                if has_active_filters(&snap) {
                    WritingUiIntent::SendCommand(Box::new(WritingCommandRequest {
                        action: "clear_filters".into(),
                        ..WritingCommandRequest::default()
                    }))
                } else {
                    WritingUiIntent::None
                }
            }
            KeyCode::Char('v') => {
                let idx = WRITING_STATUS_FILTERS
                    .iter()
                    .position(|s| *s == snap.status_filter)
                    .unwrap_or(0);
                let next_status = WRITING_STATUS_FILTERS[(idx + 1) % WRITING_STATUS_FILTERS.len()];
                WritingUiIntent::SendCommand(Box::new(WritingCommandRequest {
                    action: "set_filter".into(),
                    status_filter: Some(next_status.into()),
                    ..WritingCommandRequest::default()
                }))
            }
            KeyCode::Char('P') => {
                if snap.projects.len() < 2 {
                    return WritingUiIntent::None;
                }
                let idx = snap
                    .projects
                    .iter()
                    .position(|p| p.project_id == snap.selected_project_id)
                    .unwrap_or(0);
                let next = &snap.projects[(idx + 1) % snap.projects.len()];
                WritingUiIntent::SendCommand(Box::new(WritingCommandRequest {
                    action: "select_project".into(),
                    project_id: Some(next.project_id.clone()),
                    ..WritingCommandRequest::default()
                }))
            }
            KeyCode::Char('e') => {
                if let Some(sc) = &snap.active_scene {
                    self.input_mode = WritingInputMode::EditScene {
                        scene_id: sc.scene_id.clone(),
                        expected_version: sc.version,
                        draft_body: sc.body_markdown.clone(),
                    };
                } else {
                    self.set_notice(TransientNotice::info("No active scene to edit."), now);
                }
                WritingUiIntent::None
            }
            KeyCode::Char('t') => {
                if let Some(sc) = &snap.active_scene {
                    let idx = WRITING_MUTABLE_STATUSES
                        .iter()
                        .position(|s| *s == sc.status)
                        .unwrap_or(0);
                    let next_st =
                        WRITING_MUTABLE_STATUSES[(idx + 1) % WRITING_MUTABLE_STATUSES.len()];
                    WritingUiIntent::SendCommand(Box::new(WritingCommandRequest {
                        action: "set_scene_status".into(),
                        scene_id: Some(sc.scene_id.clone()),
                        status: Some(next_st.into()),
                        expected_version: Some(sc.version),
                        ..WritingCommandRequest::default()
                    }))
                } else {
                    WritingUiIntent::None
                }
            }
            KeyCode::Char('p') => {
                self.input_mode = WritingInputMode::NewProject {
                    draft_title: String::new(),
                };
                WritingUiIntent::None
            }
            KeyCode::Char('m')
                if snap.section == "outline" && !snap.selected_project_id.is_empty() =>
            {
                self.input_mode = WritingInputMode::NewManuscript {
                    draft_title: String::new(),
                };
                WritingUiIntent::None
            }
            KeyCode::Char('h')
                if snap.section == "outline" && !snap.selected_project_id.is_empty() =>
            {
                self.input_mode = WritingInputMode::NewChapter {
                    draft_title: String::new(),
                };
                WritingUiIntent::None
            }
            KeyCode::Char('s')
                if snap.section == "outline" && !snap.selected_project_id.is_empty() =>
            {
                self.input_mode = WritingInputMode::NewScene {
                    draft_title: String::new(),
                };
                WritingUiIntent::None
            }
            KeyCode::Char('n') => match snap.section.as_str() {
                "outline" => {
                    if snap.selected_project_id.is_empty() {
                        self.input_mode = WritingInputMode::NewProject {
                            draft_title: String::new(),
                        };
                    } else {
                        self.input_mode = WritingInputMode::NewScene {
                            draft_title: String::new(),
                        };
                    }
                    WritingUiIntent::None
                }
                "story_bible" => {
                    if !snap.capabilities.supports_story_bible {
                        self.set_notice(
                            TransientNotice::info("Story Bible is unavailable on this backend."),
                            now,
                        );
                    } else if snap.selected_project_id.is_empty() {
                        self.set_notice(
                            TransientNotice::info("Create or select a project first."),
                            now,
                        );
                    } else {
                        self.input_mode = WritingInputMode::NewBibleEntry {
                            bible_kind: snap.selected_bible_kind.clone(),
                            field_index: 0,
                            draft_name: String::new(),
                            draft_summary: String::new(),
                        };
                    }
                    WritingUiIntent::None
                }
                "versions" => {
                    if !snap.capabilities.supports_versions {
                        self.set_notice(
                            TransientNotice::info(
                                "Version history is unavailable on this backend.",
                            ),
                            now,
                        );
                    } else if snap.selected_scene_id.is_empty() {
                        self.set_notice(TransientNotice::info("Select a scene to snapshot."), now);
                    } else {
                        self.input_mode = WritingInputMode::NewVersion {
                            scene_id: snap.selected_scene_id.clone(),
                            draft_label: String::new(),
                        };
                    }
                    WritingUiIntent::None
                }
                _ => WritingUiIntent::None,
            },
            KeyCode::Char('o') if snap.section == "story_bible" => {
                let idx = WRITING_BIBLE_KINDS
                    .iter()
                    .position(|k| *k == snap.selected_bible_kind)
                    .unwrap_or(0);
                let next_kind = WRITING_BIBLE_KINDS[(idx + 1) % WRITING_BIBLE_KINDS.len()];
                WritingUiIntent::SendCommand(Box::new(WritingCommandRequest {
                    action: "set_bible_kind".into(),
                    bible_kind: Some(next_kind.into()),
                    ..WritingCommandRequest::default()
                }))
            }
            KeyCode::Char('r') if snap.section == "outline" => {
                if let Some(row) = snap
                    .outline
                    .iter()
                    .find(|r| r.row_id == snap.selected_outline_row_id)
                {
                    if row.kind != "unassigned_chapters" {
                        self.input_mode = WritingInputMode::RenameEntity {
                            entity_kind: row.kind.clone(),
                            entity_id: row.entity_id.clone(),
                            expected_version: row.version,
                            draft_title: row.title.clone(),
                        };
                    }
                } else if let Some(proj) = snap
                    .projects
                    .iter()
                    .find(|p| p.project_id == snap.selected_project_id)
                {
                    self.input_mode = WritingInputMode::RenameEntity {
                        entity_kind: "project".into(),
                        entity_id: proj.project_id.clone(),
                        expected_version: proj.version,
                        draft_title: proj.title.clone(),
                    };
                }
                WritingUiIntent::None
            }
            KeyCode::Char('d') => match snap.section.as_str() {
                "outline" => {
                    if let Some(row) = snap
                        .outline
                        .iter()
                        .find(|r| r.row_id == snap.selected_outline_row_id)
                    {
                        if row.kind != "unassigned_chapters" {
                            self.input_mode = WritingInputMode::ConfirmDeleteEntity {
                                entity_kind: row.kind.clone(),
                                entity_id: row.entity_id.clone(),
                                expected_version: row.version,
                                title: row.title.clone(),
                            };
                        }
                    }
                    WritingUiIntent::None
                }
                "story_bible" if snap.capabilities.supports_story_bible => {
                    if let Some(entry) = snap
                        .bible_entries
                        .iter()
                        .find(|b| b.entry_id == snap.selected_bible_id)
                    {
                        self.input_mode = WritingInputMode::ConfirmDeleteBible {
                            bible_kind: entry.kind.clone(),
                            entry_id: entry.entry_id.clone(),
                            expected_version: entry.version,
                            name: entry.name.clone(),
                        };
                    }
                    WritingUiIntent::None
                }
                _ => WritingUiIntent::None,
            },
            KeyCode::Enter => match snap.section.as_str() {
                "outline" if !prose_focused => {
                    if let Some(row) = snap
                        .outline
                        .iter()
                        .find(|r| r.row_id == snap.selected_outline_row_id)
                    {
                        if row.kind == "scene" {
                            self.prose_open = true;
                            if matches!(
                                self.last_layout_mode,
                                WritingLayoutMode::Split | WritingLayoutMode::Stacked
                            ) {
                                self.pane_focus = WritingPaneFocus::Prose;
                            }
                        }
                    }
                    WritingUiIntent::None
                }
                "versions" if snap.capabilities.supports_versions => {
                    if let (Some(sc), Some(vnum)) =
                        (&snap.active_scene, snap.selected_version_number)
                    {
                        if let Some(ver) = snap.versions.iter().find(|v| v.version_number == vnum) {
                            self.input_mode = WritingInputMode::ConfirmRestoreVersion {
                                scene_id: sc.scene_id.clone(),
                                version_number: ver.version_number,
                                expected_version: sc.version,
                                label: if ver.label.is_empty() {
                                    format!("v{}", ver.version_number)
                                } else {
                                    format!("v{} ({})", ver.version_number, ver.label)
                                },
                            };
                        }
                    }
                    WritingUiIntent::None
                }
                "trash" if snap.capabilities.supports_trash_restore => {
                    if let Some(item) = snap
                        .trash
                        .iter()
                        .find(|t| t.trash_id == snap.selected_trash_id)
                    {
                        self.input_mode = WritingInputMode::ConfirmRestoreTrash {
                            trash_id: item.trash_id.clone(),
                            title: item.title.clone(),
                        };
                    }
                    WritingUiIntent::None
                }
                _ => WritingUiIntent::None,
            },
            _ => WritingUiIntent::None,
        }
    }

    fn handle_modal_key(&mut self, event: KeyEvent, now: Instant) -> WritingUiIntent {
        let no_ctrl_alt = !event
            .modifiers
            .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT);

        if event.code == KeyCode::Esc && no_ctrl_alt {
            self.input_mode = WritingInputMode::Normal;
            return WritingUiIntent::None;
        }

        let current = self.input_mode.clone();
        match current {
            WritingInputMode::Normal => WritingUiIntent::None,
            WritingInputMode::FilterEdit { mut draft } => match event.code {
                KeyCode::Enter if no_ctrl_alt => {
                    self.input_mode = WritingInputMode::Normal;
                    WritingUiIntent::SendCommand(Box::new(WritingCommandRequest {
                        action: "set_filter".into(),
                        query: Some(draft),
                        ..WritingCommandRequest::default()
                    }))
                }
                KeyCode::Backspace if no_ctrl_alt => {
                    draft.pop();
                    self.input_mode = WritingInputMode::FilterEdit { draft };
                    WritingUiIntent::None
                }
                KeyCode::Char(ch) if no_ctrl_alt => {
                    push_safe_char(&mut draft, ch, MAX_WRITING_QUERY_BYTES, false);
                    self.input_mode = WritingInputMode::FilterEdit { draft };
                    WritingUiIntent::None
                }
                _ => WritingUiIntent::None,
            },
            WritingInputMode::NewProject { mut draft_title } => self.handle_single_title_modal(
                event,
                now,
                &mut draft_title,
                "create_project",
                |d| WritingInputMode::NewProject { draft_title: d },
            ),
            WritingInputMode::NewManuscript { mut draft_title } => self.handle_single_title_modal(
                event,
                now,
                &mut draft_title,
                "create_manuscript",
                |d| WritingInputMode::NewManuscript { draft_title: d },
            ),
            WritingInputMode::NewChapter { mut draft_title } => self.handle_single_title_modal(
                event,
                now,
                &mut draft_title,
                "create_chapter",
                |d| WritingInputMode::NewChapter { draft_title: d },
            ),
            WritingInputMode::NewScene { mut draft_title } => {
                self.handle_single_title_modal(event, now, &mut draft_title, "create_scene", |d| {
                    WritingInputMode::NewScene { draft_title: d }
                })
            }
            WritingInputMode::RenameEntity {
                entity_kind,
                entity_id,
                expected_version,
                mut draft_title,
            } => match event.code {
                KeyCode::Enter if no_ctrl_alt => {
                    if draft_title.trim().is_empty() {
                        self.set_notice(TransientNotice::error("Title cannot be empty."), now);
                        return WritingUiIntent::None;
                    }
                    self.input_mode = WritingInputMode::Normal;
                    WritingUiIntent::SendCommand(Box::new(WritingCommandRequest {
                        action: "rename_entity".into(),
                        entity_kind: Some(entity_kind),
                        entity_id: Some(entity_id),
                        title: Some(draft_title),
                        expected_version: Some(expected_version),
                        ..WritingCommandRequest::default()
                    }))
                }
                KeyCode::Backspace if no_ctrl_alt => {
                    draft_title.pop();
                    self.input_mode = WritingInputMode::RenameEntity {
                        entity_kind,
                        entity_id,
                        expected_version,
                        draft_title,
                    };
                    WritingUiIntent::None
                }
                KeyCode::Char(ch) if no_ctrl_alt => {
                    push_safe_char(&mut draft_title, ch, MAX_TITLE_BYTES, false);
                    self.input_mode = WritingInputMode::RenameEntity {
                        entity_kind,
                        entity_id,
                        expected_version,
                        draft_title,
                    };
                    WritingUiIntent::None
                }
                _ => WritingUiIntent::None,
            },
            WritingInputMode::EditScene {
                scene_id,
                expected_version,
                mut draft_body,
            } => match event.code {
                KeyCode::Enter
                    if event.modifiers.contains(KeyModifiers::ALT)
                        && !event.modifiers.contains(KeyModifiers::CONTROL) =>
                {
                    push_safe_char(&mut draft_body, '\n', MAX_WRITING_BODY_BYTES, true);
                    self.input_mode = WritingInputMode::EditScene {
                        scene_id,
                        expected_version,
                        draft_body,
                    };
                    WritingUiIntent::None
                }
                KeyCode::Enter if no_ctrl_alt => {
                    self.input_mode = WritingInputMode::Normal;
                    WritingUiIntent::SendCommand(Box::new(WritingCommandRequest {
                        action: "save_scene".into(),
                        scene_id: Some(scene_id),
                        body_markdown: Some(draft_body),
                        expected_version: Some(expected_version),
                        ..WritingCommandRequest::default()
                    }))
                }
                KeyCode::Backspace if no_ctrl_alt => {
                    draft_body.pop();
                    self.input_mode = WritingInputMode::EditScene {
                        scene_id,
                        expected_version,
                        draft_body,
                    };
                    WritingUiIntent::None
                }
                KeyCode::Char(ch) if no_ctrl_alt => {
                    push_safe_char(&mut draft_body, ch, MAX_WRITING_BODY_BYTES, true);
                    self.input_mode = WritingInputMode::EditScene {
                        scene_id,
                        expected_version,
                        draft_body,
                    };
                    WritingUiIntent::None
                }
                _ => WritingUiIntent::None,
            },
            WritingInputMode::NewVersion {
                scene_id,
                mut draft_label,
            } => match event.code {
                KeyCode::Enter if no_ctrl_alt => {
                    self.input_mode = WritingInputMode::Normal;
                    let label = if draft_label.trim().is_empty() {
                        None
                    } else {
                        Some(draft_label)
                    };
                    WritingUiIntent::SendCommand(Box::new(WritingCommandRequest {
                        action: "create_version".into(),
                        scene_id: Some(scene_id),
                        label,
                        ..WritingCommandRequest::default()
                    }))
                }
                KeyCode::Backspace if no_ctrl_alt => {
                    draft_label.pop();
                    self.input_mode = WritingInputMode::NewVersion {
                        scene_id,
                        draft_label,
                    };
                    WritingUiIntent::None
                }
                KeyCode::Char(ch) if no_ctrl_alt => {
                    push_safe_char(&mut draft_label, ch, MAX_LABEL_BYTES, false);
                    self.input_mode = WritingInputMode::NewVersion {
                        scene_id,
                        draft_label,
                    };
                    WritingUiIntent::None
                }
                _ => WritingUiIntent::None,
            },
            WritingInputMode::NewBibleEntry {
                bible_kind,
                field_index,
                mut draft_name,
                mut draft_summary,
            } => match event.code {
                KeyCode::Tab if no_ctrl_alt => {
                    self.input_mode = WritingInputMode::NewBibleEntry {
                        bible_kind,
                        field_index: (field_index + 1) % 2,
                        draft_name,
                        draft_summary,
                    };
                    WritingUiIntent::None
                }
                KeyCode::Enter if no_ctrl_alt => {
                    if draft_name.trim().is_empty() {
                        self.set_notice(TransientNotice::error("Entry name is required."), now);
                        return WritingUiIntent::None;
                    }
                    self.input_mode = WritingInputMode::Normal;
                    let summary = if draft_summary.trim().is_empty() {
                        None
                    } else {
                        Some(draft_summary)
                    };
                    WritingUiIntent::SendCommand(Box::new(WritingCommandRequest {
                        action: "create_bible_entry".into(),
                        bible_kind: Some(bible_kind),
                        name: Some(draft_name),
                        summary,
                        ..WritingCommandRequest::default()
                    }))
                }
                KeyCode::Backspace if no_ctrl_alt => {
                    if field_index == 0 {
                        draft_name.pop();
                    } else {
                        draft_summary.pop();
                    }
                    self.input_mode = WritingInputMode::NewBibleEntry {
                        bible_kind,
                        field_index,
                        draft_name,
                        draft_summary,
                    };
                    WritingUiIntent::None
                }
                KeyCode::Char(ch) if no_ctrl_alt => {
                    if field_index == 0 {
                        push_safe_char(&mut draft_name, ch, MAX_TITLE_BYTES, false);
                    } else {
                        push_safe_char(&mut draft_summary, ch, MAX_SUMMARY_BYTES, false);
                    }
                    self.input_mode = WritingInputMode::NewBibleEntry {
                        bible_kind,
                        field_index,
                        draft_name,
                        draft_summary,
                    };
                    WritingUiIntent::None
                }
                _ => WritingUiIntent::None,
            },
            WritingInputMode::ConfirmDeleteEntity {
                entity_kind,
                entity_id,
                expected_version,
                ..
            } => match event.code {
                KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter if no_ctrl_alt => {
                    self.input_mode = WritingInputMode::Normal;
                    WritingUiIntent::SendCommand(Box::new(WritingCommandRequest {
                        action: "delete_entity".into(),
                        entity_kind: Some(entity_kind),
                        entity_id: Some(entity_id),
                        expected_version: Some(expected_version),
                        ..WritingCommandRequest::default()
                    }))
                }
                KeyCode::Char('n') | KeyCode::Char('N') if no_ctrl_alt => {
                    self.input_mode = WritingInputMode::Normal;
                    WritingUiIntent::None
                }
                _ => WritingUiIntent::None,
            },
            WritingInputMode::ConfirmDeleteBible {
                bible_kind,
                entry_id,
                expected_version,
                ..
            } => match event.code {
                KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter if no_ctrl_alt => {
                    self.input_mode = WritingInputMode::Normal;
                    WritingUiIntent::SendCommand(Box::new(WritingCommandRequest {
                        action: "delete_bible_entry".into(),
                        bible_kind: Some(bible_kind),
                        entry_id: Some(entry_id),
                        expected_version: Some(expected_version),
                        ..WritingCommandRequest::default()
                    }))
                }
                KeyCode::Char('n') | KeyCode::Char('N') if no_ctrl_alt => {
                    self.input_mode = WritingInputMode::Normal;
                    WritingUiIntent::None
                }
                _ => WritingUiIntent::None,
            },
            WritingInputMode::ConfirmRestoreVersion {
                scene_id,
                version_number,
                expected_version,
                ..
            } => match event.code {
                KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter if no_ctrl_alt => {
                    self.input_mode = WritingInputMode::Normal;
                    WritingUiIntent::SendCommand(Box::new(WritingCommandRequest {
                        action: "restore_version".into(),
                        scene_id: Some(scene_id),
                        version_number: Some(version_number),
                        expected_version: Some(expected_version),
                        ..WritingCommandRequest::default()
                    }))
                }
                KeyCode::Char('n') | KeyCode::Char('N') if no_ctrl_alt => {
                    self.input_mode = WritingInputMode::Normal;
                    WritingUiIntent::None
                }
                _ => WritingUiIntent::None,
            },
            WritingInputMode::ConfirmRestoreTrash { trash_id, .. } => match event.code {
                KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter if no_ctrl_alt => {
                    self.input_mode = WritingInputMode::Normal;
                    WritingUiIntent::SendCommand(Box::new(WritingCommandRequest {
                        action: "restore_trash".into(),
                        trash_id: Some(trash_id),
                        ..WritingCommandRequest::default()
                    }))
                }
                KeyCode::Char('n') | KeyCode::Char('N') if no_ctrl_alt => {
                    self.input_mode = WritingInputMode::Normal;
                    WritingUiIntent::None
                }
                _ => WritingUiIntent::None,
            },
        }
    }

    fn handle_single_title_modal<F>(
        &mut self,
        event: KeyEvent,
        now: Instant,
        draft: &mut String,
        action: &str,
        rebuild: F,
    ) -> WritingUiIntent
    where
        F: FnOnce(String) -> WritingInputMode,
    {
        let no_ctrl_alt = !event
            .modifiers
            .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT);
        match event.code {
            KeyCode::Enter if no_ctrl_alt => {
                if draft.trim().is_empty() {
                    self.set_notice(TransientNotice::error("Title is required."), now);
                    return WritingUiIntent::None;
                }
                self.input_mode = WritingInputMode::Normal;
                WritingUiIntent::SendCommand(Box::new(WritingCommandRequest {
                    action: action.to_string(),
                    title: Some(draft.clone()),
                    ..WritingCommandRequest::default()
                }))
            }
            KeyCode::Backspace if no_ctrl_alt => {
                draft.pop();
                self.input_mode = rebuild(draft.clone());
                WritingUiIntent::None
            }
            KeyCode::Char(ch) if no_ctrl_alt => {
                push_safe_char(
                    draft,
                    ch,
                    MAX_TITLE_BYTES.min(MAX_WRITING_TEXT_BYTES),
                    false,
                );
                self.input_mode = rebuild(draft.clone());
                WritingUiIntent::None
            }
            _ => WritingUiIntent::None,
        }
    }
}

fn set_section_cmd(section: &str) -> WritingUiIntent {
    WritingUiIntent::SendCommand(Box::new(WritingCommandRequest {
        action: "set_section".into(),
        section: Some(section.into()),
        ..WritingCommandRequest::default()
    }))
}

fn entity_exists_in_snapshot(
    snap: &WritingSnapshotResponse,
    entity_kind: &str,
    entity_id: &str,
) -> bool {
    if entity_kind == "project" {
        return snap.projects.iter().any(|p| p.project_id == entity_id);
    }
    snap.outline
        .iter()
        .any(|r| r.kind == entity_kind && r.entity_id == entity_id)
}

fn has_active_filters(snap: &WritingSnapshotResponse) -> bool {
    !snap.filter_query.is_empty() || snap.status_filter != "all"
}

fn push_safe_char(buf: &mut String, ch: char, max_bytes: usize, allow_newline: bool) {
    let code = ch as u32;
    if allow_newline && (ch == '\n' || ch == '\t') {
        if buf.len() + ch.len_utf8() <= max_bytes {
            buf.push(ch);
        }
        return;
    }
    if code < 0x20 || code == 0x7F || (0x80..=0x9F).contains(&code) {
        return;
    }
    if buf.len() + ch.len_utf8() <= max_bytes {
        buf.push(ch);
    }
}

/// Strip ANSI CSI/OSC sequences and C0/DEL/C1 controls for single-line display.
pub fn sanitize_display_line(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            match chars.peek() {
                Some('[') => {
                    chars.next();
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                Some(']') | Some('P') | Some('_') | Some('^') | Some('X') => {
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
        let code = ch as u32;
        if code == 0x9B {
            for c in chars.by_ref() {
                if ('@'..='~').contains(&c) {
                    break;
                }
            }
            continue;
        }
        if code == 0x9D {
            while let Some(c) = chars.next() {
                if c == '\x07' || (c as u32) == 0x9C {
                    break;
                }
                if c == '\x1b' && chars.peek() == Some(&'\\') {
                    chars.next();
                    break;
                }
            }
            continue;
        }
        if ch == '\n' || ch == '\r' || ch == '\t' {
            out.push(' ');
            continue;
        }
        if code < 0x20 || code == 0x7F || (0x80..=0x9F).contains(&code) {
            continue;
        }
        out.push(ch);
    }
    out
}

fn sanitize_multiline_lines(input: &str) -> Vec<String> {
    input
        .replace("\r\n", "\n")
        .replace('\r', "\n")
        .split('\n')
        .map(sanitize_display_line)
        .collect()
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

/// Render Writing standalone (no global attention badge).
pub fn render_writing_view(
    state: &mut WritingViewState,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
) {
    render_writing_view_with_attention(state, None, contract, palette, frame);
}

/// Render Writing with an optional global shell attention badge.
pub fn render_writing_view_with_attention(
    state: &mut WritingViewState,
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
        WritingInputMode::Normal => 0,
        WritingInputMode::NewBibleEntry { .. } => 4,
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
        "writing",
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
    state: &WritingViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let Some(snap) = &state.snapshot else {
        let loading = Paragraph::new(Line::from(Span::styled(
            "Writing · waiting for host snapshot...",
            Style::default().fg(palette.text_muted),
        )));
        frame.render_widget(loading, area);
        return;
    };

    let tabs: Vec<Span> = WRITING_SECTIONS
        .iter()
        .enumerate()
        .flat_map(|(idx, sec)| {
            let active = snap.section == *sec;
            let label = match *sec {
                "outline" => "1:Outline",
                "story_bible" => "2:Bible",
                "versions" => "3:Versions",
                "trash" => "4:Trash",
                other => other,
            };
            let style = if active {
                Style::default()
                    .fg(palette.focus_accent)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(palette.text_muted)
            };
            let mut spans = vec![Span::styled(label, style)];
            if idx + 1 < WRITING_SECTIONS.len() {
                spans.push(Span::raw("  "));
            }
            spans
        })
        .collect();

    let mut line1 = tabs;
    line1.push(Span::raw("  │  "));
    line1.push(Span::styled(
        format!("[{} · {}]", snap.backend, snap.mode),
        Style::default().fg(palette.text_muted),
    ));
    if !snap.error_message.is_empty() {
        line1.push(Span::raw("  "));
        line1.push(Span::styled(
            format!("ERR: {}", sanitize_display_line(&snap.error_message)),
            Style::default().fg(palette.status_error_readable),
        ));
    }

    let mut chips: Vec<String> = Vec::new();
    if let Some(proj) = snap
        .projects
        .iter()
        .find(|p| p.project_id == snap.selected_project_id)
    {
        chips.push(format!("Project: {}", sanitize_display_line(&proj.title)));
    }
    chips.push(format!(
        "Words: {}{}",
        snap.overview.total_words,
        if snap.overview.target_words > 0 {
            format!("/{}", snap.overview.target_words)
        } else {
            String::new()
        }
    ));
    if !snap.filter_query.is_empty() {
        chips.push(format!(
            "filter:{}",
            sanitize_display_line(&snap.filter_query)
        ));
    }
    if snap.status_filter != "all" {
        chips.push(format!("status:{}", snap.status_filter));
    }
    if !snap.warnings.is_empty() {
        chips.push(format!("warn:{}", snap.warnings.len()));
    }
    let line2 = Line::from(Span::styled(
        chips.join("  ·  "),
        Style::default().fg(palette.text_muted),
    ));

    frame.render_widget(Paragraph::new(vec![Line::from(line1), line2]), area);
}

fn render_main_content(
    state: &mut WritingViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let Some(snap) = state.snapshot.clone() else {
        let block = Block::default()
            .borders(Borders::ALL)
            .title(" Writing ")
            .border_style(Style::default().fg(palette.border));
        frame.render_widget(
            Paragraph::new("Connecting to Writing host service...").block(block),
            area,
        );
        return;
    };

    let mode = writing_layout_mode(area.width, area.height, &snap.mode, state.prose_open);
    state.last_layout_mode = mode;
    match mode {
        WritingLayoutMode::ProseOnly => {
            state.pane_focus = WritingPaneFocus::Prose;
            render_prose_pane(&snap, state, true, palette, frame, area);
        }
        WritingLayoutMode::MainOnly => {
            state.pane_focus = WritingPaneFocus::Main;
            render_section_rail(&snap, true, palette, frame, area);
            state.rendered_prose_max_scroll = 0;
        }
        WritingLayoutMode::Split => {
            let cols = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(36), Constraint::Percentage(64)])
                .split(area);
            render_section_rail(
                &snap,
                state.pane_focus == WritingPaneFocus::Main,
                palette,
                frame,
                cols[0],
            );
            render_prose_pane(
                &snap,
                state,
                state.pane_focus == WritingPaneFocus::Prose,
                palette,
                frame,
                cols[1],
            );
        }
        WritingLayoutMode::Stacked => {
            let rows = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Percentage(42), Constraint::Percentage(58)])
                .split(area);
            render_section_rail(
                &snap,
                state.pane_focus == WritingPaneFocus::Main,
                palette,
                frame,
                rows[0],
            );
            render_prose_pane(
                &snap,
                state,
                state.pane_focus == WritingPaneFocus::Prose,
                palette,
                frame,
                rows[1],
            );
        }
    }
}

fn render_section_rail(
    snap: &WritingSnapshotResponse,
    focused: bool,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let border_style = if focused {
        Style::default().fg(palette.focus_accent)
    } else {
        Style::default().fg(palette.border)
    };
    let title = match snap.section.as_str() {
        "outline" => format!(" Outline ({}) ", snap.outline.len()),
        "story_bible" => format!(
            " Story Bible [{}] ({}) ",
            snap.selected_bible_kind,
            snap.bible_entries.len()
        ),
        "versions" => format!(" Versions ({}) ", snap.versions.len()),
        "trash" => format!(" Trash ({}) ", snap.trash.len()),
        _ => " Writing ".to_string(),
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .title(title)
        .border_style(border_style);

    let mut lines: Vec<Line> = Vec::new();
    let mut selected_idx: Option<usize> = None;
    match snap.section.as_str() {
        "outline" => {
            if snap.outline.is_empty() {
                lines.push(Line::from(Span::styled(
                    "No outline items. Press 'p' for project, 'm' for part, or 'h' for chapter.",
                    Style::default().fg(palette.text_muted),
                )));
            } else {
                for (idx, row) in snap.outline.iter().enumerate() {
                    let selected = row.row_id == snap.selected_outline_row_id;
                    if selected {
                        selected_idx = Some(idx);
                    }
                    let indent = "  ".repeat(row.depth as usize);
                    let marker = match row.kind.as_str() {
                        "manuscript" => "§",
                        "chapter" => "▸",
                        "scene" => {
                            if row.is_active {
                                "●"
                            } else {
                                "•"
                            }
                        }
                        _ => "·",
                    };
                    let prefix = if selected { "▶ " } else { "  " };
                    let text = format!(
                        "{prefix}{indent}{marker} {} [{} · {}w]",
                        sanitize_display_line(&row.title),
                        row.status,
                        row.word_count
                    );
                    let style = if selected {
                        Style::default()
                            .fg(palette.focus_accent)
                            .add_modifier(Modifier::BOLD)
                    } else if row.is_active {
                        Style::default().fg(palette.text_primary)
                    } else {
                        Style::default().fg(palette.text_muted)
                    };
                    lines.push(Line::from(Span::styled(text, style)));
                }
            }
        }
        "story_bible" => {
            if !snap.capabilities.supports_story_bible {
                lines.push(Line::from(Span::styled(
                    "Story Bible is unavailable on this backend.",
                    Style::default().fg(palette.status_warning_readable),
                )));
            } else if snap.bible_entries.is_empty() {
                lines.push(Line::from(Span::styled(
                    "No Story Bible entries. Press 'n' to create or 'o' to switch kind.",
                    Style::default().fg(palette.text_muted),
                )));
            } else {
                for (idx, entry) in snap.bible_entries.iter().enumerate() {
                    let selected = entry.entry_id == snap.selected_bible_id;
                    if selected {
                        selected_idx = Some(idx);
                    }
                    let prefix = if selected { "▶ " } else { "  " };
                    let text = format!(
                        "{prefix}{} — {}",
                        sanitize_display_line(&entry.name),
                        sanitize_display_line(&entry.summary)
                    );
                    let style = if selected {
                        Style::default()
                            .fg(palette.focus_accent)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default().fg(palette.text_primary)
                    };
                    lines.push(Line::from(Span::styled(text, style)));
                }
            }
        }
        "versions" => {
            if !snap.capabilities.supports_versions {
                lines.push(Line::from(Span::styled(
                    "Version history is unavailable on this backend.",
                    Style::default().fg(palette.status_warning_readable),
                )));
            } else if snap.versions.is_empty() {
                lines.push(Line::from(Span::styled(
                    "No versions yet. Press 'n' to snapshot the active scene.",
                    Style::default().fg(palette.text_muted),
                )));
            } else {
                for (idx, ver) in snap.versions.iter().enumerate() {
                    let selected = snap.selected_version_number == Some(ver.version_number);
                    if selected {
                        selected_idx = Some(idx);
                    }
                    let prefix = if selected { "▶ " } else { "  " };
                    let label = if ver.label.is_empty() {
                        String::new()
                    } else {
                        format!(" · {}", sanitize_display_line(&ver.label))
                    };
                    let text = format!(
                        "{prefix}v{} ({}w){label}",
                        ver.version_number, ver.word_count
                    );
                    let style = if selected {
                        Style::default()
                            .fg(palette.focus_accent)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default().fg(palette.text_primary)
                    };
                    lines.push(Line::from(Span::styled(text, style)));
                }
            }
        }
        "trash" => {
            if !snap.capabilities.supports_trash_restore {
                lines.push(Line::from(Span::styled(
                    "Trash restore is unavailable on this backend.",
                    Style::default().fg(palette.status_warning_readable),
                )));
            } else if snap.trash.is_empty() {
                lines.push(Line::from(Span::styled(
                    "Trash is empty.",
                    Style::default().fg(palette.text_muted),
                )));
            } else {
                for (idx, item) in snap.trash.iter().enumerate() {
                    let selected = item.trash_id == snap.selected_trash_id;
                    if selected {
                        selected_idx = Some(idx);
                    }
                    let prefix = if selected { "▶ " } else { "  " };
                    let text = format!(
                        "{prefix}[{}] {}",
                        item.entity_kind,
                        sanitize_display_line(&item.title)
                    );
                    let style = if selected {
                        Style::default()
                            .fg(palette.focus_accent)
                            .add_modifier(Modifier::BOLD)
                    } else {
                        Style::default().fg(palette.text_primary)
                    };
                    lines.push(Line::from(Span::styled(text, style)));
                }
            }
        }
        _ => {}
    }

    let inner_height = area.height.saturating_sub(2) as usize;
    let scroll_y = match (selected_idx, inner_height) {
        (Some(sel), h) if h > 0 && sel >= h => (sel + 1 - h).min(u16::MAX as usize) as u16,
        _ => 0,
    };

    frame.render_widget(
        Paragraph::new(lines).block(block).scroll((scroll_y, 0)),
        area,
    );
}

fn render_prose_pane(
    snap: &WritingSnapshotResponse,
    state: &mut WritingViewState,
    focused: bool,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    let border_style = if focused {
        Style::default().fg(palette.focus_accent)
    } else {
        Style::default().fg(palette.border)
    };
    let title = if let Some(sc) = &snap.active_scene {
        format!(
            " {} [v{} · {} · {}w] ",
            sanitize_display_line(&sc.title),
            sc.version,
            sc.status,
            sc.word_count
        )
    } else {
        " Prose ".to_string()
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .title(title)
        .border_style(border_style);

    let mut lines: Vec<Line> = Vec::new();
    if let Some(sc) = &snap.active_scene {
        if !sc.synopsis.is_empty() {
            lines.push(Line::from(Span::styled(
                format!("Synopsis: {}", sanitize_display_line(&sc.synopsis)),
                Style::default().fg(palette.text_muted),
            )));
            lines.push(Line::from(""));
        }
        if sc.body_markdown.is_empty() {
            lines.push(Line::from(Span::styled(
                "(Empty scene — press 'e' to write prose.)",
                Style::default().fg(palette.text_muted),
            )));
        } else {
            for ln in sanitize_multiline_lines(&sc.body_markdown) {
                lines.push(Line::from(ln));
            }
        }
    } else {
        let hint = if snap.section == "outline" {
            "No scene open. Create a project ('p'), part ('m'), chapter ('h'), or scene ('s')."
        } else {
            "No scene open. Press '1' for Outline to select or create a scene."
        };
        lines.push(Line::from(Span::styled(
            hint,
            Style::default().fg(palette.text_muted),
        )));
    }

    if !snap.capabilities.notices.is_empty() {
        lines.push(Line::from(""));
        for notice in &snap.capabilities.notices {
            lines.push(Line::from(Span::styled(
                format!(
                    "Notice [{}]: {}",
                    sanitize_display_line(&notice.operation_id),
                    sanitize_display_line(&notice.user_message)
                ),
                Style::default().fg(palette.status_warning_readable),
            )));
        }
    }

    let inner_width = area.width.saturating_sub(2) as usize;
    let inner_height = area.height.saturating_sub(2) as usize;
    let wrapped = wrapped_line_count(&lines, inner_width);
    let max_scroll = if inner_height == 0 {
        0
    } else {
        wrapped.saturating_sub(inner_height).min(u16::MAX as usize) as u16
    };
    state.rendered_prose_max_scroll = max_scroll;
    state.prose_scroll = state.prose_scroll.min(max_scroll);

    let paragraph = Paragraph::new(lines).wrap(Wrap { trim: false });
    frame.render_widget(paragraph.block(block).scroll((state.prose_scroll, 0)), area);
}

fn render_modal_strip(
    state: &WritingViewState,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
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
        WritingInputMode::Normal => return,
        WritingInputMode::FilterEdit { draft } => {
            let prefix = "Filter: ";
            vec![Line::from(format!(
                "{prefix}{}▌  (Enter apply · Esc cancel)",
                tail_window_display(draft, budget_for(prefix, 1))
            ))]
        }
        WritingInputMode::NewProject { draft_title } => {
            let prefix = "New Project: ";
            vec![Line::from(format!(
                "{prefix}{}▌  (Enter create · Esc cancel)",
                tail_window_display(draft_title, budget_for(prefix, 1))
            ))]
        }
        WritingInputMode::NewManuscript { draft_title } => {
            let prefix = "New Part: ";
            vec![Line::from(format!(
                "{prefix}{}▌  (Enter create · Esc cancel)",
                tail_window_display(draft_title, budget_for(prefix, 1))
            ))]
        }
        WritingInputMode::NewChapter { draft_title } => {
            let prefix = "New Chapter: ";
            vec![Line::from(format!(
                "{prefix}{}▌  (Enter create · Esc cancel)",
                tail_window_display(draft_title, budget_for(prefix, 1))
            ))]
        }
        WritingInputMode::NewScene { draft_title } => {
            let prefix = "New Scene: ";
            vec![Line::from(format!(
                "{prefix}{}▌  (Enter create · Esc cancel)",
                tail_window_display(draft_title, budget_for(prefix, 1))
            ))]
        }
        WritingInputMode::RenameEntity {
            entity_kind,
            draft_title,
            ..
        } => {
            let prefix = format!("Rename {entity_kind}: ");
            vec![Line::from(format!(
                "{prefix}{}▌  (Enter save · Esc cancel)",
                tail_window_display(draft_title, budget_for(&prefix, 1))
            ))]
        }
        WritingInputMode::EditScene { draft_body, .. } => {
            let prefix = "Edit Prose: ";
            vec![Line::from(format!(
                "{prefix}{}▌  (Enter save · Alt+Enter newline · Esc cancel)",
                tail_window_display(draft_body, budget_for(prefix, 1))
            ))]
        }
        WritingInputMode::NewVersion { draft_label, .. } => {
            let prefix = "Snapshot Label: ";
            vec![Line::from(format!(
                "{prefix}{}▌  (Enter create · Esc cancel)",
                tail_window_display(draft_label, budget_for(prefix, 1))
            ))]
        }
        WritingInputMode::NewBibleEntry {
            bible_kind,
            field_index,
            draft_name,
            draft_summary,
        } => {
            let n_cur = if *field_index == 0 { "▌" } else { "" };
            let s_cur = if *field_index == 1 { "▌" } else { "" };
            let name_prefix = format!("New {bible_kind} Name: ");
            let sum_prefix = "Summary: ";
            vec![
                Line::from(format!(
                    "{name_prefix}{}{n_cur}",
                    tail_window_display(
                        draft_name,
                        budget_for(&name_prefix, usize::from(*field_index == 0))
                    )
                )),
                Line::from(format!(
                    "{sum_prefix}{}{s_cur}  (Tab switch · Enter create · Esc cancel)",
                    tail_window_display(
                        draft_summary,
                        budget_for(sum_prefix, usize::from(*field_index == 1))
                    )
                )),
            ]
        }
        WritingInputMode::ConfirmDeleteEntity {
            entity_kind, title, ..
        } => vec![Line::from(format!(
            "Delete {entity_kind} '{}'?  (y/Enter confirm · n/Esc cancel)",
            sanitize_display_line(title)
        ))],
        WritingInputMode::ConfirmDeleteBible { name, .. } => vec![Line::from(format!(
            "Delete Story Bible entry '{}'?  (y/Enter confirm · n/Esc cancel)",
            sanitize_display_line(name)
        ))],
        WritingInputMode::ConfirmRestoreVersion { label, .. } => vec![Line::from(format!(
            "Restore scene version {}?  (y/Enter confirm · n/Esc cancel)",
            sanitize_display_line(label)
        ))],
        WritingInputMode::ConfirmRestoreTrash { title, .. } => vec![Line::from(format!(
            "Restore '{}' from trash?  (y/Enter confirm · n/Esc cancel)",
            sanitize_display_line(title)
        ))],
    };

    frame.render_widget(Paragraph::new(lines).block(block), area);
}

fn build_footer_hints(state: &WritingViewState) -> Vec<(&'static str, &'static str)> {
    if !matches!(state.input_mode, WritingInputMode::Normal) {
        return vec![("Enter", "confirm"), ("Esc", "cancel")];
    }
    let mut hints: Vec<(&'static str, &'static str)> = Vec::new();
    if let Some(snap) = &state.snapshot {
        hints.push(("1-4", "section"));
        hints.push((
            "q",
            if snap.mode == "quiet" {
                "workbench"
            } else {
                "quiet"
            },
        ));
        hints.push(("/", "filter"));
        if has_active_filters(snap) {
            hints.push(("c", "clear"));
        }
        if snap.active_scene.is_some() {
            hints.push(("e", "edit"));
            hints.push(("t", "status"));
        }
        match snap.section.as_str() {
            "outline" => {
                hints.push(("p", "project"));
                if !snap.selected_project_id.is_empty() {
                    hints.push(("s", "scene"));
                    hints.push(("h", "chapter"));
                }
                if snap.outline.iter().any(|r| {
                    r.row_id == snap.selected_outline_row_id && r.kind != "unassigned_chapters"
                }) {
                    hints.push(("r", "rename"));
                    hints.push(("d", "del"));
                }
            }
            "story_bible" => {
                hints.push(("o", "kind"));
                if snap.capabilities.supports_story_bible && !snap.selected_project_id.is_empty() {
                    hints.push(("n", "new"));
                    if !snap.selected_bible_id.is_empty() {
                        hints.push(("d", "del"));
                    }
                }
            }
            "versions" => {
                if snap.capabilities.supports_versions && !snap.selected_scene_id.is_empty() {
                    hints.push(("n", "snapshot"));
                    if snap.active_scene.is_some()
                        && snap.selected_version_number.is_some_and(|vnum| {
                            snap.versions.iter().any(|v| v.version_number == vnum)
                        })
                    {
                        hints.push(("Enter", "restore"));
                    }
                }
            }
            "trash"
                if snap.capabilities.supports_trash_restore
                    && !snap.selected_trash_id.is_empty() =>
            {
                hints.push(("Enter", "restore"));
            }
            _ => {}
        }
        if snap.capabilities.can_switch_backend {
            hints.push(("b", "backend"));
        }
        if snap.mode != "quiet"
            && state.prose_open
            && matches!(
                state.last_layout_mode,
                WritingLayoutMode::Split | WritingLayoutMode::Stacked
            )
        {
            hints.push(("Tab", "pane"));
        }
    }
    hints.push(("R", "refresh"));
    hints
}
