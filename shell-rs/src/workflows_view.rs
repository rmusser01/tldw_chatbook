//! Pure Ratatui Workflows destination view (`Ctrl+8`, ADR-385 Rule 5 Step 3).
//!
//! Renders Library, Steps, Revisions, and Run views strictly from
//! `WorkflowsSnapshotResponse` using generated `ShellContract` `$ds-*` tokens
//! and shared chrome. Owns only transient UI state (pane focus, scroll offsets,
//! field cursor, inline filter/create/step/edit/confirm prompts); all durable
//! state and mutations live in Python's `WorkflowsViewService` (ADR-385 Rule 1).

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
use crate::workflows_protocol::{
    WorkflowDetailPayload, WorkflowRunPayload, WorkflowStepDetailPayload, WorkflowsChangedEvent,
    WorkflowsCommandRequest, WorkflowsCommandResponse, WorkflowsSnapshotResponse,
    AUTHORABLE_STEP_TYPES, MAX_WORKFLOWS_BODY_BYTES, MAX_WORKFLOWS_NAME_CHARS,
    MAX_WORKFLOWS_QUERY_CHARS,
};

/// Minimum width for side-by-side List + Inspector split layout.
const SPLIT_MIN_WIDTH: u16 = 96;
/// Minimum height for side-by-side List + Inspector split layout.
const SPLIT_MIN_HEIGHT: u16 = 14;
/// Minimum height for stacked List-over-Inspector layout.
const STACKED_MIN_HEIGHT: u16 = 16;

/// Active pane focus within the Workflows workbench.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WorkflowsPaneFocus {
    #[default]
    List,
    Inspector,
}

/// Responsive layout mode chosen from content area dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkflowsLayoutMode {
    Split,
    Stacked,
    ListOnly,
}

/// Compute the responsive Workflows layout mode for the given content area.
pub fn workflows_layout_mode(width: u16, height: u16) -> WorkflowsLayoutMode {
    if width >= SPLIT_MIN_WIDTH && height >= SPLIT_MIN_HEIGHT {
        WorkflowsLayoutMode::Split
    } else if height >= STACKED_MIN_HEIGHT {
        WorkflowsLayoutMode::Stacked
    } else {
        WorkflowsLayoutMode::ListOnly
    }
}

/// Transient inline interaction mode on the Workflows view.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum WorkflowsInputMode {
    #[default]
    Normal,
    FilterEdit,
    NewWorkflow {
        draft: String,
    },
    AddStepPicker {
        workflow_id: String,
        selected_index: usize,
    },
    EditField {
        workflow_id: String,
        step_id: String,
        pointer: String,
        label: String,
        value_type: String,
        draft: String,
    },
    ConfirmDeleteStep {
        workflow_id: String,
        step_id: String,
        step_name: String,
    },
    ConfirmEffect {
        run_id: String,
        step_id: String,
        effect_digest: String,
        summary: String,
    },
}

/// Action emitted by `WorkflowsViewState::handle_key_event`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkflowsUiIntent {
    None,
    RequestSnapshot { refresh: bool },
    SendCommand(Box<WorkflowsCommandRequest>),
    SwitchDestination(String),
    Quit,
}

/// Transient client-side state for the Ratatui Workflows view.
#[derive(Debug, Clone)]
pub struct WorkflowsViewState {
    pub snapshot: Option<WorkflowsSnapshotResponse>,
    pub latest_known_revision: u64,
    pub pending_reconcile: bool,
    pub needs_host_refresh: bool,
    pub focus: WorkflowsPaneFocus,
    pub last_layout_mode: WorkflowsLayoutMode,
    pub mode: WorkflowsInputMode,
    pub filter_draft: String,
    pub list_scroll: usize,
    pub list_follow_selection: bool,
    pub inspector_scroll: usize,
    pub selected_field_index: usize,
    pub notice: Option<TransientNotice>,
}

impl Default for WorkflowsViewState {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkflowsViewState {
    pub fn new() -> Self {
        Self {
            snapshot: None,
            latest_known_revision: 0,
            pending_reconcile: false,
            needs_host_refresh: false,
            focus: WorkflowsPaneFocus::List,
            last_layout_mode: WorkflowsLayoutMode::Split,
            mode: WorkflowsInputMode::Normal,
            filter_draft: String::new(),
            list_scroll: 0,
            list_follow_selection: true,
            inspector_scroll: 0,
            selected_field_index: 0,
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

    /// Record a content-free `workflows.changed` push event.
    pub fn note_changed_event(&mut self, event: &WorkflowsChangedEvent) -> bool {
        let prev_known = self.latest_known_revision;
        self.latest_known_revision = self.latest_known_revision.max(event.revision);
        let rendered_rev = self.snapshot.as_ref().map_or(0, |s| s.revision);
        if event.revision > prev_known || (event.revision > rendered_rev && !self.pending_reconcile)
        {
            self.pending_reconcile = true;
            true
        } else {
            false
        }
    }

    pub fn apply_snapshot(&mut self, snapshot: WorkflowsSnapshotResponse) {
        self.apply_snapshot_with_refresh(snapshot, false);
    }

    pub fn apply_snapshot_with_refresh(
        &mut self,
        snapshot: WorkflowsSnapshotResponse,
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

        let (prev_view, prev_filter, prev_wf, prev_step, prev_rev) = match &self.snapshot {
            Some(prev) => (
                prev.view.clone(),
                prev.filter_text.clone(),
                prev.selected_workflow_id.clone(),
                prev.selected_step_id.clone(),
                prev.selected_revision_id.clone(),
            ),
            None => (
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
            ),
        };

        let view_changed = prev_view != snapshot.view;
        let filter_changed = prev_filter != snapshot.filter_text;
        let selection_changed = prev_wf != snapshot.selected_workflow_id
            || prev_step != snapshot.selected_step_id
            || prev_rev != snapshot.selected_revision_id;

        if view_changed || filter_changed {
            self.list_scroll = 0;
            self.list_follow_selection = true;
        }
        if view_changed || selection_changed {
            self.list_follow_selection = true;
            self.inspector_scroll = 0;
            self.selected_field_index = 0;
        } else if let Some(sd) = &snapshot.selected_step_detail {
            if sd.fields.is_empty() {
                self.selected_field_index = 0;
            } else if self.selected_field_index >= sd.fields.len() {
                self.selected_field_index = sd.fields.len() - 1;
            }
        } else {
            self.selected_field_index = 0;
        }

        // Reconcile stale inline prompts against background snapshot updates (view + workflow_id + identity).
        match &self.mode {
            WorkflowsInputMode::FilterEdit => {
                if snapshot.view != "library" {
                    self.mode = WorkflowsInputMode::Normal;
                }
            }
            WorkflowsInputMode::NewWorkflow { .. } => {
                if !snapshot.capabilities.can_create {
                    self.mode = WorkflowsInputMode::Normal;
                }
            }
            WorkflowsInputMode::AddStepPicker { workflow_id, .. } => {
                if snapshot.view != "steps"
                    || !snapshot.capabilities.can_edit
                    || snapshot.selected_workflow_id != *workflow_id
                {
                    self.mode = WorkflowsInputMode::Normal;
                }
            }
            WorkflowsInputMode::EditField {
                workflow_id,
                step_id,
                pointer,
                ..
            } => {
                let valid_field = snapshot.view == "steps"
                    && snapshot.capabilities.can_edit
                    && snapshot.selected_workflow_id == *workflow_id
                    && snapshot.selected_step_detail.as_ref().is_some_and(|sd| {
                        sd.step_id == *step_id
                            && sd
                                .fields
                                .iter()
                                .any(|f| f.pointer == *pointer && f.editable)
                    });
                if !valid_field {
                    self.mode = WorkflowsInputMode::Normal;
                }
            }
            WorkflowsInputMode::ConfirmDeleteStep {
                workflow_id,
                step_id,
                ..
            } => {
                let still_deletable = snapshot.view == "steps"
                    && snapshot.capabilities.can_edit
                    && snapshot.selected_workflow_id == *workflow_id
                    && snapshot.step_rows.iter().any(|s| s.step_id == *step_id)
                    && snapshot
                        .selected_step_detail
                        .as_ref()
                        .is_none_or(|sd| sd.step_id != *step_id || sd.can_delete);
                if !still_deletable {
                    self.mode = WorkflowsInputMode::Normal;
                }
            }
            WorkflowsInputMode::ConfirmEffect {
                run_id,
                step_id,
                effect_digest,
                ..
            } => {
                let still_waiting = snapshot.view == "run"
                    && snapshot.run_view.as_ref().is_some_and(|rv| {
                        rv.can_answer_effect
                            && rv.run_id == *run_id
                            && rv.step_id == *step_id
                            && rv.pending_effect_digest == *effect_digest
                            && !rv.pending_effect_digest.is_empty()
                    });
                if !still_waiting {
                    self.mode = WorkflowsInputMode::Normal;
                }
            }
            WorkflowsInputMode::Normal => {}
        }

        if !matches!(self.mode, WorkflowsInputMode::FilterEdit) {
            self.filter_draft = snapshot.filter_text.clone();
        }

        if was_refresh {
            self.needs_host_refresh = false;
        }
        self.pending_reconcile =
            self.latest_known_revision > snapshot.revision || self.needs_host_refresh;
        self.snapshot = Some(snapshot);
    }

    pub fn apply_command_response(&mut self, response: WorkflowsCommandResponse) {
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
                "Workflows action '{}' declined ({reason})",
                sanitize_display_line(&response.action)
            )));
        }
    }

    fn authorable_step_types(&self) -> Vec<String> {
        if let Some(snap) = &self.snapshot {
            if !snap.capabilities.authorable_step_types.is_empty() {
                return snap.capabilities.authorable_step_types.clone();
            }
        }
        AUTHORABLE_STEP_TYPES
            .iter()
            .map(|s| (*s).to_string())
            .collect()
    }

    pub fn handle_key_event(
        &mut self,
        key: KeyEvent,
        contract: &ShellContract,
    ) -> WorkflowsUiIntent {
        if key.kind == KeyEventKind::Release {
            return WorkflowsUiIntent::None;
        }

        // Ctrl+C cancels inline modals first, or quits in Normal mode.
        if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
            if !matches!(self.mode, WorkflowsInputMode::Normal) {
                if matches!(self.mode, WorkflowsInputMode::FilterEdit) {
                    if let Some(snap) = &self.snapshot {
                        self.filter_draft = snap.filter_text.clone();
                    }
                }
                self.mode = WorkflowsInputMode::Normal;
                return WorkflowsUiIntent::None;
            }
            return WorkflowsUiIntent::Quit;
        }

        let quit_key = contract
            .keybindings
            .global
            .iter()
            .find(|b| b.action == "quit")
            .map_or("ctrl+q", |b| b.key.as_str());
        if matches_binding_key(&key, quit_key) {
            return WorkflowsUiIntent::Quit;
        }

        match self.mode.clone() {
            WorkflowsInputMode::FilterEdit => return self.handle_filter_edit_key(key),
            WorkflowsInputMode::NewWorkflow { draft } => {
                return self.handle_new_workflow_key(key, draft);
            }
            WorkflowsInputMode::AddStepPicker {
                workflow_id,
                selected_index,
            } => {
                return self.handle_add_step_picker_key(key, workflow_id, selected_index);
            }
            WorkflowsInputMode::EditField {
                workflow_id,
                step_id,
                pointer,
                label,
                value_type,
                draft,
            } => {
                return self.handle_edit_field_key(
                    key,
                    workflow_id,
                    step_id,
                    pointer,
                    label,
                    value_type,
                    draft,
                );
            }
            WorkflowsInputMode::ConfirmDeleteStep { step_id, .. } => {
                return self.handle_confirm_delete_key(key, step_id);
            }
            WorkflowsInputMode::ConfirmEffect {
                run_id,
                step_id,
                effect_digest,
                ..
            } => {
                return self.handle_confirm_effect_key(key, run_id, step_id, effect_digest);
            }
            WorkflowsInputMode::Normal => {}
        }

        if let Some(dest) = resolve_destination_shortcut(key, contract) {
            return WorkflowsUiIntent::SwitchDestination(dest.to_string());
        }

        self.handle_normal_key(key)
    }

    fn handle_filter_edit_key(&mut self, key: KeyEvent) -> WorkflowsUiIntent {
        if key.modifiers.contains(KeyModifiers::CONTROL)
            || key.modifiers.contains(KeyModifiers::ALT)
        {
            return WorkflowsUiIntent::None;
        }
        match key.code {
            KeyCode::Esc => {
                if let Some(snap) = &self.snapshot {
                    self.filter_draft = snap.filter_text.clone();
                } else {
                    self.filter_draft.clear();
                }
                self.mode = WorkflowsInputMode::Normal;
                WorkflowsUiIntent::None
            }
            KeyCode::Enter => {
                let query = self.filter_draft.trim().to_string();
                self.mode = WorkflowsInputMode::Normal;
                let cmd = WorkflowsCommandRequest::set_filter(query);
                if cmd.validate().is_err() {
                    self.notice = Some(TransientNotice::error(
                        "Filter query exceeds length or contains disallowed characters.",
                    ));
                    return WorkflowsUiIntent::None;
                }
                WorkflowsUiIntent::SendCommand(Box::new(cmd))
            }
            KeyCode::Backspace => {
                self.filter_draft.pop();
                WorkflowsUiIntent::None
            }
            KeyCode::Char(ch) => {
                if !ch.is_control() && self.filter_draft.chars().count() < MAX_WORKFLOWS_QUERY_CHARS
                {
                    self.filter_draft.push(ch);
                }
                WorkflowsUiIntent::None
            }
            _ => WorkflowsUiIntent::None,
        }
    }

    fn handle_new_workflow_key(&mut self, key: KeyEvent, mut draft: String) -> WorkflowsUiIntent {
        if key.modifiers.contains(KeyModifiers::CONTROL)
            || key.modifiers.contains(KeyModifiers::ALT)
        {
            self.mode = WorkflowsInputMode::NewWorkflow { draft };
            return WorkflowsUiIntent::None;
        }
        match key.code {
            KeyCode::Esc => {
                self.mode = WorkflowsInputMode::Normal;
                WorkflowsUiIntent::None
            }
            KeyCode::Enter => {
                let name = draft.trim().to_string();
                if name.is_empty() {
                    self.notice = Some(TransientNotice::info("Workflow name cannot be empty."));
                    self.mode = WorkflowsInputMode::NewWorkflow { draft };
                    return WorkflowsUiIntent::None;
                }
                self.mode = WorkflowsInputMode::Normal;
                let cmd = WorkflowsCommandRequest::create_workflow(name);
                if cmd.validate().is_err() {
                    self.notice = Some(TransientNotice::error(
                        "Workflow name exceeds length or contains disallowed characters.",
                    ));
                    return WorkflowsUiIntent::None;
                }
                WorkflowsUiIntent::SendCommand(Box::new(cmd))
            }
            KeyCode::Backspace => {
                draft.pop();
                self.mode = WorkflowsInputMode::NewWorkflow { draft };
                WorkflowsUiIntent::None
            }
            KeyCode::Char(ch) => {
                if !ch.is_control() && draft.chars().count() < MAX_WORKFLOWS_NAME_CHARS {
                    draft.push(ch);
                }
                self.mode = WorkflowsInputMode::NewWorkflow { draft };
                WorkflowsUiIntent::None
            }
            _ => {
                self.mode = WorkflowsInputMode::NewWorkflow { draft };
                WorkflowsUiIntent::None
            }
        }
    }

    fn handle_add_step_picker_key(
        &mut self,
        key: KeyEvent,
        workflow_id: String,
        selected_index: usize,
    ) -> WorkflowsUiIntent {
        if key.modifiers.contains(KeyModifiers::CONTROL)
            || key.modifiers.contains(KeyModifiers::ALT)
        {
            self.mode = WorkflowsInputMode::AddStepPicker {
                workflow_id,
                selected_index,
            };
            return WorkflowsUiIntent::None;
        }
        let options = self.authorable_step_types();
        if options.is_empty() {
            self.mode = WorkflowsInputMode::Normal;
            return WorkflowsUiIntent::None;
        }
        let max_idx = options.len() - 1;
        let cur = selected_index.min(max_idx);
        match key.code {
            KeyCode::Esc => {
                self.mode = WorkflowsInputMode::Normal;
                WorkflowsUiIntent::None
            }
            KeyCode::Down | KeyCode::Char('j') => {
                self.mode = WorkflowsInputMode::AddStepPicker {
                    workflow_id,
                    selected_index: (cur + 1).min(max_idx),
                };
                WorkflowsUiIntent::None
            }
            KeyCode::Up | KeyCode::Char('k') => {
                self.mode = WorkflowsInputMode::AddStepPicker {
                    workflow_id,
                    selected_index: cur.saturating_sub(1),
                };
                WorkflowsUiIntent::None
            }
            KeyCode::Char(d @ '1'..='9') => {
                let idx = (d as usize) - ('1' as usize);
                if let Some(step_type) = options.get(idx).cloned() {
                    self.mode = WorkflowsInputMode::Normal;
                    let after = self
                        .snapshot
                        .as_ref()
                        .map(|s| s.selected_step_id.clone())
                        .filter(|id| !id.is_empty());
                    return WorkflowsUiIntent::SendCommand(Box::new(
                        WorkflowsCommandRequest::add_step(step_type, after),
                    ));
                }
                self.mode = WorkflowsInputMode::AddStepPicker {
                    workflow_id,
                    selected_index: cur,
                };
                WorkflowsUiIntent::None
            }
            KeyCode::Enter => {
                let step_type = options[cur].clone();
                self.mode = WorkflowsInputMode::Normal;
                let after = self
                    .snapshot
                    .as_ref()
                    .map(|s| s.selected_step_id.clone())
                    .filter(|id| !id.is_empty());
                WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::add_step(
                    step_type, after,
                )))
            }
            _ => {
                self.mode = WorkflowsInputMode::AddStepPicker {
                    workflow_id,
                    selected_index: cur,
                };
                WorkflowsUiIntent::None
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_edit_field_key(
        &mut self,
        key: KeyEvent,
        workflow_id: String,
        step_id: String,
        pointer: String,
        label: String,
        value_type: String,
        mut draft: String,
    ) -> WorkflowsUiIntent {
        if key.modifiers.contains(KeyModifiers::CONTROL)
            || key.modifiers.contains(KeyModifiers::ALT)
        {
            self.mode = WorkflowsInputMode::EditField {
                workflow_id,
                step_id,
                pointer,
                label,
                value_type,
                draft,
            };
            return WorkflowsUiIntent::None;
        }
        match key.code {
            KeyCode::Esc => {
                self.mode = WorkflowsInputMode::Normal;
                WorkflowsUiIntent::None
            }
            KeyCode::Enter => {
                let as_json = matches!(
                    value_type.as_str(),
                    "integer" | "boolean" | "object" | "array"
                );
                let outgoing_value = if as_json {
                    let trimmed = draft.trim();
                    let type_valid = match value_type.as_str() {
                        "integer" => trimmed.parse::<i64>().is_ok(),
                        "boolean" => matches!(trimmed, "true" | "false"),
                        "object" => serde_json::from_str::<serde_json::Value>(trimmed)
                            .is_ok_and(|v| v.is_object()),
                        "array" => serde_json::from_str::<serde_json::Value>(trimmed)
                            .is_ok_and(|v| v.is_array()),
                        _ => false,
                    };
                    if !type_valid {
                        let expected_hint = match value_type.as_str() {
                            "integer" => "an integer (e.g. 512)",
                            "boolean" => "'true' or 'false'",
                            "object" => "a JSON object (e.g. {})",
                            "array" => "a JSON array (e.g. [])",
                            _ => "a valid JSON value",
                        };
                        self.notice = Some(TransientNotice::error(format!(
                            "Field '{}' requires {expected_hint}.",
                            sanitize_display_line(&label)
                        )));
                        self.mode = WorkflowsInputMode::EditField {
                            workflow_id,
                            step_id,
                            pointer,
                            label,
                            value_type,
                            draft,
                        };
                        return WorkflowsUiIntent::None;
                    }
                    trimmed.to_string()
                } else {
                    draft.clone()
                };
                let cmd = WorkflowsCommandRequest::edit_field(
                    pointer.clone(),
                    outgoing_value,
                    Some(as_json),
                );
                if cmd.validate().is_err() {
                    self.notice = Some(TransientNotice::error(
                        "Field value exceeds byte ceiling or contains disallowed characters.",
                    ));
                    self.mode = WorkflowsInputMode::EditField {
                        workflow_id,
                        step_id,
                        pointer,
                        label,
                        value_type,
                        draft,
                    };
                    return WorkflowsUiIntent::None;
                }
                self.mode = WorkflowsInputMode::Normal;
                WorkflowsUiIntent::SendCommand(Box::new(cmd))
            }
            KeyCode::Backspace => {
                draft.pop();
                self.mode = WorkflowsInputMode::EditField {
                    workflow_id,
                    step_id,
                    pointer,
                    label,
                    value_type,
                    draft,
                };
                WorkflowsUiIntent::None
            }
            KeyCode::Char(ch) => {
                let allowed_char = !ch.is_control() || ch == '\t';
                if allowed_char && draft.len() + ch.len_utf8() <= MAX_WORKFLOWS_BODY_BYTES {
                    draft.push(ch);
                }
                self.mode = WorkflowsInputMode::EditField {
                    workflow_id,
                    step_id,
                    pointer,
                    label,
                    value_type,
                    draft,
                };
                WorkflowsUiIntent::None
            }
            _ => {
                self.mode = WorkflowsInputMode::EditField {
                    workflow_id,
                    step_id,
                    pointer,
                    label,
                    value_type,
                    draft,
                };
                WorkflowsUiIntent::None
            }
        }
    }

    fn handle_confirm_delete_key(&mut self, key: KeyEvent, step_id: String) -> WorkflowsUiIntent {
        if key.modifiers.contains(KeyModifiers::CONTROL)
            || key.modifiers.contains(KeyModifiers::ALT)
        {
            return WorkflowsUiIntent::None;
        }
        match key.code {
            KeyCode::Esc | KeyCode::Char('n') | KeyCode::Char('N') => {
                self.mode = WorkflowsInputMode::Normal;
                WorkflowsUiIntent::None
            }
            KeyCode::Enter | KeyCode::Char('y') | KeyCode::Char('Y') => {
                self.mode = WorkflowsInputMode::Normal;
                WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::delete_step(
                    step_id,
                )))
            }
            _ => WorkflowsUiIntent::None,
        }
    }

    fn handle_confirm_effect_key(
        &mut self,
        key: KeyEvent,
        run_id: String,
        step_id: String,
        effect_digest: String,
    ) -> WorkflowsUiIntent {
        if key.modifiers.contains(KeyModifiers::CONTROL)
            || key.modifiers.contains(KeyModifiers::ALT)
        {
            return WorkflowsUiIntent::None;
        }
        match key.code {
            KeyCode::Esc => {
                self.mode = WorkflowsInputMode::Normal;
                WorkflowsUiIntent::None
            }
            KeyCode::Enter | KeyCode::Char('y') | KeyCode::Char('Y') => {
                self.mode = WorkflowsInputMode::Normal;
                WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::answer_effect(
                    run_id,
                    step_id,
                    effect_digest,
                    true,
                )))
            }
            KeyCode::Char('n') | KeyCode::Char('N') => {
                self.mode = WorkflowsInputMode::Normal;
                WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::answer_effect(
                    run_id,
                    step_id,
                    effect_digest,
                    false,
                )))
            }
            _ => WorkflowsUiIntent::None,
        }
    }

    fn handle_normal_key(&mut self, key: KeyEvent) -> WorkflowsUiIntent {
        if key.modifiers.contains(KeyModifiers::CONTROL)
            || key.modifiers.contains(KeyModifiers::ALT)
        {
            return WorkflowsUiIntent::None;
        }

        let Some(snap) = self.snapshot.clone() else {
            return match key.code {
                KeyCode::Char('r') => WorkflowsUiIntent::RequestSnapshot { refresh: true },
                KeyCode::Char('q') => WorkflowsUiIntent::Quit,
                _ => WorkflowsUiIntent::None,
            };
        };

        match key.code {
            KeyCode::Char('q') => WorkflowsUiIntent::Quit,
            KeyCode::Char('r') => WorkflowsUiIntent::RequestSnapshot { refresh: true },
            KeyCode::Char('1') => WorkflowsUiIntent::SendCommand(Box::new(
                WorkflowsCommandRequest::set_view("library"),
            )),
            KeyCode::Char('2') => {
                WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::set_view("steps")))
            }
            KeyCode::Char('3') => WorkflowsUiIntent::SendCommand(Box::new(
                WorkflowsCommandRequest::set_view("revisions"),
            )),
            KeyCode::Char('4') => {
                WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::set_view("run")))
            }
            KeyCode::Tab | KeyCode::BackTab => {
                if self.last_layout_mode == WorkflowsLayoutMode::ListOnly {
                    self.focus = WorkflowsPaneFocus::List;
                } else {
                    self.focus = match self.focus {
                        WorkflowsPaneFocus::List => WorkflowsPaneFocus::Inspector,
                        WorkflowsPaneFocus::Inspector => WorkflowsPaneFocus::List,
                    };
                }
                WorkflowsUiIntent::None
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if self.focus == WorkflowsPaneFocus::Inspector {
                    self.inspector_scroll = self.inspector_scroll.saturating_add(1);
                    return WorkflowsUiIntent::None;
                }
                if snap.view == "run" {
                    self.inspector_scroll = self.inspector_scroll.saturating_add(1);
                    return WorkflowsUiIntent::None;
                }
                self.list_follow_selection = true;
                WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::move_selection(
                    "down",
                )))
            }
            KeyCode::Up | KeyCode::Char('k') => {
                if self.focus == WorkflowsPaneFocus::Inspector {
                    self.inspector_scroll = self.inspector_scroll.saturating_sub(1);
                    return WorkflowsUiIntent::None;
                }
                if snap.view == "run" {
                    self.inspector_scroll = self.inspector_scroll.saturating_sub(1);
                    return WorkflowsUiIntent::None;
                }
                self.list_follow_selection = true;
                WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::move_selection(
                    "up",
                )))
            }
            KeyCode::PageDown => {
                if self.focus == WorkflowsPaneFocus::Inspector || snap.view == "run" {
                    self.inspector_scroll = self.inspector_scroll.saturating_add(10);
                } else {
                    self.list_follow_selection = false;
                    self.list_scroll = self.list_scroll.saturating_add(10);
                }
                WorkflowsUiIntent::None
            }
            KeyCode::PageUp => {
                if self.focus == WorkflowsPaneFocus::Inspector || snap.view == "run" {
                    self.inspector_scroll = self.inspector_scroll.saturating_sub(10);
                } else {
                    self.list_follow_selection = false;
                    self.list_scroll = self.list_scroll.saturating_sub(10);
                }
                WorkflowsUiIntent::None
            }
            KeyCode::Char('/') => {
                if snap.view == "library" {
                    self.filter_draft = snap.filter_text.clone();
                    self.mode = WorkflowsInputMode::FilterEdit;
                } else {
                    self.notice = Some(TransientNotice::info(
                        "Switch to Library [1] to filter workflows.",
                    ));
                }
                WorkflowsUiIntent::None
            }
            KeyCode::Char('c') => {
                if !snap.filter_text.is_empty() {
                    WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::simple(
                        "clear_filters",
                    )))
                } else {
                    WorkflowsUiIntent::None
                }
            }
            KeyCode::Char('n') => {
                if snap.capabilities.can_create {
                    self.mode = WorkflowsInputMode::NewWorkflow {
                        draft: String::new(),
                    };
                } else {
                    self.notice = Some(TransientNotice::info(
                        "Workflow creation is currently unavailable or draft-locked.",
                    ));
                }
                WorkflowsUiIntent::None
            }
            KeyCode::Char('a') => {
                if snap.view != "steps" {
                    self.notice = Some(TransientNotice::info(
                        "Switch to Steps [2] to add workflow steps.",
                    ));
                } else if snap.capabilities.can_edit && !snap.selected_workflow_id.is_empty() {
                    self.mode = WorkflowsInputMode::AddStepPicker {
                        workflow_id: snap.selected_workflow_id.clone(),
                        selected_index: 0,
                    };
                } else {
                    self.notice = Some(TransientNotice::info(
                        "Select a live editable workflow draft before adding steps.",
                    ));
                }
                WorkflowsUiIntent::None
            }
            KeyCode::Char('d') => {
                if snap.view != "steps" {
                    self.notice = Some(TransientNotice::info(
                        "Switch to Steps [2] to duplicate workflow steps.",
                    ));
                    return WorkflowsUiIntent::None;
                }
                if let Some(sd) = &snap.selected_step_detail {
                    if sd.can_duplicate {
                        return WorkflowsUiIntent::SendCommand(Box::new(
                            WorkflowsCommandRequest::duplicate_step(sd.step_id.clone()),
                        ));
                    }
                }
                self.notice = Some(TransientNotice::info(
                    "No editable step selected to duplicate.",
                ));
                WorkflowsUiIntent::None
            }
            KeyCode::Char('K') => {
                if snap.view != "steps" {
                    return WorkflowsUiIntent::None;
                }
                if let Some(sd) = &snap.selected_step_detail {
                    if sd.can_move_up {
                        return WorkflowsUiIntent::SendCommand(Box::new(
                            WorkflowsCommandRequest::move_step(sd.step_id.clone(), "up"),
                        ));
                    }
                }
                WorkflowsUiIntent::None
            }
            KeyCode::Char('J') => {
                if snap.view != "steps" {
                    return WorkflowsUiIntent::None;
                }
                if let Some(sd) = &snap.selected_step_detail {
                    if sd.can_move_down {
                        return WorkflowsUiIntent::SendCommand(Box::new(
                            WorkflowsCommandRequest::move_step(sd.step_id.clone(), "down"),
                        ));
                    }
                }
                WorkflowsUiIntent::None
            }
            KeyCode::Char('x') => {
                if snap.view != "steps" {
                    self.notice = Some(TransientNotice::info(
                        "Switch to Steps [2] to delete workflow steps.",
                    ));
                    return WorkflowsUiIntent::None;
                }
                if let Some(sd) = &snap.selected_step_detail {
                    if sd.can_delete && !snap.selected_workflow_id.is_empty() {
                        self.mode = WorkflowsInputMode::ConfirmDeleteStep {
                            workflow_id: snap.selected_workflow_id.clone(),
                            step_id: sd.step_id.clone(),
                            step_name: sanitize_display_line(&sd.name),
                        };
                        return WorkflowsUiIntent::None;
                    }
                }
                self.notice = Some(TransientNotice::info(
                    "No editable step selected to delete.",
                ));
                WorkflowsUiIntent::None
            }
            KeyCode::Char('[') => {
                if snap.view != "steps" {
                    return WorkflowsUiIntent::None;
                }
                if let Some(sd) = &snap.selected_step_detail {
                    if !sd.fields.is_empty() {
                        self.selected_field_index = self.selected_field_index.saturating_sub(1);
                    }
                }
                WorkflowsUiIntent::None
            }
            KeyCode::Char(']') => {
                if snap.view != "steps" {
                    return WorkflowsUiIntent::None;
                }
                if let Some(sd) = &snap.selected_step_detail {
                    if !sd.fields.is_empty() {
                        self.selected_field_index =
                            (self.selected_field_index + 1).min(sd.fields.len() - 1);
                    }
                }
                WorkflowsUiIntent::None
            }
            KeyCode::Char('e') => {
                if snap.view != "steps" {
                    self.notice = Some(TransientNotice::info(
                        "Switch to Steps [2] to edit step fields.",
                    ));
                    return WorkflowsUiIntent::None;
                }
                if let Some(sd) = &snap.selected_step_detail {
                    let field = sd
                        .fields
                        .get(self.selected_field_index)
                        .or_else(|| sd.fields.first());
                    if let Some(f) = field {
                        if snap.capabilities.can_edit
                            && f.editable
                            && !snap.selected_workflow_id.is_empty()
                        {
                            self.mode = WorkflowsInputMode::EditField {
                                workflow_id: snap.selected_workflow_id.clone(),
                                step_id: sd.step_id.clone(),
                                pointer: f.pointer.clone(),
                                label: sanitize_display_line(&f.label),
                                value_type: f.value_type.clone(),
                                draft: f.value_text.clone(),
                            };
                            return WorkflowsUiIntent::None;
                        }
                    }
                }
                self.notice = Some(TransientNotice::info(
                    "Selected step field is not editable.",
                ));
                WorkflowsUiIntent::None
            }
            KeyCode::Char('s') => {
                if snap.capabilities.can_save {
                    WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::simple(
                        "save_revision",
                    )))
                } else {
                    self.notice = Some(TransientNotice::info("No valid dirty draft to save."));
                    WorkflowsUiIntent::None
                }
            }
            KeyCode::Char('u') => {
                if snap
                    .selected_workflow_detail
                    .as_ref()
                    .is_some_and(|d| d.can_discard)
                {
                    WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::simple(
                        "discard_draft",
                    )))
                } else {
                    self.notice = Some(TransientNotice::info("No uncommitted draft to discard."));
                    WorkflowsUiIntent::None
                }
            }
            KeyCode::Char('v') => {
                if snap.capabilities.authoring_available {
                    WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::simple(
                        "validate_draft",
                    )))
                } else {
                    WorkflowsUiIntent::None
                }
            }
            KeyCode::Enter => {
                if snap.view == "library" && !snap.selected_workflow_id.is_empty() {
                    return WorkflowsUiIntent::SendCommand(Box::new(
                        WorkflowsCommandRequest::set_view("steps"),
                    ));
                }
                if snap.view == "revisions" && !snap.selected_revision_id.is_empty() {
                    return WorkflowsUiIntent::SendCommand(Box::new(
                        WorkflowsCommandRequest::inspect_revision(
                            snap.selected_revision_id.clone(),
                        ),
                    ));
                }
                WorkflowsUiIntent::None
            }
            KeyCode::Char('b') => {
                if snap
                    .selected_workflow_detail
                    .as_ref()
                    .is_some_and(|d| d.is_inspecting)
                {
                    WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::simple(
                        "return_to_draft",
                    )))
                } else {
                    WorkflowsUiIntent::None
                }
            }
            KeyCode::Char('C') => {
                if snap
                    .selected_workflow_detail
                    .as_ref()
                    .is_some_and(|d| d.is_inspecting)
                {
                    WorkflowsUiIntent::SendCommand(Box::new(WorkflowsCommandRequest::simple(
                        "copy_inspected_to_head",
                    )))
                } else {
                    self.notice = Some(TransientNotice::info(
                        "Inspect a historical revision first to copy it to head.",
                    ));
                    WorkflowsUiIntent::None
                }
            }
            KeyCode::Char('X') => {
                if snap.view != "run" {
                    self.notice = Some(TransientNotice::info(
                        "Switch to Run [4] to control active workflow runs.",
                    ));
                    return WorkflowsUiIntent::None;
                }
                if let Some(rv) = &snap.run_view {
                    if rv.can_cancel && !rv.run_id.is_empty() {
                        return WorkflowsUiIntent::SendCommand(Box::new(
                            WorkflowsCommandRequest::cancel_run(rv.run_id.clone()),
                        ));
                    }
                }
                self.notice = Some(TransientNotice::info("No active workflow run to cancel."));
                WorkflowsUiIntent::None
            }
            KeyCode::Char('y') => {
                if snap.view != "run" {
                    return WorkflowsUiIntent::None;
                }
                if let Some(rv) = &snap.run_view {
                    if rv.can_answer_effect
                        && !rv.run_id.is_empty()
                        && !rv.step_id.is_empty()
                        && !rv.pending_effect_digest.is_empty()
                    {
                        self.mode = WorkflowsInputMode::ConfirmEffect {
                            run_id: rv.run_id.clone(),
                            step_id: rv.step_id.clone(),
                            effect_digest: rv.pending_effect_digest.clone(),
                            summary: sanitize_display_line(&rv.pending_effect_summary),
                        };
                        return WorkflowsUiIntent::None;
                    }
                    if rv.can_answer_review && !rv.run_id.is_empty() && !rv.step_id.is_empty() {
                        return WorkflowsUiIntent::SendCommand(Box::new(
                            WorkflowsCommandRequest::answer_review(
                                rv.run_id.clone(),
                                rv.step_id.clone(),
                                true,
                                None,
                            ),
                        ));
                    }
                }
                WorkflowsUiIntent::None
            }
            KeyCode::Char('N') => {
                if snap.view != "run" {
                    return WorkflowsUiIntent::None;
                }
                if let Some(rv) = &snap.run_view {
                    if rv.can_answer_effect
                        && !rv.run_id.is_empty()
                        && !rv.step_id.is_empty()
                        && !rv.pending_effect_digest.is_empty()
                    {
                        return WorkflowsUiIntent::SendCommand(Box::new(
                            WorkflowsCommandRequest::answer_effect(
                                rv.run_id.clone(),
                                rv.step_id.clone(),
                                rv.pending_effect_digest.clone(),
                                false,
                            ),
                        ));
                    }
                    if rv.can_answer_review && !rv.run_id.is_empty() && !rv.step_id.is_empty() {
                        return WorkflowsUiIntent::SendCommand(Box::new(
                            WorkflowsCommandRequest::answer_review(
                                rv.run_id.clone(),
                                rv.step_id.clone(),
                                false,
                                None,
                            ),
                        ));
                    }
                }
                WorkflowsUiIntent::None
            }
            _ => WorkflowsUiIntent::None,
        }
    }
}

/// Render the standalone Ratatui Workflows destination.
pub fn render_workflows_view(
    state: &mut WorkflowsViewState,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
) {
    render_workflows_view_with_attention(state, None, contract, palette, frame);
}

/// Render the Ratatui Workflows destination with an optional global nav attention badge.
pub fn render_workflows_view_with_attention(
    state: &mut WorkflowsViewState,
    global_attention_badge: Option<&str>,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
) {
    let area = frame.area();
    if area.width < 10 || area.height < 6 {
        return;
    }

    let has_prompt = !matches!(state.mode, WorkflowsInputMode::Normal);
    let has_notice = state.notice.is_some();

    let mut constraints = vec![
        Constraint::Length(1), // shared top nav bar
        Constraint::Length(2), // workflows tabs + draft/run status bar
        Constraint::Min(3),    // main content
    ];
    if has_prompt {
        constraints.push(Constraint::Length(3));
    }
    if has_notice {
        constraints.push(Constraint::Length(1));
    }
    constraints.push(Constraint::Length(1)); // footer

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints(constraints)
        .split(area);

    render_shell_nav_bar(
        "workflows",
        global_attention_badge,
        contract,
        palette,
        frame,
        chunks[0],
    );

    render_header_strip(state, palette, chunks[1], frame);

    let main_area = chunks[2];
    let layout_mode = workflows_layout_mode(main_area.width, main_area.height);
    state.last_layout_mode = layout_mode;
    if layout_mode == WorkflowsLayoutMode::ListOnly {
        state.focus = WorkflowsPaneFocus::List;
    }

    if let Some(snap) = state.snapshot.clone() {
        render_main_content(state, &snap, layout_mode, palette, main_area, frame);
    } else {
        let block = Block::default()
            .borders(Borders::ALL)
            .title(" Workflows ")
            .border_style(Style::default().fg(palette.text_muted));
        let p = Paragraph::new("Connecting to Workflows service…")
            .style(Style::default().fg(palette.text_muted))
            .block(block);
        frame.render_widget(p, main_area);
    }

    let mut next_chunk = 3;
    if has_prompt {
        render_inline_prompt(state, palette, chunks[next_chunk], frame);
        next_chunk += 1;
    }
    if has_notice {
        if let Some(notice) = &state.notice {
            let fg = if notice.is_error {
                palette.status_error_readable
            } else {
                palette.value_fg
            };
            let line = Line::from(Span::styled(
                sanitize_display_line(&notice.text),
                Style::default().fg(fg),
            ));
            frame.render_widget(Paragraph::new(line), chunks[next_chunk]);
        }
        next_chunk += 1;
    }

    let footer_hints = footer_hints_for_state(state);
    render_shell_footer(&footer_hints, contract, palette, frame, chunks[next_chunk]);
}

fn render_header_strip(
    state: &WorkflowsViewState,
    palette: &ResolvedPalette,
    area: Rect,
    frame: &mut Frame<'_>,
) {
    let active_view = state
        .snapshot
        .as_ref()
        .map_or("library", |s| s.view.as_str());
    let tabs = [
        ("1", "Library", "library"),
        ("2", "Steps", "steps"),
        ("3", "Revisions", "revisions"),
        ("4", "Run", "run"),
    ];
    let mut tab_spans: Vec<Span<'static>> = vec![Span::styled(
        " Workflows ",
        Style::default()
            .fg(palette.focus_accent)
            .add_modifier(Modifier::BOLD),
    )];
    for (num, label, id) in tabs {
        let is_active = active_view == id;
        let style = if is_active {
            Style::default()
                .fg(palette.background)
                .bg(palette.focus_accent)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(palette.text_muted)
        };
        tab_spans.push(Span::raw(" "));
        tab_spans.push(Span::styled(format!(" [{num}] {label} "), style));
    }

    if let Some(snap) = &state.snapshot {
        let (badge_text, badge_color) = match snap.draft_status.as_str() {
            "dirty" => (" DIRTY ", palette.status_warning_readable),
            "invalid_json" => (" INVALID JSON ", palette.status_error_readable),
            "inspecting" => (" INSPECTING ", palette.value_fg),
            "locked" => (" LOCKED ", palette.status_error_readable),
            "unavailable" => (" UNAVAILABLE ", palette.text_muted),
            _ => (" CLEAN ", palette.status_ready_readable),
        };
        tab_spans.push(Span::raw("  "));
        tab_spans.push(Span::styled(
            badge_text.to_string(),
            Style::default()
                .fg(palette.background)
                .bg(badge_color)
                .add_modifier(Modifier::BOLD),
        ));
    }

    let status_line = state
        .snapshot
        .as_ref()
        .map(|s| {
            let mut parts = vec![sanitize_display_line(&s.status_line)];
            if !s.filter_text.is_empty() {
                parts.push(format!(
                    "filter: '{}'",
                    sanitize_display_line(&s.filter_text)
                ));
            }
            parts.join(" · ")
        })
        .unwrap_or_else(|| "Awaiting snapshot…".to_string());

    let lines = vec![
        Line::from(tab_spans),
        Line::from(Span::styled(
            format!(" {status_line}"),
            Style::default().fg(palette.text_muted),
        )),
    ];
    frame.render_widget(Paragraph::new(lines), area);
}

fn render_main_content(
    state: &mut WorkflowsViewState,
    snap: &WorkflowsSnapshotResponse,
    layout_mode: WorkflowsLayoutMode,
    palette: &ResolvedPalette,
    area: Rect,
    frame: &mut Frame<'_>,
) {
    if snap.view == "run" {
        render_run_pane(state, snap, palette, area, frame);
        return;
    }

    match layout_mode {
        WorkflowsLayoutMode::Split => {
            let cols = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(42), Constraint::Percentage(58)])
                .split(area);
            render_list_pane(state, snap, palette, cols[0], frame);
            render_inspector_pane(state, snap, palette, cols[1], frame);
        }
        WorkflowsLayoutMode::Stacked => {
            let rows = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Percentage(45), Constraint::Percentage(55)])
                .split(area);
            render_list_pane(state, snap, palette, rows[0], frame);
            render_inspector_pane(state, snap, palette, rows[1], frame);
        }
        WorkflowsLayoutMode::ListOnly => {
            render_list_pane(state, snap, palette, area, frame);
        }
    }
}

fn render_list_pane(
    state: &mut WorkflowsViewState,
    snap: &WorkflowsSnapshotResponse,
    palette: &ResolvedPalette,
    area: Rect,
    frame: &mut Frame<'_>,
) {
    let focused = state.focus == WorkflowsPaneFocus::List;
    let border_fg = if focused {
        palette.focus_accent
    } else {
        palette.text_muted
    };
    let title = match snap.view.as_str() {
        "steps" => format!(" Steps ({}) ", snap.step_rows.len()),
        "revisions" => format!(" Revisions ({}) ", snap.revision_rows.len()),
        _ => format!(
            " Workflows ({}/{}) ",
            snap.workflow_rows.len(),
            snap.total_workflows_count
        ),
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .title(title)
        .border_style(Style::default().fg(border_fg));
    let inner = block.inner(area);
    let visible_rows = inner.height as usize;

    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut selected_idx: Option<usize> = None;

    match snap.view.as_str() {
        "steps" => {
            if snap.step_rows.is_empty() {
                lines.push(Line::from(Span::styled(
                    "No steps yet. Press 'a' to add a step.",
                    Style::default().fg(palette.text_muted),
                )));
            } else {
                for (i, row) in snap.step_rows.iter().enumerate() {
                    let is_sel = row.step_id == snap.selected_step_id;
                    if is_sel {
                        selected_idx = Some(i);
                    }
                    let marker = if is_sel { "▸" } else { " " };
                    let issue_tag = if row.issue_count > 0 {
                        format!(" [!{}]", row.issue_count)
                    } else {
                        String::new()
                    };
                    let text = format!(
                        "{marker} {}. {} [{}]{issue_tag}",
                        row.index + 1,
                        sanitize_display_line(&row.name),
                        sanitize_display_line(&row.type_label)
                    );
                    let style = if is_sel {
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
        "revisions" => {
            if snap.revision_rows.is_empty() {
                lines.push(Line::from(Span::styled(
                    "No saved revisions for this workflow.",
                    Style::default().fg(palette.text_muted),
                )));
            } else {
                for (i, row) in snap.revision_rows.iter().enumerate() {
                    let is_sel = row.revision_id == snap.selected_revision_id;
                    if is_sel {
                        selected_idx = Some(i);
                    }
                    let marker = if is_sel { "▸" } else { " " };
                    let mut flags = Vec::new();
                    if row.is_head {
                        flags.push("HEAD");
                    }
                    if row.is_inspected {
                        flags.push("INSPECTED");
                    }
                    let flag_str = if flags.is_empty() {
                        String::new()
                    } else {
                        format!(" [{}]", flags.join(","))
                    };
                    let short_id: String = row.revision_id.chars().take(8).collect();
                    let text = format!(
                        "{marker} {} · {} ({} steps){flag_str}",
                        sanitize_display_line(&short_id),
                        sanitize_display_line(&row.name),
                        row.step_count
                    );
                    let style = if is_sel {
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
        _ => {
            if snap.workflow_rows.is_empty() {
                let empty_msg = if !snap.capabilities.authoring_available {
                    "Workflows authoring service is unavailable."
                } else if !snap.filter_text.is_empty() {
                    "No workflows match filter. Press 'c' to clear."
                } else {
                    "No workflows yet. Press 'n' to create one."
                };
                lines.push(Line::from(Span::styled(
                    empty_msg,
                    Style::default().fg(palette.text_muted),
                )));
            } else {
                for (i, row) in snap.workflow_rows.iter().enumerate() {
                    let is_sel = row.is_selected || row.workflow_id == snap.selected_workflow_id;
                    if is_sel {
                        selected_idx = Some(i);
                    }
                    let marker = if is_sel { "▸" } else { " " };
                    let dirty_mark = if row.is_dirty { " *" } else { "" };
                    let text = format!(
                        "{marker} {}{dirty_mark} ({} steps)",
                        sanitize_display_line(&row.name),
                        row.step_count
                    );
                    let style = if is_sel {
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
    }

    if state.list_follow_selection {
        if let Some(sel) = selected_idx {
            if visible_rows > 0 {
                if sel < state.list_scroll {
                    state.list_scroll = sel;
                } else if sel >= state.list_scroll + visible_rows {
                    state.list_scroll = sel + 1 - visible_rows;
                }
            }
        }
    }
    let max_scroll = lines.len().saturating_sub(visible_rows.max(1));
    state.list_scroll = state.list_scroll.min(max_scroll);

    let paragraph = Paragraph::new(lines)
        .block(block)
        .scroll((state.list_scroll.min(u16::MAX as usize) as u16, 0));
    frame.render_widget(paragraph, area);
}

fn render_inspector_pane(
    state: &mut WorkflowsViewState,
    snap: &WorkflowsSnapshotResponse,
    palette: &ResolvedPalette,
    area: Rect,
    frame: &mut Frame<'_>,
) {
    let focused = state.focus == WorkflowsPaneFocus::Inspector;
    let border_fg = if focused {
        palette.focus_accent
    } else {
        palette.text_muted
    };
    let title = match snap.view.as_str() {
        "steps" => " Step Inspector ",
        "revisions" => " Revision & Workflow Detail ",
        _ => " Workflow Detail ",
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .title(title)
        .border_style(Style::default().fg(border_fg));
    let inner = block.inner(area);

    let mut lines: Vec<Line<'static>> = Vec::new();
    if snap.view == "steps" {
        if let Some(sd) = &snap.selected_step_detail {
            append_step_detail_lines(sd, state.selected_field_index, palette, &mut lines);
        } else {
            lines.push(Line::from(Span::styled(
                "No step selected.",
                Style::default().fg(palette.text_muted),
            )));
        }
    } else if let Some(wd) = &snap.selected_workflow_detail {
        append_workflow_detail_lines(wd, palette, &mut lines);
    } else {
        lines.push(Line::from(Span::styled(
            "No workflow selected.",
            Style::default().fg(palette.text_muted),
        )));
    }

    if !snap.issues.is_empty() {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            format!("Validation Issues ({})", snap.issues.len()),
            Style::default()
                .fg(palette.status_warning_readable)
                .add_modifier(Modifier::BOLD),
        )));
        for iss in &snap.issues {
            let ptr = sanitize_display_line(&iss.pointer);
            let msg = sanitize_display_line(&iss.message);
            let code = sanitize_display_line(&iss.code);
            let prefix = if ptr.is_empty() {
                code
            } else {
                format!("{ptr} [{code}]")
            };
            lines.push(Line::from(Span::styled(
                format!("• {prefix}: {msg}"),
                Style::default().fg(palette.status_warning_readable),
            )));
        }
    }

    let inner_width = inner.width.max(1) as usize;
    let wrapped_total: usize = lines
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
    let max_scroll = wrapped_total.saturating_sub(inner.height.max(1) as usize);
    state.inspector_scroll = state.inspector_scroll.min(max_scroll);

    let paragraph = Paragraph::new(lines)
        .block(block)
        .wrap(Wrap { trim: false })
        .scroll((state.inspector_scroll.min(u16::MAX as usize) as u16, 0));
    frame.render_widget(paragraph, area);
}

fn append_workflow_detail_lines(
    wd: &WorkflowDetailPayload,
    palette: &ResolvedPalette,
    lines: &mut Vec<Line<'static>>,
) {
    lines.push(Line::from(Span::styled(
        sanitize_display_line(&wd.name),
        Style::default()
            .fg(palette.text_primary)
            .add_modifier(Modifier::BOLD),
    )));
    lines.push(Line::from(Span::styled(
        format!(
            "ID: {} · Head: {}",
            sanitize_display_line(&wd.workflow_id),
            sanitize_display_line(&wd.head_revision_id)
        ),
        Style::default().fg(palette.text_muted),
    )));
    if !wd.description.is_empty() {
        for desc_line in wd.description.lines().take(4) {
            lines.push(Line::from(sanitize_display_line(desc_line)));
        }
    }
    if !wd.input_keys.is_empty() {
        let keys: Vec<String> = wd
            .input_keys
            .iter()
            .map(|k| sanitize_display_line(k))
            .collect();
        lines.push(Line::from(format!("Inputs: {}", keys.join(", "))));
    }
    let ready_color = if wd.run_readiness_ok {
        palette.status_ready_readable
    } else {
        palette.status_warning_readable
    };
    lines.push(Line::from(Span::styled(
        format!(
            "Run readiness: {}",
            sanitize_display_line(&wd.run_readiness_reason)
        ),
        Style::default().fg(ready_color),
    )));
    if wd.is_inspecting {
        lines.push(Line::from(Span::styled(
            format!(
                "Inspecting immutable revision {} ([b] return · [C] copy to head)",
                sanitize_display_line(&wd.inspected_revision_id)
            ),
            Style::default().fg(palette.value_fg),
        )));
    }
    if !wd.draft_error.is_empty() {
        lines.push(Line::from(Span::styled(
            format!("Draft error: {}", sanitize_display_line(&wd.draft_error)),
            Style::default().fg(palette.status_error_readable),
        )));
    }
    if !wd.raw_json_excerpt.is_empty() {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "Definition JSON (excerpt):",
            Style::default().fg(palette.text_muted),
        )));
        for raw_line in wd.raw_json_excerpt.lines().take(12) {
            lines.push(Line::from(Span::styled(
                sanitize_display_line(raw_line),
                Style::default().fg(palette.text_muted),
            )));
        }
    }
}

fn append_step_detail_lines(
    sd: &WorkflowStepDetailPayload,
    selected_field_index: usize,
    palette: &ResolvedPalette,
    lines: &mut Vec<Line<'static>>,
) {
    lines.push(Line::from(Span::styled(
        format!(
            "{}. {} ({})",
            sd.index + 1,
            sanitize_display_line(&sd.name),
            sanitize_display_line(&sd.type_label)
        ),
        Style::default()
            .fg(palette.text_primary)
            .add_modifier(Modifier::BOLD),
    )));
    lines.push(Line::from(Span::styled(
        format!(
            "ID: {} · type: {} · retry: {} · timeout: {}s",
            sanitize_display_line(&sd.step_id),
            sanitize_display_line(&sd.step_type),
            sd.retry,
            sd.timeout_seconds
        ),
        Style::default().fg(palette.text_muted),
    )));
    if !sd.fields.is_empty() {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "Fields ([ / ] select · e edit):",
            Style::default()
                .fg(palette.focus_accent)
                .add_modifier(Modifier::BOLD),
        )));
        for (idx, field) in sd.fields.iter().enumerate() {
            let is_sel = idx == selected_field_index;
            let marker = if is_sel { "▸" } else { " " };
            let req = if field.required { "*" } else { "" };
            let lock = if field.editable { "" } else { " [ro]" };
            let preview = sanitize_display_line(&field.value_text);
            let style = if is_sel {
                Style::default()
                    .fg(palette.focus_accent)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(palette.text_primary)
            };
            lines.push(Line::from(Span::styled(
                format!(
                    "{marker} {}{req} ({}){lock}: {preview}",
                    sanitize_display_line(&field.label),
                    sanitize_display_line(&field.value_type)
                ),
                style,
            )));
        }
    }
    if !sd.raw_json_excerpt.is_empty() {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "Step JSON:",
            Style::default().fg(palette.text_muted),
        )));
        for raw_line in sd.raw_json_excerpt.lines().take(10) {
            lines.push(Line::from(Span::styled(
                sanitize_display_line(raw_line),
                Style::default().fg(palette.text_muted),
            )));
        }
    }
}

fn render_run_pane(
    state: &mut WorkflowsViewState,
    snap: &WorkflowsSnapshotResponse,
    palette: &ResolvedPalette,
    area: Rect,
    frame: &mut Frame<'_>,
) {
    let block = Block::default()
        .borders(Borders::ALL)
        .title(" Workflow Run Session ")
        .border_style(Style::default().fg(palette.focus_accent));
    let inner = block.inner(area);

    let mut lines: Vec<Line<'static>> = Vec::new();
    if let Some(rv) = &snap.run_view {
        append_run_view_lines(rv, palette, &mut lines);
    } else if !snap.capabilities.session_available {
        lines.push(Line::from(Span::styled(
            "No live WorkflowSession attached.",
            Style::default().fg(palette.text_muted),
        )));
    } else {
        lines.push(Line::from(Span::styled(
            "Idle — no active workflow run.",
            Style::default().fg(palette.text_muted),
        )));
    }

    let inner_width = inner.width.max(1) as usize;
    let wrapped_total: usize = lines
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
    let max_scroll = wrapped_total.saturating_sub(inner.height.max(1) as usize);
    state.inspector_scroll = state.inspector_scroll.min(max_scroll);

    let paragraph = Paragraph::new(lines)
        .block(block)
        .wrap(Wrap { trim: false })
        .scroll((state.inspector_scroll.min(u16::MAX as usize) as u16, 0));
    frame.render_widget(paragraph, area);
}

fn append_run_view_lines(
    rv: &WorkflowRunPayload,
    palette: &ResolvedPalette,
    lines: &mut Vec<Line<'static>>,
) {
    let state_color = match rv.state.as_str() {
        "running" | "ready" => palette.value_fg,
        "review" | "approval" => palette.status_warning_readable,
        "completed" => palette.status_ready_readable,
        "failed" | "rejected" | "cancelled" | "uncertain" => palette.status_error_readable,
        _ => palette.text_muted,
    };
    lines.push(Line::from(vec![
        Span::styled("State: ", Style::default().fg(palette.text_muted)),
        Span::styled(
            sanitize_display_line(&rv.state).to_uppercase(),
            Style::default()
                .fg(state_color)
                .add_modifier(Modifier::BOLD),
        ),
    ]));
    lines.push(Line::from(format!(
        "Run: {} · Workflow: {} · Step: {}",
        sanitize_display_line(&rv.run_id),
        sanitize_display_line(&rv.workflow_id),
        sanitize_display_line(&rv.step_id)
    )));
    if !rv.message_code.is_empty() {
        lines.push(Line::from(format!(
            "Code: {}",
            sanitize_display_line(&rv.message_code)
        )));
    }
    if !rv.note_id.is_empty() {
        lines.push(Line::from(format!(
            "Created Note: {}",
            sanitize_display_line(&rv.note_id)
        )));
    }
    if rv.can_answer_review {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "Human Review Waiting ([y] Accept · [N] Reject):",
            Style::default()
                .fg(palette.status_warning_readable)
                .add_modifier(Modifier::BOLD),
        )));
        if !rv.review_instructions.is_empty() {
            for line in rv.review_instructions.lines().take(6) {
                lines.push(Line::from(sanitize_display_line(line)));
            }
        }
        if !rv.review_text.is_empty() {
            lines.push(Line::from(Span::styled(
                "Review Text:",
                Style::default().fg(palette.text_muted),
            )));
            for line in rv.review_text.lines().take(6) {
                lines.push(Line::from(sanitize_display_line(line)));
            }
        }
    }
    if rv.can_answer_effect {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "Effect Approval Waiting ([y] Approve · [N] Deny):",
            Style::default()
                .fg(palette.status_warning_readable)
                .add_modifier(Modifier::BOLD),
        )));
        lines.push(Line::from(format!(
            "Effect: {}",
            sanitize_display_line(&rv.pending_effect_summary)
        )));
        let short_digest: String = rv.pending_effect_digest.chars().take(12).collect();
        lines.push(Line::from(Span::styled(
            format!("Digest: {}", sanitize_display_line(&short_digest)),
            Style::default().fg(palette.text_muted),
        )));
    }
    if rv.can_cancel {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "Press [X] to cancel active run.",
            Style::default().fg(palette.text_muted),
        )));
    }
}

fn tail_window(text: &str, max_width: usize) -> String {
    if max_width == 0 {
        return String::new();
    }
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_width {
        return text.to_string();
    }
    let start = chars.len().saturating_sub(max_width.saturating_sub(1));
    let mut out = String::from("…");
    for ch in &chars[start..] {
        out.push(*ch);
    }
    out
}

fn render_inline_prompt(
    state: &WorkflowsViewState,
    palette: &ResolvedPalette,
    area: Rect,
    frame: &mut Frame<'_>,
) {
    let (title, raw_body): (String, String) = match &state.mode {
        WorkflowsInputMode::FilterEdit => (
            " Filter Workflows (Enter apply · Esc cancel) ".to_string(),
            format!("/{}", sanitize_display_line(&state.filter_draft)),
        ),
        WorkflowsInputMode::NewWorkflow { draft } => (
            " New Workflow Name (Enter create · Esc cancel) ".to_string(),
            format!("> {}", sanitize_display_line(draft)),
        ),
        WorkflowsInputMode::AddStepPicker { selected_index, .. } => {
            let options = state.authorable_step_types();
            let clamped_idx = (*selected_index).min(options.len().saturating_sub(1));
            let items: Vec<String> = options
                .iter()
                .enumerate()
                .map(|(i, st)| {
                    let clean = sanitize_display_line(st);
                    if i == clamped_idx {
                        format!("[{}:*{clean}*]", i + 1)
                    } else {
                        format!("{}:{clean}", i + 1)
                    }
                })
                .collect();
            let max_pick = options.len().clamp(1, 9);
            (
                format!(" Add Step (j/k or 1-{max_pick} · Enter confirm · Esc cancel) "),
                items.join("  "),
            )
        }
        WorkflowsInputMode::EditField {
            label,
            value_type,
            draft,
            ..
        } => (
            " Edit Field (Enter save · Esc cancel) ".to_string(),
            format!(
                "{} ({}): {}",
                sanitize_display_line(label),
                sanitize_display_line(value_type),
                sanitize_display_line(draft)
            ),
        ),
        WorkflowsInputMode::ConfirmDeleteStep { step_name, .. } => (
            " Confirm Delete Step (y/Enter delete · n/Esc cancel) ".to_string(),
            format!("Delete step '{}'?", sanitize_display_line(step_name)),
        ),
        WorkflowsInputMode::ConfirmEffect {
            summary,
            effect_digest,
            ..
        } => {
            let short_digest: String = effect_digest.chars().take(12).collect();
            (
                " Confirm Effect Approval (y/Enter approve · n deny · Esc cancel) ".to_string(),
                format!(
                    "{} [{}]",
                    sanitize_display_line(summary),
                    sanitize_display_line(&short_digest)
                ),
            )
        }
        WorkflowsInputMode::Normal => return,
    };

    let block = Block::default()
        .borders(Borders::ALL)
        .title(title)
        .border_style(Style::default().fg(palette.focus_accent));
    let inner_width = block.inner(area).width as usize;
    let body = if matches!(
        state.mode,
        WorkflowsInputMode::FilterEdit
            | WorkflowsInputMode::NewWorkflow { .. }
            | WorkflowsInputMode::EditField { .. }
    ) {
        tail_window(&raw_body, inner_width)
    } else {
        raw_body
    };
    let p = Paragraph::new(body)
        .style(Style::default().fg(palette.text_primary))
        .block(block);
    frame.render_widget(p, area);
}

fn footer_hints_for_state(state: &WorkflowsViewState) -> Vec<(&'static str, &'static str)> {
    match state.mode {
        WorkflowsInputMode::FilterEdit => vec![("Enter", "Apply"), ("Esc", "Cancel")],
        WorkflowsInputMode::NewWorkflow { .. } => vec![("Enter", "Create"), ("Esc", "Cancel")],
        WorkflowsInputMode::AddStepPicker { .. } => {
            vec![("j/k", "Pick"), ("Enter", "Add"), ("Esc", "Cancel")]
        }
        WorkflowsInputMode::EditField { .. } => vec![("Enter", "Save"), ("Esc", "Cancel")],
        WorkflowsInputMode::ConfirmDeleteStep { .. } => {
            vec![("y", "Delete"), ("n", "Cancel")]
        }
        WorkflowsInputMode::ConfirmEffect { .. } => {
            vec![("y", "Approve"), ("n", "Deny"), ("Esc", "Cancel")]
        }
        WorkflowsInputMode::Normal => {
            let Some(snap) = state.snapshot.as_ref() else {
                return vec![("r", "Refresh")];
            };
            match snap.view.as_str() {
                "steps" => vec![
                    ("j/k", "Nav"),
                    ("a", "Add"),
                    ("e", "Edit"),
                    ("s", "Save"),
                    ("x", "Del"),
                    ("1-4", "View"),
                ],
                "revisions" => vec![
                    ("j/k", "Nav"),
                    ("Enter", "Inspect"),
                    ("b", "Draft"),
                    ("C", "Copy"),
                    ("1-4", "View"),
                ],
                "run" => vec![
                    ("y", "Accept"),
                    ("N", "Deny"),
                    ("X", "Cancel"),
                    ("r", "Refresh"),
                    ("1-4", "View"),
                ],
                _ => vec![
                    ("j/k", "Nav"),
                    ("/", "Filter"),
                    ("n", "New"),
                    ("s", "Save"),
                    ("v", "Check"),
                    ("1-4", "View"),
                ],
            }
        }
    }
}
