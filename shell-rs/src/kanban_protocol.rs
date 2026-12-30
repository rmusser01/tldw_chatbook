//! Typed protocol models for the Kanban destination (ADR-385 Rule 5 Step 2).
//!
//! Mirrors `tldw_chatbook/Kanban_Interop/protocol.py` 1:1 over the single v3
//! `ControlMessage` framing in `crate::protocol`.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::protocol::{validate_payload_keys, ControlMessage, ProtocolError};

/// Kanban payload schema version matching `KANBAN_PROTOCOL_SCHEMA_VERSION`.
pub const KANBAN_PROTOCOL_SCHEMA_VERSION: u32 = 1;

/// Maximum Kanban board key length in Unicode scalar values.
pub const MAX_KANBAN_BOARD_KEY_CHARS: usize = 1024;

/// Maximum Kanban wire identifier length in Unicode scalar values.
pub const MAX_KANBAN_ID_CHARS: usize = 256;

/// Maximum Kanban filter text length in Unicode scalar values.
pub const MAX_KANBAN_QUERY_CHARS: usize = 1024;

/// Maximum Kanban command refusal reason length in Unicode scalar values.
pub const MAX_KANBAN_REASON_CHARS: usize = 128;

/// Bounded collection ceilings matching `Kanban_Interop/protocol.py`.
pub const MAX_KANBAN_BOARDS: usize = 128;
pub const MAX_KANBAN_COLUMNS: usize = 32;
pub const MAX_KANBAN_CARDS_PER_COLUMN: usize = 500;
pub const MAX_KANBAN_TOTAL_CARDS: usize = 2_000;
pub const MAX_KANBAN_COUNT: usize = 1_000_000;
pub const MAX_KANBAN_CHECKLIST_ITEMS: usize = 200;
pub const MAX_KANBAN_TAGS: usize = 64;
pub const MAX_KANBAN_WARNINGS: usize = 32;
pub const MAX_KANBAN_ACTIONS: usize = 16;

/// Per-string UTF-8 byte ceiling for short display strings.
pub const MAX_KANBAN_TEXT_BYTES: usize = 4096;

/// Per-string UTF-8 byte ceiling for multi-line card description payloads.
pub const MAX_KANBAN_DESCRIPTION_BYTES: usize = 65_536;

/// Valid Kanban selection directions.
pub const VALID_KANBAN_DIRECTIONS: &[&str] = &["left", "right", "up", "down"];

/// Valid Kanban board source kinds on `boards` entries.
pub const VALID_KANBAN_BOARD_SOURCE_KINDS: &[&str] = &["local", "backlog_md"];

/// Valid Kanban snapshot `source_kind` values (including `"none"` when empty).
pub const VALID_KANBAN_SNAPSHOT_SOURCE_KINDS: &[&str] = &["local", "backlog_md", "none"];

/// Valid Kanban board origins.
pub const VALID_KANBAN_ORIGINS: &[&str] = &["local_db", "config", "workspace"];

/// Valid Kanban command action names matching `VALID_KANBAN_ACTIONS`.
pub const VALID_KANBAN_ACTIONS: &[&str] = &[
    "refresh",
    "select_board",
    "apply_nav_context",
    "set_filter",
    "clear_filters",
    "select_card",
    "move_selection",
    "bootstrap_board",
    "create_card",
    "update_card",
    "move_card",
    "move_card_relative",
    "reorder_card",
    "toggle_checklist_item",
    "add_checklist_item",
    "archive_card",
    "delete_card",
];

/// Valid Kanban command response statuses.
pub const VALID_KANBAN_STATUSES: &[&str] = &["ok", "declined", "error"];

/// Valid Kanban command response severities.
pub const VALID_KANBAN_SEVERITIES: &[&str] = &["information", "warning", "error"];

fn has_control_chars(value: &str) -> bool {
    value.chars().any(|ch| {
        let code = ch as u32;
        code < 0x20 || code == 0x7F || (0x80..=0x9F).contains(&code)
    })
}

fn has_disallowed_multiline_control_chars(value: &str) -> bool {
    value.chars().any(|ch| {
        let code = ch as u32;
        if code == 0x09 || code == 0x0A || code == 0x0D {
            return false;
        }
        code < 0x20 || code == 0x7F || (0x80..=0x9F).contains(&code)
    })
}

pub fn validate_kanban_identifier(
    value: &str,
    allow_empty: bool,
    max_chars: usize,
    err_code: &'static str,
) -> Result<(), ProtocolError> {
    if value.is_empty() {
        if allow_empty {
            return Ok(());
        }
        return Err(ProtocolError::new(err_code, "identifier must not be empty"));
    }
    if value.chars().count() > max_chars || has_control_chars(value) {
        return Err(ProtocolError::new(
            err_code,
            format!("identifier must be <= {max_chars} control-free characters"),
        ));
    }
    Ok(())
}

fn validate_bounded_text(
    value: &str,
    max_bytes: usize,
    allow_multiline: bool,
    err_code: &'static str,
) -> Result<(), ProtocolError> {
    if value.len() > max_bytes {
        return Err(ProtocolError::new(
            err_code,
            format!("text exceeds {max_bytes} UTF-8 bytes"),
        ));
    }
    if allow_multiline {
        if has_disallowed_multiline_control_chars(value) {
            return Err(ProtocolError::new(
                err_code,
                "multiline text contains disallowed control characters",
            ));
        }
    } else if has_control_chars(value) {
        return Err(ProtocolError::new(
            err_code,
            "single-line text contains control characters",
        ));
    }
    Ok(())
}

fn validate_query(value: &str) -> Result<(), ProtocolError> {
    if value.chars().count() > MAX_KANBAN_QUERY_CHARS || has_control_chars(value) {
        return Err(ProtocolError::new(
            "invalid_kanban_filter",
            format!("filter text must be <= {MAX_KANBAN_QUERY_CHARS} control-free characters"),
        ));
    }
    Ok(())
}

fn validate_string_list(
    items: &[String],
    max_items: usize,
    max_bytes: usize,
) -> Result<(), ProtocolError> {
    if items.len() > max_items {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            format!("list exceeds {max_items} items"),
        ));
    }
    for item in items {
        validate_bounded_text(item, max_bytes, false, "invalid_payload_field")?;
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KanbanBoardPayload {
    pub board_key: String,
    pub source_kind: String,
    pub name: String,
    pub read_only: bool,
    pub origin: String,
}

impl KanbanBoardPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_kanban_identifier(
            &self.board_key,
            false,
            MAX_KANBAN_BOARD_KEY_CHARS,
            "invalid_kanban_board_key",
        )?;
        if !VALID_KANBAN_BOARD_SOURCE_KINDS.contains(&self.source_kind.as_str()) {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                format!("unsupported board source_kind {}", self.source_kind),
            ));
        }
        if !VALID_KANBAN_ORIGINS.contains(&self.origin.as_str()) {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                format!("unsupported board origin {}", self.origin),
            ));
        }
        validate_bounded_text(
            &self.name,
            MAX_KANBAN_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KanbanCapabilitiesPayload {
    pub can_manage_columns: bool,
    pub can_edit_due_date: bool,
    pub can_edit_assignees: bool,
    pub can_edit_milestone: bool,
    pub can_reorder_cards: bool,
    pub can_delete_cards: bool,
    pub can_add_checklist_items: bool,
    pub read_only: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KanbanChecklistItemPayload {
    pub checklist_id: String,
    pub checklist_name: String,
    pub item_id: String,
    pub text: String,
    pub checked: bool,
}

impl KanbanChecklistItemPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_kanban_identifier(
            &self.checklist_id,
            false,
            MAX_KANBAN_ID_CHARS,
            "invalid_payload_field",
        )?;
        validate_bounded_text(
            &self.checklist_name,
            MAX_KANBAN_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_kanban_identifier(
            &self.item_id,
            false,
            MAX_KANBAN_ID_CHARS,
            "invalid_payload_field",
        )?;
        validate_bounded_text(
            &self.text,
            MAX_KANBAN_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KanbanCardSummaryPayload {
    pub card_id: String,
    pub display_id: String,
    pub title: String,
    pub status: String,
    pub priority: String,
    pub due_date: String,
    pub labels: Vec<String>,
    pub assignees: Vec<String>,
    pub milestone: String,
    pub checklist_done: usize,
    pub checklist_total: usize,
    pub details_loaded: bool,
}

impl KanbanCardSummaryPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_kanban_identifier(
            &self.card_id,
            false,
            MAX_KANBAN_ID_CHARS,
            "invalid_kanban_card_id",
        )?;
        validate_bounded_text(
            &self.display_id,
            MAX_KANBAN_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_bounded_text(
            &self.title,
            MAX_KANBAN_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_kanban_identifier(
            &self.status,
            false,
            MAX_KANBAN_ID_CHARS,
            "invalid_payload_field",
        )?;
        validate_bounded_text(
            &self.priority,
            MAX_KANBAN_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_bounded_text(
            &self.due_date,
            MAX_KANBAN_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_string_list(&self.labels, MAX_KANBAN_TAGS, MAX_KANBAN_TEXT_BYTES)?;
        validate_string_list(&self.assignees, MAX_KANBAN_TAGS, MAX_KANBAN_TEXT_BYTES)?;
        validate_bounded_text(
            &self.milestone,
            MAX_KANBAN_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        if self.checklist_total > MAX_KANBAN_CHECKLIST_ITEMS
            || self.checklist_done > self.checklist_total
        {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "invalid checklist_done/checklist_total counts",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KanbanCardDetailPayload {
    pub card_id: String,
    pub display_id: String,
    pub title: String,
    pub status: String,
    pub description: String,
    pub priority: String,
    pub due_date: String,
    pub labels: Vec<String>,
    pub assignees: Vec<String>,
    pub milestone: String,
    pub checklist_done: usize,
    pub checklist_total: usize,
    pub checklists: Vec<KanbanChecklistItemPayload>,
    pub updated_at: String,
    pub details_loaded: bool,
}

impl KanbanCardDetailPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_kanban_identifier(
            &self.card_id,
            false,
            MAX_KANBAN_ID_CHARS,
            "invalid_kanban_card_id",
        )?;
        validate_bounded_text(
            &self.display_id,
            MAX_KANBAN_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_bounded_text(
            &self.title,
            MAX_KANBAN_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_kanban_identifier(
            &self.status,
            false,
            MAX_KANBAN_ID_CHARS,
            "invalid_payload_field",
        )?;
        validate_bounded_text(
            &self.description,
            MAX_KANBAN_DESCRIPTION_BYTES,
            true,
            "invalid_payload_field",
        )?;
        validate_bounded_text(
            &self.priority,
            MAX_KANBAN_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_bounded_text(
            &self.due_date,
            MAX_KANBAN_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_string_list(&self.labels, MAX_KANBAN_TAGS, MAX_KANBAN_TEXT_BYTES)?;
        validate_string_list(&self.assignees, MAX_KANBAN_TAGS, MAX_KANBAN_TEXT_BYTES)?;
        validate_bounded_text(
            &self.milestone,
            MAX_KANBAN_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        if self.checklist_total > MAX_KANBAN_CHECKLIST_ITEMS
            || self.checklist_done > self.checklist_total
        {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "invalid checklist_done/checklist_total counts",
            ));
        }
        if self.checklists.len() > MAX_KANBAN_CHECKLIST_ITEMS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                format!("checklists exceeds {MAX_KANBAN_CHECKLIST_ITEMS}"),
            ));
        }
        for item in &self.checklists {
            item.validate()?;
        }
        validate_bounded_text(
            &self.updated_at,
            MAX_KANBAN_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KanbanColumnPayload {
    pub status: String,
    pub list_id: String,
    pub total_count: usize,
    pub visible_count: usize,
    pub cards: Vec<KanbanCardSummaryPayload>,
}

impl KanbanColumnPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_kanban_identifier(
            &self.status,
            false,
            MAX_KANBAN_ID_CHARS,
            "invalid_payload_field",
        )?;
        validate_kanban_identifier(
            &self.list_id,
            true,
            MAX_KANBAN_ID_CHARS,
            "invalid_payload_field",
        )?;
        if self.cards.len() > MAX_KANBAN_CARDS_PER_COLUMN {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                format!("column cards exceeds {MAX_KANBAN_CARDS_PER_COLUMN}"),
            ));
        }
        if self.visible_count != self.cards.len()
            || self.total_count < self.visible_count
            || self.total_count > MAX_KANBAN_COUNT
        {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "inconsistent column visible_count/total_count",
            ));
        }
        for card in &self.cards {
            card.validate()?;
            if card.status != self.status {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "card.status must match enclosing column status",
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KanbanActionPayload {
    pub action_id: String,
    pub label: String,
    pub enabled: bool,
    pub reason: String,
}

impl KanbanActionPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_kanban_identifier(
            &self.action_id,
            false,
            MAX_KANBAN_ID_CHARS,
            "invalid_payload_field",
        )?;
        validate_bounded_text(
            &self.label,
            MAX_KANBAN_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_bounded_text(
            &self.reason,
            MAX_KANBAN_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        Ok(())
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KanbanSnapshotRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refresh: Option<bool>,
}

impl KanbanSnapshotRequest {
    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        ControlMessage::new("kanban.snapshot.request", request_id, deadline_ms, payload)
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "kanban.snapshot.request" {
            return Err(ProtocolError::new(
                "unexpected_message_type",
                &msg.message_type,
            ));
        }
        validate_payload_keys(&msg.payload, &[], &["refresh"])?;
        if let Some(obj) = msg.payload.as_object() {
            if let Some(val) = obj.get("refresh") {
                if !val.is_boolean() {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "refresh must be a boolean",
                    ));
                }
            }
        }
        serde_json::from_value(msg.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KanbanSnapshotResponse {
    pub schema_version: u32,
    pub revision: u64,
    pub boards: Vec<KanbanBoardPayload>,
    pub active_board_key: String,
    pub board_name: String,
    pub source_kind: String,
    pub has_board: bool,
    pub capabilities: KanbanCapabilitiesPayload,
    pub filter_text: String,
    pub filter_priority: String,
    pub filter_label: String,
    pub available_priorities: Vec<String>,
    pub available_labels: Vec<String>,
    pub status_line: String,
    pub parse_warnings: Vec<String>,
    pub columns: Vec<KanbanColumnPayload>,
    pub selected_column: String,
    pub selected_card_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_card: Option<KanbanCardDetailPayload>,
    pub actions: Vec<KanbanActionPayload>,
}

impl KanbanSnapshotResponse {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.schema_version != KANBAN_PROTOCOL_SCHEMA_VERSION {
            return Err(ProtocolError::new(
                "unsupported_schema_version",
                format!("unsupported kanban schema_version {}", self.schema_version),
            ));
        }
        if self.boards.len() > MAX_KANBAN_BOARDS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                format!("boards exceeds {MAX_KANBAN_BOARDS}"),
            ));
        }
        for board in &self.boards {
            board.validate()?;
        }
        validate_kanban_identifier(
            &self.active_board_key,
            true,
            MAX_KANBAN_BOARD_KEY_CHARS,
            "invalid_kanban_board_key",
        )?;
        validate_bounded_text(
            &self.board_name,
            MAX_KANBAN_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        if !VALID_KANBAN_SNAPSHOT_SOURCE_KINDS.contains(&self.source_kind.as_str()) {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                format!("unsupported snapshot source_kind {}", self.source_kind),
            ));
        }
        if (!self.has_board && (self.source_kind != "none" || !self.active_board_key.is_empty()))
            || (self.has_board && self.source_kind == "none")
        {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "inconsistent has_board, source_kind, or active_board_key",
            ));
        }
        validate_query(&self.filter_text)?;
        validate_bounded_text(
            &self.filter_priority,
            MAX_KANBAN_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_bounded_text(
            &self.filter_label,
            MAX_KANBAN_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_string_list(
            &self.available_priorities,
            MAX_KANBAN_TAGS,
            MAX_KANBAN_TEXT_BYTES,
        )?;
        validate_string_list(
            &self.available_labels,
            MAX_KANBAN_TAGS,
            MAX_KANBAN_TEXT_BYTES,
        )?;
        validate_bounded_text(
            &self.status_line,
            MAX_KANBAN_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_string_list(
            &self.parse_warnings,
            MAX_KANBAN_WARNINGS,
            MAX_KANBAN_TEXT_BYTES,
        )?;

        if self.columns.len() > MAX_KANBAN_COLUMNS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                format!("columns exceeds {MAX_KANBAN_COLUMNS}"),
            ));
        }
        if !self.has_board && !self.columns.is_empty() {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "columns must be empty when has_board is false",
            ));
        }
        let mut seen_statuses = HashSet::new();
        let mut card_status_by_id: HashMap<&str, &str> = HashMap::new();
        let mut total_cards = 0usize;
        for col in &self.columns {
            col.validate()?;
            if !seen_statuses.insert(col.status.as_str()) {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    format!("duplicate column status {}", col.status),
                ));
            }
            for card in &col.cards {
                if card_status_by_id
                    .insert(card.card_id.as_str(), col.status.as_str())
                    .is_some()
                {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        format!("duplicate card_id {}", card.card_id),
                    ));
                }
            }
            total_cards = total_cards.saturating_add(col.cards.len());
        }
        if total_cards > MAX_KANBAN_TOTAL_CARDS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                format!("total cards exceeds {MAX_KANBAN_TOTAL_CARDS}"),
            ));
        }

        validate_kanban_identifier(
            &self.selected_column,
            true,
            MAX_KANBAN_ID_CHARS,
            "invalid_payload_field",
        )?;
        if !self.selected_column.is_empty()
            && !seen_statuses.contains(self.selected_column.as_str())
        {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "selected_column is not present in columns",
            ));
        }

        validate_kanban_identifier(
            &self.selected_card_id,
            true,
            MAX_KANBAN_ID_CHARS,
            "invalid_kanban_card_id",
        )?;
        if self.selected_card_id.is_empty() {
            if self.selected_card.is_some() {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "selected_card must be absent when selected_card_id is empty",
                ));
            }
        } else {
            let owner_col = card_status_by_id
                .get(self.selected_card_id.as_str())
                .copied()
                .ok_or_else(|| {
                    ProtocolError::new(
                        "invalid_payload_field",
                        "selected_card_id must exist in snapshot columns",
                    )
                })?;
            if self.selected_column != owner_col {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "selected_column must match selected card column",
                ));
            }
            let detail = self.selected_card.as_ref().ok_or_else(|| {
                ProtocolError::new(
                    "invalid_payload_field",
                    "selected_card must be present when selected_card_id is non-empty",
                )
            })?;
            detail.validate()?;
            if detail.card_id != self.selected_card_id || detail.status != owner_col {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "selected_card id/status must match selected_card_id and column",
                ));
            }
        }
        if !self.has_board
            && (!self.selected_column.is_empty()
                || !self.selected_card_id.is_empty()
                || self.selected_card.is_some())
        {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "selection must be empty when has_board is false",
            ));
        }

        if self.actions.len() > MAX_KANBAN_ACTIONS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                format!("actions exceeds {MAX_KANBAN_ACTIONS}"),
            ));
        }
        for action in &self.actions {
            action.validate()?;
        }
        Ok(())
    }

    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        ControlMessage::new("kanban.snapshot.response", request_id, deadline_ms, payload)
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "kanban.snapshot.response" {
            return Err(ProtocolError::new(
                "unexpected_message_type",
                &msg.message_type,
            ));
        }
        validate_payload_keys(
            &msg.payload,
            &[
                "schema_version",
                "revision",
                "boards",
                "active_board_key",
                "board_name",
                "source_kind",
                "has_board",
                "capabilities",
                "filter_text",
                "filter_priority",
                "filter_label",
                "available_priorities",
                "available_labels",
                "status_line",
                "parse_warnings",
                "columns",
                "selected_column",
                "selected_card_id",
                "actions",
            ],
            &["selected_card"],
        )?;
        let decoded: Self = serde_json::from_value(msg.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        decoded.validate()?;
        Ok(decoded)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KanbanCommandRequest {
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub board_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub column: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub due_date: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub labels: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assignees: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub milestone: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clear_priority: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clear_due_date: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clear_milestone: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checklist_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checked: Option<bool>,
}

impl KanbanCommandRequest {
    fn empty(action: impl Into<String>) -> Self {
        Self {
            action: action.into(),
            board_key: None,
            column: None,
            card_id: None,
            text: None,
            priority: None,
            label: None,
            direction: None,
            title: None,
            status: None,
            description: None,
            due_date: None,
            labels: None,
            assignees: None,
            milestone: None,
            clear_priority: None,
            clear_due_date: None,
            clear_milestone: None,
            target_status: None,
            delta: None,
            checklist_id: None,
            item_id: None,
            checked: None,
        }
    }

    pub fn refresh() -> Self {
        Self::empty("refresh")
    }

    pub fn select_board(board_key: impl Into<String>) -> Self {
        let mut req = Self::empty("select_board");
        req.board_key = Some(board_key.into());
        req
    }

    pub fn apply_nav_context(
        board_key: Option<String>,
        column: Option<String>,
        card_id: Option<String>,
    ) -> Self {
        let mut req = Self::empty("apply_nav_context");
        req.board_key = board_key;
        req.column = column;
        req.card_id = card_id;
        req
    }

    pub fn set_filter(
        text: Option<String>,
        priority: Option<String>,
        label: Option<String>,
    ) -> Self {
        let mut req = Self::empty("set_filter");
        req.text = text;
        req.priority = priority;
        req.label = label;
        req
    }

    pub fn clear_filters() -> Self {
        Self::empty("clear_filters")
    }

    pub fn select_card(card_id: impl Into<String>) -> Self {
        let mut req = Self::empty("select_card");
        req.card_id = Some(card_id.into());
        req
    }

    pub fn move_selection(direction: impl Into<String>) -> Self {
        let mut req = Self::empty("move_selection");
        req.direction = Some(direction.into());
        req
    }

    pub fn bootstrap_board() -> Self {
        Self::empty("bootstrap_board")
    }

    pub fn create_card(title: impl Into<String>, status: Option<String>) -> Self {
        let mut req = Self::empty("create_card");
        req.title = Some(title.into());
        req.status = status;
        req
    }

    pub fn update_card(card_id: impl Into<String>) -> Self {
        let mut req = Self::empty("update_card");
        req.card_id = Some(card_id.into());
        req
    }

    pub fn move_card(card_id: impl Into<String>, target_status: impl Into<String>) -> Self {
        let mut req = Self::empty("move_card");
        req.card_id = Some(card_id.into());
        req.target_status = Some(target_status.into());
        req
    }

    pub fn move_card_relative(card_id: impl Into<String>, delta: i64) -> Self {
        let mut req = Self::empty("move_card_relative");
        req.card_id = Some(card_id.into());
        req.delta = Some(delta);
        req
    }

    pub fn reorder_card(card_id: impl Into<String>, delta: i64) -> Self {
        let mut req = Self::empty("reorder_card");
        req.card_id = Some(card_id.into());
        req.delta = Some(delta);
        req
    }

    pub fn toggle_checklist_item(
        card_id: impl Into<String>,
        checklist_id: impl Into<String>,
        item_id: impl Into<String>,
        checked: bool,
    ) -> Self {
        let mut req = Self::empty("toggle_checklist_item");
        req.card_id = Some(card_id.into());
        req.checklist_id = Some(checklist_id.into());
        req.item_id = Some(item_id.into());
        req.checked = Some(checked);
        req
    }

    pub fn add_checklist_item(
        card_id: impl Into<String>,
        text: impl Into<String>,
        checklist_id: Option<String>,
    ) -> Self {
        let mut req = Self::empty("add_checklist_item");
        req.card_id = Some(card_id.into());
        req.text = Some(text.into());
        req.checklist_id = checklist_id;
        req
    }

    pub fn archive_card(card_id: impl Into<String>) -> Self {
        let mut req = Self::empty("archive_card");
        req.card_id = Some(card_id.into());
        req
    }

    pub fn delete_card(card_id: impl Into<String>) -> Self {
        let mut req = Self::empty("delete_card");
        req.card_id = Some(card_id.into());
        req
    }

    fn allowed_optional_keys_for_action(
        action: &str,
    ) -> Result<&'static [&'static str], ProtocolError> {
        match action {
            "refresh" | "clear_filters" | "bootstrap_board" => Ok(&[]),
            "select_board" => Ok(&["board_key"]),
            "apply_nav_context" => Ok(&["board_key", "column", "card_id"]),
            "set_filter" => Ok(&["text", "priority", "label"]),
            "select_card" | "archive_card" | "delete_card" => Ok(&["card_id"]),
            "move_selection" => Ok(&["direction"]),
            "create_card" => Ok(&[
                "title",
                "status",
                "description",
                "priority",
                "due_date",
                "labels",
                "assignees",
                "milestone",
            ]),
            "update_card" => Ok(&[
                "card_id",
                "title",
                "status",
                "description",
                "priority",
                "due_date",
                "labels",
                "assignees",
                "milestone",
                "clear_priority",
                "clear_due_date",
                "clear_milestone",
            ]),
            "move_card" => Ok(&["card_id", "target_status"]),
            "move_card_relative" | "reorder_card" => Ok(&["card_id", "delta"]),
            "toggle_checklist_item" => Ok(&["card_id", "checklist_id", "item_id", "checked"]),
            "add_checklist_item" => Ok(&["card_id", "text", "checklist_id"]),
            _ => Err(ProtocolError::new(
                "invalid_kanban_action",
                format!("unsupported kanban action {action}"),
            )),
        }
    }

    pub fn validate(&self) -> Result<(), ProtocolError> {
        let allowed = Self::allowed_optional_keys_for_action(&self.action)?;
        let val = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        validate_payload_keys(&val, &["action"], allowed)?;

        match self.action.as_str() {
            "refresh" | "clear_filters" | "bootstrap_board" => Ok(()),
            "select_board" => {
                let key = self.board_key.as_deref().ok_or_else(|| {
                    ProtocolError::new("invalid_kanban_board_key", "missing board_key")
                })?;
                validate_kanban_identifier(
                    key,
                    false,
                    MAX_KANBAN_BOARD_KEY_CHARS,
                    "invalid_kanban_board_key",
                )
            }
            "apply_nav_context" => {
                if let Some(key) = &self.board_key {
                    validate_kanban_identifier(
                        key,
                        true,
                        MAX_KANBAN_BOARD_KEY_CHARS,
                        "invalid_kanban_board_key",
                    )?;
                }
                if let Some(col) = &self.column {
                    validate_kanban_identifier(
                        col,
                        true,
                        MAX_KANBAN_ID_CHARS,
                        "invalid_payload_field",
                    )?;
                }
                if let Some(cid) = &self.card_id {
                    validate_kanban_identifier(
                        cid,
                        true,
                        MAX_KANBAN_ID_CHARS,
                        "invalid_kanban_card_id",
                    )?;
                }
                Ok(())
            }
            "set_filter" => {
                if let Some(text) = &self.text {
                    validate_query(text)?;
                }
                if let Some(priority) = &self.priority {
                    validate_bounded_text(
                        priority,
                        MAX_KANBAN_TEXT_BYTES,
                        false,
                        "invalid_kanban_filter",
                    )?;
                }
                if let Some(label) = &self.label {
                    validate_bounded_text(
                        label,
                        MAX_KANBAN_TEXT_BYTES,
                        false,
                        "invalid_kanban_filter",
                    )?;
                }
                Ok(())
            }
            "select_card" | "archive_card" | "delete_card" => {
                let cid = self.card_id.as_deref().ok_or_else(|| {
                    ProtocolError::new("invalid_kanban_card_id", "missing card_id")
                })?;
                validate_kanban_identifier(
                    cid,
                    false,
                    MAX_KANBAN_ID_CHARS,
                    "invalid_kanban_card_id",
                )
            }
            "move_selection" => {
                let dir = self.direction.as_deref().ok_or_else(|| {
                    ProtocolError::new("invalid_kanban_direction", "missing direction")
                })?;
                if !VALID_KANBAN_DIRECTIONS.contains(&dir) {
                    return Err(ProtocolError::new(
                        "invalid_kanban_direction",
                        format!("unsupported direction {dir}"),
                    ));
                }
                Ok(())
            }
            "create_card" => {
                let title = self
                    .title
                    .as_deref()
                    .ok_or_else(|| ProtocolError::new("invalid_payload_field", "missing title"))?;
                validate_bounded_text(
                    title,
                    MAX_KANBAN_TEXT_BYTES,
                    false,
                    "invalid_payload_field",
                )?;
                if title.trim().is_empty() {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "title must not be blank",
                    ));
                }
                if let Some(status) = &self.status {
                    validate_kanban_identifier(
                        status,
                        true,
                        MAX_KANBAN_ID_CHARS,
                        "invalid_payload_field",
                    )?;
                }
                if let Some(desc) = &self.description {
                    validate_bounded_text(
                        desc,
                        MAX_KANBAN_DESCRIPTION_BYTES,
                        true,
                        "invalid_payload_field",
                    )?;
                }
                if let Some(priority) = &self.priority {
                    validate_bounded_text(
                        priority,
                        MAX_KANBAN_TEXT_BYTES,
                        false,
                        "invalid_payload_field",
                    )?;
                }
                if let Some(due_date) = &self.due_date {
                    validate_bounded_text(
                        due_date,
                        MAX_KANBAN_TEXT_BYTES,
                        false,
                        "invalid_payload_field",
                    )?;
                }
                if let Some(labels) = &self.labels {
                    validate_string_list(labels, MAX_KANBAN_TAGS, MAX_KANBAN_TEXT_BYTES)?;
                }
                if let Some(assignees) = &self.assignees {
                    validate_string_list(assignees, MAX_KANBAN_TAGS, MAX_KANBAN_TEXT_BYTES)?;
                }
                if let Some(milestone) = &self.milestone {
                    validate_bounded_text(
                        milestone,
                        MAX_KANBAN_TEXT_BYTES,
                        false,
                        "invalid_payload_field",
                    )?;
                }
                Ok(())
            }
            "update_card" => {
                let cid = self.card_id.as_deref().ok_or_else(|| {
                    ProtocolError::new("invalid_kanban_card_id", "missing card_id")
                })?;
                validate_kanban_identifier(
                    cid,
                    false,
                    MAX_KANBAN_ID_CHARS,
                    "invalid_kanban_card_id",
                )?;
                if let Some(title) = &self.title {
                    validate_bounded_text(
                        title,
                        MAX_KANBAN_TEXT_BYTES,
                        false,
                        "invalid_payload_field",
                    )?;
                    if title.trim().is_empty() {
                        return Err(ProtocolError::new(
                            "invalid_payload_field",
                            "title must not be blank",
                        ));
                    }
                }
                if let Some(status) = &self.status {
                    validate_kanban_identifier(
                        status,
                        false,
                        MAX_KANBAN_ID_CHARS,
                        "invalid_payload_field",
                    )?;
                }
                if let Some(desc) = &self.description {
                    validate_bounded_text(
                        desc,
                        MAX_KANBAN_DESCRIPTION_BYTES,
                        true,
                        "invalid_payload_field",
                    )?;
                }
                if let Some(priority) = &self.priority {
                    validate_bounded_text(
                        priority,
                        MAX_KANBAN_TEXT_BYTES,
                        false,
                        "invalid_payload_field",
                    )?;
                }
                if let Some(due_date) = &self.due_date {
                    validate_bounded_text(
                        due_date,
                        MAX_KANBAN_TEXT_BYTES,
                        false,
                        "invalid_payload_field",
                    )?;
                }
                if let Some(labels) = &self.labels {
                    validate_string_list(labels, MAX_KANBAN_TAGS, MAX_KANBAN_TEXT_BYTES)?;
                }
                if let Some(assignees) = &self.assignees {
                    validate_string_list(assignees, MAX_KANBAN_TAGS, MAX_KANBAN_TEXT_BYTES)?;
                }
                if let Some(milestone) = &self.milestone {
                    validate_bounded_text(
                        milestone,
                        MAX_KANBAN_TEXT_BYTES,
                        false,
                        "invalid_payload_field",
                    )?;
                }
                Ok(())
            }
            "move_card" => {
                let cid = self.card_id.as_deref().ok_or_else(|| {
                    ProtocolError::new("invalid_payload_field", "missing card_id")
                })?;
                let target = self.target_status.as_deref().ok_or_else(|| {
                    ProtocolError::new("invalid_payload_field", "missing target_status")
                })?;
                validate_kanban_identifier(
                    cid,
                    false,
                    MAX_KANBAN_ID_CHARS,
                    "invalid_kanban_card_id",
                )?;
                validate_kanban_identifier(
                    target,
                    false,
                    MAX_KANBAN_ID_CHARS,
                    "invalid_payload_field",
                )
            }
            "move_card_relative" | "reorder_card" => {
                let cid = self.card_id.as_deref().ok_or_else(|| {
                    ProtocolError::new("invalid_payload_field", "missing card_id")
                })?;
                let delta = self
                    .delta
                    .ok_or_else(|| ProtocolError::new("invalid_payload_field", "missing delta"))?;
                if delta != -1 && delta != 1 {
                    return Err(ProtocolError::new(
                        "invalid_kanban_delta",
                        "delta must be -1 or 1",
                    ));
                }
                validate_kanban_identifier(
                    cid,
                    false,
                    MAX_KANBAN_ID_CHARS,
                    "invalid_kanban_card_id",
                )
            }
            "toggle_checklist_item" => {
                let cid = self.card_id.as_deref().ok_or_else(|| {
                    ProtocolError::new("invalid_payload_field", "missing card_id")
                })?;
                let cl_id = self.checklist_id.as_deref().ok_or_else(|| {
                    ProtocolError::new("invalid_payload_field", "missing checklist_id")
                })?;
                let item_id = self.item_id.as_deref().ok_or_else(|| {
                    ProtocolError::new("invalid_payload_field", "missing item_id")
                })?;
                if self.checked.is_none() {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "missing checked",
                    ));
                }
                validate_kanban_identifier(
                    cid,
                    false,
                    MAX_KANBAN_ID_CHARS,
                    "invalid_kanban_card_id",
                )?;
                validate_kanban_identifier(
                    cl_id,
                    false,
                    MAX_KANBAN_ID_CHARS,
                    "invalid_payload_field",
                )?;
                validate_kanban_identifier(
                    item_id,
                    false,
                    MAX_KANBAN_ID_CHARS,
                    "invalid_payload_field",
                )
            }
            "add_checklist_item" => {
                let cid = self.card_id.as_deref().ok_or_else(|| {
                    ProtocolError::new("invalid_payload_field", "missing card_id")
                })?;
                let text = self
                    .text
                    .as_deref()
                    .ok_or_else(|| ProtocolError::new("invalid_payload_field", "missing text"))?;
                validate_kanban_identifier(
                    cid,
                    false,
                    MAX_KANBAN_ID_CHARS,
                    "invalid_kanban_card_id",
                )?;
                validate_bounded_text(text, MAX_KANBAN_TEXT_BYTES, false, "invalid_payload_field")?;
                if text.trim().is_empty() {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "checklist item text must not be blank",
                    ));
                }
                if let Some(cl_id) = &self.checklist_id {
                    validate_kanban_identifier(
                        cl_id,
                        true,
                        MAX_KANBAN_ID_CHARS,
                        "invalid_payload_field",
                    )?;
                }
                Ok(())
            }
            _ => Err(ProtocolError::new("invalid_kanban_action", &self.action)),
        }
    }

    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        ControlMessage::new("kanban.command.request", request_id, deadline_ms, payload)
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "kanban.command.request" {
            return Err(ProtocolError::new(
                "unexpected_message_type",
                &msg.message_type,
            ));
        }
        let obj = msg.payload.as_object().ok_or_else(|| {
            ProtocolError::new("invalid_payload_field", "payload must be an object")
        })?;
        let action = obj
            .get("action")
            .and_then(Value::as_str)
            .ok_or_else(|| ProtocolError::new("invalid_kanban_action", "missing string action"))?;
        let allowed = Self::allowed_optional_keys_for_action(action)?;
        validate_payload_keys(&msg.payload, &["action"], allowed)?;
        // Enforce Python<->Rust 1:1 error codes and reject explicit null on request fields
        // before serde deserialization turns null into None.
        if let Some(val) = obj.get("board_key") {
            if !val.is_string() {
                return Err(ProtocolError::new(
                    "invalid_kanban_board_key",
                    "board_key must be a string",
                ));
            }
        }
        if let Some(val) = obj.get("card_id") {
            if !val.is_string() {
                return Err(ProtocolError::new(
                    "invalid_kanban_card_id",
                    "card_id must be a string",
                ));
            }
        }
        if let Some(val) = obj.get("direction") {
            if !val.is_string() {
                return Err(ProtocolError::new(
                    "invalid_kanban_direction",
                    "direction must be a string",
                ));
            }
        }
        if let Some(val) = obj.get("delta") {
            match val.as_i64() {
                Some(-1 | 1) => {}
                _ => {
                    return Err(ProtocolError::new(
                        "invalid_kanban_delta",
                        "delta must be -1 or 1",
                    ));
                }
            }
        }
        if action == "set_filter" {
            for key in ["text", "priority", "label"] {
                if let Some(val) = obj.get(key) {
                    if !val.is_string() {
                        return Err(ProtocolError::new(
                            "invalid_kanban_filter",
                            format!("{key} must be a string"),
                        ));
                    }
                }
            }
        }
        for (key, val) in obj {
            if val.is_null() {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    format!("explicit null not permitted for {key}"),
                ));
            }
        }
        let decoded: Self = serde_json::from_value(msg.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        decoded.validate()?;
        Ok(decoded)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KanbanCommandResponse {
    pub action: String,
    pub accepted: bool,
    pub revision: u64,
    pub status: String,
    pub message: String,
    pub severity: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<KanbanSnapshotResponse>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl KanbanCommandResponse {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if !VALID_KANBAN_ACTIONS.contains(&self.action.as_str()) {
            return Err(ProtocolError::new("invalid_kanban_action", &self.action));
        }
        if !VALID_KANBAN_STATUSES.contains(&self.status.as_str()) {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                format!("unsupported status {}", self.status),
            ));
        }
        if (self.accepted && self.status != "ok") || (!self.accepted && self.status == "ok") {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "accepted and status disagree",
            ));
        }
        if !VALID_KANBAN_SEVERITIES.contains(&self.severity.as_str()) {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                format!("unsupported severity {}", self.severity),
            ));
        }
        validate_bounded_text(
            &self.message,
            MAX_KANBAN_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        if let Some(snap) = &self.snapshot {
            snap.validate()?;
            if snap.revision != self.revision {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "snapshot.revision must match command response revision",
                ));
            }
        }
        match &self.reason {
            Some(reason) => {
                validate_kanban_identifier(
                    reason,
                    false,
                    MAX_KANBAN_REASON_CHARS,
                    "invalid_payload_field",
                )?;
            }
            None if !self.accepted => {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "declined/error command response requires reason",
                ));
            }
            None => {}
        }
        Ok(())
    }

    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        ControlMessage::new("kanban.command.response", request_id, deadline_ms, payload)
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "kanban.command.response" {
            return Err(ProtocolError::new(
                "unexpected_message_type",
                &msg.message_type,
            ));
        }
        validate_payload_keys(
            &msg.payload,
            &[
                "action", "accepted", "revision", "status", "message", "severity",
            ],
            &["snapshot", "reason"],
        )?;
        let decoded: Self = serde_json::from_value(msg.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        decoded.validate()?;
        Ok(decoded)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KanbanChangedEvent {
    pub revision: u64,
    pub active_board_key: String,
    pub board_count: usize,
    pub column_count: usize,
    pub visible_card_count: usize,
    pub read_only: bool,
}

impl KanbanChangedEvent {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_kanban_identifier(
            &self.active_board_key,
            true,
            MAX_KANBAN_BOARD_KEY_CHARS,
            "invalid_kanban_board_key",
        )?;
        if self.board_count > MAX_KANBAN_BOARDS
            || self.column_count > MAX_KANBAN_COLUMNS
            || self.visible_card_count > MAX_KANBAN_COUNT
        {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "kanban.changed counts exceed protocol ceiling",
            ));
        }
        Ok(())
    }

    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        ControlMessage::new("kanban.changed", request_id, deadline_ms, payload)
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "kanban.changed" {
            return Err(ProtocolError::new(
                "unexpected_message_type",
                &msg.message_type,
            ));
        }
        validate_payload_keys(
            &msg.payload,
            &[
                "revision",
                "active_board_key",
                "board_count",
                "column_count",
                "visible_card_count",
                "read_only",
            ],
            &[],
        )?;
        let decoded: Self = serde_json::from_value(msg.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        decoded.validate()?;
        Ok(decoded)
    }
}
