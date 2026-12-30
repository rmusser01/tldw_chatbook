//! Strict v3 `schedules.*` control protocol models and validation (ADR-385 Step 2).
//!
//! Mirrored 1:1 with `tldw_chatbook/Scheduling/protocol.py` and pinned by shared
//! golden fixtures under `Tests/fixtures/protocol/schedules/`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::protocol::{
    validate_payload_keys, ControlMessage, ProtocolError, CONTROL_PROTOCOL_VERSION,
};

pub const SCHEDULES_PROTOCOL_SCHEMA_VERSION: u32 = 1;

pub const MAX_SCHEDULES_ROWS: usize = 500;
pub const MAX_SCHEDULES_CONFLICTS: usize = 200;
pub const MAX_SCHEDULES_RUNS: usize = 20;
pub const MAX_SCHEDULES_INCIDENTS: usize = 20;
pub const MAX_SCHEDULES_REFS: usize = 25;
pub const MAX_SCHEDULES_COUNT: usize = 1_000_000;
pub const MAX_SCHEDULES_ID_CHARS: usize = 160;
pub const MAX_SCHEDULES_QUERY_CHARS: usize = 256;
pub const MAX_SCHEDULES_TITLE_CHARS: usize = 300;
pub const MAX_SCHEDULES_TEXT_BYTES: usize = 1024;
pub const MAX_SCHEDULES_BODY_BYTES: usize = 16_384;

pub const SCHEDULES_VIEW_MODES: &[&str] = &["queue", "results", "conflicts"];
pub const SCHEDULES_CHIPS: &[&str] = &["all", "active", "paused", "completed"];
pub const SCHEDULES_LIVENESS_STATES: &[&str] = &["live", "stale", "never_started"];
pub const SCHEDULES_ACTIONS: &[&str] = &[
    "refresh",
    "set_view",
    "set_chip",
    "set_filter",
    "clear_filters",
    "select_row",
    "move_selection",
    "apply_nav_context",
    "toggle_enabled",
    "run_now",
    "create_reminder",
    "delete_reminder",
    "duplicate_row",
    "review_result",
    "acknowledge_incident",
    "sync_now",
];
pub const SCHEDULES_STATUSES: &[&str] = &["ok", "declined", "error"];
pub const SCHEDULES_SEVERITIES: &[&str] = &["information", "warning", "error"];
pub const SCHEDULES_ROW_KINDS: &[&str] = &["reminder", "definition"];
pub const SCHEDULES_BUCKETS: &[&str] = &["active", "paused", "completed"];
pub const SCHEDULES_REVIEW_STATES: &[&str] = &["unread", "read", "dismissed"];
pub const SCHEDULES_DIRECTIONS: &[&str] = &["up", "down"];
pub const SCHEDULES_KINDS: &[&str] = &["one_time", "recurring"];

fn has_control_chars(value: &str) -> bool {
    value
        .chars()
        .any(|ch| (ch as u32) < 0x20 || (0x7F..=0x9F).contains(&(ch as u32)))
}

fn has_disallowed_multiline_control_chars(value: &str) -> bool {
    value.chars().any(|ch| {
        let code = ch as u32;
        if code == 0x09 || code == 0x0A || code == 0x0D {
            return false;
        }
        code < 0x20 || (0x7F..=0x9F).contains(&code)
    })
}

fn validate_envelope(
    msg: &ControlMessage,
    expected_version: u32,
    expected_type: &str,
) -> Result<(), ProtocolError> {
    if msg.version != expected_version {
        return Err(ProtocolError::new(
            "unsupported_protocol_version",
            format!("expected protocol version {expected_version}"),
        ));
    }
    if msg.message_type != expected_type {
        return Err(ProtocolError::new(
            "unexpected_message_type",
            format!("expected {expected_type}, got {}", msg.message_type),
        ));
    }
    if !msg.payload.is_object() {
        return Err(ProtocolError::new(
            "invalid_payload",
            "payload must be a JSON object",
        ));
    }
    Ok(())
}

fn validate_id(
    value: &str,
    allow_empty: bool,
    err_code: &'static str,
) -> Result<(), ProtocolError> {
    if value.is_empty() {
        return if allow_empty {
            Ok(())
        } else {
            Err(ProtocolError::new(err_code, "identifier must be non-empty"))
        };
    }
    if value.chars().count() > MAX_SCHEDULES_ID_CHARS || has_control_chars(value) {
        return Err(ProtocolError::new(
            err_code,
            "identifier exceeds limit or contains control characters",
        ));
    }
    Ok(())
}

fn validate_text(
    value: &str,
    max_bytes: usize,
    allow_multiline: bool,
    err_code: &'static str,
) -> Result<(), ProtocolError> {
    if value.len() > max_bytes {
        return Err(ProtocolError::new(err_code, "text exceeds byte ceiling"));
    }
    let bad = if allow_multiline {
        has_disallowed_multiline_control_chars(value)
    } else {
        has_control_chars(value)
    };
    if bad {
        return Err(ProtocolError::new(
            err_code,
            "text contains disallowed control characters",
        ));
    }
    Ok(())
}

fn validate_query(value: &str) -> Result<(), ProtocolError> {
    if value.chars().count() > MAX_SCHEDULES_QUERY_CHARS || has_control_chars(value) {
        return Err(ProtocolError::new(
            "invalid_schedules_filter",
            "filter query exceeds limit or contains control characters",
        ));
    }
    Ok(())
}

fn validate_enum(
    value: &str,
    allowed: &[&str],
    err_code: &'static str,
) -> Result<(), ProtocolError> {
    if !allowed.contains(&value) {
        return Err(ProtocolError::new(
            err_code,
            format!("unexpected value {value:?}"),
        ));
    }
    Ok(())
}

fn validate_count(value: usize) -> Result<(), ProtocolError> {
    if value > MAX_SCHEDULES_COUNT {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "count exceeds MAX_SCHEDULES_COUNT",
        ));
    }
    Ok(())
}

fn deserialize_field<T: for<'de> Deserialize<'de>>(
    value: &Value,
    err_code: &'static str,
) -> Result<T, ProtocolError> {
    serde_json::from_value(value.clone())
        .map_err(|err| ProtocolError::new(err_code, err.to_string()))
}

// -- Snapshot Sub-Models -----------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchedulesCapabilitiesPayload {
    pub has_service: bool,
    pub can_create_reminder: bool,
    pub can_sync: bool,
    pub has_scheduler_loop: bool,
    pub has_automation_runner: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduleQueueRowPayload {
    pub row_id: String,
    pub local_id: String,
    pub kind: String,
    pub title: String,
    pub schedule_summary: String,
    pub next_run_label: String,
    pub owner_id: String,
    pub owner_label: String,
    pub bucket: String,
    pub glyph: String,
    pub status_label: String,
    pub unread_count: usize,
    pub transfer_state: String,
    pub family: String,
}

impl ScheduleQueueRowPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_id(&self.row_id, false, "invalid_payload_field")?;
        validate_id(&self.local_id, false, "invalid_payload_field")?;
        validate_enum(&self.kind, SCHEDULES_ROW_KINDS, "invalid_payload_field")?;
        validate_text(
            &self.title,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.schedule_summary,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.next_run_label,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_id(&self.owner_id, true, "invalid_payload_field")?;
        validate_text(
            &self.owner_label,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_enum(&self.bucket, SCHEDULES_BUCKETS, "invalid_payload_field")?;
        validate_text(&self.glyph, 16, false, "invalid_payload_field")?;
        validate_text(&self.status_label, 64, false, "invalid_payload_field")?;
        validate_count(self.unread_count)?;
        validate_text(&self.transfer_state, 64, false, "invalid_payload_field")?;
        validate_text(&self.family, 64, false, "invalid_payload_field")?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduleRunSummaryPayload {
    pub run_id: String,
    pub status: String,
    pub outcome: String,
    pub trigger_reason: String,
    pub started_at: String,
    pub ended_at: String,
    pub summary: String,
}

impl ScheduleRunSummaryPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_id(&self.run_id, true, "invalid_payload_field")?;
        validate_text(&self.status, 64, false, "invalid_payload_field")?;
        validate_text(&self.outcome, 64, false, "invalid_payload_field")?;
        validate_text(&self.trigger_reason, 64, false, "invalid_payload_field")?;
        validate_text(&self.started_at, 128, false, "invalid_payload_field")?;
        validate_text(&self.ended_at, 128, false, "invalid_payload_field")?;
        validate_text(
            &self.summary,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduleIncidentSummaryPayload {
    pub incident_id: u64,
    pub severity: String,
    pub summary: String,
    pub created_at: String,
    pub acknowledged: bool,
}

impl ScheduleIncidentSummaryPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_text(&self.severity, 32, false, "invalid_payload_field")?;
        validate_text(
            &self.summary,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(&self.created_at, 128, false, "invalid_payload_field")?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduleQueueDetailPayload {
    pub row_id: String,
    pub local_id: String,
    pub kind: String,
    pub title: String,
    pub subtitle: String,
    pub body_text: String,
    pub schedule_summary: String,
    pub next_run_label: String,
    pub last_run_label: String,
    pub owner_id: String,
    pub owner_label: String,
    pub bucket: String,
    pub status_label: String,
    pub health_label: String,
    pub family: String,
    pub transfer_state: String,
    pub transfer_locked_reason: String,
    pub missed_count: usize,
    pub unread_count: usize,
    pub can_toggle: bool,
    pub toggle_label: String,
    pub can_run_now: bool,
    pub run_now_reason: String,
    pub can_delete: bool,
    pub delete_label: String,
    pub can_duplicate: bool,
    pub recent_runs: Vec<ScheduleRunSummaryPayload>,
    pub open_incidents: Vec<ScheduleIncidentSummaryPayload>,
}

impl ScheduleQueueDetailPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_id(&self.row_id, false, "invalid_payload_field")?;
        validate_id(&self.local_id, false, "invalid_payload_field")?;
        validate_enum(&self.kind, SCHEDULES_ROW_KINDS, "invalid_payload_field")?;
        validate_text(
            &self.title,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.subtitle,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.body_text,
            MAX_SCHEDULES_BODY_BYTES,
            true,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.schedule_summary,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.next_run_label,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.last_run_label,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_id(&self.owner_id, true, "invalid_payload_field")?;
        validate_text(
            &self.owner_label,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_enum(&self.bucket, SCHEDULES_BUCKETS, "invalid_payload_field")?;
        validate_text(&self.status_label, 64, false, "invalid_payload_field")?;
        validate_text(&self.health_label, 64, false, "invalid_payload_field")?;
        validate_text(&self.family, 64, false, "invalid_payload_field")?;
        validate_text(&self.transfer_state, 64, false, "invalid_payload_field")?;
        validate_text(
            &self.transfer_locked_reason,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_count(self.missed_count)?;
        validate_count(self.unread_count)?;
        validate_text(&self.toggle_label, 64, false, "invalid_payload_field")?;
        validate_text(
            &self.run_now_reason,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(&self.delete_label, 64, false, "invalid_payload_field")?;
        if self.recent_runs.len() > MAX_SCHEDULES_RUNS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "too many recent runs",
            ));
        }
        for run in &self.recent_runs {
            run.validate()?;
        }
        if self.open_incidents.len() > MAX_SCHEDULES_INCIDENTS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "too many open incidents",
            ));
        }
        for inc in &self.open_incidents {
            inc.validate()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduleResultRowPayload {
    pub result_id: String,
    pub definition_id: String,
    pub definition_name: String,
    pub kind: String,
    pub title: String,
    pub summary: String,
    pub review_state: String,
    pub owner_label: String,
    pub created_at: String,
    pub source_ref_count: usize,
}

impl ScheduleResultRowPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_id(&self.result_id, false, "invalid_payload_field")?;
        validate_id(&self.definition_id, true, "invalid_payload_field")?;
        validate_text(
            &self.definition_name,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(&self.kind, 64, false, "invalid_payload_field")?;
        validate_text(
            &self.title,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.summary,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_enum(
            &self.review_state,
            SCHEDULES_REVIEW_STATES,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.owner_label,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(&self.created_at, 128, false, "invalid_payload_field")?;
        validate_count(self.source_ref_count)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduleResultDetailPayload {
    pub result_id: String,
    pub definition_id: String,
    pub definition_name: String,
    pub run_id: String,
    pub kind: String,
    pub title: String,
    pub summary: String,
    pub answer_text: String,
    pub review_state: String,
    pub review_note: String,
    pub owner_label: String,
    pub created_at: String,
    pub source_refs: Vec<String>,
}

impl ScheduleResultDetailPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_id(&self.result_id, false, "invalid_payload_field")?;
        validate_id(&self.definition_id, true, "invalid_payload_field")?;
        validate_text(
            &self.definition_name,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_id(&self.run_id, true, "invalid_payload_field")?;
        validate_text(&self.kind, 64, false, "invalid_payload_field")?;
        validate_text(
            &self.title,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.summary,
            MAX_SCHEDULES_BODY_BYTES,
            true,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.answer_text,
            MAX_SCHEDULES_BODY_BYTES,
            true,
            "invalid_payload_field",
        )?;
        validate_enum(
            &self.review_state,
            SCHEDULES_REVIEW_STATES,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.review_note,
            MAX_SCHEDULES_TEXT_BYTES,
            true,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.owner_label,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(&self.created_at, 128, false, "invalid_payload_field")?;
        if self.source_refs.len() > MAX_SCHEDULES_REFS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "too many source refs",
            ));
        }
        for r in &self.source_refs {
            validate_text(r, MAX_SCHEDULES_TEXT_BYTES, false, "invalid_payload_field")?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduleConflictRowPayload {
    pub conflict_id: String,
    pub entity_kind: String,
    pub entity_id: String,
    pub title: String,
    pub owner_label: String,
    pub local_updated_at: String,
    pub server_updated_at: String,
    pub summary: String,
    pub retry_count: usize,
}

impl ScheduleConflictRowPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_id(&self.conflict_id, false, "invalid_payload_field")?;
        validate_text(&self.entity_kind, 64, false, "invalid_payload_field")?;
        validate_id(&self.entity_id, true, "invalid_payload_field")?;
        validate_text(
            &self.title,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.owner_label,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(&self.local_updated_at, 128, false, "invalid_payload_field")?;
        validate_text(&self.server_updated_at, 128, false, "invalid_payload_field")?;
        validate_text(
            &self.summary,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_count(self.retry_count)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduleConflictDetailPayload {
    pub conflict_id: String,
    pub entity_kind: String,
    pub entity_id: String,
    pub title: String,
    pub owner_label: String,
    pub local_updated_at: String,
    pub server_updated_at: String,
    pub summary: String,
    pub local_excerpt: String,
    pub server_excerpt: String,
    pub retry_count: usize,
}

impl ScheduleConflictDetailPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_id(&self.conflict_id, false, "invalid_payload_field")?;
        validate_text(&self.entity_kind, 64, false, "invalid_payload_field")?;
        validate_id(&self.entity_id, true, "invalid_payload_field")?;
        validate_text(
            &self.title,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.owner_label,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(&self.local_updated_at, 128, false, "invalid_payload_field")?;
        validate_text(&self.server_updated_at, 128, false, "invalid_payload_field")?;
        validate_text(
            &self.summary,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.local_excerpt,
            MAX_SCHEDULES_BODY_BYTES,
            true,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.server_excerpt,
            MAX_SCHEDULES_BODY_BYTES,
            true,
            "invalid_payload_field",
        )?;
        validate_count(self.retry_count)?;
        Ok(())
    }
}

// -- Protocol Messages -------------------------------------------------------

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchedulesSnapshotRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refresh: Option<bool>,
}

impl SchedulesSnapshotRequest {
    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new(
            "schedules.snapshot.request",
            request_id.into(),
            deadline_ms,
            payload,
        )
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        validate_envelope(msg, CONTROL_PROTOCOL_VERSION, "schedules.snapshot.request")?;
        validate_payload_keys(&msg.payload, &[], &["refresh"])?;
        deserialize_field(&msg.payload, "invalid_payload_field")
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchedulesSnapshotResponse {
    pub schema_version: u32,
    pub revision: u64,
    pub view: String,
    pub chip: String,
    pub filter_text: String,
    pub liveness_state: String,
    pub liveness_line: String,
    pub sync_status_line: String,
    pub status_line: String,
    pub total_queue_count: usize,
    pub active_count: usize,
    pub paused_count: usize,
    pub completed_count: usize,
    pub unread_results_count: usize,
    pub total_results_count: usize,
    pub open_conflicts_count: usize,
    pub selected_row_id: String,
    pub queue_rows: Vec<ScheduleQueueRowPayload>,
    pub result_rows: Vec<ScheduleResultRowPayload>,
    pub conflict_rows: Vec<ScheduleConflictRowPayload>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_queue_detail: Option<ScheduleQueueDetailPayload>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_result_detail: Option<ScheduleResultDetailPayload>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_conflict_detail: Option<ScheduleConflictDetailPayload>,
    pub capabilities: SchedulesCapabilitiesPayload,
}

impl SchedulesSnapshotResponse {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.schema_version != SCHEDULES_PROTOCOL_SCHEMA_VERSION {
            return Err(ProtocolError::new(
                "unsupported_schema_version",
                "unsupported schedules snapshot schema_version",
            ));
        }
        validate_enum(&self.view, SCHEDULES_VIEW_MODES, "invalid_schedules_view")?;
        validate_enum(&self.chip, SCHEDULES_CHIPS, "invalid_schedules_chip")?;
        validate_query(&self.filter_text)?;
        validate_enum(
            &self.liveness_state,
            SCHEDULES_LIVENESS_STATES,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.liveness_line,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.sync_status_line,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.status_line,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_count(self.total_queue_count)?;
        validate_count(self.active_count)?;
        validate_count(self.paused_count)?;
        validate_count(self.completed_count)?;
        validate_count(self.unread_results_count)?;
        validate_count(self.total_results_count)?;
        validate_count(self.open_conflicts_count)?;
        validate_id(&self.selected_row_id, true, "invalid_payload_field")?;

        if self.queue_rows.len() > MAX_SCHEDULES_ROWS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "too many queue rows",
            ));
        }
        for row in &self.queue_rows {
            row.validate()?;
        }
        if self.result_rows.len() > MAX_SCHEDULES_ROWS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "too many result rows",
            ));
        }
        for row in &self.result_rows {
            row.validate()?;
        }
        if self.conflict_rows.len() > MAX_SCHEDULES_CONFLICTS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "too many conflict rows",
            ));
        }
        for row in &self.conflict_rows {
            row.validate()?;
        }

        if self.total_queue_count < self.queue_rows.len()
            || self
                .active_count
                .saturating_add(self.paused_count)
                .saturating_add(self.completed_count)
                != self.total_queue_count
            || self.total_results_count < self.result_rows.len()
            || self.unread_results_count > self.total_results_count
            || self.open_conflicts_count < self.conflict_rows.len()
        {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "snapshot counts violate cross-field invariants",
            ));
        }

        if !self.selected_row_id.is_empty() {
            let exists = match self.view.as_str() {
                "queue" => self
                    .queue_rows
                    .iter()
                    .any(|r| r.row_id == self.selected_row_id),
                "results" => self
                    .result_rows
                    .iter()
                    .any(|r| r.result_id == self.selected_row_id),
                "conflicts" => self
                    .conflict_rows
                    .iter()
                    .any(|r| r.conflict_id == self.selected_row_id),
                _ => false,
            };
            if !exists {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "selected_row_id does not exist in active view rows",
                ));
            }
        }

        if let Some(detail) = &self.selected_queue_detail {
            detail.validate()?;
            if self.view != "queue" || detail.row_id != self.selected_row_id {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "selected_queue_detail mismatches view or selected_row_id",
                ));
            }
        }
        if let Some(detail) = &self.selected_result_detail {
            detail.validate()?;
            if self.view != "results" || detail.result_id != self.selected_row_id {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "selected_result_detail mismatches view or selected_row_id",
                ));
            }
        }
        if let Some(detail) = &self.selected_conflict_detail {
            detail.validate()?;
            if self.view != "conflicts" || detail.conflict_id != self.selected_row_id {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "selected_conflict_detail mismatches view or selected_row_id",
                ));
            }
        }
        Ok(())
    }

    pub fn from_payload_value(payload: &Value) -> Result<Self, ProtocolError> {
        validate_payload_keys(
            payload,
            &[
                "schema_version",
                "revision",
                "view",
                "chip",
                "filter_text",
                "liveness_state",
                "liveness_line",
                "sync_status_line",
                "status_line",
                "total_queue_count",
                "active_count",
                "paused_count",
                "completed_count",
                "unread_results_count",
                "total_results_count",
                "open_conflicts_count",
                "selected_row_id",
                "queue_rows",
                "result_rows",
                "conflict_rows",
                "capabilities",
            ],
            &[
                "selected_queue_detail",
                "selected_result_detail",
                "selected_conflict_detail",
            ],
        )?;
        // Validate nested sub-object key sets for exact Python<->Rust error-code parity (C5).
        if let Some(caps) = payload.get("capabilities") {
            validate_payload_keys(
                caps,
                &[
                    "has_service",
                    "can_create_reminder",
                    "can_sync",
                    "has_scheduler_loop",
                    "has_automation_runner",
                ],
                &[],
            )?;
        }
        if let Some(rows) = payload.get("queue_rows").and_then(Value::as_array) {
            for row in rows {
                validate_payload_keys(
                    row,
                    &[
                        "row_id",
                        "local_id",
                        "kind",
                        "title",
                        "schedule_summary",
                        "next_run_label",
                        "owner_id",
                        "owner_label",
                        "bucket",
                        "glyph",
                        "status_label",
                        "unread_count",
                        "transfer_state",
                        "family",
                    ],
                    &[],
                )?;
            }
        }
        if let Some(rows) = payload.get("result_rows").and_then(Value::as_array) {
            for row in rows {
                validate_payload_keys(
                    row,
                    &[
                        "result_id",
                        "definition_id",
                        "definition_name",
                        "kind",
                        "title",
                        "summary",
                        "review_state",
                        "owner_label",
                        "created_at",
                        "source_ref_count",
                    ],
                    &[],
                )?;
            }
        }
        if let Some(rows) = payload.get("conflict_rows").and_then(Value::as_array) {
            for row in rows {
                validate_payload_keys(
                    row,
                    &[
                        "conflict_id",
                        "entity_kind",
                        "entity_id",
                        "title",
                        "owner_label",
                        "local_updated_at",
                        "server_updated_at",
                        "summary",
                        "retry_count",
                    ],
                    &[],
                )?;
            }
        }
        if let Some(detail) = payload.get("selected_queue_detail") {
            validate_payload_keys(
                detail,
                &[
                    "row_id",
                    "local_id",
                    "kind",
                    "title",
                    "subtitle",
                    "body_text",
                    "schedule_summary",
                    "next_run_label",
                    "last_run_label",
                    "owner_id",
                    "owner_label",
                    "bucket",
                    "status_label",
                    "health_label",
                    "family",
                    "transfer_state",
                    "transfer_locked_reason",
                    "missed_count",
                    "unread_count",
                    "can_toggle",
                    "toggle_label",
                    "can_run_now",
                    "run_now_reason",
                    "can_delete",
                    "delete_label",
                    "can_duplicate",
                    "recent_runs",
                    "open_incidents",
                ],
                &[],
            )?;
            if let Some(runs) = detail.get("recent_runs").and_then(Value::as_array) {
                for run in runs {
                    validate_payload_keys(
                        run,
                        &[
                            "run_id",
                            "status",
                            "outcome",
                            "trigger_reason",
                            "started_at",
                            "ended_at",
                            "summary",
                        ],
                        &[],
                    )?;
                }
            }
            if let Some(incs) = detail.get("open_incidents").and_then(Value::as_array) {
                for inc in incs {
                    validate_payload_keys(
                        inc,
                        &[
                            "incident_id",
                            "severity",
                            "summary",
                            "created_at",
                            "acknowledged",
                        ],
                        &[],
                    )?;
                }
            }
        }
        if let Some(detail) = payload.get("selected_result_detail") {
            validate_payload_keys(
                detail,
                &[
                    "result_id",
                    "definition_id",
                    "definition_name",
                    "run_id",
                    "kind",
                    "title",
                    "summary",
                    "answer_text",
                    "review_state",
                    "review_note",
                    "owner_label",
                    "created_at",
                    "source_refs",
                ],
                &[],
            )?;
        }
        if let Some(detail) = payload.get("selected_conflict_detail") {
            validate_payload_keys(
                detail,
                &[
                    "conflict_id",
                    "entity_kind",
                    "entity_id",
                    "title",
                    "owner_label",
                    "local_updated_at",
                    "server_updated_at",
                    "summary",
                    "local_excerpt",
                    "server_excerpt",
                    "retry_count",
                ],
                &[],
            )?;
        }
        let parsed: Self = deserialize_field(payload, "invalid_payload_field")?;
        parsed.validate()?;
        Ok(parsed)
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        validate_envelope(msg, CONTROL_PROTOCOL_VERSION, "schedules.snapshot.response")?;
        Self::from_payload_value(&msg.payload)
    }

    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
    ) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new(
            "schedules.snapshot.response",
            request_id.into(),
            None,
            payload,
        )
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchedulesCommandRequest {
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chip: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter_text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub row_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schedule_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cron: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timezone_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review_state: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review_note: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incident_id: Option<u64>,
}

impl SchedulesCommandRequest {
    pub fn simple(action: impl Into<String>) -> Self {
        Self {
            action: action.into(),
            ..Self::default()
        }
    }

    pub fn set_view(view: impl Into<String>) -> Self {
        Self {
            action: "set_view".into(),
            view: Some(view.into()),
            ..Self::default()
        }
    }

    pub fn set_chip(chip: impl Into<String>) -> Self {
        Self {
            action: "set_chip".into(),
            chip: Some(chip.into()),
            ..Self::default()
        }
    }

    pub fn set_filter(filter_text: impl Into<String>) -> Self {
        Self {
            action: "set_filter".into(),
            filter_text: Some(filter_text.into()),
            ..Self::default()
        }
    }

    pub fn select_row(row_id: impl Into<String>) -> Self {
        Self {
            action: "select_row".into(),
            row_id: Some(row_id.into()),
            ..Self::default()
        }
    }

    pub fn move_selection(direction: impl Into<String>) -> Self {
        Self {
            action: "move_selection".into(),
            direction: Some(direction.into()),
            ..Self::default()
        }
    }

    pub fn apply_nav_context(task_id: Option<String>, view: Option<String>) -> Self {
        Self {
            action: "apply_nav_context".into(),
            task_id,
            view,
            ..Self::default()
        }
    }

    pub fn toggle_enabled(row_id: impl Into<String>) -> Self {
        Self {
            action: "toggle_enabled".into(),
            row_id: Some(row_id.into()),
            ..Self::default()
        }
    }

    pub fn run_now(row_id: impl Into<String>) -> Self {
        Self {
            action: "run_now".into(),
            row_id: Some(row_id.into()),
            ..Self::default()
        }
    }

    pub fn create_reminder(
        title: impl Into<String>,
        schedule_kind: Option<String>,
        cron: Option<String>,
        run_at: Option<String>,
    ) -> Self {
        Self {
            action: "create_reminder".into(),
            title: Some(title.into()),
            schedule_kind,
            cron,
            run_at,
            ..Self::default()
        }
    }

    pub fn delete_reminder(row_id: impl Into<String>) -> Self {
        Self {
            action: "delete_reminder".into(),
            row_id: Some(row_id.into()),
            ..Self::default()
        }
    }

    pub fn duplicate_row(row_id: impl Into<String>) -> Self {
        Self {
            action: "duplicate_row".into(),
            row_id: Some(row_id.into()),
            ..Self::default()
        }
    }

    pub fn review_result(result_id: impl Into<String>, review_state: impl Into<String>) -> Self {
        Self {
            action: "review_result".into(),
            result_id: Some(result_id.into()),
            review_state: Some(review_state.into()),
            ..Self::default()
        }
    }

    pub fn acknowledge_incident(incident_id: u64) -> Self {
        Self {
            action: "acknowledge_incident".into(),
            incident_id: Some(incident_id),
            ..Self::default()
        }
    }

    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_enum(&self.action, SCHEDULES_ACTIONS, "invalid_schedules_action")?;
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        Self::validate_action_payload(&self.action, &payload)?;
        Ok(())
    }

    fn validate_action_payload(action: &str, payload: &Value) -> Result<(), ProtocolError> {
        match action {
            "refresh" | "clear_filters" | "sync_now" => {
                validate_payload_keys(payload, &["action"], &[])?;
            }
            "set_view" => {
                validate_payload_keys(payload, &["action", "view"], &[])?;
                let view = payload.get("view").and_then(Value::as_str).ok_or_else(|| {
                    ProtocolError::new("invalid_payload_field", "view must be string")
                })?;
                validate_enum(view, SCHEDULES_VIEW_MODES, "invalid_schedules_view")?;
            }
            "set_chip" => {
                validate_payload_keys(payload, &["action", "chip"], &[])?;
                let chip = payload.get("chip").and_then(Value::as_str).ok_or_else(|| {
                    ProtocolError::new("invalid_payload_field", "chip must be string")
                })?;
                validate_enum(chip, SCHEDULES_CHIPS, "invalid_schedules_chip")?;
            }
            "set_filter" => {
                validate_payload_keys(payload, &["action", "filter_text"], &[])?;
                let q = payload
                    .get("filter_text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "filter_text must be string")
                    })?;
                validate_query(q)?;
            }
            "select_row" | "toggle_enabled" | "run_now" | "delete_reminder" | "duplicate_row" => {
                validate_payload_keys(payload, &["action", "row_id"], &[])?;
                let row_id = payload
                    .get("row_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "row_id must be string")
                    })?;
                validate_id(row_id, false, "invalid_payload_field")?;
            }
            "move_selection" => {
                validate_payload_keys(payload, &["action", "direction"], &[])?;
                let dir = payload
                    .get("direction")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "direction must be string")
                    })?;
                validate_enum(dir, SCHEDULES_DIRECTIONS, "invalid_payload_field")?;
            }
            "apply_nav_context" => {
                validate_payload_keys(payload, &["action"], &["task_id", "view"])?;
                let has_task = payload.get("task_id").is_some();
                let has_view = payload.get("view").is_some();
                if !has_task && !has_view {
                    return Err(ProtocolError::new(
                        "missing_payload_field",
                        "apply_nav_context requires task_id or view",
                    ));
                }
                if let Some(tid) = payload.get("task_id") {
                    let s = tid.as_str().ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "task_id must be string")
                    })?;
                    validate_id(s, false, "invalid_payload_field")?;
                }
                if let Some(v) = payload.get("view") {
                    let s = v.as_str().ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "view must be string")
                    })?;
                    validate_enum(s, SCHEDULES_VIEW_MODES, "invalid_schedules_view")?;
                }
            }
            "create_reminder" => {
                validate_payload_keys(
                    payload,
                    &["action", "title"],
                    &["schedule_kind", "cron", "run_at", "body", "timezone_name"],
                )?;
                let title = payload
                    .get("title")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "title must be string")
                    })?;
                validate_text(
                    title,
                    MAX_SCHEDULES_TITLE_CHARS * 4,
                    false,
                    "invalid_payload_field",
                )?;
                if title.trim().is_empty() || title.chars().count() > MAX_SCHEDULES_TITLE_CHARS {
                    return Err(ProtocolError::new("invalid_payload_field", "invalid title"));
                }
                if let Some(k) = payload.get("schedule_kind") {
                    let s = k.as_str().ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "schedule_kind must be string")
                    })?;
                    validate_enum(s, SCHEDULES_KINDS, "invalid_payload_field")?;
                }
                for key in ["cron", "run_at", "timezone_name"] {
                    if let Some(val) = payload.get(key) {
                        let s = val.as_str().ok_or_else(|| {
                            ProtocolError::new("invalid_payload_field", "field must be string")
                        })?;
                        validate_text(s, 128, false, "invalid_payload_field")?;
                    }
                }
                if let Some(b) = payload.get("body") {
                    let s = b.as_str().ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "body must be string")
                    })?;
                    validate_text(s, MAX_SCHEDULES_BODY_BYTES, true, "invalid_payload_field")?;
                }
            }
            "review_result" => {
                validate_payload_keys(
                    payload,
                    &["action", "result_id", "review_state"],
                    &["review_note"],
                )?;
                let rid = payload
                    .get("result_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "result_id must be string")
                    })?;
                validate_id(rid, false, "invalid_payload_field")?;
                let rs = payload
                    .get("review_state")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "review_state must be string")
                    })?;
                validate_enum(rs, SCHEDULES_REVIEW_STATES, "invalid_payload_field")?;
                if let Some(note) = payload.get("review_note") {
                    let s = note.as_str().ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "review_note must be string")
                    })?;
                    validate_text(s, MAX_SCHEDULES_TEXT_BYTES, true, "invalid_payload_field")?;
                }
            }
            "acknowledge_incident" => {
                validate_payload_keys(payload, &["action", "incident_id"], &[])?;
                let id = payload
                    .get("incident_id")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "incident_id must be u64")
                    })?;
                if id == 0 {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "incident_id must be >= 1",
                    ));
                }
            }
            _ => {
                return Err(ProtocolError::new(
                    "invalid_schedules_action",
                    format!("unknown schedules action {action:?}"),
                ));
            }
        }
        Ok(())
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        validate_envelope(msg, CONTROL_PROTOCOL_VERSION, "schedules.command.request")?;
        let obj: &Map<String, Value> = msg
            .payload
            .as_object()
            .ok_or_else(|| ProtocolError::new("invalid_payload", "payload must be an object"))?;
        let action_val = obj.get("action").ok_or_else(|| {
            ProtocolError::new("missing_payload_field", "missing required action")
        })?;
        let action = action_val
            .as_str()
            .ok_or_else(|| ProtocolError::new("invalid_payload_field", "action must be string"))?;
        validate_enum(action, SCHEDULES_ACTIONS, "invalid_schedules_action")?;
        Self::validate_action_payload(action, &msg.payload)?;
        deserialize_field(&msg.payload, "invalid_payload_field")
    }

    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new(
            "schedules.command.request",
            request_id.into(),
            deadline_ms,
            payload,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchedulesCommandResponse {
    pub action: String,
    pub accepted: bool,
    pub revision: u64,
    pub status: String,
    pub message: String,
    pub severity: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<SchedulesSnapshotResponse>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl SchedulesCommandResponse {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_enum(&self.action, SCHEDULES_ACTIONS, "invalid_schedules_action")?;
        validate_enum(&self.status, SCHEDULES_STATUSES, "invalid_payload_field")?;
        validate_text(
            &self.message,
            MAX_SCHEDULES_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_enum(
            &self.severity,
            SCHEDULES_SEVERITIES,
            "invalid_payload_field",
        )?;
        if let Some(snap) = &self.snapshot {
            snap.validate()?;
        }
        if let Some(reason) = &self.reason {
            validate_text(reason, 128, false, "invalid_payload_field")?;
        }
        Ok(())
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        validate_envelope(msg, CONTROL_PROTOCOL_VERSION, "schedules.command.response")?;
        validate_payload_keys(
            &msg.payload,
            &[
                "action", "accepted", "revision", "status", "message", "severity",
            ],
            &["snapshot", "reason"],
        )?;
        if let Some(snap_val) = msg.payload.get("snapshot") {
            let _ = SchedulesSnapshotResponse::from_payload_value(snap_val)?;
        }
        let parsed: Self = deserialize_field(&msg.payload, "invalid_payload_field")?;
        parsed.validate()?;
        Ok(parsed)
    }

    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
    ) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new(
            "schedules.command.response",
            request_id.into(),
            None,
            payload,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchedulesChangedEvent {
    pub revision: u64,
    pub view: String,
    pub active_count: usize,
    pub unread_results_count: usize,
    pub open_conflicts_count: usize,
    pub liveness_state: String,
}

impl SchedulesChangedEvent {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_enum(&self.view, SCHEDULES_VIEW_MODES, "invalid_schedules_view")?;
        validate_count(self.active_count)?;
        validate_count(self.unread_results_count)?;
        validate_count(self.open_conflicts_count)?;
        validate_enum(
            &self.liveness_state,
            SCHEDULES_LIVENESS_STATES,
            "invalid_payload_field",
        )?;
        Ok(())
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        validate_envelope(msg, CONTROL_PROTOCOL_VERSION, "schedules.changed")?;
        validate_payload_keys(
            &msg.payload,
            &[
                "revision",
                "view",
                "active_count",
                "unread_results_count",
                "open_conflicts_count",
                "liveness_state",
            ],
            &[],
        )?;
        let parsed: Self = deserialize_field(&msg.payload, "invalid_payload_field")?;
        parsed.validate()?;
        Ok(parsed)
    }

    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
    ) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new("schedules.changed", request_id.into(), None, payload)
    }
}
