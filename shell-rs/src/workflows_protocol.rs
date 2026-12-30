//! Strict v3 `workflows.*` control protocol models and validation (ADR-385 Step 2).
//!
//! Mirrored 1:1 with `tldw_chatbook/Workflows/protocol.py` and pinned by shared
//! golden fixtures under `Tests/fixtures/protocol/workflows/`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::protocol::{
    validate_payload_keys, ControlMessage, ProtocolError, CONTROL_PROTOCOL_VERSION,
};

pub const WORKFLOWS_PROTOCOL_SCHEMA_VERSION: u32 = 1;

pub const MAX_WORKFLOWS_ROWS: usize = 100;
pub const MAX_WORKFLOWS_STEPS: usize = 100;
pub const MAX_WORKFLOWS_REVISIONS: usize = 100;
pub const MAX_WORKFLOWS_ISSUES: usize = 200;
pub const MAX_WORKFLOWS_FIELDS: usize = 50;
pub const MAX_WORKFLOWS_INPUT_KEYS: usize = 50;
pub const MAX_WORKFLOWS_COUNT: usize = 1_000_000;
pub const MAX_WORKFLOWS_ID_CHARS: usize = 160;
pub const MAX_WORKFLOWS_QUERY_CHARS: usize = 256;
pub const MAX_WORKFLOWS_NAME_CHARS: usize = 256;
pub const MAX_WORKFLOWS_POINTER_CHARS: usize = 256;
pub const MAX_WORKFLOWS_TEXT_BYTES: usize = 1024;
pub const MAX_WORKFLOWS_BODY_BYTES: usize = 16_384;

pub const WORKFLOWS_VIEW_MODES: &[&str] = &["library", "steps", "revisions", "run"];
pub const WORKFLOWS_DRAFT_STATUSES: &[&str] = &[
    "clean",
    "dirty",
    "invalid_json",
    "inspecting",
    "locked",
    "unavailable",
];
pub const AUTHORABLE_STEP_TYPES: &[&str] =
    &["media_ingest", "prompt", "llm", "wait_for_human", "notes"];
pub const WORKFLOWS_ACTIONS: &[&str] = &[
    "refresh",
    "set_view",
    "set_filter",
    "clear_filters",
    "select_workflow",
    "select_step",
    "move_selection",
    "apply_nav_context",
    "create_workflow",
    "save_revision",
    "discard_draft",
    "validate_draft",
    "add_step",
    "duplicate_step",
    "move_step",
    "delete_step",
    "edit_field",
    "inspect_revision",
    "return_to_draft",
    "copy_inspected_to_head",
    "cancel_run",
    "answer_review",
    "answer_effect",
];
pub const WORKFLOWS_STATUSES: &[&str] = &["ok", "declined", "error"];
pub const WORKFLOWS_SEVERITIES: &[&str] = &["information", "warning", "error"];
pub const WORKFLOWS_DIRECTIONS: &[&str] = &["up", "down"];
pub const WORKFLOWS_FIELD_VALUE_TYPES: &[&str] =
    &["string", "integer", "boolean", "object", "array"];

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
            "unsupported_version",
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

fn validate_nested_keys(
    value: &Value,
    required: &[&str],
    optional: &[&str],
) -> Result<(), ProtocolError> {
    if !value.is_object() {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "nested field must be a JSON object",
        ));
    }
    validate_payload_keys(value, required, optional).map(|_| ())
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
    if value.chars().count() > MAX_WORKFLOWS_ID_CHARS || has_control_chars(value) {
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

fn validate_enum(
    value: &str,
    allowed: &[&str],
    err_code: &'static str,
) -> Result<(), ProtocolError> {
    if allowed.contains(&value) {
        Ok(())
    } else {
        Err(ProtocolError::new(
            err_code,
            format!("unsupported value '{value}'"),
        ))
    }
}

fn validate_query(value: &str) -> Result<(), ProtocolError> {
    if value.chars().count() > MAX_WORKFLOWS_QUERY_CHARS || has_control_chars(value) {
        return Err(ProtocolError::new(
            "invalid_workflows_query",
            "query exceeds limit or contains control characters",
        ));
    }
    Ok(())
}

fn validate_pointer(value: &str) -> Result<(), ProtocolError> {
    if value.is_empty()
        || !value.starts_with('/')
        || value.chars().count() > MAX_WORKFLOWS_POINTER_CHARS
        || has_control_chars(value)
    {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "pointer must start with '/' and fit length limits",
        ));
    }
    Ok(())
}

fn validate_count(value: usize) -> Result<(), ProtocolError> {
    if value > MAX_WORKFLOWS_COUNT {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "count exceeds ceiling",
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

// -- Nested Snapshot Payloads ------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkflowSummaryRowPayload {
    pub workflow_id: String,
    pub head_revision_id: String,
    pub name: String,
    pub step_count: usize,
    pub is_dirty: bool,
    pub is_selected: bool,
}

impl WorkflowSummaryRowPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_id(&self.workflow_id, false, "invalid_payload_field")?;
        validate_id(&self.head_revision_id, true, "invalid_payload_field")?;
        validate_text(
            &self.name,
            MAX_WORKFLOWS_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_count(self.step_count)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkflowStepRowPayload {
    pub step_id: String,
    pub index: usize,
    pub step_type: String,
    pub type_label: String,
    pub name: String,
    pub summary: String,
    pub retry: usize,
    pub timeout_seconds: usize,
    pub issue_count: usize,
}

impl WorkflowStepRowPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_id(&self.step_id, false, "invalid_payload_field")?;
        validate_count(self.index)?;
        validate_text(&self.step_type, 64, false, "invalid_payload_field")?;
        validate_text(&self.type_label, 128, false, "invalid_payload_field")?;
        validate_text(
            &self.name,
            MAX_WORKFLOWS_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.summary,
            MAX_WORKFLOWS_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_count(self.retry)?;
        validate_count(self.timeout_seconds)?;
        validate_count(self.issue_count)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkflowRevisionRowPayload {
    pub revision_id: String,
    pub parent_count: usize,
    pub is_head: bool,
    pub is_inspected: bool,
    pub step_count: usize,
    pub name: String,
}

impl WorkflowRevisionRowPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_id(&self.revision_id, false, "invalid_payload_field")?;
        validate_count(self.parent_count)?;
        validate_count(self.step_count)?;
        validate_text(
            &self.name,
            MAX_WORKFLOWS_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkflowIssuePayload {
    pub pointer: String,
    pub code: String,
    pub message: String,
}

impl WorkflowIssuePayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_text(
            &self.pointer,
            MAX_WORKFLOWS_POINTER_CHARS,
            false,
            "invalid_payload_field",
        )?;
        validate_text(&self.code, 64, false, "invalid_payload_field")?;
        validate_text(
            &self.message,
            MAX_WORKFLOWS_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkflowStepFieldPayload {
    pub pointer: String,
    pub label: String,
    pub value_text: String,
    pub value_type: String,
    pub required: bool,
    pub multiline: bool,
    pub editable: bool,
}

impl WorkflowStepFieldPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_text(
            &self.pointer,
            MAX_WORKFLOWS_POINTER_CHARS,
            false,
            "invalid_payload_field",
        )?;
        validate_text(&self.label, 128, false, "invalid_payload_field")?;
        validate_text(
            &self.value_text,
            MAX_WORKFLOWS_BODY_BYTES,
            true,
            "invalid_payload_field",
        )?;
        validate_enum(
            &self.value_type,
            WORKFLOWS_FIELD_VALUE_TYPES,
            "invalid_payload_field",
        )?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkflowDetailPayload {
    pub workflow_id: String,
    pub head_revision_id: String,
    pub name: String,
    pub description: String,
    pub step_count: usize,
    pub input_keys: Vec<String>,
    pub is_dirty: bool,
    pub is_inspecting: bool,
    pub inspected_revision_id: String,
    pub draft_error: String,
    pub raw_json_excerpt: String,
    pub run_readiness_ok: bool,
    pub run_readiness_reason: String,
    pub can_save: bool,
    pub can_discard: bool,
    pub can_edit_steps: bool,
}

impl WorkflowDetailPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_id(&self.workflow_id, false, "invalid_payload_field")?;
        validate_id(&self.head_revision_id, true, "invalid_payload_field")?;
        validate_text(
            &self.name,
            MAX_WORKFLOWS_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.description,
            MAX_WORKFLOWS_BODY_BYTES,
            true,
            "invalid_payload_field",
        )?;
        validate_count(self.step_count)?;
        if self.input_keys.len() > MAX_WORKFLOWS_INPUT_KEYS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "too many input_keys",
            ));
        }
        for key in &self.input_keys {
            validate_text(key, 128, false, "invalid_payload_field")?;
        }
        validate_id(&self.inspected_revision_id, true, "invalid_payload_field")?;
        validate_text(
            &self.draft_error,
            MAX_WORKFLOWS_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.raw_json_excerpt,
            MAX_WORKFLOWS_BODY_BYTES,
            true,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.run_readiness_reason,
            MAX_WORKFLOWS_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkflowStepDetailPayload {
    pub step_id: String,
    pub index: usize,
    pub step_type: String,
    pub type_label: String,
    pub name: String,
    pub retry: usize,
    pub timeout_seconds: usize,
    pub fields: Vec<WorkflowStepFieldPayload>,
    pub raw_json_excerpt: String,
    pub can_move_up: bool,
    pub can_move_down: bool,
    pub can_duplicate: bool,
    pub can_delete: bool,
}

impl WorkflowStepDetailPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_id(&self.step_id, false, "invalid_payload_field")?;
        validate_count(self.index)?;
        validate_text(&self.step_type, 64, false, "invalid_payload_field")?;
        validate_text(&self.type_label, 128, false, "invalid_payload_field")?;
        validate_text(
            &self.name,
            MAX_WORKFLOWS_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_count(self.retry)?;
        validate_count(self.timeout_seconds)?;
        if self.fields.len() > MAX_WORKFLOWS_FIELDS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "too many step fields",
            ));
        }
        for f in &self.fields {
            f.validate()?;
        }
        validate_text(
            &self.raw_json_excerpt,
            MAX_WORKFLOWS_BODY_BYTES,
            true,
            "invalid_payload_field",
        )?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkflowRunPayload {
    pub run_id: String,
    pub workflow_id: String,
    pub revision_id: String,
    pub step_id: String,
    pub state: String,
    pub message_code: String,
    pub review_instructions: String,
    pub review_text: String,
    pub note_id: String,
    pub pending_effect_summary: String,
    pub pending_effect_digest: String,
    pub can_cancel: bool,
    pub can_answer_review: bool,
    pub can_answer_effect: bool,
}

impl WorkflowRunPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_id(&self.run_id, true, "invalid_payload_field")?;
        validate_id(&self.workflow_id, true, "invalid_payload_field")?;
        validate_id(&self.revision_id, true, "invalid_payload_field")?;
        validate_id(&self.step_id, true, "invalid_payload_field")?;
        validate_text(&self.state, 64, false, "invalid_payload_field")?;
        validate_text(&self.message_code, 128, false, "invalid_payload_field")?;
        validate_text(
            &self.review_instructions,
            MAX_WORKFLOWS_BODY_BYTES,
            true,
            "invalid_payload_field",
        )?;
        validate_text(
            &self.review_text,
            MAX_WORKFLOWS_BODY_BYTES,
            true,
            "invalid_payload_field",
        )?;
        validate_id(&self.note_id, true, "invalid_payload_field")?;
        validate_text(
            &self.pending_effect_summary,
            MAX_WORKFLOWS_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_id(&self.pending_effect_digest, true, "invalid_payload_field")?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkflowsCapabilitiesPayload {
    pub authoring_available: bool,
    pub session_available: bool,
    pub can_create: bool,
    pub can_save: bool,
    pub can_edit: bool,
    pub can_run_control: bool,
    pub authorable_step_types: Vec<String>,
}

impl WorkflowsCapabilitiesPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.authorable_step_types.len() > 32 {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "too many authorable_step_types",
            ));
        }
        for st in &self.authorable_step_types {
            validate_enum(st, AUTHORABLE_STEP_TYPES, "invalid_payload_field")?;
        }
        Ok(())
    }
}

// -- Protocol Messages -------------------------------------------------------

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkflowsSnapshotRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refresh: Option<bool>,
}

impl WorkflowsSnapshotRequest {
    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new(
            "workflows.snapshot.request",
            request_id.into(),
            deadline_ms,
            payload,
        )
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        validate_envelope(msg, CONTROL_PROTOCOL_VERSION, "workflows.snapshot.request")?;
        validate_payload_keys(&msg.payload, &[], &["refresh"])?;
        if let Some(refresh_val) = msg.payload.get("refresh") {
            if !refresh_val.is_boolean() {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "refresh must be boolean",
                ));
            }
        }
        deserialize_field(&msg.payload, "invalid_payload_field")
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkflowsSnapshotResponse {
    pub schema_version: u32,
    pub revision: u64,
    pub view: String,
    pub filter_text: String,
    pub status_line: String,
    pub draft_status: String,
    pub total_workflows_count: usize,
    pub issue_count: usize,
    pub step_count: usize,
    pub revision_count: usize,
    pub selected_workflow_id: String,
    pub selected_step_id: String,
    pub selected_revision_id: String,
    pub workflow_rows: Vec<WorkflowSummaryRowPayload>,
    pub step_rows: Vec<WorkflowStepRowPayload>,
    pub revision_rows: Vec<WorkflowRevisionRowPayload>,
    pub issues: Vec<WorkflowIssuePayload>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_workflow_detail: Option<WorkflowDetailPayload>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_step_detail: Option<WorkflowStepDetailPayload>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_view: Option<WorkflowRunPayload>,
    pub capabilities: WorkflowsCapabilitiesPayload,
}

impl WorkflowsSnapshotResponse {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.schema_version != WORKFLOWS_PROTOCOL_SCHEMA_VERSION {
            return Err(ProtocolError::new(
                "unsupported_schema_version",
                "unsupported workflows snapshot schema_version",
            ));
        }
        validate_enum(&self.view, WORKFLOWS_VIEW_MODES, "invalid_workflows_view")?;
        validate_query(&self.filter_text)?;
        validate_text(
            &self.status_line,
            MAX_WORKFLOWS_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_enum(
            &self.draft_status,
            WORKFLOWS_DRAFT_STATUSES,
            "invalid_payload_field",
        )?;
        validate_count(self.total_workflows_count)?;
        validate_count(self.issue_count)?;
        validate_count(self.step_count)?;
        validate_count(self.revision_count)?;
        validate_id(&self.selected_workflow_id, true, "invalid_payload_field")?;
        validate_id(&self.selected_step_id, true, "invalid_payload_field")?;
        validate_id(&self.selected_revision_id, true, "invalid_payload_field")?;

        if self.workflow_rows.len() > MAX_WORKFLOWS_ROWS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "too many workflow rows",
            ));
        }
        for r in &self.workflow_rows {
            r.validate()?;
        }
        if self.step_rows.len() > MAX_WORKFLOWS_STEPS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "too many step rows",
            ));
        }
        for r in &self.step_rows {
            r.validate()?;
        }
        if self.revision_rows.len() > MAX_WORKFLOWS_REVISIONS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "too many revision rows",
            ));
        }
        for r in &self.revision_rows {
            r.validate()?;
        }
        if self.issues.len() > MAX_WORKFLOWS_ISSUES {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "too many issues",
            ));
        }
        for i in &self.issues {
            i.validate()?;
        }

        if self.total_workflows_count < self.workflow_rows.len()
            || self.step_count < self.step_rows.len()
            || self.revision_count < self.revision_rows.len()
            || self.issue_count < self.issues.len()
        {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "snapshot counts violate cross-field invariants",
            ));
        }
        if !self.selected_workflow_id.is_empty()
            && !self
                .workflow_rows
                .iter()
                .any(|r| r.workflow_id == self.selected_workflow_id)
        {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "selected_workflow_id missing from workflow_rows",
            ));
        }
        if !self.selected_step_id.is_empty()
            && !self
                .step_rows
                .iter()
                .any(|r| r.step_id == self.selected_step_id)
        {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "selected_step_id missing from step_rows",
            ));
        }
        if !self.selected_revision_id.is_empty()
            && !self
                .revision_rows
                .iter()
                .any(|r| r.revision_id == self.selected_revision_id)
        {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "selected_revision_id missing from revision_rows",
            ));
        }

        if let Some(detail) = &self.selected_workflow_detail {
            detail.validate()?;
            if detail.workflow_id != self.selected_workflow_id {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "selected_workflow_detail mismatches selected_workflow_id",
                ));
            }
        }
        if let Some(detail) = &self.selected_step_detail {
            detail.validate()?;
            if detail.step_id != self.selected_step_id {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "selected_step_detail mismatches selected_step_id",
                ));
            }
        }
        if let Some(rv) = &self.run_view {
            rv.validate()?;
        }
        self.capabilities.validate()?;
        Ok(())
    }

    pub fn from_payload_value(payload: &Value) -> Result<Self, ProtocolError> {
        validate_payload_keys(
            payload,
            &[
                "schema_version",
                "revision",
                "view",
                "filter_text",
                "status_line",
                "draft_status",
                "total_workflows_count",
                "issue_count",
                "step_count",
                "revision_count",
                "selected_workflow_id",
                "selected_step_id",
                "selected_revision_id",
                "workflow_rows",
                "step_rows",
                "revision_rows",
                "issues",
                "capabilities",
            ],
            &[
                "selected_workflow_detail",
                "selected_step_detail",
                "run_view",
            ],
        )?;
        let obj = payload
            .as_object()
            .ok_or_else(|| ProtocolError::new("invalid_payload", "payload must be object"))?;

        // Check schema_version explicitly before field deserialization.
        let raw_sv = obj
            .get("schema_version")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                ProtocolError::new("invalid_payload_field", "schema_version must be integer")
            })?;
        if raw_sv > u64::from(u32::MAX) {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "schema_version out of u32 range",
            ));
        }
        if raw_sv != u64::from(WORKFLOWS_PROTOCOL_SCHEMA_VERSION) {
            return Err(ProtocolError::new(
                "unsupported_schema_version",
                "unsupported workflows snapshot schema_version",
            ));
        }

        // Validate exact nested keys before serde deserialization for error-code parity.
        validate_nested_keys(
            &obj["capabilities"],
            &[
                "authoring_available",
                "session_available",
                "can_create",
                "can_save",
                "can_edit",
                "can_run_control",
                "authorable_step_types",
            ],
            &[],
        )?;
        let wf_arr = obj["workflow_rows"].as_array().ok_or_else(|| {
            ProtocolError::new("invalid_payload_field", "workflow_rows must be array")
        })?;
        for item in wf_arr {
            validate_nested_keys(
                item,
                &[
                    "workflow_id",
                    "head_revision_id",
                    "name",
                    "step_count",
                    "is_dirty",
                    "is_selected",
                ],
                &[],
            )?;
        }
        let step_arr = obj["step_rows"].as_array().ok_or_else(|| {
            ProtocolError::new("invalid_payload_field", "step_rows must be array")
        })?;
        for item in step_arr {
            validate_nested_keys(
                item,
                &[
                    "step_id",
                    "index",
                    "step_type",
                    "type_label",
                    "name",
                    "summary",
                    "retry",
                    "timeout_seconds",
                    "issue_count",
                ],
                &[],
            )?;
        }
        let rev_arr = obj["revision_rows"].as_array().ok_or_else(|| {
            ProtocolError::new("invalid_payload_field", "revision_rows must be array")
        })?;
        for item in rev_arr {
            validate_nested_keys(
                item,
                &[
                    "revision_id",
                    "parent_count",
                    "is_head",
                    "is_inspected",
                    "step_count",
                    "name",
                ],
                &[],
            )?;
        }
        let iss_arr = obj["issues"]
            .as_array()
            .ok_or_else(|| ProtocolError::new("invalid_payload_field", "issues must be array"))?;
        for item in iss_arr {
            validate_nested_keys(item, &["pointer", "code", "message"], &[])?;
        }
        if let Some(detail) = obj.get("selected_workflow_detail") {
            validate_nested_keys(
                detail,
                &[
                    "workflow_id",
                    "head_revision_id",
                    "name",
                    "description",
                    "step_count",
                    "input_keys",
                    "is_dirty",
                    "is_inspecting",
                    "inspected_revision_id",
                    "draft_error",
                    "raw_json_excerpt",
                    "run_readiness_ok",
                    "run_readiness_reason",
                    "can_save",
                    "can_discard",
                    "can_edit_steps",
                ],
                &[],
            )?;
        }
        if let Some(detail) = obj.get("selected_step_detail") {
            validate_nested_keys(
                detail,
                &[
                    "step_id",
                    "index",
                    "step_type",
                    "type_label",
                    "name",
                    "retry",
                    "timeout_seconds",
                    "fields",
                    "raw_json_excerpt",
                    "can_move_up",
                    "can_move_down",
                    "can_duplicate",
                    "can_delete",
                ],
                &[],
            )?;
            let farr = detail
                .get("fields")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    ProtocolError::new("invalid_payload_field", "fields must be array")
                })?;
            for fitem in farr {
                validate_nested_keys(
                    fitem,
                    &[
                        "pointer",
                        "label",
                        "value_text",
                        "value_type",
                        "required",
                        "multiline",
                        "editable",
                    ],
                    &[],
                )?;
            }
        }
        if let Some(rv) = obj.get("run_view") {
            validate_nested_keys(
                rv,
                &[
                    "run_id",
                    "workflow_id",
                    "revision_id",
                    "step_id",
                    "state",
                    "message_code",
                    "review_instructions",
                    "review_text",
                    "note_id",
                    "pending_effect_summary",
                    "pending_effect_digest",
                    "can_cancel",
                    "can_answer_review",
                    "can_answer_effect",
                ],
                &[],
            )?;
        }

        let parsed: Self = deserialize_field(payload, "invalid_payload_field")?;
        parsed.validate()?;
        Ok(parsed)
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        validate_envelope(msg, CONTROL_PROTOCOL_VERSION, "workflows.snapshot.response")?;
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
            "workflows.snapshot.response",
            request_id.into(),
            None,
            payload,
        )
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkflowsCommandRequest {
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter_text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workflow_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after_step_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pointer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value_text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub as_json: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accept: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review_text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effect_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approved: Option<bool>,
}

impl WorkflowsCommandRequest {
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

    pub fn set_filter(filter_text: impl Into<String>) -> Self {
        Self {
            action: "set_filter".into(),
            filter_text: Some(filter_text.into()),
            ..Self::default()
        }
    }

    pub fn select_workflow(workflow_id: impl Into<String>) -> Self {
        Self {
            action: "select_workflow".into(),
            workflow_id: Some(workflow_id.into()),
            ..Self::default()
        }
    }

    pub fn select_step(step_id: impl Into<String>) -> Self {
        Self {
            action: "select_step".into(),
            step_id: Some(step_id.into()),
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

    pub fn apply_nav_context(workflow_id: Option<String>, view: Option<String>) -> Self {
        Self {
            action: "apply_nav_context".into(),
            workflow_id,
            view,
            ..Self::default()
        }
    }

    pub fn create_workflow(name: impl Into<String>) -> Self {
        Self {
            action: "create_workflow".into(),
            name: Some(name.into()),
            ..Self::default()
        }
    }

    pub fn add_step(step_type: impl Into<String>, after_step_id: Option<String>) -> Self {
        Self {
            action: "add_step".into(),
            step_type: Some(step_type.into()),
            after_step_id,
            ..Self::default()
        }
    }

    pub fn duplicate_step(step_id: impl Into<String>) -> Self {
        Self {
            action: "duplicate_step".into(),
            step_id: Some(step_id.into()),
            ..Self::default()
        }
    }

    pub fn move_step(step_id: impl Into<String>, direction: impl Into<String>) -> Self {
        Self {
            action: "move_step".into(),
            step_id: Some(step_id.into()),
            direction: Some(direction.into()),
            ..Self::default()
        }
    }

    pub fn delete_step(step_id: impl Into<String>) -> Self {
        Self {
            action: "delete_step".into(),
            step_id: Some(step_id.into()),
            ..Self::default()
        }
    }

    pub fn edit_field(
        pointer: impl Into<String>,
        value_text: impl Into<String>,
        as_json: Option<bool>,
    ) -> Self {
        Self {
            action: "edit_field".into(),
            pointer: Some(pointer.into()),
            value_text: Some(value_text.into()),
            as_json,
            ..Self::default()
        }
    }

    pub fn inspect_revision(revision_id: impl Into<String>) -> Self {
        Self {
            action: "inspect_revision".into(),
            revision_id: Some(revision_id.into()),
            ..Self::default()
        }
    }

    pub fn cancel_run(run_id: impl Into<String>) -> Self {
        Self {
            action: "cancel_run".into(),
            run_id: Some(run_id.into()),
            ..Self::default()
        }
    }

    pub fn answer_review(
        run_id: impl Into<String>,
        step_id: impl Into<String>,
        accept: bool,
        review_text: Option<String>,
    ) -> Self {
        Self {
            action: "answer_review".into(),
            run_id: Some(run_id.into()),
            step_id: Some(step_id.into()),
            accept: Some(accept),
            review_text,
            ..Self::default()
        }
    }

    pub fn answer_effect(
        run_id: impl Into<String>,
        step_id: impl Into<String>,
        effect_digest: impl Into<String>,
        approved: bool,
    ) -> Self {
        Self {
            action: "answer_effect".into(),
            run_id: Some(run_id.into()),
            step_id: Some(step_id.into()),
            effect_digest: Some(effect_digest.into()),
            approved: Some(approved),
            ..Self::default()
        }
    }

    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_enum(&self.action, WORKFLOWS_ACTIONS, "invalid_workflows_action")?;
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        Self::validate_action_payload(&self.action, &payload)?;
        Ok(())
    }

    fn validate_action_payload(action: &str, payload: &Value) -> Result<(), ProtocolError> {
        match action {
            "refresh"
            | "clear_filters"
            | "save_revision"
            | "discard_draft"
            | "validate_draft"
            | "return_to_draft"
            | "copy_inspected_to_head" => {
                validate_payload_keys(payload, &["action"], &[])?;
            }
            "set_view" => {
                validate_payload_keys(payload, &["action", "view"], &[])?;
                let view = payload.get("view").and_then(Value::as_str).ok_or_else(|| {
                    ProtocolError::new("invalid_payload_field", "view must be string")
                })?;
                validate_enum(view, WORKFLOWS_VIEW_MODES, "invalid_workflows_view")?;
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
            "select_workflow" => {
                validate_payload_keys(payload, &["action", "workflow_id"], &[])?;
                let id = payload
                    .get("workflow_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "workflow_id must be string")
                    })?;
                validate_id(id, false, "invalid_payload_field")?;
            }
            "select_step" | "duplicate_step" | "delete_step" => {
                validate_payload_keys(payload, &["action", "step_id"], &[])?;
                let id = payload
                    .get("step_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "step_id must be string")
                    })?;
                validate_id(id, false, "invalid_payload_field")?;
            }
            "move_selection" => {
                validate_payload_keys(payload, &["action", "direction"], &[])?;
                let dir = payload
                    .get("direction")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "direction must be string")
                    })?;
                validate_enum(dir, WORKFLOWS_DIRECTIONS, "invalid_payload_field")?;
            }
            "apply_nav_context" => {
                validate_payload_keys(payload, &["action"], &["workflow_id", "view"])?;
                let has_wf = payload.get("workflow_id").is_some();
                let has_view = payload.get("view").is_some();
                if !has_wf && !has_view {
                    return Err(ProtocolError::new(
                        "missing_payload_field",
                        "apply_nav_context requires workflow_id or view",
                    ));
                }
                if let Some(val) = payload.get("workflow_id") {
                    let s = val.as_str().ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "workflow_id must be string")
                    })?;
                    validate_id(s, false, "invalid_payload_field")?;
                }
                if let Some(val) = payload.get("view") {
                    let s = val.as_str().ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "view must be string")
                    })?;
                    validate_enum(s, WORKFLOWS_VIEW_MODES, "invalid_workflows_view")?;
                }
            }
            "create_workflow" => {
                validate_payload_keys(payload, &["action", "name"], &[])?;
                let name = payload.get("name").and_then(Value::as_str).ok_or_else(|| {
                    ProtocolError::new("invalid_payload_field", "name must be string")
                })?;
                validate_text(
                    name,
                    MAX_WORKFLOWS_NAME_CHARS * 4,
                    false,
                    "invalid_payload_field",
                )?;
                if name.trim().is_empty() || name.chars().count() > MAX_WORKFLOWS_NAME_CHARS {
                    return Err(ProtocolError::new("invalid_payload_field", "invalid name"));
                }
            }
            "add_step" => {
                validate_payload_keys(payload, &["action", "step_type"], &["after_step_id"])?;
                let st = payload
                    .get("step_type")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "step_type must be string")
                    })?;
                validate_enum(st, AUTHORABLE_STEP_TYPES, "invalid_payload_field")?;
                if let Some(after) = payload.get("after_step_id") {
                    let s = after.as_str().ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "after_step_id must be string")
                    })?;
                    validate_id(s, true, "invalid_payload_field")?;
                }
            }
            "move_step" => {
                validate_payload_keys(payload, &["action", "step_id", "direction"], &[])?;
                let sid = payload
                    .get("step_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "step_id must be string")
                    })?;
                validate_id(sid, false, "invalid_payload_field")?;
                let dir = payload
                    .get("direction")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "direction must be string")
                    })?;
                validate_enum(dir, WORKFLOWS_DIRECTIONS, "invalid_payload_field")?;
            }
            "edit_field" => {
                validate_payload_keys(payload, &["action", "pointer", "value_text"], &["as_json"])?;
                let ptr = payload
                    .get("pointer")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "pointer must be string")
                    })?;
                validate_pointer(ptr)?;
                let val = payload
                    .get("value_text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "value_text must be string")
                    })?;
                validate_text(val, MAX_WORKFLOWS_BODY_BYTES, true, "invalid_payload_field")?;
                if let Some(b) = payload.get("as_json") {
                    if !b.is_boolean() {
                        return Err(ProtocolError::new(
                            "invalid_payload_field",
                            "as_json must be boolean",
                        ));
                    }
                }
            }
            "inspect_revision" => {
                validate_payload_keys(payload, &["action", "revision_id"], &[])?;
                let rid = payload
                    .get("revision_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "revision_id must be string")
                    })?;
                validate_id(rid, false, "invalid_payload_field")?;
            }
            "cancel_run" => {
                validate_payload_keys(payload, &["action", "run_id"], &[])?;
                let rid = payload
                    .get("run_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "run_id must be string")
                    })?;
                validate_id(rid, false, "invalid_payload_field")?;
            }
            "answer_review" => {
                validate_payload_keys(
                    payload,
                    &["action", "run_id", "step_id", "accept"],
                    &["review_text"],
                )?;
                let rid = payload
                    .get("run_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "run_id must be string")
                    })?;
                validate_id(rid, false, "invalid_payload_field")?;
                let sid = payload
                    .get("step_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "step_id must be string")
                    })?;
                validate_id(sid, false, "invalid_payload_field")?;
                if !payload["accept"].is_boolean() {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "accept must be boolean",
                    ));
                }
                if let Some(rt) = payload.get("review_text") {
                    let s = rt.as_str().ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "review_text must be string")
                    })?;
                    validate_text(s, MAX_WORKFLOWS_BODY_BYTES, true, "invalid_payload_field")?;
                }
            }
            "answer_effect" => {
                validate_payload_keys(
                    payload,
                    &["action", "run_id", "step_id", "effect_digest", "approved"],
                    &[],
                )?;
                let rid = payload
                    .get("run_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "run_id must be string")
                    })?;
                validate_id(rid, false, "invalid_payload_field")?;
                let sid = payload
                    .get("step_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "step_id must be string")
                    })?;
                validate_id(sid, false, "invalid_payload_field")?;
                let digest = payload
                    .get("effect_digest")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ProtocolError::new("invalid_payload_field", "effect_digest must be string")
                    })?;
                validate_id(digest, false, "invalid_payload_field")?;
                if !payload["approved"].is_boolean() {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "approved must be boolean",
                    ));
                }
            }
            _ => {
                return Err(ProtocolError::new(
                    "invalid_workflows_action",
                    format!("unsupported workflows action '{action}'"),
                ));
            }
        }
        Ok(())
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        validate_envelope(msg, CONTROL_PROTOCOL_VERSION, "workflows.command.request")?;
        let obj = msg
            .payload
            .as_object()
            .ok_or_else(|| ProtocolError::new("invalid_payload", "payload must be object"))?;
        let action_val = obj.get("action").ok_or_else(|| {
            ProtocolError::new("missing_payload_field", "missing required field 'action'")
        })?;
        let action = action_val
            .as_str()
            .ok_or_else(|| ProtocolError::new("invalid_payload_field", "action must be string"))?;
        validate_enum(action, WORKFLOWS_ACTIONS, "invalid_workflows_action")?;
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
            "workflows.command.request",
            request_id.into(),
            deadline_ms,
            payload,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkflowsCommandResponse {
    pub action: String,
    pub accepted: bool,
    pub revision: u64,
    pub status: String,
    pub message: String,
    pub severity: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<WorkflowsSnapshotResponse>,
}

impl WorkflowsCommandResponse {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_enum(&self.action, WORKFLOWS_ACTIONS, "invalid_workflows_action")?;
        validate_enum(&self.status, WORKFLOWS_STATUSES, "invalid_payload_field")?;
        validate_text(
            &self.message,
            MAX_WORKFLOWS_TEXT_BYTES,
            false,
            "invalid_payload_field",
        )?;
        validate_enum(
            &self.severity,
            WORKFLOWS_SEVERITIES,
            "invalid_payload_field",
        )?;
        if let Some(reason) = &self.reason {
            validate_text(reason, 128, false, "invalid_payload_field")?;
        }
        if let Some(snap) = &self.snapshot {
            snap.validate()?;
        }
        Ok(())
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        validate_envelope(msg, CONTROL_PROTOCOL_VERSION, "workflows.command.response")?;
        validate_payload_keys(
            &msg.payload,
            &[
                "action", "accepted", "revision", "status", "message", "severity",
            ],
            &["reason", "snapshot"],
        )?;
        let obj = msg
            .payload
            .as_object()
            .ok_or_else(|| ProtocolError::new("invalid_payload", "payload must be object"))?;
        if let Some(snap_val) = obj.get("snapshot") {
            if !snap_val.is_object() {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "snapshot must be object",
                ));
            }
            let _ = WorkflowsSnapshotResponse::from_payload_value(snap_val)?;
        }
        if let Some(reason_val) = obj.get("reason") {
            if !reason_val.is_string() {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "reason must be string",
                ));
            }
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
            "workflows.command.response",
            request_id.into(),
            None,
            payload,
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkflowsChangedEvent {
    pub revision: u64,
    pub view: String,
    pub total_workflows_count: usize,
    pub issue_count: usize,
    pub draft_status: String,
    pub run_state: String,
}

impl WorkflowsChangedEvent {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_enum(&self.view, WORKFLOWS_VIEW_MODES, "invalid_workflows_view")?;
        validate_count(self.total_workflows_count)?;
        validate_count(self.issue_count)?;
        validate_enum(
            &self.draft_status,
            WORKFLOWS_DRAFT_STATUSES,
            "invalid_payload_field",
        )?;
        validate_text(&self.run_state, 64, false, "invalid_payload_field")?;
        Ok(())
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        validate_envelope(msg, CONTROL_PROTOCOL_VERSION, "workflows.changed")?;
        validate_payload_keys(
            &msg.payload,
            &[
                "revision",
                "view",
                "total_workflows_count",
                "issue_count",
                "draft_status",
                "run_state",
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
        let mut payload = Map::new();
        payload.insert("revision".to_string(), Value::from(self.revision));
        payload.insert("view".to_string(), Value::from(self.view.clone()));
        payload.insert(
            "total_workflows_count".to_string(),
            Value::from(self.total_workflows_count),
        );
        payload.insert("issue_count".to_string(), Value::from(self.issue_count));
        payload.insert(
            "draft_status".to_string(),
            Value::from(self.draft_status.clone()),
        );
        payload.insert("run_state".to_string(), Value::from(self.run_state.clone()));
        ControlMessage::new(
            "workflows.changed",
            request_id.into(),
            None,
            Value::Object(payload),
        )
    }
}
