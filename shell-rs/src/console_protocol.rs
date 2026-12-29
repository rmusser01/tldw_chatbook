//! Typed ADR-244 + ADR-385 Q6 Console wire protocol models for `tldw-shell`.
//!
//! Uses the single `Canvas/control_protocol.py` (v3) framing from [`crate::protocol`].
//! Every positive and negative wire shape is cross-verified against the shared
//! JSON fixtures under `Tests/fixtures/protocol/console/`.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::protocol::{
    validate_console_json_budget, validate_host_identity_component, validate_identifier,
    validate_opaque_identifier, ControlMessage, ProtocolError,
};

/// Upper bound on `max_chars` in `console.reply_tail.request`, matching
/// `ConsoleRemoteProjection.read_reply_tail` (`1..=8192`).
///
/// Offsets and limits are measured in Unicode scalar values (Python `len(str)`,
/// Rust `str::chars().count()`), NOT UTF-8 byte lengths.
pub const MAX_REPLY_TAIL_CHARS: u32 = 8192;

/// Upper bound on `limit` in `console.snapshot.request`, matching
/// `ConsoleRemoteProjection.snapshot` (`1..=100`).
pub const MAX_SNAPSHOT_LIMIT: u32 = 100;

/// Valid message roles projected by Console snapshots and reply tails.
pub const VALID_CONSOLE_ROLES: &[&str] = &["user", "assistant", "tool"];

/// Valid receipt lifecycle states from `DB/console_command_receipts.py::RECEIPT_STATES`.
pub const VALID_RECEIPT_STATES: &[&str] = &[
    "pending",
    "accepted",
    "queued",
    "applied",
    "refused",
    "outcome_unknown",
];

/// Validate a 64-character lowercase hex SHA-256 digest.
pub fn validate_sha256_hex(value: &str, err_code: &'static str) -> Result<(), ProtocolError> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(ProtocolError::new(
            err_code,
            "digest must be 64 lowercase hex characters",
        ));
    }
    Ok(())
}

/// Exact live chat incarnation target matching Python `ConsoleTarget`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleTarget {
    pub server_epoch: String,
    pub console_id: String,
    pub session_id: String,
    pub incarnation_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handle_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub round_id: Option<String>,
}

impl ConsoleTarget {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        for component in [
            &self.server_epoch,
            &self.console_id,
            &self.session_id,
            &self.incarnation_id,
        ] {
            validate_host_identity_component(component)
                .map_err(|err| ProtocolError::new("invalid_console_request", err.detail))?;
        }
        for opt in [&self.turn_id, &self.run_id, &self.handle_id, &self.round_id]
            .into_iter()
            .flatten()
        {
            validate_host_identity_component(opt)
                .map_err(|err| ProtocolError::new("invalid_console_request", err.detail))?;
        }
        Ok(())
    }
}

/// Inner `request` object of `console.snapshot.request`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleSnapshotRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<ConsoleTarget>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cursor: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt_cursor: Option<String>,
}

impl ConsoleSnapshotRequest {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if let Some(target) = &self.target {
            target.validate()?;
        }
        if let Some(limit) = self.limit {
            if limit == 0 || limit > MAX_SNAPSHOT_LIMIT {
                return Err(ProtocolError::new(
                    "invalid_console_request",
                    format!("limit must be in 1..={MAX_SNAPSHOT_LIMIT}"),
                ));
            }
        }
        if let Some(cursor) = &self.cursor {
            if cursor.len() > 2048 {
                return Err(ProtocolError::new(
                    "invalid_console_request",
                    "cursor exceeds 2048 bytes",
                ));
            }
        }
        Ok(())
    }

    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: i64,
    ) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        let req_val = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new(
            "console.snapshot.request",
            request_id,
            Some(deadline_ms),
            json!({ "request": req_val }),
        )
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "console.snapshot.request" {
            return Err(ProtocolError::new(
                "unexpected_message_type",
                &msg.message_type,
            ));
        }
        let inner = extract_single_field(&msg.payload, "request")?;
        reject_null_fields(inner, &["limit"], "invalid_console_request")?;
        let parsed: Self = serde_json::from_value(inner.clone())
            .map_err(|err| ProtocolError::new("invalid_console_request", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}

/// Per-chat revision fence carried on each live chat row in a Console snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleExpectedRevisions {
    pub context_policy_revision: u64,
    pub conversation_binding_revision: u64,
    pub generation_settings_revision: u64,
    pub identity_revision: u64,
    pub settings_revision: u64,
}

/// One projected chat summary row in `console.snapshot.response`.
///
/// Covers both live chats (`live == true`, full incarnation/revision fields) and
/// saved non-live discovery rows (`live == false`, conversation metadata only).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleChatSummary {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_epoch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub console_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incarnation_id: Option<String>,
    #[serde(default)]
    pub conversation_id: Option<String>,
    pub title: String,
    pub scope_type: String,
    #[serde(default)]
    pub workspace_id: Option<String>,
    #[serde(default)]
    pub workspace_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    pub live: bool,
    #[serde(default)]
    pub last_modified: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_decision_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revisions: Option<ConsoleExpectedRevisions>,
}

impl ConsoleChatSummary {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.live {
            for (name, opt) in [
                ("server_epoch", &self.server_epoch),
                ("console_id", &self.console_id),
                ("session_id", &self.session_id),
                ("incarnation_id", &self.incarnation_id),
            ] {
                let value = opt.as_deref().ok_or_else(|| {
                    ProtocolError::new(
                        "invalid_payload_field",
                        format!("live chat summary missing {name}"),
                    )
                })?;
                validate_host_identity_component(value)?;
            }
            if self.pending_decision_count.is_none() || self.expected_revisions.is_none() {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "live chat summary missing pending_decision_count or expected_revisions",
                ));
            }
        } else if self.conversation_id.as_deref().unwrap_or("").is_empty() {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "saved chat summary missing conversation_id",
            ));
        }
        Ok(())
    }
}

/// One projected message slice in `console.snapshot.response`.
///
/// Covers both live session message pages (with incarnation/status metadata) and
/// saved-history message pages (with `revision` and without live incarnation fields).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleMessageRow {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_epoch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub console_id: Option<String>,
    pub session_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incarnation_id: Option<String>,
    pub message_id: String,
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    pub content: String,
    pub offset: u64,
    pub complete: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<Value>,
}

impl ConsoleMessageRow {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_host_identity_component(&self.session_id)?;
        for opt in [&self.server_epoch, &self.console_id, &self.incarnation_id]
            .into_iter()
            .flatten()
        {
            validate_host_identity_component(opt)?;
        }
        validate_opaque_identifier(&self.message_id, "invalid_payload_field")?;
        if !VALID_CONSOLE_ROLES.contains(&self.role.as_str()) {
            return Err(ProtocolError::new("invalid_payload_field", &self.role));
        }
        Ok(())
    }
}

/// Latest message summary carried on targeted `console.snapshot.response` pages.
///
/// `offset` and `total_chars` are Unicode scalar counts (`.chars().count()`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleLatestMessage {
    pub server_epoch: String,
    pub console_id: String,
    pub session_id: String,
    pub incarnation_id: String,
    pub message_id: String,
    pub role: String,
    pub status: String,
    pub content: String,
    pub offset: u64,
    pub total_chars: u64,
}

impl ConsoleLatestMessage {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        for component in [
            &self.server_epoch,
            &self.console_id,
            &self.session_id,
            &self.incarnation_id,
        ] {
            validate_host_identity_component(component)?;
        }
        validate_opaque_identifier(&self.message_id, "invalid_payload_field")?;
        if !VALID_CONSOLE_ROLES.contains(&self.role.as_str()) {
            return Err(ProtocolError::new("invalid_payload_field", &self.role));
        }
        if self.offset > self.total_chars {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "latest_message offset exceeds total_chars",
            ));
        }
        Ok(())
    }
}

/// Inner `snapshot` object of `console.snapshot.response`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleSnapshot {
    pub server_epoch: String,
    pub console_id: String,
    pub sequence: u64,
    pub reset_required: bool,
    pub execution_admitted: bool,
    pub chats: Vec<ConsoleChatSummary>,
    pub messages: Vec<ConsoleMessageRow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latest_message: Option<ConsoleLatestMessage>,
    pub next_cursor: Option<String>,
    pub next_receipt_cursor: Option<String>,
    pub command_receipts: Vec<Value>,
    pub fleet: Vec<Value>,
    pub decisions: Vec<Value>,
    pub recoveries: Vec<Value>,
}

impl ConsoleSnapshot {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_host_identity_component(&self.server_epoch)?;
        validate_host_identity_component(&self.console_id)?;
        for chat in &self.chats {
            chat.validate()?;
        }
        for msg in &self.messages {
            msg.validate()?;
        }
        if let Some(latest) = &self.latest_message {
            latest.validate()?;
        }
        Ok(())
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "console.snapshot.response" {
            return Err(ProtocolError::new(
                "unexpected_message_type",
                &msg.message_type,
            ));
        }
        let inner = extract_single_field(&msg.payload, "snapshot")?;
        let parsed: Self = serde_json::from_value(inner.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}

/// Inner `request` object of `console.reply_tail.request` (ADR-385 Q6).
///
/// `after_offset` and `max_chars` are measured in Unicode scalar values
/// (Python `len(str)`, Rust `str::chars().count()`), NOT UTF-8 bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleReplyTailRequest {
    pub target: ConsoleTarget,
    pub message_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after_offset: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_chars: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_prefix_sha256: Option<String>,
}

impl ConsoleReplyTailRequest {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        self.target.validate()?;
        validate_opaque_identifier(&self.message_id, "invalid_console_request")?;
        if let Some(max_chars) = self.max_chars {
            if max_chars == 0 || max_chars > MAX_REPLY_TAIL_CHARS {
                return Err(ProtocolError::new(
                    "invalid_console_request",
                    format!("max_chars must be in 1..={MAX_REPLY_TAIL_CHARS}"),
                ));
            }
        }
        if let Some(digest) = &self.expected_prefix_sha256 {
            validate_sha256_hex(digest, "invalid_console_request")?;
        }
        Ok(())
    }

    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: i64,
    ) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        let req_val = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new(
            "console.reply_tail.request",
            request_id,
            Some(deadline_ms),
            json!({ "request": req_val }),
        )
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "console.reply_tail.request" {
            return Err(ProtocolError::new(
                "unexpected_message_type",
                &msg.message_type,
            ));
        }
        let inner = extract_single_field(&msg.payload, "request")?;
        reject_null_fields(
            inner,
            &["after_offset", "max_chars"],
            "invalid_console_request",
        )?;
        let parsed: Self = serde_json::from_value(inner.clone())
            .map_err(|err| ProtocolError::new("invalid_console_request", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}

/// Inner `tail` object of `console.reply_tail.response` (ADR-385 Q6).
///
/// `offset` and `total_chars` are Unicode scalar counts (`.chars().count()`),
/// matching Python `len(str)`. `prefix_sha256` is the lowercase hex SHA-256 of
/// the UTF-8 encoding of the message prefix up to `offset + delta.chars().count()`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleReplyTail {
    pub server_epoch: String,
    pub console_id: String,
    pub session_id: String,
    pub incarnation_id: String,
    pub message_id: String,
    pub role: String,
    pub status: String,
    pub offset: u64,
    pub total_chars: u64,
    pub delta: String,
    pub has_more: bool,
    pub reset_required: bool,
    pub prefix_sha256: String,
    pub sequence: u64,
}

impl ConsoleReplyTail {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        for component in [
            &self.server_epoch,
            &self.console_id,
            &self.session_id,
            &self.incarnation_id,
        ] {
            validate_host_identity_component(component)?;
        }
        validate_opaque_identifier(&self.message_id, "invalid_payload_field")?;
        if !VALID_CONSOLE_ROLES.contains(&self.role.as_str()) {
            return Err(ProtocolError::new("invalid_payload_field", &self.role));
        }
        validate_sha256_hex(&self.prefix_sha256, "invalid_payload_field")?;
        let delta_chars = self.delta.chars().count() as u64;
        let end_offset = self.offset.checked_add(delta_chars).ok_or_else(|| {
            ProtocolError::new("invalid_payload_field", "offset + delta_chars overflow")
        })?;
        if end_offset > self.total_chars {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "offset + delta.chars().count() exceeds total_chars",
            ));
        }
        let expected_has_more = end_offset < self.total_chars;
        if self.has_more != expected_has_more {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "has_more disagrees with offset + delta.chars().count() < total_chars",
            ));
        }
        Ok(())
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "console.reply_tail.response" {
            return Err(ProtocolError::new(
                "unexpected_message_type",
                &msg.message_type,
            ));
        }
        let inner = extract_single_field(&msg.payload, "tail")?;
        let parsed: Self = serde_json::from_value(inner.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}

/// Content-free `console.changed` push event payload (ADR-244 + ADR-385 Q6).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleChangedEvent {
    pub sequence: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset_required: Option<bool>,
}

impl ConsoleChangedEvent {
    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "console.changed" {
            return Err(ProtocolError::new(
                "unexpected_message_type",
                &msg.message_type,
            ));
        }
        let obj = msg
            .payload
            .as_object()
            .ok_or_else(|| ProtocolError::new("invalid_payload", "expected object"))?;
        for key in obj.keys() {
            if key != "sequence" && key != "reset_required" {
                return Err(ProtocolError::new("unknown_payload_field", key));
            }
        }
        if !obj.contains_key("sequence") {
            return Err(ProtocolError::new(
                "missing_payload_field",
                "missing sequence",
            ));
        }
        reject_null_fields(&msg.payload, &["reset_required"], "invalid_payload_field")?;
        let parsed: Self = serde_json::from_value(msg.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        Ok(parsed)
    }
}

fn default_events_operation() -> String {
    "read".to_string()
}

/// Inner `request` object of `console.events.request`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleEventsRequest {
    #[serde(default = "default_events_operation")]
    pub operation: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after_sequence: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequence: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<ConsoleTarget>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answerable: Option<bool>,
}

impl ConsoleEventsRequest {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        match self.operation.as_str() {
            "read" => {
                if self.client_id.is_some()
                    || self.sequence.is_some()
                    || self.target.is_some()
                    || self.answerable.is_some()
                {
                    return Err(ProtocolError::new(
                        "invalid_console_request",
                        "read operation only permits after_sequence",
                    ));
                }
            }
            "register" | "disconnect" => {
                let cid = self.client_id.as_deref().ok_or_else(|| {
                    ProtocolError::new(
                        "invalid_console_request",
                        "register/disconnect requires client_id",
                    )
                })?;
                validate_opaque_identifier(cid, "invalid_console_request")?;
                if self.after_sequence.is_some()
                    || self.sequence.is_some()
                    || self.target.is_some()
                    || self.answerable.is_some()
                {
                    return Err(ProtocolError::new(
                        "invalid_console_request",
                        "register/disconnect only permits client_id",
                    ));
                }
            }
            "acknowledge" => {
                if self.sequence.is_none()
                    || self.after_sequence.is_some()
                    || self.client_id.is_some()
                    || self.target.is_some()
                    || self.answerable.is_some()
                {
                    return Err(ProtocolError::new(
                        "invalid_console_request",
                        "acknowledge requires only sequence",
                    ));
                }
            }
            "answerable" => {
                let cid = self.client_id.as_deref().ok_or_else(|| {
                    ProtocolError::new("invalid_console_request", "answerable requires client_id")
                })?;
                validate_opaque_identifier(cid, "invalid_console_request")?;
                let target = self.target.as_ref().ok_or_else(|| {
                    ProtocolError::new("invalid_console_request", "answerable requires target")
                })?;
                target.validate()?;
                if self.answerable.is_none()
                    || self.after_sequence.is_some()
                    || self.sequence.is_some()
                {
                    return Err(ProtocolError::new(
                        "invalid_console_request",
                        "answerable requires exact fields client_id, target, answerable",
                    ));
                }
            }
            other => {
                return Err(ProtocolError::new(
                    "invalid_console_request",
                    format!("unsupported console.events operation '{other}'"),
                ));
            }
        }
        Ok(())
    }

    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: i64,
    ) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        let req_val = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new(
            "console.events.request",
            request_id,
            Some(deadline_ms),
            json!({ "request": req_val }),
        )
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "console.events.request" {
            return Err(ProtocolError::new(
                "unexpected_message_type",
                &msg.message_type,
            ));
        }
        let inner = extract_single_field(&msg.payload, "request")?;
        reject_null_fields(
            inner,
            &[
                "operation",
                "after_sequence",
                "client_id",
                "sequence",
                "target",
                "answerable",
            ],
            "invalid_console_request",
        )?;
        let parsed: Self = serde_json::from_value(inner.clone())
            .map_err(|err| ProtocolError::new("invalid_console_request", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}

/// One buffered event inside `console.events.response["batch"]["events"]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleBufferedEvent {
    pub sequence: u64,
    pub kind: String,
    pub payload: Value,
}

/// Inner `batch` object of `console.events.response`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleEventBatch {
    pub sequence: u64,
    pub reset_required: bool,
    pub events: Vec<ConsoleBufferedEvent>,
}

impl ConsoleEventBatch {
    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "console.events.response" {
            return Err(ProtocolError::new(
                "unexpected_message_type",
                &msg.message_type,
            ));
        }
        let inner = extract_single_field(&msg.payload, "batch")?;
        serde_json::from_value(inner.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))
    }
}

/// Inner `request` object of `console.ticket.request`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleTicketRequest {
    pub action: String,
    pub target: Value,
    pub payload: Value,
}

impl ConsoleTicketRequest {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_identifier(&self.action, "invalid_console_request")?;
        if !self.target.is_object() {
            return Err(ProtocolError::new(
                "invalid_console_request",
                "ticket target must be a JSON object",
            ));
        }
        if !self.payload.is_object() {
            return Err(ProtocolError::new(
                "invalid_console_request",
                "ticket payload must be a JSON object",
            ));
        }
        Ok(())
    }

    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: i64,
    ) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        let req_val = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new(
            "console.ticket.request",
            request_id,
            Some(deadline_ms),
            json!({ "request": req_val }),
        )
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "console.ticket.request" {
            return Err(ProtocolError::new(
                "unexpected_message_type",
                &msg.message_type,
            ));
        }
        let inner = extract_single_field(&msg.payload, "request")?;
        let parsed: Self = serde_json::from_value(inner.clone())
            .map_err(|err| ProtocolError::new("invalid_console_request", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}

/// Inner `ticket` object of `console.ticket.response`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleTicket {
    pub token: String,
    pub command_id: String,
}

impl ConsoleTicket {
    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "console.ticket.response" {
            return Err(ProtocolError::new(
                "unexpected_message_type",
                &msg.message_type,
            ));
        }
        let inner = extract_single_field(&msg.payload, "ticket")?;
        serde_json::from_value(inner.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))
    }
}

/// Inner `request` object of `console.command.request`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleCommandRequest {
    pub ticket: String,
    pub payload: Value,
}

impl ConsoleCommandRequest {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.ticket.is_empty() {
            return Err(ProtocolError::new(
                "invalid_console_request",
                "command ticket must be non-empty",
            ));
        }
        if !self.payload.is_object() {
            return Err(ProtocolError::new(
                "invalid_console_request",
                "command payload must be a JSON object",
            ));
        }
        Ok(())
    }

    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: i64,
    ) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        let req_val = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new(
            "console.command.request",
            request_id,
            Some(deadline_ms),
            json!({ "request": req_val }),
        )
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "console.command.request" {
            return Err(ProtocolError::new(
                "unexpected_message_type",
                &msg.message_type,
            ));
        }
        let inner = extract_single_field(&msg.payload, "request")?;
        let parsed: Self = serde_json::from_value(inner.clone())
            .map_err(|err| ProtocolError::new("invalid_console_request", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}

/// Inner `request` object of `console.receipt.request`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleReceiptRequest {
    pub command_id: String,
}

impl ConsoleReceiptRequest {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_opaque_identifier(&self.command_id, "invalid_console_request")
    }

    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: i64,
    ) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        let req_val = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new(
            "console.receipt.request",
            request_id,
            Some(deadline_ms),
            json!({ "request": req_val }),
        )
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "console.receipt.request" {
            return Err(ProtocolError::new(
                "unexpected_message_type",
                &msg.message_type,
            ));
        }
        let inner = extract_single_field(&msg.payload, "request")?;
        let parsed: Self = serde_json::from_value(inner.clone())
            .map_err(|err| ProtocolError::new("invalid_console_request", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}

/// Inner `receipt` object of `console.command.response` / `console.receipt.response`,
/// matching `DB/console_command_receipts.py::ConsoleCommandReceipt.public()` plus
/// `payload_fingerprint`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleReceipt {
    pub command_id: String,
    pub server_epoch: String,
    pub console_id: String,
    pub action: String,
    pub state: String,
    pub native_id: Option<String>,
    pub reason: Option<String>,
    pub issued_ns: u64,
    pub expires_ns: u64,
    pub updated_at: String,
    pub target: Value,
    pub payload_fingerprint: String,
}

impl ConsoleReceipt {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_opaque_identifier(&self.command_id, "invalid_payload_field")?;
        validate_host_identity_component(&self.server_epoch)?;
        validate_host_identity_component(&self.console_id)?;
        validate_identifier(&self.action, "invalid_payload_field")?;
        if !VALID_RECEIPT_STATES.contains(&self.state.as_str()) {
            return Err(ProtocolError::new("invalid_payload_field", &self.state));
        }
        if self.issued_ns >= self.expires_ns {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "receipt issued_ns must be less than expires_ns",
            ));
        }
        if !self.target.is_object() {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "receipt target must be a JSON object",
            ));
        }
        validate_sha256_hex(&self.payload_fingerprint, "invalid_payload_field")?;
        Ok(())
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Option<Self>, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "console.command.response"
            && msg.message_type != "console.receipt.response"
        {
            return Err(ProtocolError::new(
                "unexpected_message_type",
                &msg.message_type,
            ));
        }
        let inner = extract_single_field(&msg.payload, "receipt")?;
        if inner.is_null() {
            if msg.message_type == "console.receipt.response" {
                return Ok(None);
            }
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "command response receipt cannot be null",
            ));
        }
        let parsed: Self = serde_json::from_value(inner.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        parsed.validate()?;
        Ok(Some(parsed))
    }
}

/// Validate a raw `console.*` JSON payload against the 64 KiB budget explicitly.
pub fn validate_console_payload_budget(payload: &Value) -> Result<(), ProtocolError> {
    validate_console_json_budget(payload)
}

fn reject_null_fields(
    value: &Value,
    fields: &[&str],
    err_code: &'static str,
) -> Result<(), ProtocolError> {
    let Some(obj) = value.as_object() else {
        return Err(ProtocolError::new(err_code, "expected JSON object"));
    };
    for &field in fields {
        if let Some(val) = obj.get(field) {
            if val.is_null() {
                return Err(ProtocolError::new(
                    err_code,
                    format!("field '{field}' must not be null"),
                ));
            }
        }
    }
    Ok(())
}

fn extract_single_field<'a>(payload: &'a Value, key: &str) -> Result<&'a Value, ProtocolError> {
    let obj = payload
        .as_object()
        .ok_or_else(|| ProtocolError::new("invalid_payload", "expected JSON object"))?;
    for existing in obj.keys() {
        if existing != key {
            return Err(ProtocolError::new("unknown_payload_field", existing));
        }
    }
    obj.get(key)
        .ok_or_else(|| ProtocolError::new("missing_payload_field", key))
}
