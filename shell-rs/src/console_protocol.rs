//! Typed ADR-244 + ADR-385 Q6 Console wire protocol models for `tldw-shell`.
//!
//! Uses the single `Canvas/control_protocol.py` (v3) framing from [`crate::protocol`].
//! Every positive and negative wire shape is cross-verified against the shared
//! JSON fixtures under `Tests/fixtures/protocol/console/`.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::protocol::{
    validate_host_identity_component, validate_identifier, ControlMessage, ProtocolError,
};

/// Upper bound on `max_chars` in `console.reply_tail.request`, matching
/// `ConsoleRemoteProjection.read_reply_tail` (`1..=8192`).
pub const MAX_REPLY_TAIL_CHARS: u32 = 8192;

/// Upper bound on `limit` in `console.snapshot.request`, matching
/// `ConsoleRemoteProjection.snapshot` (`1..=100`).
pub const MAX_SNAPSHOT_LIMIT: u32 = 100;

/// Valid message roles projected by Console snapshots and reply tails.
pub const VALID_CONSOLE_ROLES: &[&str] = &["user", "assistant", "tool"];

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
        let parsed: Self = serde_json::from_value(inner.clone())
            .map_err(|err| ProtocolError::new("invalid_console_request", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}

/// Per-chat revision fence carried on each chat row in a Console snapshot.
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleChatSummary {
    pub server_epoch: String,
    pub console_id: String,
    pub session_id: String,
    pub incarnation_id: String,
    pub conversation_id: Option<String>,
    pub title: String,
    pub scope_type: String,
    pub workspace_id: Option<String>,
    pub workspace_name: Option<String>,
    pub status: String,
    pub live: bool,
    pub last_modified: String,
    pub pending_decision_count: u64,
    pub run_id: Option<String>,
    pub turn_id: Option<String>,
    pub expected_revisions: ConsoleExpectedRevisions,
}

/// One projected message slice in `console.snapshot.response`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleMessageRow {
    pub server_epoch: String,
    pub console_id: String,
    pub session_id: String,
    pub incarnation_id: String,
    pub message_id: String,
    pub role: String,
    pub status: String,
    pub content: String,
    pub offset: u64,
    pub complete: bool,
}

/// Latest message summary carried on targeted `console.snapshot.response` pages.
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

/// Inner `snapshot` object of `console.snapshot.response`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
        validate_host_identity_component(&parsed.server_epoch)?;
        validate_host_identity_component(&parsed.console_id)?;
        Ok(parsed)
    }
}

/// Inner `request` object of `console.reply_tail.request` (ADR-385 Q6).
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
        validate_identifier(&self.message_id, "invalid_console_request")?;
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
        let parsed: Self = serde_json::from_value(inner.clone())
            .map_err(|err| ProtocolError::new("invalid_console_request", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}

/// Inner `tail` object of `console.reply_tail.response` (ADR-385 Q6).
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
        validate_identifier(&self.message_id, "invalid_payload_field")?;
        if !VALID_CONSOLE_ROLES.contains(&self.role.as_str()) {
            return Err(ProtocolError::new("invalid_payload_field", &self.role));
        }
        validate_sha256_hex(&self.prefix_sha256, "invalid_payload_field")?;
        if self.offset > self.total_chars {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "offset exceeds total_chars",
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
        let parsed: Self = serde_json::from_value(msg.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        Ok(parsed)
    }
}

/// Inner `request` object of `console.events.request`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleEventsRequest {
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
    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "console.events.request" {
            return Err(ProtocolError::new(
                "unexpected_message_type",
                &msg.message_type,
            ));
        }
        let inner = extract_single_field(&msg.payload, "request")?;
        serde_json::from_value(inner.clone())
            .map_err(|err| ProtocolError::new("invalid_console_request", err.to_string()))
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
    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "console.ticket.request" {
            return Err(ProtocolError::new(
                "unexpected_message_type",
                &msg.message_type,
            ));
        }
        let inner = extract_single_field(&msg.payload, "request")?;
        serde_json::from_value(inner.clone())
            .map_err(|err| ProtocolError::new("invalid_console_request", err.to_string()))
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
    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "console.command.request" {
            return Err(ProtocolError::new(
                "unexpected_message_type",
                &msg.message_type,
            ));
        }
        let inner = extract_single_field(&msg.payload, "request")?;
        serde_json::from_value(inner.clone())
            .map_err(|err| ProtocolError::new("invalid_console_request", err.to_string()))
    }
}

/// Inner `request` object of `console.receipt.request`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConsoleReceiptRequest {
    pub command_id: String,
}

impl ConsoleReceiptRequest {
    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "console.receipt.request" {
            return Err(ProtocolError::new(
                "unexpected_message_type",
                &msg.message_type,
            ));
        }
        let inner = extract_single_field(&msg.payload, "request")?;
        serde_json::from_value(inner.clone())
            .map_err(|err| ProtocolError::new("invalid_console_request", err.to_string()))
    }
}

/// Inner `receipt` object of `console.command.response` / `console.receipt.response`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConsoleReceipt {
    pub command_id: String,
    pub action: String,
    pub status: String,
    pub target: Value,
    pub payload_fingerprint: String,
}

impl ConsoleReceipt {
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
        validate_sha256_hex(&parsed.payload_fingerprint, "invalid_payload_field")?;
        Ok(Some(parsed))
    }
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
