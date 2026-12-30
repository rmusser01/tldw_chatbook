//! Typed protocol models for the ACP destination (ADR-385 Rule 5 Step 2).
//!
//! Mirrors `tldw_chatbook/ACP_Interop/protocol.py` over the single v3
//! `ControlMessage` framing in `crate::protocol`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::protocol::{validate_payload_keys, ControlMessage, ProtocolError};

/// ACP payload schema version matching `tldw_chatbook.ACP_Interop.protocol.ACP_PROTOCOL_SCHEMA_VERSION`.
pub const ACP_PROTOCOL_SCHEMA_VERSION: u32 = 1;

/// Maximum ACP wire identifier length in Unicode scalar values matching `MAX_ACP_ID_CHARS`.
pub const MAX_ACP_ID_CHARS: usize = 128;

/// Maximum ACP follow target record id length matching `MAX_ACP_TARGET_ID_CHARS`
/// (holds `local:acp_session:<128-char session_id>` without hashing).
pub const MAX_ACP_TARGET_ID_CHARS: usize = 200;

/// Maximum ACP launch/restart session title length in Unicode scalar values matching `MAX_ACP_TITLE_CHARS`.
pub const MAX_ACP_TITLE_CHARS: usize = 128;

/// Maximum ACP refusal reason length in Unicode scalar values matching `MAX_ACP_REASON_CHARS`.
pub const MAX_ACP_REASON_CHARS: usize = 128;

/// Per-string UTF-8 byte ceiling matching `MAX_ACP_TEXT_BYTES`.
pub const MAX_ACP_TEXT_BYTES: usize = 4096;

/// Valid ACP process status values matching `VALID_ACP_PROCESS_STATUSES`.
pub const VALID_ACP_PROCESS_STATUSES: &[&str] = &[
    "not_configured",
    "configured",
    "starting",
    "running",
    "failed",
    "stopped",
    "unknown",
];

/// Valid ACP command action names matching `VALID_ACP_ACTIONS`.
pub const VALID_ACP_ACTIONS: &[&str] =
    &["launch", "restart", "stop", "follow_in_console", "refresh"];

/// Valid ACP command response severities matching `VALID_ACP_SEVERITIES`.
pub const VALID_ACP_SEVERITIES: &[&str] = &["information", "warning", "error"];

fn has_control_chars(value: &str) -> bool {
    value.chars().any(|ch| {
        let code = ch as u32;
        code < 0x20 || code == 0x7F || (0x80..=0x9F).contains(&code)
    })
}

pub fn validate_acp_identifier_with_max(
    value: &str,
    allow_empty: bool,
    max_chars: usize,
    err_code: &'static str,
) -> Result<(), ProtocolError> {
    let char_len = value.chars().count();
    if char_len == 0 {
        if allow_empty {
            return Ok(());
        }
        return Err(ProtocolError::new(
            err_code,
            format!("identifier must be 1..={max_chars} characters"),
        ));
    }
    if char_len > max_chars {
        return Err(ProtocolError::new(
            err_code,
            format!("identifier exceeds {max_chars} characters"),
        ));
    }
    if has_control_chars(value) {
        return Err(ProtocolError::new(
            err_code,
            "identifier contains control characters",
        ));
    }
    Ok(())
}

pub fn validate_acp_identifier(
    value: &str,
    allow_empty: bool,
    err_code: &'static str,
) -> Result<(), ProtocolError> {
    validate_acp_identifier_with_max(value, allow_empty, MAX_ACP_ID_CHARS, err_code)
}

fn validate_acp_title(value: &str) -> Result<(), ProtocolError> {
    let char_len = value.chars().count();
    let trimmed_len = value.trim().chars().count();
    if trimmed_len == 0
        || trimmed_len > MAX_ACP_TITLE_CHARS
        || char_len > MAX_ACP_TITLE_CHARS
        || has_control_chars(value)
    {
        return Err(ProtocolError::new(
            "invalid_acp_title",
            format!("title must be 1..={MAX_ACP_TITLE_CHARS} control-free non-blank characters"),
        ));
    }
    Ok(())
}

fn validate_acp_reason(value: &str) -> Result<(), ProtocolError> {
    let char_len = value.chars().count();
    if char_len == 0 || char_len > MAX_ACP_REASON_CHARS || has_control_chars(value) {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "reason must be 1..=128 control-free characters",
        ));
    }
    Ok(())
}

fn validate_bounded_text(value: &str) -> Result<(), ProtocolError> {
    if value.len() > MAX_ACP_TEXT_BYTES {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            format!("display string exceeds {MAX_ACP_TEXT_BYTES} UTF-8 bytes"),
        ));
    }
    Ok(())
}

fn validate_process_status(value: &str) -> Result<(), ProtocolError> {
    if !VALID_ACP_PROCESS_STATUSES.contains(&value) {
        return Err(ProtocolError::new("invalid_acp_status", value));
    }
    Ok(())
}

fn check_snapshot_schema_version_value(payload: &Map<String, Value>) -> Result<(), ProtocolError> {
    let raw = payload
        .get("schema_version")
        .ok_or_else(|| ProtocolError::new("missing_payload_field", "schema_version"))?;
    let Some(version) = raw.as_u64() else {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "schema_version must be a non-negative integer",
        ));
    };
    if version != u64::from(ACP_PROTOCOL_SCHEMA_VERSION) {
        return Err(ProtocolError::new(
            "unsupported_acp_schema_version",
            format!("unsupported schema_version {version}"),
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AcpConsoleFollowIntentPayload {
    pub destination: String,
    pub target_id: String,
    pub session_id: String,
    pub runtime_id: String,
    pub runtime_label: String,
    pub title: String,
    pub status: String,
}

impl AcpConsoleFollowIntentPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_acp_identifier(&self.destination, false, "invalid_acp_destination")?;
        if self.destination != "chat" {
            return Err(ProtocolError::new(
                "invalid_acp_destination",
                &self.destination,
            ));
        }
        validate_acp_identifier_with_max(
            &self.target_id,
            false,
            MAX_ACP_TARGET_ID_CHARS,
            "invalid_acp_session_id",
        )?;
        validate_acp_identifier(&self.session_id, false, "invalid_acp_session_id")?;
        validate_acp_identifier(&self.runtime_id, true, "invalid_acp_runtime_id")?;
        validate_bounded_text(&self.runtime_label)?;
        validate_bounded_text(&self.title)?;
        validate_bounded_text(&self.status)?;
        Ok(())
    }

    pub fn from_payload(payload: &Value) -> Result<Self, ProtocolError> {
        validate_payload_keys(
            payload,
            &[
                "destination",
                "target_id",
                "session_id",
                "runtime_id",
                "runtime_label",
                "title",
                "status",
            ],
            &[],
        )?;
        let parsed: Self = serde_json::from_value(payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AcpSnapshotRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refresh: Option<bool>,
}

impl AcpSnapshotRequest {
    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new("acp.snapshot.request", request_id, deadline_ms, payload)
    }

    pub fn from_control_message(message: &ControlMessage) -> Result<Self, ProtocolError> {
        if message.message_type != "acp.snapshot.request" {
            return Err(ProtocolError::new(
                "unsupported_type",
                &message.message_type,
            ));
        }
        validate_payload_keys(&message.payload, &[], &["refresh"])?;
        serde_json::from_value(message.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AcpSnapshotResponse {
    pub schema_version: u32,
    pub revision: u64,
    pub runtime_configured: bool,
    pub has_session_payload: bool,
    pub process_status: String,
    pub display_process_status: String,
    pub title_state: String,
    pub state_summary: String,
    pub runtime_id: String,
    pub runtime_display_name: String,
    pub runtime_version: String,
    pub session_id: String,
    pub session_display_name: String,
    pub session_status: String,
    pub process_id: Option<u32>,
    pub started_at: Option<String>,
    pub command_display: String,
    pub launch_available: bool,
    pub stop_available: bool,
    pub process_recovery: String,
    pub follow_label: String,
    pub follow_disabled_reason: String,
    pub launch_reason: String,
    pub list_row_label: String,
    pub list_row_badges: String,
    pub session_detail_title: String,
    pub runtime_line: String,
    pub session_line: String,
}

impl AcpSnapshotResponse {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.schema_version != ACP_PROTOCOL_SCHEMA_VERSION {
            return Err(ProtocolError::new(
                "unsupported_acp_schema_version",
                format!("unsupported schema_version {}", self.schema_version),
            ));
        }
        validate_process_status(&self.process_status)?;
        validate_bounded_text(&self.display_process_status)?;
        validate_bounded_text(&self.title_state)?;
        validate_bounded_text(&self.state_summary)?;
        validate_acp_identifier(&self.runtime_id, true, "invalid_acp_runtime_id")?;
        validate_bounded_text(&self.runtime_display_name)?;
        validate_bounded_text(&self.runtime_version)?;
        validate_acp_identifier(&self.session_id, true, "invalid_acp_session_id")?;
        validate_bounded_text(&self.session_display_name)?;
        validate_bounded_text(&self.session_status)?;
        if let Some(started_at) = &self.started_at {
            validate_bounded_text(started_at)?;
        }
        validate_bounded_text(&self.command_display)?;
        validate_bounded_text(&self.process_recovery)?;
        validate_bounded_text(&self.follow_label)?;
        validate_bounded_text(&self.follow_disabled_reason)?;
        validate_bounded_text(&self.launch_reason)?;
        validate_bounded_text(&self.list_row_label)?;
        validate_bounded_text(&self.list_row_badges)?;
        validate_bounded_text(&self.session_detail_title)?;
        validate_bounded_text(&self.runtime_line)?;
        validate_bounded_text(&self.session_line)?;
        Ok(())
    }

    pub fn from_payload(payload: &Value) -> Result<Self, ProtocolError> {
        let obj = validate_payload_keys(
            payload,
            &[
                "schema_version",
                "revision",
                "runtime_configured",
                "has_session_payload",
                "process_status",
                "display_process_status",
                "title_state",
                "state_summary",
                "runtime_id",
                "runtime_display_name",
                "runtime_version",
                "session_id",
                "session_display_name",
                "session_status",
                "process_id",
                "started_at",
                "command_display",
                "launch_available",
                "stop_available",
                "process_recovery",
                "follow_label",
                "follow_disabled_reason",
                "launch_reason",
                "list_row_label",
                "list_row_badges",
                "session_detail_title",
                "runtime_line",
                "session_line",
            ],
            &[],
        )?;
        check_snapshot_schema_version_value(obj)?;
        let parsed: Self = serde_json::from_value(payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }

    pub fn from_control_message(message: &ControlMessage) -> Result<Self, ProtocolError> {
        if message.message_type != "acp.snapshot.response" {
            return Err(ProtocolError::new(
                "unsupported_type",
                &message.message_type,
            ));
        }
        Self::from_payload(&message.payload)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AcpCommandRequest {
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
}

impl AcpCommandRequest {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if !VALID_ACP_ACTIONS.contains(&self.action.as_str()) {
            return Err(ProtocolError::new("invalid_acp_action", &self.action));
        }
        match self.action.as_str() {
            "launch" | "restart" => {
                if let Some(title) = &self.title {
                    validate_acp_title(title)?;
                }
            }
            "stop" | "follow_in_console" | "refresh" => {
                if self.title.is_some() {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "action accepts no extra parameters",
                    ));
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        let normalized = Self {
            action: self.action.clone(),
            title: self.title.as_deref().map(|t| t.trim().to_string()),
        };
        let payload = serde_json::to_value(&normalized)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new("acp.command.request", request_id, deadline_ms, payload)
    }

    pub fn from_control_message(message: &ControlMessage) -> Result<Self, ProtocolError> {
        if message.message_type != "acp.command.request" {
            return Err(ProtocolError::new(
                "unsupported_type",
                &message.message_type,
            ));
        }
        validate_payload_keys(&message.payload, &["action"], &["title"])?;
        let mut parsed: Self = serde_json::from_value(message.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        parsed.validate()?;
        if let Some(title) = parsed.title.take() {
            parsed.title = Some(title.trim().to_string());
        }
        Ok(parsed)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AcpCommandResponse {
    pub action: String,
    pub accepted: bool,
    pub revision: u64,
    pub status: String,
    pub message: String,
    pub severity: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<AcpSnapshotResponse>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub follow_intent: Option<AcpConsoleFollowIntentPayload>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl AcpCommandResponse {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if !VALID_ACP_ACTIONS.contains(&self.action.as_str()) {
            return Err(ProtocolError::new("invalid_acp_action", &self.action));
        }
        validate_process_status(&self.status)?;
        validate_bounded_text(&self.message)?;
        if !VALID_ACP_SEVERITIES.contains(&self.severity.as_str()) {
            return Err(ProtocolError::new("invalid_payload_field", &self.severity));
        }
        if let Some(reason) = &self.reason {
            validate_acp_reason(reason)?;
        }
        if let Some(snap) = &self.snapshot {
            snap.validate()?;
            if snap.revision != self.revision {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "snapshot.revision disagrees with response revision",
                ));
            }
        }
        if let Some(intent) = &self.follow_intent {
            if self.action != "follow_in_console" || !self.accepted {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "follow_intent is only allowed on accepted follow_in_console responses",
                ));
            }
            intent.validate()?;
        }
        if self.action == "follow_in_console" && self.accepted && self.follow_intent.is_none() {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "accepted follow_in_console response requires follow_intent",
            ));
        }
        if self.action == "refresh" && self.accepted && self.snapshot.is_none() {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "accepted refresh response requires snapshot",
            ));
        }
        Ok(())
    }

    pub fn from_control_message(message: &ControlMessage) -> Result<Self, ProtocolError> {
        if message.message_type != "acp.command.response" {
            return Err(ProtocolError::new(
                "unsupported_type",
                &message.message_type,
            ));
        }
        let obj = validate_payload_keys(
            &message.payload,
            &[
                "action", "accepted", "revision", "status", "message", "severity",
            ],
            &["snapshot", "follow_intent", "reason"],
        )?;
        let action = obj["action"]
            .as_str()
            .ok_or_else(|| ProtocolError::new("invalid_acp_action", "action must be a string"))?;
        if !VALID_ACP_ACTIONS.contains(&action) {
            return Err(ProtocolError::new("invalid_acp_action", action));
        }
        let accepted = obj["accepted"]
            .as_bool()
            .ok_or_else(|| ProtocolError::new("invalid_payload_field", "accepted must be bool"))?;
        if let Some(snap_val) = obj.get("snapshot") {
            let _ = AcpSnapshotResponse::from_payload(snap_val)?;
        }
        if let Some(intent_val) = obj.get("follow_intent") {
            if action != "follow_in_console" || !accepted {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "follow_intent is only allowed on accepted follow_in_console responses",
                ));
            }
            let _ = AcpConsoleFollowIntentPayload::from_payload(intent_val)?;
        }
        let parsed: Self = serde_json::from_value(message.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AcpChangedEvent {
    pub revision: u64,
    pub process_status: String,
    pub runtime_configured: bool,
    pub has_session_payload: bool,
    pub session_id: String,
}

impl AcpChangedEvent {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_process_status(&self.process_status)?;
        validate_acp_identifier(&self.session_id, true, "invalid_acp_session_id")?;
        Ok(())
    }

    pub fn from_control_message(message: &ControlMessage) -> Result<Self, ProtocolError> {
        if message.message_type != "acp.changed" {
            return Err(ProtocolError::new(
                "unsupported_type",
                &message.message_type,
            ));
        }
        validate_payload_keys(
            &message.payload,
            &[
                "revision",
                "process_status",
                "runtime_configured",
                "has_session_payload",
                "session_id",
            ],
            &[],
        )?;
        let parsed: Self = serde_json::from_value(message.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}
