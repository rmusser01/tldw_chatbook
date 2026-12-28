//! Typed `Canvas/control_protocol.py` framing and Logs destination models (ADR-385 Rule 4).
//!
//! Single framing: 4-byte big-endian unsigned length prefix (`>I`) followed by
//! a canonical UTF-8 JSON `ControlMessage` envelope. No second framing or wire
//! version is introduced.

use std::collections::BTreeMap;
use std::fmt;
use std::io::{Read, Write};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Wire envelope version matching `tldw_chatbook.Canvas.control_protocol.CONTROL_PROTOCOL_VERSION`.
pub const CONTROL_PROTOCOL_VERSION: u32 = 3;

/// Logs payload schema version matching `tldw_chatbook.Logs.protocol.LOGS_PROTOCOL_SCHEMA_VERSION`.
pub const LOGS_PROTOCOL_SCHEMA_VERSION: u32 = 1;

/// Maximum filter text length in Unicode scalar values (`.chars().count()`),
/// matching Python `len(filter_text) <= MAX_LOGS_FILTER_TEXT_CHARS`.
pub const MAX_LOGS_FILTER_TEXT_CHARS: usize = 1024;

/// Maximum length-prefixed JSON frame size matching `Canvas/control_protocol.py::MAX_CONTROL_FRAME_BYTES`.
pub const MAX_CONTROL_FRAME_BYTES: usize = 14_308_696;

/// Valid Logs level chip identifiers.
pub const VALID_LEVEL_CHIPS: &[&str] = &["all", "info", "warning", "error"];

/// Valid Logs command action names.
pub const VALID_LOGS_ACTIONS: &[&str] = &[
    "set_level",
    "set_filter",
    "set_paused",
    "toggle_pause",
    "flush_filter",
    "copy_visible",
    "copy_all",
    "report_bug",
];

/// Control message types supported by the Logs shell channel.
pub const KNOWN_MESSAGE_TYPES: &[&str] = &[
    "auth.request",
    "auth.response",
    "control.cancel",
    "control.error",
    "health.request",
    "health.response",
    "shutdown.request",
    "shutdown.response",
    "logs.snapshot.request",
    "logs.snapshot.response",
    "logs.command.request",
    "logs.command.response",
    "logs.changed",
];

/// Validate an opaque wire identifier (`1..=200` visible ASCII `0x21..=0x7E`),
/// matching `Canvas/control_protocol.py::_identifier`.
pub fn validate_identifier(value: &str, err_code: &'static str) -> Result<(), ProtocolError> {
    if value.is_empty() || value.len() > 200 {
        return Err(ProtocolError::new(
            err_code,
            "identifier must be 1..=200 bytes",
        ));
    }
    if !value.bytes().all(|b| (0x21..=0x7E).contains(&b)) {
        return Err(ProtocolError::new(
            err_code,
            "identifier must contain only printable non-whitespace ASCII",
        ));
    }
    Ok(())
}

/// Validate a per-child auth secret (`32..=128` ASCII characters),
/// matching `Canvas/control_protocol.py::_secret_bytes`.
pub fn validate_secret(value: &str) -> Result<(), ProtocolError> {
    if !(32..=128).contains(&value.len()) || !value.is_ascii() {
        return Err(ProtocolError::new(
            "invalid_secret",
            "secret must be 32..=128 ASCII characters",
        ));
    }
    Ok(())
}

/// Validate a runtime snapshot identity (`64` lowercase hex characters),
/// matching `Canvas/control_protocol.py::_snapshot_identity`.
pub fn validate_runtime_snapshot_id(value: &str) -> Result<(), ProtocolError> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(ProtocolError::new(
            "invalid_runtime_snapshot_id",
            "runtime_snapshot_id must be 64 lowercase hex characters",
        ));
    }
    Ok(())
}

/// Bounded protocol error carrying the exact wire error code used by Python.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProtocolError {
    pub code: &'static str,
    pub detail: String,
}

impl ProtocolError {
    pub fn new(code: &'static str, detail: impl Into<String>) -> Self {
        Self {
            code,
            detail: detail.into(),
        }
    }
}

impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.detail.is_empty() {
            write!(f, "{}", self.code)
        } else {
            write!(f, "{}: {}", self.code, self.detail)
        }
    }
}

impl std::error::Error for ProtocolError {}

/// Top-level `Canvas/control_protocol.py` wire envelope.
///
/// Note: `deadline_ms` is always serialized (including `null` when absent),
/// matching `encode_control_frame` in `Canvas/control_protocol.py`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ControlMessage {
    pub version: u32,
    #[serde(rename = "type")]
    pub message_type: String,
    pub request_id: String,
    pub deadline_ms: Option<i64>,
    pub payload: Value,
}

impl ControlMessage {
    pub fn new(
        message_type: impl Into<String>,
        request_id: impl Into<String>,
        deadline_ms: Option<i64>,
        payload: Value,
    ) -> Result<Self, ProtocolError> {
        let msg = Self {
            version: CONTROL_PROTOCOL_VERSION,
            message_type: message_type.into(),
            request_id: request_id.into(),
            deadline_ms,
            payload,
        };
        msg.validate_envelope()?;
        Ok(msg)
    }

    pub fn validate_envelope(&self) -> Result<(), ProtocolError> {
        if self.version != CONTROL_PROTOCOL_VERSION {
            return Err(ProtocolError::new(
                "unsupported_version",
                format!(
                    "expected protocol version {CONTROL_PROTOCOL_VERSION}, got {}",
                    self.version
                ),
            ));
        }
        if !KNOWN_MESSAGE_TYPES.contains(&self.message_type.as_str()) {
            return Err(ProtocolError::new("unsupported_type", &self.message_type));
        }
        validate_identifier(&self.request_id, "invalid_request_id")?;
        if let Some(deadline) = self.deadline_ms {
            if deadline <= 0 {
                return Err(ProtocolError::new(
                    "invalid_deadline",
                    "deadline_ms must be positive when present",
                ));
            }
        }
        if !self.payload.is_object() {
            return Err(ProtocolError::new(
                "invalid_payload",
                "payload must be a JSON object",
            ));
        }
        Ok(())
    }
}

/// Canonicalize a `serde_json::Value` with recursively sorted object keys so
/// compact JSON serialization matches Python `json.dumps(..., sort_keys=True, separators=(',', ':'))`.
pub fn canonicalize_value(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut sorted: BTreeMap<String, Value> = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.clone(), canonicalize_value(v));
            }
            let mut out = Map::new();
            for (k, v) in sorted {
                out.insert(k, v);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_value).collect()),
        other => other.clone(),
    }
}

/// Encode a `ControlMessage` into a 4-byte big-endian length-prefixed JSON frame.
pub fn encode_control_frame(message: &ControlMessage) -> Result<Vec<u8>, ProtocolError> {
    message.validate_envelope()?;
    let raw_val = serde_json::to_value(message)
        .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
    let canonical = canonicalize_value(&raw_val);
    let body = serde_json::to_vec(&canonical)
        .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
    if body.len() > MAX_CONTROL_FRAME_BYTES {
        return Err(ProtocolError::new(
            "frame_too_large",
            format!(
                "frame body {} exceeds {MAX_CONTROL_FRAME_BYTES}",
                body.len()
            ),
        ));
    }
    let len = u32::try_from(body.len())
        .map_err(|_| ProtocolError::new("frame_too_large", "length overflow"))?;
    let mut out = Vec::with_capacity(4 + body.len());
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

/// Decode a JSON frame body (without the 4-byte length prefix) into a `ControlMessage`.
pub fn decode_control_frame_body(body: &[u8]) -> Result<ControlMessage, ProtocolError> {
    if body.len() > MAX_CONTROL_FRAME_BYTES {
        return Err(ProtocolError::new(
            "frame_too_large",
            format!(
                "frame body {} exceeds {MAX_CONTROL_FRAME_BYTES}",
                body.len()
            ),
        ));
    }
    let msg: ControlMessage = serde_json::from_slice(body)
        .map_err(|err| ProtocolError::new("invalid_frame", err.to_string()))?;
    msg.validate_envelope()?;
    Ok(msg)
}

/// Decode a complete length-prefixed frame (`4-byte >I` + JSON body).
pub fn decode_control_frame(frame: &[u8]) -> Result<ControlMessage, ProtocolError> {
    if frame.len() < 4 {
        return Err(ProtocolError::new(
            "invalid_frame",
            "frame shorter than 4-byte length prefix",
        ));
    }
    let declared = u32::from_be_bytes([frame[0], frame[1], frame[2], frame[3]]) as usize;
    if declared > MAX_CONTROL_FRAME_BYTES {
        return Err(ProtocolError::new(
            "frame_too_large",
            format!("declared frame length {declared} exceeds {MAX_CONTROL_FRAME_BYTES}"),
        ));
    }
    if frame.len() - 4 != declared {
        return Err(ProtocolError::new(
            "invalid_frame",
            format!("declared {declared} bytes, got {}", frame.len() - 4),
        ));
    }
    decode_control_frame_body(&frame[4..])
}

/// Write one length-prefixed `ControlMessage` frame to a synchronous writer.
pub fn write_control_frame<W: Write>(
    writer: &mut W,
    message: &ControlMessage,
) -> Result<(), ProtocolError> {
    let encoded = encode_control_frame(message)?;
    writer
        .write_all(&encoded)
        .and_then(|()| writer.flush())
        .map_err(|err| ProtocolError::new("transport_io_error", err.to_string()))
}

/// Read one length-prefixed `ControlMessage` frame from a synchronous reader.
pub fn read_control_frame<R: Read>(reader: &mut R) -> Result<ControlMessage, ProtocolError> {
    let mut header = [0u8; 4];
    reader
        .read_exact(&mut header)
        .map_err(|err| ProtocolError::new("transport_eof", err.to_string()))?;
    let declared = u32::from_be_bytes(header) as usize;
    if declared > MAX_CONTROL_FRAME_BYTES {
        return Err(ProtocolError::new(
            "frame_too_large",
            format!("declared frame length {declared} exceeds {MAX_CONTROL_FRAME_BYTES}"),
        ));
    }
    let mut body = vec![0u8; declared];
    reader
        .read_exact(&mut body)
        .map_err(|err| ProtocolError::new("transport_eof", err.to_string()))?;
    decode_control_frame_body(&body)
}

// ---------------------------------------------------------------------------
// Auth & control.error payloads
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthRequestPayload {
    pub child_id: String,
    pub secret: String,
    pub runtime_snapshot_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostIdentity {
    pub server_epoch: String,
    pub console_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthResponsePayload {
    pub status: String,
    pub host_identity: HostIdentity,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ControlErrorPayload {
    pub code: String,
}

// ---------------------------------------------------------------------------
// Typed Logs payloads (mirroring tldw_chatbook/Logs/protocol.py)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LogsRenderedLine {
    pub level: String,
    pub name: String,
    pub message: String,
    pub display: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LogsCopyView {
    pub ok: bool,
    pub text: String,
    pub count: usize,
    pub notice: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LogsSnapshotRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reseed: Option<bool>,
}

impl LogsSnapshotRequest {
    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new("logs.snapshot.request", request_id, deadline_ms, payload)
    }

    pub fn from_control_message(message: &ControlMessage) -> Result<Self, ProtocolError> {
        if message.message_type != "logs.snapshot.request" {
            return Err(ProtocolError::new(
                "unsupported_type",
                &message.message_type,
            ));
        }
        serde_json::from_value(message.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LogsSnapshotResponse {
    pub schema_version: u32,
    pub revision: u64,
    pub seeded_through: u64,
    pub is_empty: bool,
    pub rendered: Vec<LogsRenderedLine>,
    pub rendered_count: usize,
    pub visible_total: usize,
    pub total_buffered: usize,
    pub max_records: usize,
    pub level_chip: String,
    pub filter_text: String,
    pub chip_counts: BTreeMap<String, usize>,
    pub paused: bool,
    pub pending_while_paused: usize,
    pub status_line: String,
    pub error_count: usize,
    pub header_status: String,
    pub header_label: String,
    pub error_row_indices: Vec<usize>,
}

impl LogsSnapshotResponse {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.schema_version != LOGS_PROTOCOL_SCHEMA_VERSION {
            return Err(ProtocolError::new(
                "unsupported_logs_schema_version",
                format!("unsupported schema_version {}", self.schema_version),
            ));
        }
        if !VALID_LEVEL_CHIPS.contains(&self.level_chip.as_str()) {
            return Err(ProtocolError::new(
                "invalid_logs_level_chip",
                &self.level_chip,
            ));
        }
        if self.filter_text.contains('\0')
            || self.filter_text.chars().count() > MAX_LOGS_FILTER_TEXT_CHARS
        {
            return Err(ProtocolError::new(
                "invalid_logs_filter_text",
                "snapshot filter_text violates length or NUL bound",
            ));
        }
        if self.rendered_count != self.rendered.len() {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "rendered_count does not match rendered.len()",
            ));
        }
        if self.visible_total < self.rendered_count {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "visible_total < rendered_count",
            ));
        }
        if self.is_empty != (self.total_buffered == 0) {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "is_empty disagrees with total_buffered",
            ));
        }
        if self.header_status != "ready" && self.header_status != "error" {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                format!("invalid header_status {:?}", self.header_status),
            ));
        }
        for chip in VALID_LEVEL_CHIPS {
            if !self.chip_counts.contains_key(*chip) {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    format!("missing chip_counts[{chip}]"),
                ));
            }
        }
        if self.chip_counts.len() != VALID_LEVEL_CHIPS.len() {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "unexpected key in chip_counts",
            ));
        }
        if self.chip_counts.get("error").copied() != Some(self.error_count) {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "error_count disagrees with chip_counts['error']",
            ));
        }
        for &idx in &self.error_row_indices {
            if idx >= self.rendered.len() {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "error_row_indices out of bounds",
                ));
            }
        }
        Ok(())
    }

    pub fn from_control_message(message: &ControlMessage) -> Result<Self, ProtocolError> {
        if message.message_type != "logs.snapshot.response" {
            return Err(ProtocolError::new(
                "unsupported_type",
                &message.message_type,
            ));
        }
        let parsed: Self = serde_json::from_value(message.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }

    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new("logs.snapshot.response", request_id, deadline_ms, payload)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LogsCommandRequest {
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level_chip: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter_text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paused: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persist: Option<bool>,
}

impl LogsCommandRequest {
    pub fn set_level(level_chip: impl Into<String>, persist: Option<bool>) -> Self {
        Self {
            action: "set_level".to_string(),
            level_chip: Some(level_chip.into()),
            filter_text: None,
            paused: None,
            persist,
        }
    }

    pub fn set_filter(filter_text: impl Into<String>, persist: Option<bool>) -> Self {
        Self {
            action: "set_filter".to_string(),
            level_chip: None,
            filter_text: Some(filter_text.into()),
            paused: None,
            persist,
        }
    }

    pub fn set_paused(paused: bool) -> Self {
        Self {
            action: "set_paused".to_string(),
            level_chip: None,
            filter_text: None,
            paused: Some(paused),
            persist: None,
        }
    }

    pub fn simple(action: &str) -> Self {
        Self {
            action: action.to_string(),
            level_chip: None,
            filter_text: None,
            paused: None,
            persist: None,
        }
    }

    /// Validate command fields using the exact same rules and error codes as
    /// `tldw_chatbook.Logs.protocol.LogsCommandRequest`.
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if !VALID_LOGS_ACTIONS.contains(&self.action.as_str()) {
            return Err(ProtocolError::new("invalid_logs_action", &self.action));
        }
        match self.action.as_str() {
            "set_level" => {
                match self.level_chip.as_deref() {
                    Some(chip) if VALID_LEVEL_CHIPS.contains(&chip) => {}
                    _ => {
                        return Err(ProtocolError::new(
                            "invalid_logs_level_chip",
                            "set_level requires a valid level_chip",
                        ));
                    }
                }
                if self.filter_text.is_some() || self.paused.is_some() {
                    return Err(ProtocolError::new(
                        "unexpected_command_field",
                        "set_level only permits level_chip and optional persist",
                    ));
                }
            }
            "set_filter" => {
                match self.filter_text.as_deref() {
                    Some(text)
                        if !text.contains('\0')
                            && text.chars().count() <= MAX_LOGS_FILTER_TEXT_CHARS => {}
                    _ => {
                        return Err(ProtocolError::new(
                            "invalid_logs_filter_text",
                            "set_filter requires filter_text without NUL and <= 1024 chars",
                        ));
                    }
                }
                if self.level_chip.is_some() || self.paused.is_some() {
                    return Err(ProtocolError::new(
                        "unexpected_command_field",
                        "set_filter only permits filter_text and optional persist",
                    ));
                }
            }
            "set_paused" => {
                if self.paused.is_none() {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "set_paused requires boolean paused",
                    ));
                }
                if self.level_chip.is_some() || self.filter_text.is_some() || self.persist.is_some()
                {
                    return Err(ProtocolError::new(
                        "unexpected_command_field",
                        "set_paused only permits paused",
                    ));
                }
            }
            _ => {
                if self.level_chip.is_some()
                    || self.filter_text.is_some()
                    || self.paused.is_some()
                    || self.persist.is_some()
                {
                    return Err(ProtocolError::new(
                        "unexpected_command_field",
                        format!("action {} accepts no extra fields", self.action),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Parse and validate a raw JSON payload, preserving exact Python error codes.
    pub fn from_payload(payload: &Value) -> Result<Self, ProtocolError> {
        let obj = payload
            .as_object()
            .ok_or_else(|| ProtocolError::new("invalid_payload", "expected JSON object"))?;
        const ALLOWED: &[&str] = &["action", "level_chip", "filter_text", "paused", "persist"];
        for key in obj.keys() {
            if !ALLOWED.contains(&key.as_str()) {
                return Err(ProtocolError::new("unknown_payload_field", key));
            }
        }
        if !obj.contains_key("action") {
            return Err(ProtocolError::new("missing_payload_field", "action"));
        }
        let parsed: Self = serde_json::from_value(payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }

    pub fn from_control_message(message: &ControlMessage) -> Result<Self, ProtocolError> {
        if message.message_type != "logs.command.request" {
            return Err(ProtocolError::new(
                "unsupported_type",
                &message.message_type,
            ));
        }
        Self::from_payload(&message.payload)
    }

    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new("logs.command.request", request_id, deadline_ms, payload)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LogsCommandResponse {
    pub action: String,
    pub accepted: bool,
    pub revision: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<LogsSnapshotResponse>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub copy: Option<LogsCopyView>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persisted: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl LogsCommandResponse {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if !VALID_LOGS_ACTIONS.contains(&self.action.as_str()) {
            return Err(ProtocolError::new("invalid_logs_action", &self.action));
        }
        if let Some(snap) = &self.snapshot {
            snap.validate()?;
        }
        Ok(())
    }

    pub fn from_control_message(message: &ControlMessage) -> Result<Self, ProtocolError> {
        if message.message_type != "logs.command.response" {
            return Err(ProtocolError::new(
                "unsupported_type",
                &message.message_type,
            ));
        }
        let parsed: Self = serde_json::from_value(message.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }

    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new("logs.command.response", request_id, deadline_ms, payload)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LogsChangedEvent {
    pub revision: u64,
    pub total_buffered: usize,
    pub error_count: usize,
    pub paused: bool,
    pub pending_while_paused: usize,
}

impl LogsChangedEvent {
    pub fn from_control_message(message: &ControlMessage) -> Result<Self, ProtocolError> {
        if message.message_type != "logs.changed" {
            return Err(ProtocolError::new(
                "unsupported_type",
                &message.message_type,
            ));
        }
        serde_json::from_value(message.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))
    }

    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new("logs.changed", request_id, deadline_ms, payload)
    }
}
