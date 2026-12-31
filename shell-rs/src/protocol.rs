//! Typed `Canvas/control_protocol.py` framing and Logs destination models (ADR-385 Rule 4).
//!
//! Single framing: 4-byte big-endian unsigned length prefix (`>I`) followed by
//! a canonical UTF-8 JSON `ControlMessage` envelope. No second framing or wire
//! version is introduced.

use std::collections::BTreeMap;
use std::fmt;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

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

/// Maximum JSON string byte length matching `Canvas/control_protocol.py::MAX_CONTROL_VALUE_BYTES`.
pub const MAX_CONTROL_VALUE_BYTES: usize = 13_981_016;

/// Maximum JSON nesting depth matching `Canvas/control_protocol.py::_validate_json`.
pub const MAX_JSON_DEPTH: usize = 16;

/// Maximum JSON array/object length matching `Canvas/control_protocol.py::_validate_json`.
pub const MAX_JSON_COLLECTION_LEN: usize = 5_000;

/// Maximum JSON object key length matching `Canvas/control_protocol.py::_validate_json`.
pub const MAX_JSON_KEY_CHARS: usize = 100;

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

/// Control message types supported by the Logs shell channel (including valid
/// host child event types so hidden-host relay/console events never tear down the channel).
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
    "home.snapshot.request",
    "home.snapshot.response",
    "home.command.request",
    "home.command.response",
    "home.changed",
    "acp.snapshot.request",
    "acp.snapshot.response",
    "acp.command.request",
    "acp.command.response",
    "acp.changed",
    "plugins.snapshot.request",
    "plugins.snapshot.response",
    "plugins.command.request",
    "plugins.command.response",
    "plugins.changed",
    "kanban.snapshot.request",
    "kanban.snapshot.response",
    "kanban.command.request",
    "kanban.command.response",
    "kanban.changed",
    "schedules.snapshot.request",
    "schedules.snapshot.response",
    "schedules.command.request",
    "schedules.command.response",
    "schedules.changed",
    "workflows.snapshot.request",
    "workflows.snapshot.response",
    "workflows.command.request",
    "workflows.command.response",
    "workflows.changed",
    "calendar.snapshot.request",
    "calendar.snapshot.response",
    "calendar.command.request",
    "calendar.command.response",
    "calendar.changed",
    "watchlists.snapshot.request",
    "watchlists.snapshot.response",
    "watchlists.command.request",
    "watchlists.command.response",
    "watchlists.changed",
    "writing.snapshot.request",
    "writing.snapshot.response",
    "writing.command.request",
    "writing.command.response",
    "writing.changed",
    "console.snapshot.request",
    "console.snapshot.response",
    "console.reply_tail.request",
    "console.reply_tail.response",
    "console.events.request",
    "console.events.response",
    "console.ticket.request",
    "console.ticket.response",
    "console.command.request",
    "console.command.response",
    "console.receipt.request",
    "console.receipt.response",
    "canvas.events",
    "console.changed",
    "relay.approval.raised",
    "relay.approval.cleared",
    "relay.run.status",
    "shell.handoff.request",
    "shell.handoff.response",
    "shell.handoff.returned",
];

/// Validate a `HostIdentity` component (`1..=256` bytes in `[A-Za-z0-9_:.-]`,
/// neither `"."` nor `".."`), matching Python `ConsoleHostIdentity`.
pub fn validate_host_identity_component(value: &str) -> Result<(), ProtocolError> {
    if value.is_empty() || value.len() > 256 || value == "." || value == ".." {
        return Err(ProtocolError::new(
            "invalid_host_identity",
            "host_identity component must be 1..=256 valid characters and not '.' or '..'",
        ));
    }
    if !value
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b':' | b'.' | b'-'))
    {
        return Err(ProtocolError::new(
            "invalid_host_identity",
            "host_identity component contains invalid characters",
        ));
    }
    Ok(())
}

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

/// Maximum byte length for opaque identifiers matching `Utils/text.py::validate_opaque_identifier`.
pub const MAX_OPAQUE_IDENTIFIER_BYTES: usize = 256;

/// Validate an opaque identifier (`1..=256` UTF-8 bytes),
/// matching `tldw_chatbook.Utils.text.validate_opaque_identifier`.
pub fn validate_opaque_identifier(
    value: &str,
    err_code: &'static str,
) -> Result<(), ProtocolError> {
    if value.is_empty() || value.len() > MAX_OPAQUE_IDENTIFIER_BYTES {
        return Err(ProtocolError::new(
            err_code,
            format!("opaque identifier must be 1..={MAX_OPAQUE_IDENTIFIER_BYTES} UTF-8 bytes"),
        ));
    }
    Ok(())
}

/// Maximum JSON serialization budget for `console.*` payloads matching
/// `Canvas/control_protocol.py::_console_json_budget` (64 KiB).
pub const MAX_CONSOLE_JSON_BUDGET: isize = 64 * 1024;

fn console_json_budget_step(value: &Value, mut remaining: isize) -> Result<isize, ProtocolError> {
    match value {
        Value::String(s) => {
            remaining -= 2;
            for ch in s.chars() {
                let ord = ch as u32;
                remaining -= if !(32..=127).contains(&ord) {
                    6
                } else if ch == '"' || ch == '\\' {
                    2
                } else {
                    1
                };
                if remaining < 0 {
                    break;
                }
            }
        }
        Value::Object(map) => {
            remaining -= 2;
            if remaining < 0 {
                return Err(ProtocolError::new(
                    "console_payload_too_large",
                    "console payload exceeds 64 KiB JSON budget",
                ));
            }
            for (k, v) in map {
                remaining = console_json_budget_step(&Value::String(k.clone()), remaining)?;
                remaining -= 2;
                if remaining < 0 {
                    return Err(ProtocolError::new(
                        "console_payload_too_large",
                        "console payload exceeds 64 KiB JSON budget",
                    ));
                }
                remaining = console_json_budget_step(v, remaining)?;
            }
        }
        Value::Array(items) => {
            remaining -= 2;
            if remaining < 0 {
                return Err(ProtocolError::new(
                    "console_payload_too_large",
                    "console payload exceeds 64 KiB JSON budget",
                ));
            }
            for item in items {
                remaining = console_json_budget_step(item, remaining - 1)?;
            }
        }
        Value::Null => {
            // Python len(str(None)) + 1 == 5
            remaining -= 5;
        }
        Value::Bool(b) => {
            // Python len(str(True)) + 1 == 5, len(str(False)) + 1 == 6
            remaining -= if *b { 5 } else { 6 };
        }
        Value::Number(num) => {
            remaining -= num.to_string().len() as isize + 1;
        }
    }
    if remaining < 0 {
        return Err(ProtocolError::new(
            "console_payload_too_large",
            "console payload exceeds 64 KiB JSON budget",
        ));
    }
    Ok(remaining)
}

/// Enforce the exact 64 KiB `console.*` JSON budget from
/// `Canvas/control_protocol.py::_console_json_budget`.
pub fn validate_console_json_budget(value: &Value) -> Result<(), ProtocolError> {
    console_json_budget_step(value, MAX_CONSOLE_JSON_BUDGET).map(|_| ())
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
        validate_json_value(&self.payload, 0)?;
        if self.message_type.starts_with("console.") {
            validate_console_json_budget(&self.payload)?;
        }
        Ok(())
    }
}

/// Recursively enforce `Canvas/control_protocol.py::_validate_json` bounds:
/// depth <= 16, arrays/objects <= 5,000 items, keys <= 100 chars, strings <=
/// `MAX_CONTROL_VALUE_BYTES`, and no floating-point numbers.
pub fn validate_json_value(value: &Value, depth: usize) -> Result<(), ProtocolError> {
    if depth > MAX_JSON_DEPTH {
        return Err(ProtocolError::new(
            "payload_too_deep",
            format!("JSON nesting depth exceeded {MAX_JSON_DEPTH}"),
        ));
    }
    match value {
        Value::Null | Value::Bool(_) => Ok(()),
        Value::Number(num) => {
            if num.is_f64() && num.as_i64().is_none() && num.as_u64().is_none() {
                return Err(ProtocolError::new(
                    "invalid_payload_value",
                    "floating-point values are not permitted in control payloads",
                ));
            }
            Ok(())
        }
        Value::String(s) => {
            if s.len() > MAX_CONTROL_VALUE_BYTES {
                return Err(ProtocolError::new(
                    "payload_value_too_large",
                    "string exceeds MAX_CONTROL_VALUE_BYTES",
                ));
            }
            Ok(())
        }
        Value::Array(items) => {
            if items.len() > MAX_JSON_COLLECTION_LEN {
                return Err(ProtocolError::new(
                    "payload_collection_too_large",
                    "array exceeds MAX_JSON_COLLECTION_LEN",
                ));
            }
            for item in items {
                validate_json_value(item, depth + 1)?;
            }
            Ok(())
        }
        Value::Object(map) => {
            if map.len() > MAX_JSON_COLLECTION_LEN {
                return Err(ProtocolError::new(
                    "payload_collection_too_large",
                    "object exceeds MAX_JSON_COLLECTION_LEN",
                ));
            }
            for (k, v) in map {
                if k.chars().count() > MAX_JSON_KEY_CHARS {
                    return Err(ProtocolError::new(
                        "invalid_payload_key",
                        "object key exceeds MAX_JSON_KEY_CHARS",
                    ));
                }
                validate_json_value(v, depth + 1)?;
            }
            Ok(())
        }
    }
}

pub(crate) fn validate_payload_keys<'a>(
    payload: &'a Value,
    required: &[&str],
    optional: &[&str],
) -> Result<&'a Map<String, Value>, ProtocolError> {
    let obj = payload
        .as_object()
        .ok_or_else(|| ProtocolError::new("invalid_payload", "expected JSON object"))?;
    for key in obj.keys() {
        if !required.contains(&key.as_str()) && !optional.contains(&key.as_str()) {
            return Err(ProtocolError::new("unknown_payload_field", key));
        }
    }
    for &req in required {
        if !obj.contains_key(req) {
            return Err(ProtocolError::new("missing_payload_field", req));
        }
    }
    for &opt in optional {
        if let Some(val) = obj.get(opt) {
            if val.is_null() {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    format!("optional field '{opt}' must not be null"),
                ));
            }
        }
    }
    Ok(obj)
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

/// Decode a JSON frame body (without the 4-byte length prefix) into a `ControlMessage`,
/// preserving exact Python `Canvas/control_protocol.py` wire error codes.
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
    let raw: Value = serde_json::from_slice(body)
        .map_err(|err| ProtocolError::new("invalid_json", err.to_string()))?;
    let obj = raw
        .as_object()
        .ok_or_else(|| ProtocolError::new("invalid_envelope", "envelope must be a JSON object"))?;
    const ENVELOPE_FIELDS: &[&str] = &["version", "type", "request_id", "deadline_ms", "payload"];
    for key in obj.keys() {
        if !ENVELOPE_FIELDS.contains(&key.as_str()) {
            return Err(ProtocolError::new("unknown_field", key));
        }
    }
    for &field in ENVELOPE_FIELDS {
        if !obj.contains_key(field) {
            return Err(ProtocolError::new("missing_field", field));
        }
    }
    let version_u64 = obj["version"]
        .as_u64()
        .ok_or_else(|| ProtocolError::new("unsupported_version", "version must be an integer"))?;
    let version = u32::try_from(version_u64)
        .map_err(|_| ProtocolError::new("unsupported_version", "version overflow"))?;
    let message_type = obj["type"]
        .as_str()
        .ok_or_else(|| ProtocolError::new("unsupported_type", "type must be a string"))?
        .to_string();
    let request_id = obj["request_id"]
        .as_str()
        .ok_or_else(|| ProtocolError::new("invalid_request_id", "request_id must be a string"))?
        .to_string();
    let deadline_ms = match &obj["deadline_ms"] {
        Value::Null => None,
        Value::Number(num) => {
            let val = num.as_i64().ok_or_else(|| {
                ProtocolError::new("invalid_deadline", "deadline_ms must be an integer")
            })?;
            Some(val)
        }
        _ => {
            return Err(ProtocolError::new(
                "invalid_deadline",
                "deadline_ms must be null or integer",
            ))
        }
    };
    let msg = ControlMessage {
        version,
        message_type,
        request_id,
        deadline_ms,
        payload: obj["payload"].clone(),
    };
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

/// Read one length-prefixed `ControlMessage` frame from a `TcpStream` bounded by
/// an absolute wall-clock `deadline` and tighter `max_bytes` ceiling (e.g. pre-auth).
///
/// Updates `SO_RCVTIMEO` before each `read()` syscall so a Slowloris peer dripping
/// 1 byte at a time cannot extend past `deadline`.
pub fn read_control_frame_with_deadline(
    stream: &mut TcpStream,
    max_bytes: usize,
    deadline: Instant,
) -> Result<ControlMessage, ProtocolError> {
    let cap = max_bytes.min(MAX_CONTROL_FRAME_BYTES);
    let mut header = [0u8; 4];
    read_exact_with_deadline(stream, &mut header, deadline)?;
    let declared = u32::from_be_bytes(header) as usize;
    if declared > cap {
        return Err(ProtocolError::new(
            "frame_too_large",
            format!("declared frame length {declared} exceeds {cap}"),
        ));
    }
    let mut body = vec![0u8; declared];
    read_exact_with_deadline(stream, &mut body, deadline)?;
    decode_control_frame_body(&body)
}

fn read_exact_with_deadline(
    stream: &mut TcpStream,
    mut buf: &mut [u8],
    deadline: Instant,
) -> Result<(), ProtocolError> {
    while !buf.is_empty() {
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return Err(ProtocolError::new(
                "authentication_timeout",
                "handshake deadline exceeded",
            ));
        };
        if remaining.is_zero() {
            return Err(ProtocolError::new(
                "authentication_timeout",
                "handshake deadline exceeded",
            ));
        }
        stream
            .set_read_timeout(Some(remaining.max(Duration::from_millis(1))))
            .map_err(|err| ProtocolError::new("transport_io_error", err.to_string()))?;
        match stream.read(buf) {
            Ok(0) => {
                return Err(ProtocolError::new(
                    "transport_eof",
                    "peer closed stream before frame completed",
                ))
            }
            Ok(n) => buf = &mut buf[n..],
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                return Err(ProtocolError::new(
                    "authentication_timeout",
                    err.to_string(),
                ));
            }
            Err(err) => return Err(ProtocolError::new("transport_eof", err.to_string())),
        }
    }
    Ok(())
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

impl HostIdentity {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_host_identity_component(&self.server_epoch)?;
        validate_host_identity_component(&self.console_id)?;
        Ok(())
    }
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

impl ControlErrorPayload {
    pub fn from_value(payload: &Value) -> Result<Self, ProtocolError> {
        validate_payload_keys(payload, &["code"], &[])?;
        let parsed: Self = serde_json::from_value(payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        validate_identifier(&parsed.code, "invalid_payload_field")?;
        Ok(parsed)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HealthResponsePayload {
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handoff_supported: Option<bool>,
}

impl HealthResponsePayload {
    pub fn from_control_message(message: &ControlMessage) -> Result<Self, ProtocolError> {
        if message.message_type != "health.response" {
            return Err(ProtocolError::new(
                "out_of_order_reply",
                format!("expected health.response, got {}", message.message_type),
            ));
        }
        validate_payload_keys(&message.payload, &["status"], &["handoff_supported"])?;
        if message
            .payload
            .get("handoff_supported")
            .is_some_and(Value::is_null)
        {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "handoff_supported must be a boolean, not null",
            ));
        }
        let parsed: Self = serde_json::from_value(message.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        if parsed.status != "ok" {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                format!("unexpected health status '{}'", parsed.status),
            ));
        }
        Ok(parsed)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShutdownResponsePayload {
    pub status: String,
}

// ---------------------------------------------------------------------------
// Typed Shell Terminal Handoff payloads (ADR-385 Rules 3 & 4)
// ---------------------------------------------------------------------------

pub const MAX_HANDOFF_ID_CHARS: usize = 64;
pub const MAX_HANDOFF_DESTINATION_CHARS: usize = 64;
pub const MAX_HANDOFF_LATE_KEYS: usize = 64;
pub const MAX_HANDOFF_LATE_KEY_CHARS: usize = 32;
pub const MAX_HANDOFF_REASON_CHARS: usize = 128;

pub fn validate_handoff_id(value: &str) -> Result<(), ProtocolError> {
    if value.is_empty() || value.len() > MAX_HANDOFF_ID_CHARS {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "handoff_id must be 1..=64 printable non-whitespace ASCII characters",
        ));
    }
    if !value.bytes().all(|b| (0x21..=0x7E).contains(&b)) {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "handoff_id contains invalid characters",
        ));
    }
    Ok(())
}

pub fn validate_handoff_reason(value: &str) -> Result<(), ProtocolError> {
    if value.is_empty() || value.len() > MAX_HANDOFF_REASON_CHARS {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "handoff reason must be 1..=128 printable ASCII characters",
        ));
    }
    if !value.bytes().all(|b| (0x20..=0x7E).contains(&b)) {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "handoff reason contains non-printable ASCII",
        ));
    }
    Ok(())
}

pub fn validate_handoff_destination(value: &str) -> Result<(), ProtocolError> {
    if value.is_empty() || value.len() > MAX_HANDOFF_DESTINATION_CHARS {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "handoff destination must be 1..=64 ASCII characters",
        ));
    }
    if !value
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'-'))
    {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            format!("invalid handoff destination '{value}'"),
        ));
    }
    Ok(())
}

pub fn validate_handoff_late_keys(keys: &[String]) -> Result<(), ProtocolError> {
    if keys.len() > MAX_HANDOFF_LATE_KEYS {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "late_keys exceeds maximum count (64)",
        ));
    }
    for key in keys {
        if key.is_empty() || key.len() > MAX_HANDOFF_LATE_KEY_CHARS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "late_keys entry must be 1..=32 printable ASCII characters",
            ));
        }
        if !key.bytes().all(|b| (0x20..=0x7E).contains(&b)) {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "late_keys entry contains non-printable ASCII",
            ));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShellHandoffRequest {
    pub handoff_id: String,
    pub destination: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub late_keys: Option<Vec<String>>,
}

impl ShellHandoffRequest {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_handoff_id(&self.handoff_id)?;
        validate_handoff_destination(&self.destination)?;
        if let Some(keys) = &self.late_keys {
            validate_handoff_late_keys(keys)?;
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
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new("shell.handoff.request", request_id, deadline_ms, payload)
    }

    pub fn from_control_message(message: &ControlMessage) -> Result<Self, ProtocolError> {
        if message.message_type != "shell.handoff.request" {
            return Err(ProtocolError::new(
                "unsupported_type",
                &message.message_type,
            ));
        }
        validate_payload_keys(
            &message.payload,
            &["handoff_id", "destination"],
            &["late_keys"],
        )?;
        if message.payload.get("late_keys").is_some_and(Value::is_null) {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "late_keys must be an array, not null",
            ));
        }
        let parsed: Self = serde_json::from_value(message.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShellHandoffResponse {
    pub handoff_id: String,
    pub accepted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destination: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl ShellHandoffResponse {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_handoff_id(&self.handoff_id)?;
        if self.accepted && self.destination.is_none() {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "accepted handoff response requires destination",
            ));
        }
        if !self.accepted && self.destination.is_some() {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "refused handoff response must not carry destination",
            ));
        }
        if let Some(dest) = &self.destination {
            validate_handoff_destination(dest)?;
        }
        if let Some(reason) = &self.reason {
            validate_handoff_reason(reason)?;
        }
        Ok(())
    }

    pub fn from_control_message(message: &ControlMessage) -> Result<Self, ProtocolError> {
        if message.message_type != "shell.handoff.response" {
            return Err(ProtocolError::new(
                "unsupported_type",
                &message.message_type,
            ));
        }
        validate_payload_keys(
            &message.payload,
            &["handoff_id", "accepted"],
            &["destination", "reason"],
        )?;
        for opt in ["destination", "reason"] {
            if message.payload.get(opt).is_some_and(Value::is_null) {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    format!("{opt} must be a string, not null"),
                ));
            }
        }
        let parsed: Self = serde_json::from_value(message.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShellHandoffReturnedEvent {
    pub handoff_id: String,
    pub return_destination: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub late_keys: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl ShellHandoffReturnedEvent {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_handoff_id(&self.handoff_id)?;
        if let Some(dest) = &self.return_destination {
            validate_handoff_destination(dest)?;
        }
        if let Some(keys) = &self.late_keys {
            validate_handoff_late_keys(keys)?;
        }
        if let Some(reason) = &self.reason {
            validate_handoff_reason(reason)?;
        }
        Ok(())
    }

    pub fn from_control_message(message: &ControlMessage) -> Result<Self, ProtocolError> {
        if message.message_type != "shell.handoff.returned" {
            return Err(ProtocolError::new(
                "unsupported_type",
                &message.message_type,
            ));
        }
        validate_payload_keys(
            &message.payload,
            &["handoff_id", "return_destination"],
            &["late_keys", "reason"],
        )?;
        for opt in ["late_keys", "reason"] {
            if message.payload.get(opt).is_some_and(Value::is_null) {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    format!("{opt} must not be null"),
                ));
            }
        }
        let parsed: Self = serde_json::from_value(message.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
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
        validate_payload_keys(&message.payload, &[], &["reseed"])?;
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
        const REQUIRED: &[&str] = &[
            "schema_version",
            "revision",
            "seeded_through",
            "is_empty",
            "rendered",
            "rendered_count",
            "visible_total",
            "total_buffered",
            "max_records",
            "level_chip",
            "filter_text",
            "chip_counts",
            "paused",
            "pending_while_paused",
            "status_line",
            "error_count",
            "header_status",
            "header_label",
            "error_row_indices",
        ];
        validate_payload_keys(&message.payload, REQUIRED, &[])?;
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
        validate_payload_keys(
            payload,
            &["action"],
            &["level_chip", "filter_text", "paused", "persist"],
        )?;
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
        validate_payload_keys(
            &message.payload,
            &["action", "accepted", "revision"],
            &["snapshot", "copy", "persisted", "reason"],
        )?;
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
        validate_payload_keys(
            &message.payload,
            &[
                "revision",
                "total_buffered",
                "error_count",
                "paused",
                "pending_while_paused",
            ],
            &[],
        )?;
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
