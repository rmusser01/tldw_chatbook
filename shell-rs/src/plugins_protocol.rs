//! Typed `plugins.*` destination models over `Canvas/control_protocol.py` v3 framing
//! (ADR-385 Rule 5 Step 2).
//!
//! Strictly mirrors `tldw_chatbook/Plugins/protocol.py` 1:1 (exact required/optional keys,
//! Unicode scalar limits, UTF-8 byte bounds, C0/DEL/C1 control-char checks, and exact
//! `ProtocolError` codes).

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::protocol::{ControlMessage, ProtocolError, CONTROL_PROTOCOL_VERSION};

/// Plugins payload schema version matching Python `PLUGINS_PROTOCOL_SCHEMA_VERSION`.
pub const PLUGINS_PROTOCOL_SCHEMA_VERSION: u32 = 1;

/// Upper bound on Plugins wire identifier lengths in Unicode scalar values.
/// Matches real Python `Installation.installation_id` / `CatalogEntry.identity` ceiling (256).
pub const MAX_PLUGINS_ID_CHARS: usize = 256;

/// Upper bound on Plugins search query length in Unicode scalar values.
pub const MAX_PLUGINS_QUERY_CHARS: usize = 1024;

/// Upper bound on Plugins refusal reason length in Unicode scalar values.
pub const MAX_PLUGINS_REASON_CHARS: usize = 128;

/// Upper bound on 0-based page index.
pub const MAX_PLUGINS_PAGE: u64 = 10_000;

/// Upper bound on rows per snapshot page.
pub const MAX_PLUGINS_ROWS: usize = 100;

/// Upper bound on actions per snapshot.
pub const MAX_PLUGINS_ACTIONS: usize = 16;

/// Per-string UTF-8 byte ceiling for short display strings.
pub const MAX_PLUGINS_TEXT_BYTES: usize = 4096;

/// UTF-8 byte ceiling for `detail_text` and `readme_text` documents.
pub const MAX_PLUGINS_DOCUMENT_BYTES: usize = 65_536;

/// Valid Plugins browse view names.
pub const VALID_PLUGINS_VIEWS: &[&str] = &["installed", "browse", "marketplaces"];

/// Valid Plugins command action names.
pub const VALID_PLUGINS_ACTIONS: &[&str] = &[
    "set_view",
    "set_query",
    "set_page",
    "select_item",
    "refresh_source",
    "read_readme",
    "refresh",
];

/// Valid Plugins command response severities.
pub const VALID_PLUGINS_SEVERITIES: &[&str] = &["information", "warning", "error"];

/// Valid Plugins command response statuses.
pub const VALID_PLUGINS_STATUSES: &[&str] = &["ok", "declined", "error"];

fn has_control_chars(value: &str) -> bool {
    value.chars().any(|ch| {
        let code = ch as u32;
        code < 0x20 || code == 0x7F || (0x80..=0x9F).contains(&code)
    })
}

pub fn validate_plugins_identifier(
    value: &str,
    allow_empty: bool,
    err_code: &'static str,
) -> Result<(), ProtocolError> {
    if value.is_empty() {
        if allow_empty {
            return Ok(());
        }
        return Err(ProtocolError::new(err_code, "identifier must not be empty"));
    }
    if value.chars().count() > MAX_PLUGINS_ID_CHARS {
        return Err(ProtocolError::new(
            err_code,
            format!("identifier exceeds {MAX_PLUGINS_ID_CHARS} characters"),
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

fn validate_plugins_view(value: &str) -> Result<(), ProtocolError> {
    if !VALID_PLUGINS_VIEWS.contains(&value) {
        return Err(ProtocolError::new("invalid_plugins_view", value));
    }
    Ok(())
}

fn validate_plugins_query(value: &str) -> Result<(), ProtocolError> {
    if value.chars().count() > MAX_PLUGINS_QUERY_CHARS || has_control_chars(value) {
        return Err(ProtocolError::new(
            "invalid_plugins_query",
            format!("query must be <= {MAX_PLUGINS_QUERY_CHARS} control-free characters"),
        ));
    }
    Ok(())
}

fn validate_plugins_reason(value: &str) -> Result<(), ProtocolError> {
    let char_len = value.chars().count();
    if char_len == 0 || char_len > MAX_PLUGINS_REASON_CHARS || has_control_chars(value) {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "reason must be 1..=128 control-free characters",
        ));
    }
    Ok(())
}

fn validate_bounded_text(value: &str, max_bytes: usize) -> Result<(), ProtocolError> {
    if value.len() > max_bytes {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            format!("display string exceeds {max_bytes} UTF-8 bytes"),
        ));
    }
    Ok(())
}

fn validate_exact_keys(
    obj: &Map<String, Value>,
    required: &[&str],
    optional: &[&str],
) -> Result<(), ProtocolError> {
    for key in required {
        if !obj.contains_key(*key) {
            return Err(ProtocolError::new("missing_payload_field", *key));
        }
    }
    for (key, value) in obj {
        let is_req = required.contains(&key.as_str());
        let is_opt = optional.contains(&key.as_str());
        if !is_req && !is_opt {
            return Err(ProtocolError::new("unknown_payload_field", key.clone()));
        }
        if is_opt && value.is_null() {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                format!("optional field '{key}' must not be null"),
            ));
        }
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
    if version != u64::from(PLUGINS_PROTOCOL_SCHEMA_VERSION) {
        return Err(ProtocolError::new(
            "unsupported_plugins_schema_version",
            format!("unsupported schema_version {version}"),
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PluginsRowPayload {
    pub item_id: String,
    pub label: String,
    pub source_id: String,
    pub badge: String,
    pub support: String,
    pub effective_active: bool,
    pub trusted: bool,
    pub cached: bool,
    pub stale: bool,
}

impl PluginsRowPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_plugins_identifier(&self.item_id, false, "invalid_plugins_item_id")?;
        validate_bounded_text(&self.label, MAX_PLUGINS_TEXT_BYTES)?;
        validate_plugins_identifier(&self.source_id, true, "invalid_plugins_source_id")?;
        validate_bounded_text(&self.badge, MAX_PLUGINS_TEXT_BYTES)?;
        validate_bounded_text(&self.support, MAX_PLUGINS_TEXT_BYTES)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PluginsActionPayload {
    pub action: String,
    pub label: String,
    pub enabled: bool,
    pub visible: bool,
}

impl PluginsActionPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if !VALID_PLUGINS_ACTIONS.contains(&self.action.as_str()) {
            return Err(ProtocolError::new("invalid_plugins_action", &self.action));
        }
        validate_bounded_text(&self.label, MAX_PLUGINS_TEXT_BYTES)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PluginsSnapshotRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refresh: Option<bool>,
}

impl PluginsSnapshotRequest {
    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new("plugins.snapshot.request", request_id, deadline_ms, payload)
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "plugins.snapshot.request" {
            return Err(ProtocolError::new("unsupported_type", &msg.message_type));
        }
        let obj = msg
            .payload
            .as_object()
            .ok_or_else(|| ProtocolError::new("invalid_payload", "payload must be an object"))?;
        validate_exact_keys(obj, &[], &["refresh"])?;
        serde_json::from_value(msg.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))
    }
}

const SNAPSHOT_REQUIRED_KEYS: &[&str] = &[
    "schema_version",
    "revision",
    "view",
    "query",
    "page",
    "has_previous",
    "has_next",
    "workspace_id",
    "workspace_label",
    "scope_line",
    "status_line",
    "authority_status",
    "stale_cache",
    "plugin_rows",
    "selected_item_id",
    "detail_text",
    "readme_text",
    "plugin_actions",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PluginsSnapshotResponse {
    pub schema_version: u32,
    pub revision: u64,
    pub view: String,
    pub query: String,
    pub page: u64,
    pub has_previous: bool,
    pub has_next: bool,
    pub workspace_id: Option<String>,
    pub workspace_label: String,
    pub scope_line: String,
    pub status_line: String,
    pub authority_status: String,
    pub stale_cache: bool,
    pub plugin_rows: Vec<PluginsRowPayload>,
    pub selected_item_id: Option<String>,
    pub detail_text: String,
    pub readme_text: String,
    pub plugin_actions: Vec<PluginsActionPayload>,
}

impl PluginsSnapshotResponse {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.schema_version != PLUGINS_PROTOCOL_SCHEMA_VERSION {
            return Err(ProtocolError::new(
                "unsupported_plugins_schema_version",
                format!("unsupported schema_version {}", self.schema_version),
            ));
        }
        validate_plugins_view(&self.view)?;
        validate_plugins_query(&self.query)?;
        if self.page > MAX_PLUGINS_PAGE {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "page exceeds MAX_PLUGINS_PAGE",
            ));
        }
        if let Some(ws_id) = &self.workspace_id {
            validate_plugins_identifier(ws_id, false, "invalid_plugins_workspace_id")?;
        }
        validate_bounded_text(&self.workspace_label, MAX_PLUGINS_TEXT_BYTES)?;
        validate_bounded_text(&self.scope_line, MAX_PLUGINS_TEXT_BYTES)?;
        validate_bounded_text(&self.status_line, MAX_PLUGINS_TEXT_BYTES)?;
        validate_bounded_text(&self.authority_status, MAX_PLUGINS_TEXT_BYTES)?;
        if self.plugin_rows.len() > MAX_PLUGINS_ROWS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "plugin_rows exceeds MAX_PLUGINS_ROWS",
            ));
        }
        let mut seen_ids = HashSet::with_capacity(self.plugin_rows.len());
        for row in &self.plugin_rows {
            row.validate()?;
            if !seen_ids.insert(row.item_id.as_str()) {
                return Err(ProtocolError::new(
                    "invalid_plugins_item_id",
                    "duplicate item_id in plugin_rows",
                ));
            }
        }
        if let Some(selected) = &self.selected_item_id {
            validate_plugins_identifier(selected, false, "invalid_plugins_item_id")?;
            if !seen_ids.contains(selected.as_str()) {
                return Err(ProtocolError::new(
                    "invalid_plugins_item_id",
                    "selected_item_id is not present in plugin_rows",
                ));
            }
        }
        validate_bounded_text(&self.detail_text, MAX_PLUGINS_DOCUMENT_BYTES)?;
        validate_bounded_text(&self.readme_text, MAX_PLUGINS_DOCUMENT_BYTES)?;
        if self.plugin_actions.len() > MAX_PLUGINS_ACTIONS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "plugin_actions exceeds MAX_PLUGINS_ACTIONS",
            ));
        }
        for action in &self.plugin_actions {
            action.validate()?;
        }
        Ok(())
    }

    pub fn from_payload(value: &Value) -> Result<Self, ProtocolError> {
        let obj = value.as_object().ok_or_else(|| {
            ProtocolError::new("invalid_payload_field", "snapshot must be object")
        })?;
        validate_exact_keys(obj, SNAPSHOT_REQUIRED_KEYS, &[])?;
        check_snapshot_schema_version_value(obj)?;
        let parsed: Self = serde_json::from_value(value.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "plugins.snapshot.response" {
            return Err(ProtocolError::new("unsupported_type", &msg.message_type));
        }
        Self::from_payload(&msg.payload)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PluginsCommandRequest {
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installation_id: Option<String>,
}

impl PluginsCommandRequest {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if !VALID_PLUGINS_ACTIONS.contains(&self.action.as_str()) {
            return Err(ProtocolError::new("invalid_plugins_action", &self.action));
        }
        let allowed: &[&str] = match self.action.as_str() {
            "set_view" => &["view"],
            "set_query" => &["query"],
            "set_page" => &["page"],
            "select_item" => &["item_id"],
            "refresh_source" => &["source_id"],
            "read_readme" => &["installation_id"],
            "refresh" => &[],
            _ => unreachable!(),
        };
        let present = [
            ("view", self.view.is_some()),
            ("query", self.query.is_some()),
            ("page", self.page.is_some()),
            ("item_id", self.item_id.is_some()),
            ("source_id", self.source_id.is_some()),
            ("installation_id", self.installation_id.is_some()),
        ];
        for (name, is_set) in present {
            if is_set && !allowed.contains(&name) {
                return Err(ProtocolError::new("unknown_payload_field", name));
            }
        }
        match self.action.as_str() {
            "set_view" => {
                let view = self
                    .view
                    .as_deref()
                    .ok_or_else(|| ProtocolError::new("missing_payload_field", "view"))?;
                validate_plugins_view(view)?;
            }
            "set_query" => {
                let query = self
                    .query
                    .as_deref()
                    .ok_or_else(|| ProtocolError::new("missing_payload_field", "query"))?;
                validate_plugins_query(query)?;
            }
            "set_page" => {
                let page = self
                    .page
                    .ok_or_else(|| ProtocolError::new("missing_payload_field", "page"))?;
                if page > MAX_PLUGINS_PAGE {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "page exceeds MAX_PLUGINS_PAGE",
                    ));
                }
            }
            "select_item" => {
                if let Some(item_id) = &self.item_id {
                    validate_plugins_identifier(item_id, true, "invalid_plugins_item_id")?;
                }
            }
            "refresh_source" => {
                if let Some(source_id) = &self.source_id {
                    validate_plugins_identifier(source_id, false, "invalid_plugins_source_id")?;
                }
            }
            "read_readme" => {
                if let Some(inst_id) = &self.installation_id {
                    validate_plugins_identifier(inst_id, false, "invalid_plugins_item_id")?;
                }
            }
            "refresh" => {}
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
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new("plugins.command.request", request_id, deadline_ms, payload)
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "plugins.command.request" {
            return Err(ProtocolError::new("unsupported_type", &msg.message_type));
        }
        let obj = msg
            .payload
            .as_object()
            .ok_or_else(|| ProtocolError::new("invalid_payload", "payload must be an object"))?;
        validate_exact_keys(
            obj,
            &["action"],
            &[
                "view",
                "query",
                "page",
                "item_id",
                "source_id",
                "installation_id",
            ],
        )?;
        let parsed: Self = serde_json::from_value(msg.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PluginsCommandResponse {
    pub action: String,
    pub accepted: bool,
    pub revision: u64,
    pub status: String,
    pub message: String,
    pub severity: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<PluginsSnapshotResponse>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl PluginsCommandResponse {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if !VALID_PLUGINS_ACTIONS.contains(&self.action.as_str()) {
            return Err(ProtocolError::new("invalid_plugins_action", &self.action));
        }
        if !VALID_PLUGINS_STATUSES.contains(&self.status.as_str()) {
            return Err(ProtocolError::new("invalid_payload_field", &self.status));
        }
        validate_bounded_text(&self.message, MAX_PLUGINS_TEXT_BYTES)?;
        if !VALID_PLUGINS_SEVERITIES.contains(&self.severity.as_str()) {
            return Err(ProtocolError::new("invalid_payload_field", &self.severity));
        }
        if let Some(snap) = &self.snapshot {
            snap.validate()?;
            if snap.revision != self.revision {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "snapshot.revision must match response.revision",
                ));
            }
        }
        if let Some(reason) = &self.reason {
            validate_plugins_reason(reason)?;
            if self.accepted {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "accepted response must not include reason",
                ));
            }
        }
        Ok(())
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "plugins.command.response" {
            return Err(ProtocolError::new("unsupported_type", &msg.message_type));
        }
        let obj = msg
            .payload
            .as_object()
            .ok_or_else(|| ProtocolError::new("invalid_payload", "payload must be an object"))?;
        validate_exact_keys(
            obj,
            &[
                "action", "accepted", "revision", "status", "message", "severity",
            ],
            &["snapshot", "reason"],
        )?;
        if let Some(snap_val) = obj.get("snapshot") {
            PluginsSnapshotResponse::from_payload(snap_val)?;
        }
        let parsed: Self = serde_json::from_value(msg.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PluginsChangedEvent {
    pub revision: u64,
    pub view: String,
    pub workspace_id: Option<String>,
    pub authority_status: String,
    pub row_count: usize,
    pub stale_cache: bool,
}

impl PluginsChangedEvent {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_plugins_view(&self.view)?;
        if let Some(ws_id) = &self.workspace_id {
            validate_plugins_identifier(ws_id, false, "invalid_plugins_workspace_id")?;
        }
        validate_bounded_text(&self.authority_status, MAX_PLUGINS_TEXT_BYTES)?;
        if self.row_count > MAX_PLUGINS_ROWS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "row_count exceeds MAX_PLUGINS_ROWS",
            ));
        }
        Ok(())
    }

    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
    ) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        let msg = ControlMessage {
            version: CONTROL_PROTOCOL_VERSION,
            message_type: "plugins.changed".to_string(),
            request_id: request_id.into(),
            deadline_ms: None,
            payload,
        };
        msg.validate_envelope()?;
        Ok(msg)
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        msg.validate_envelope()?;
        if msg.message_type != "plugins.changed" {
            return Err(ProtocolError::new("unsupported_type", &msg.message_type));
        }
        let obj = msg
            .payload
            .as_object()
            .ok_or_else(|| ProtocolError::new("invalid_payload", "payload must be an object"))?;
        validate_exact_keys(
            obj,
            &[
                "revision",
                "view",
                "workspace_id",
                "authority_status",
                "row_count",
                "stale_cache",
            ],
            &[],
        )?;
        let parsed: Self = serde_json::from_value(msg.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}
