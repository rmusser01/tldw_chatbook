//! Typed protocol models for the Home destination (ADR-385 Rule 5 Step 2).
//!
//! Mirrors `tldw_chatbook/Home/protocol.py` over the single v3 `ControlMessage`
//! framing in `crate::protocol`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::protocol::{validate_payload_keys, ControlMessage, ProtocolError};

/// Home payload schema version matching `tldw_chatbook.Home.protocol.HOME_PROTOCOL_SCHEMA_VERSION`.
pub const HOME_PROTOCOL_SCHEMA_VERSION: u32 = 1;

/// Maximum Home identifier length in Unicode scalar values matching `MAX_HOME_ID_CHARS`.
pub const MAX_HOME_ID_CHARS: usize = 128;

/// Valid Home triage rail section identifiers matching `HOME_RAIL_SECTION_IDS`.
pub const VALID_HOME_SECTION_IDS: &[&str] = &["attention", "running", "recent", "details"];

/// Valid Home command action names matching `VALID_HOME_ACTIONS`.
pub const VALID_HOME_ACTIONS: &[&str] = &[
    "select_row",
    "set_rail_section",
    "toggle_rail_section",
    "activate_primary",
    "activate_control",
    "refresh",
];

pub fn validate_home_identifier(value: &str, err_code: &'static str) -> Result<(), ProtocolError> {
    let char_len = value.chars().count();
    if char_len == 0 || char_len > MAX_HOME_ID_CHARS {
        return Err(ProtocolError::new(
            err_code,
            format!("identifier must be 1..={MAX_HOME_ID_CHARS} characters"),
        ));
    }
    if value
        .chars()
        .any(|ch| ch == '\0' || (ch as u32) < 0x20 || (ch as u32) == 0x7F)
    {
        return Err(ProtocolError::new(
            err_code,
            "identifier contains control characters",
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HomeRailPreferencesPayload {
    pub attention_open: bool,
    pub running_open: bool,
    pub recent_open: bool,
    pub details_open: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HomeRailRowPayload {
    pub row_id: String,
    pub section_id: String,
    pub glyph: String,
    pub title: String,
    pub age_label: String,
    pub source: String,
    pub status_category: String,
    pub detail_route: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HomeRailSectionPayload {
    pub section_id: String,
    pub title: String,
    pub count: usize,
    pub empty_copy: String,
    pub rows: Vec<HomeRailRowPayload>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HomeActionPayload {
    pub action_id: String,
    pub label: String,
    pub target_route: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HomeControlPayload {
    pub control_id: String,
    pub label: String,
    pub target_route: String,
    pub applies_to: String,
    pub target_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HomeCanvasPayload {
    pub title: String,
    pub lines: Vec<String>,
    pub primary_control_id: String,
    pub next_action_is_canvas: bool,
    pub next_action: HomeActionPayload,
    pub actions: Vec<HomeControlPayload>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HomeNavigationPayload {
    pub target_route: String,
    pub screen_context: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HomeSnapshotRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refresh: Option<bool>,
}

impl HomeSnapshotRequest {
    pub fn to_control_message(
        &self,
        request_id: impl Into<String>,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new("home.snapshot.request", request_id, deadline_ms, payload)
    }

    pub fn from_control_message(message: &ControlMessage) -> Result<Self, ProtocolError> {
        if message.message_type != "home.snapshot.request" {
            return Err(ProtocolError::new(
                "unsupported_type",
                &message.message_type,
            ));
        }
        validate_payload_keys(&message.payload, &[], &["refresh"])?;
        if message.payload.get("refresh").is_some_and(Value::is_null) {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "refresh must be a boolean, not null",
            ));
        }
        serde_json::from_value(message.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HomeSnapshotResponse {
    pub schema_version: u32,
    pub revision: u64,
    pub header_line: String,
    pub selected_row_id: String,
    pub rail_preferences: HomeRailPreferencesPayload,
    pub rail_sections: Vec<HomeRailSectionPayload>,
    pub details_lines: Vec<String>,
    pub canvas: HomeCanvasPayload,
    pub pending_approvals: usize,
    pub active_work_count: usize,
}

impl HomeSnapshotResponse {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.schema_version != HOME_PROTOCOL_SCHEMA_VERSION {
            return Err(ProtocolError::new(
                "unsupported_home_schema_version",
                format!("unsupported schema_version {}", self.schema_version),
            ));
        }
        for section in &self.rail_sections {
            if !VALID_HOME_SECTION_IDS.contains(&section.section_id.as_str()) {
                return Err(ProtocolError::new(
                    "invalid_home_section_id",
                    &section.section_id,
                ));
            }
            if section.count != section.rows.len() {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "rail section count disagrees with rows.len()",
                ));
            }
            for row in &section.rows {
                if row.section_id != section.section_id {
                    return Err(ProtocolError::new(
                        "invalid_home_section_id",
                        "rail row section_id disagrees with enclosing section",
                    ));
                }
                validate_home_identifier(&row.row_id, "invalid_home_row_id")?;
            }
        }
        Ok(())
    }

    pub fn from_control_message(message: &ControlMessage) -> Result<Self, ProtocolError> {
        if message.message_type != "home.snapshot.response" {
            return Err(ProtocolError::new(
                "unsupported_type",
                &message.message_type,
            ));
        }
        validate_payload_keys(
            &message.payload,
            &[
                "schema_version",
                "revision",
                "header_line",
                "selected_row_id",
                "rail_preferences",
                "rail_sections",
                "details_lines",
                "canvas",
                "pending_approvals",
                "active_work_count",
            ],
            &[],
        )?;
        let parsed: Self = serde_json::from_value(message.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HomeCommandRequest {
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub row_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub section_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persist: Option<bool>,
}

impl HomeCommandRequest {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if !VALID_HOME_ACTIONS.contains(&self.action.as_str()) {
            return Err(ProtocolError::new("invalid_home_action", &self.action));
        }
        match self.action.as_str() {
            "select_row" => {
                if self.section_id.is_some()
                    || self.open.is_some()
                    || self.control_id.is_some()
                    || self.persist.is_some()
                {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "select_row only accepts row_id",
                    ));
                }
                let row_id = self.row_id.as_deref().ok_or_else(|| {
                    ProtocolError::new("invalid_home_row_id", "select_row requires row_id")
                })?;
                validate_home_identifier(row_id, "invalid_home_row_id")?;
            }
            "set_rail_section" => {
                if self.row_id.is_some() || self.control_id.is_some() {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "set_rail_section only accepts section_id, open, and persist",
                    ));
                }
                let sec = self.section_id.as_deref().ok_or_else(|| {
                    ProtocolError::new(
                        "invalid_home_section_id",
                        "set_rail_section requires section_id",
                    )
                })?;
                if !VALID_HOME_SECTION_IDS.contains(&sec) {
                    return Err(ProtocolError::new("invalid_home_section_id", sec));
                }
                if self.open.is_none() {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "set_rail_section requires open",
                    ));
                }
            }
            "toggle_rail_section" => {
                if self.row_id.is_some() || self.open.is_some() || self.control_id.is_some() {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "toggle_rail_section only accepts section_id and persist",
                    ));
                }
                let sec = self.section_id.as_deref().ok_or_else(|| {
                    ProtocolError::new(
                        "invalid_home_section_id",
                        "toggle_rail_section requires section_id",
                    )
                })?;
                if !VALID_HOME_SECTION_IDS.contains(&sec) {
                    return Err(ProtocolError::new("invalid_home_section_id", sec));
                }
            }
            "activate_control" => {
                if self.row_id.is_some()
                    || self.section_id.is_some()
                    || self.open.is_some()
                    || self.persist.is_some()
                {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "activate_control only accepts control_id",
                    ));
                }
                let cid = self.control_id.as_deref().ok_or_else(|| {
                    ProtocolError::new(
                        "invalid_home_control_id",
                        "activate_control requires control_id",
                    )
                })?;
                validate_home_identifier(cid, "invalid_home_control_id")?;
            }
            "activate_primary" | "refresh" => {
                if self.row_id.is_some()
                    || self.section_id.is_some()
                    || self.open.is_some()
                    || self.control_id.is_some()
                    || self.persist.is_some()
                {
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
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        ControlMessage::new("home.command.request", request_id, deadline_ms, payload)
    }

    pub fn from_control_message(message: &ControlMessage) -> Result<Self, ProtocolError> {
        if message.message_type != "home.command.request" {
            return Err(ProtocolError::new(
                "unsupported_type",
                &message.message_type,
            ));
        }
        validate_payload_keys(
            &message.payload,
            &["action"],
            &["row_id", "section_id", "open", "control_id", "persist"],
        )?;
        for opt in ["row_id", "section_id", "open", "control_id", "persist"] {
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HomeCommandResponse {
    pub action: String,
    pub accepted: bool,
    pub revision: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<HomeSnapshotResponse>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub navigation: Option<HomeNavigationPayload>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persisted: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl HomeCommandResponse {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if !VALID_HOME_ACTIONS.contains(&self.action.as_str()) {
            return Err(ProtocolError::new("invalid_home_action", &self.action));
        }
        if let Some(snap) = &self.snapshot {
            snap.validate()?;
        }
        Ok(())
    }

    pub fn from_control_message(message: &ControlMessage) -> Result<Self, ProtocolError> {
        if message.message_type != "home.command.response" {
            return Err(ProtocolError::new(
                "unsupported_type",
                &message.message_type,
            ));
        }
        validate_payload_keys(
            &message.payload,
            &["action", "accepted", "revision"],
            &["snapshot", "navigation", "persisted", "reason"],
        )?;
        for opt in ["snapshot", "navigation", "persisted", "reason"] {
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HomeChangedEvent {
    pub revision: u64,
    pub pending_approvals: usize,
    pub active_work_count: usize,
    pub selected_row_id: String,
}

impl HomeChangedEvent {
    pub fn from_control_message(message: &ControlMessage) -> Result<Self, ProtocolError> {
        if message.message_type != "home.changed" {
            return Err(ProtocolError::new(
                "unsupported_type",
                &message.message_type,
            ));
        }
        validate_payload_keys(
            &message.payload,
            &[
                "revision",
                "pending_approvals",
                "active_work_count",
                "selected_row_id",
            ],
            &[],
        )?;
        serde_json::from_value(message.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))
    }
}
