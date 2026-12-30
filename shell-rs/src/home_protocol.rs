//! Typed protocol models for the Home destination (ADR-385 Rule 5 Step 2).
//!
//! Mirrors `tldw_chatbook/Home/protocol.py` over the single v3 `ControlMessage`
//! framing in `crate::protocol`.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::protocol::{validate_payload_keys, ControlMessage, ProtocolError};

/// Home payload schema version matching `tldw_chatbook.Home.protocol.HOME_PROTOCOL_SCHEMA_VERSION`.
pub const HOME_PROTOCOL_SCHEMA_VERSION: u32 = 1;

/// Maximum Home identifier length in Unicode scalar values matching `MAX_HOME_ID_CHARS`.
pub const MAX_HOME_ID_CHARS: usize = 128;

/// Maximum Home reason length in Unicode scalar values matching `MAX_HOME_REASON_CHARS`.
pub const MAX_HOME_REASON_CHARS: usize = 128;

/// Bounded per-section row ceiling matching `MAX_HOME_SECTION_ROWS`.
pub const MAX_HOME_SECTION_ROWS: usize = 200;

/// Bounded display collection ceilings matching `Home/protocol.py`.
pub const MAX_HOME_DETAILS_LINES: usize = 64;
pub const MAX_HOME_CANVAS_LINES: usize = 128;
pub const MAX_HOME_CANVAS_ACTIONS: usize = 32;

/// Per-string UTF-8 byte ceiling matching `MAX_HOME_TEXT_BYTES`.
pub const MAX_HOME_TEXT_BYTES: usize = 4096;

/// Valid triage rail section ids carried in `rail_sections` (excluding `"details"`).
pub const VALID_HOME_RAIL_SECTION_IDS: &[&str] = &["attention", "running", "recent"];

/// Valid preference section ids accepted by `set_rail_section` / `toggle_rail_section`.
pub const VALID_HOME_PREF_SECTION_IDS: &[&str] = &["attention", "running", "recent", "details"];

/// Valid Home command action names matching `VALID_HOME_ACTIONS`.
pub const VALID_HOME_ACTIONS: &[&str] = &[
    "select_row",
    "set_rail_section",
    "toggle_rail_section",
    "activate_primary",
    "activate_control",
    "refresh",
];

fn has_control_chars(value: &str) -> bool {
    value.chars().any(|ch| {
        let code = ch as u32;
        code < 0x20 || code == 0x7F || (0x80..=0x9F).contains(&code)
    })
}

pub fn validate_home_identifier(value: &str, err_code: &'static str) -> Result<(), ProtocolError> {
    let char_len = value.chars().count();
    if char_len == 0 || char_len > MAX_HOME_ID_CHARS {
        return Err(ProtocolError::new(
            err_code,
            format!("identifier must be 1..={MAX_HOME_ID_CHARS} characters"),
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

fn validate_home_reason(value: &str) -> Result<(), ProtocolError> {
    let char_len = value.chars().count();
    if char_len == 0 || char_len > MAX_HOME_REASON_CHARS || has_control_chars(value) {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "reason must be 1..=128 control-free characters",
        ));
    }
    Ok(())
}

fn validate_bounded_text(value: &str) -> Result<(), ProtocolError> {
    if value.len() > MAX_HOME_TEXT_BYTES {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            format!("display string exceeds {MAX_HOME_TEXT_BYTES} UTF-8 bytes"),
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

impl HomeRailRowPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_home_identifier(&self.row_id, "invalid_home_row_id")?;
        if !VALID_HOME_RAIL_SECTION_IDS.contains(&self.section_id.as_str()) {
            return Err(ProtocolError::new(
                "invalid_home_section_id",
                &self.section_id,
            ));
        }
        validate_bounded_text(&self.glyph)?;
        validate_bounded_text(&self.title)?;
        validate_bounded_text(&self.age_label)?;
        validate_bounded_text(&self.source)?;
        validate_bounded_text(&self.status_category)?;
        validate_bounded_text(&self.detail_route)?;
        Ok(())
    }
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

impl HomeActionPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_bounded_text(&self.action_id)?;
        validate_bounded_text(&self.label)?;
        validate_bounded_text(&self.target_route)?;
        validate_bounded_text(&self.reason)?;
        Ok(())
    }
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

impl HomeControlPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_home_identifier(&self.control_id, "invalid_home_control_id")?;
        validate_bounded_text(&self.label)?;
        validate_bounded_text(&self.target_route)?;
        validate_bounded_text(&self.applies_to)?;
        if let Some(target_id) = &self.target_id {
            validate_bounded_text(target_id)?;
        }
        Ok(())
    }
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

impl HomeCanvasPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_bounded_text(&self.title)?;
        if self.lines.len() > MAX_HOME_CANVAS_LINES {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "canvas.lines exceeds MAX_HOME_CANVAS_LINES",
            ));
        }
        for line in &self.lines {
            validate_bounded_text(line)?;
        }
        if !self.primary_control_id.is_empty() {
            validate_home_identifier(&self.primary_control_id, "invalid_home_control_id")?;
        }
        self.next_action.validate()?;
        if self.actions.len() > MAX_HOME_CANVAS_ACTIONS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "canvas.actions exceeds MAX_HOME_CANVAS_ACTIONS",
            ));
        }
        for ctrl in &self.actions {
            ctrl.validate()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HomeNavigationPayload {
    pub target_route: String,
    pub screen_context: Map<String, Value>,
}

impl HomeNavigationPayload {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        validate_home_identifier(&self.target_route, "invalid_payload_field")
    }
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
    if version != u64::from(HOME_PROTOCOL_SCHEMA_VERSION) {
        return Err(ProtocolError::new(
            "unsupported_home_schema_version",
            format!("unsupported schema_version {version}"),
        ));
    }
    Ok(())
}

impl HomeSnapshotResponse {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.schema_version != HOME_PROTOCOL_SCHEMA_VERSION {
            return Err(ProtocolError::new(
                "unsupported_home_schema_version",
                format!("unsupported schema_version {}", self.schema_version),
            ));
        }
        validate_bounded_text(&self.header_line)?;
        if self.details_lines.len() > MAX_HOME_DETAILS_LINES {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "details_lines exceeds MAX_HOME_DETAILS_LINES",
            ));
        }
        for line in &self.details_lines {
            validate_bounded_text(line)?;
        }
        let mut seen_sections: HashSet<&str> = HashSet::new();
        let mut seen_rows: HashSet<&str> = HashSet::new();
        for section in &self.rail_sections {
            if !VALID_HOME_RAIL_SECTION_IDS.contains(&section.section_id.as_str()) {
                return Err(ProtocolError::new(
                    "invalid_home_section_id",
                    &section.section_id,
                ));
            }
            if !seen_sections.insert(section.section_id.as_str()) {
                return Err(ProtocolError::new(
                    "invalid_home_section_id",
                    "duplicate rail section_id",
                ));
            }
            validate_bounded_text(&section.title)?;
            validate_bounded_text(&section.empty_copy)?;
            if section.rows.len() > MAX_HOME_SECTION_ROWS {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "rail section rows exceed MAX_HOME_SECTION_ROWS",
                ));
            }
            if section.count != section.rows.len() {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "rail section count disagrees with rows.len()",
                ));
            }
            for row in &section.rows {
                row.validate()?;
                if row.section_id != section.section_id {
                    return Err(ProtocolError::new(
                        "invalid_home_section_id",
                        "rail row section_id disagrees with enclosing section",
                    ));
                }
                if !seen_rows.insert(row.row_id.as_str()) {
                    return Err(ProtocolError::new(
                        "invalid_home_row_id",
                        "duplicate row_id across rail sections",
                    ));
                }
            }
        }
        if !self.selected_row_id.is_empty() {
            validate_home_identifier(&self.selected_row_id, "invalid_home_row_id")?;
            if !seen_rows.contains(self.selected_row_id.as_str()) {
                return Err(ProtocolError::new(
                    "invalid_home_row_id",
                    "selected_row_id does not exist in rail_sections",
                ));
            }
        }
        self.canvas.validate()?;
        Ok(())
    }

    pub fn from_payload(payload: &Value) -> Result<Self, ProtocolError> {
        let obj = validate_payload_keys(
            payload,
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
        check_snapshot_schema_version_value(obj)?;
        let parsed: Self = serde_json::from_value(payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }

    pub fn from_control_message(message: &ControlMessage) -> Result<Self, ProtocolError> {
        if message.message_type != "home.snapshot.response" {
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
                if !VALID_HOME_PREF_SECTION_IDS.contains(&sec) {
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
                if !VALID_HOME_PREF_SECTION_IDS.contains(&sec) {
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
        if let Some(reason) = &self.reason {
            validate_home_reason(reason)?;
        }
        if let Some(nav) = &self.navigation {
            nav.validate()?;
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
        match self.action.as_str() {
            "refresh" | "select_row" => {
                if self.navigation.is_some() || self.persisted.is_some() {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "navigation and persisted are disallowed on refresh/select_row responses",
                    ));
                }
                if self.accepted && self.snapshot.is_none() {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "accepted refresh/select_row response requires snapshot",
                    ));
                }
            }
            "set_rail_section" | "toggle_rail_section" => {
                if self.navigation.is_some() || self.persisted.is_none() {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "rail section response requires persisted and forbids navigation",
                    ));
                }
                if self.accepted && self.snapshot.is_none() {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "accepted rail section response requires snapshot",
                    ));
                }
            }
            "activate_primary" | "activate_control" => {
                if self.snapshot.is_some() || self.persisted.is_some() {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "activate_* response forbids snapshot and persisted",
                    ));
                }
            }
            _ => unreachable!(),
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
        let obj = validate_payload_keys(
            &message.payload,
            &["action", "accepted", "revision"],
            &["snapshot", "navigation", "persisted", "reason"],
        )?;
        if let Some(snap_val) = obj.get("snapshot") {
            let snap_obj = snap_val.as_object().ok_or_else(|| {
                ProtocolError::new("invalid_payload_field", "snapshot must be object")
            })?;
            check_snapshot_schema_version_value(snap_obj)?;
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
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if !self.selected_row_id.is_empty() {
            validate_home_identifier(&self.selected_row_id, "invalid_home_row_id")?;
        }
        Ok(())
    }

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
        let parsed: Self = serde_json::from_value(message.payload.clone())
            .map_err(|err| ProtocolError::new("invalid_payload_field", err.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}
