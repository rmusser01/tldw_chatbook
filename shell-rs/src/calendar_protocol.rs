//! Strict v3 `calendar.*` control protocol models and validation (ADR-385 Step 2).
//!
//! Mirrored 1:1 with `tldw_chatbook/Calendar_Interop/protocol.py` and pinned by
//! shared golden fixtures under `Tests/fixtures/protocol/calendar/`.

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::protocol::{
    validate_payload_keys, ControlMessage, ProtocolError, CONTROL_PROTOCOL_VERSION,
};

pub const CALENDAR_PROTOCOL_SCHEMA_VERSION: u32 = 1;

pub const MAX_CALENDAR_ITEMS: usize = 250;
pub const MAX_CALENDAR_CALENDARS: usize = 100;
pub const MAX_CALENDAR_DAY_BUCKETS: usize = 42;
pub const MAX_CALENDAR_ANNOTATIONS: usize = 100;
pub const MAX_CALENDAR_LINKS: usize = 50;
pub const MAX_CALENDAR_TAGS: usize = 50;
pub const MAX_CALENDAR_FREE_SLOTS: usize = 48;
pub const MAX_CALENDAR_WARNINGS: usize = 32;
pub const MAX_CALENDAR_CAPABILITY_NOTICES: usize = 32;
pub const MAX_CALENDAR_SYNC_ACCOUNTS: usize = 50;
pub const MAX_CALENDAR_SYNC_BINDINGS: usize = 100;
pub const MAX_CALENDAR_SYNC_EVENTS: usize = 100;
pub const MAX_CALENDAR_DISCOVERED: usize = 100;
pub const MAX_CALENDAR_NAV_CONTEXT_ENTRIES: usize = 16;
pub const MAX_CALENDAR_DAY_MINUTES: u64 = 1560;
pub const MAX_CALENDAR_COUNT: u64 = 1_000_000;
pub const MAX_CALENDAR_ID_CHARS: usize = 160;
pub const MAX_CALENDAR_QUERY_CHARS: usize = 256;
pub const MAX_CALENDAR_TEXT_BYTES: usize = 1024;
pub const MAX_CALENDAR_BODY_BYTES: usize = 8192;

pub const CALENDAR_VIEW_MODES: &[&str] = &["agenda", "week", "sync", "month", "day", "free_busy"];
pub const CALENDAR_SOURCE_MODES: &[&str] = &["local", "server"];
pub const CALENDAR_ITEM_KINDS: &[&str] = &["event", "todo"];
pub const CALENDAR_EDIT_SCOPES: &[&str] = &["series", "single", "following"];
pub const CALENDAR_DELETE_SCOPES: &[&str] = &["series", "single"];
pub const CALENDAR_SYNC_OPS: &[&str] = &[
    "select_account",
    "select_binding",
    "verify_account",
    "discover_account",
    "revoke_account",
    "delete_account",
    "trigger_sync",
    "enable_binding",
    "disable_binding",
    "delete_binding",
    "bind_remote",
    "toggle_auto_sync",
];
pub const CALENDAR_ACTIONS: &[&str] = &[
    "refresh",
    "set_view",
    "step_window",
    "step_day",
    "jump_today",
    "drill_into_day",
    "select_item",
    "move_selection",
    "set_filter",
    "clear_filters",
    "switch_source",
    "apply_nav_context",
    "create_calendar",
    "create_item",
    "update_item",
    "delete_item",
    "copy_item",
    "add_annotation",
    "update_tags",
    "create_link",
    "delete_link",
    "create_reminder",
    "open_linked",
    "sync_action",
];
pub const CALENDAR_STATUSES: &[&str] = &["ok", "declined", "error"];
pub const CALENDAR_SEVERITIES: &[&str] = &["information", "warning", "error"];
pub const CALENDAR_DELTAS: &[&str] = &["prev", "next"];
pub const CALENDAR_DIRECTIONS: &[&str] = &["up", "down"];
pub const CALENDAR_SAFE_LINK_TARGETS: &[&str] =
    &["scheduled_task", "note", "media", "conversation"];
pub const CALENDAR_REMINDER_SCHEDULE_KINDS: &[&str] = &["one_time", "recurring"];
pub const CALENDAR_NAV_TARGET_ROUTES: &[&str] = &["schedules", "library"];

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

fn validate_nested_keys<'a>(
    value: &'a Value,
    required: &[&str],
    optional: &[&str],
) -> Result<&'a Map<String, Value>, ProtocolError> {
    if !value.is_object() {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "nested field must be a JSON object",
        ));
    }
    validate_payload_keys(value, required, optional)
}

fn require_bool(obj: &Map<String, Value>, key: &str) -> Result<bool, ProtocolError> {
    obj.get(key)
        .and_then(Value::as_bool)
        .ok_or_else(|| ProtocolError::new("invalid_payload_field", format!("{key} must be bool")))
}

fn require_u64(
    obj: &Map<String, Value>,
    key: &str,
    min: u64,
    max: u64,
) -> Result<u64, ProtocolError> {
    let raw = obj
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| ProtocolError::new("invalid_payload_field", format!("{key} must be u64")))?;
    if raw < min || raw > max {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            format!("{key} out of range"),
        ));
    }
    Ok(raw)
}

fn require_pos_i64(obj: &Map<String, Value>, key: &str) -> Result<i64, ProtocolError> {
    let raw = obj
        .get(key)
        .and_then(Value::as_i64)
        .ok_or_else(|| ProtocolError::new("invalid_payload_field", format!("{key} must be i64")))?;
    if raw <= 0 {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            format!("{key} must be positive"),
        ));
    }
    Ok(raw)
}

fn require_str<'a>(obj: &'a Map<String, Value>, key: &str) -> Result<&'a str, ProtocolError> {
    obj.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| ProtocolError::new("invalid_payload_field", format!("{key} must be string")))
}

fn validate_enum_val<'a>(
    obj: &'a Map<String, Value>,
    key: &str,
    allowed: &[&str],
    err_code: &'static str,
) -> Result<&'a str, ProtocolError> {
    let raw = require_str(obj, key)?;
    if !allowed.contains(&raw) {
        return Err(ProtocolError::new(
            err_code,
            format!("invalid {key}: {raw}"),
        ));
    }
    Ok(raw)
}

fn validate_id_str(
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
    if value.chars().count() > MAX_CALENDAR_ID_CHARS || has_control_chars(value) {
        return Err(ProtocolError::new(
            err_code,
            "identifier exceeds limit or contains control characters",
        ));
    }
    Ok(())
}

fn validate_text_str(
    value: &str,
    max_bytes: usize,
    allow_multiline: bool,
    allow_empty: bool,
    err_code: &'static str,
) -> Result<(), ProtocolError> {
    if !allow_empty && value.is_empty() {
        return Err(ProtocolError::new(err_code, "text field must be non-empty"));
    }
    if value.len() > max_bytes {
        return Err(ProtocolError::new(
            err_code,
            "text field exceeds byte limit",
        ));
    }
    let bad = if allow_multiline {
        has_disallowed_multiline_control_chars(value)
    } else {
        has_control_chars(value)
    };
    if bad {
        return Err(ProtocolError::new(
            err_code,
            "text field contains disallowed control characters",
        ));
    }
    Ok(())
}

fn validate_query_str(value: &str) -> Result<(), ProtocolError> {
    if value.chars().count() > MAX_CALENDAR_QUERY_CHARS || has_control_chars(value) {
        return Err(ProtocolError::new(
            "invalid_calendar_query",
            "query exceeds limit or contains control characters",
        ));
    }
    Ok(())
}

fn is_leap_year(year: u32) -> bool {
    (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400)
}

fn validate_iso_date_str(value: &str, err_code: &'static str) -> Result<(), ProtocolError> {
    let bytes = value.as_bytes();
    if bytes.len() != 10
        || bytes[4] != b'-'
        || bytes[7] != b'-'
        || !bytes[0..4].iter().all(u8::is_ascii_digit)
        || !bytes[5..7].iter().all(u8::is_ascii_digit)
        || !bytes[8..10].iter().all(u8::is_ascii_digit)
        || has_control_chars(value)
    {
        return Err(ProtocolError::new(err_code, "expected YYYY-MM-DD date"));
    }
    let year: u32 = value[0..4]
        .parse()
        .map_err(|_| ProtocolError::new(err_code, "invalid year"))?;
    let month: u32 = value[5..7]
        .parse()
        .map_err(|_| ProtocolError::new(err_code, "invalid month"))?;
    let day: u32 = value[8..10]
        .parse()
        .map_err(|_| ProtocolError::new(err_code, "invalid day"))?;
    if !(1..=9999).contains(&year) || !(1..=12).contains(&month) {
        return Err(ProtocolError::new(err_code, "date out of range"));
    }
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => return Err(ProtocolError::new(err_code, "invalid month")),
    };
    if day < 1 || day > max_day {
        return Err(ProtocolError::new(err_code, "day out of range"));
    }
    Ok(())
}

fn validate_string_array(
    value: &Value,
    max_items: usize,
    max_bytes: usize,
    allow_empty_item: bool,
) -> Result<Vec<String>, ProtocolError> {
    let arr = value
        .as_array()
        .ok_or_else(|| ProtocolError::new("invalid_payload_field", "expected array of strings"))?;
    if arr.len() > max_items {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "string array exceeds limit",
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    for entry in arr {
        let s = entry.as_str().ok_or_else(|| {
            ProtocolError::new("invalid_payload_field", "array item must be string")
        })?;
        validate_text_str(
            s,
            max_bytes,
            false,
            allow_empty_item,
            "invalid_payload_field",
        )?;
        out.push(s.to_string());
    }
    Ok(out)
}

fn validate_pos_i64_array(value: &Value, max_items: usize) -> Result<Vec<i64>, ProtocolError> {
    let arr = value
        .as_array()
        .ok_or_else(|| ProtocolError::new("invalid_payload_field", "expected array of integers"))?;
    if arr.len() > max_items {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "integer array exceeds limit",
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    for entry in arr {
        let n = entry.as_i64().ok_or_else(|| {
            ProtocolError::new("invalid_payload_field", "array item must be integer")
        })?;
        if n <= 0 {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "array integer must be positive",
            ));
        }
        out.push(n);
    }
    Ok(out)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarSnapshotRequest {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refresh: Option<bool>,
}

impl CalendarSnapshotRequest {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        Ok(())
    }

    pub fn to_control_message(
        &self,
        request_id: String,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        Ok(ControlMessage {
            version: CONTROL_PROTOCOL_VERSION,
            message_type: "calendar.snapshot.request".to_string(),
            request_id,
            deadline_ms,
            payload,
        })
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        validate_envelope(msg, CONTROL_PROTOCOL_VERSION, "calendar.snapshot.request")?;
        let obj = validate_payload_keys(&msg.payload, &[], &["refresh"])?;
        let refresh = if obj.contains_key("refresh") {
            Some(require_bool(obj, "refresh")?)
        } else {
            None
        };
        Ok(Self { refresh })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarChangedEvent {
    pub revision: u64,
    pub view_mode: String,
    pub source_mode: String,
    pub visible_item_count: u32,
}

impl CalendarChangedEvent {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if !CALENDAR_VIEW_MODES.contains(&self.view_mode.as_str()) {
            return Err(ProtocolError::new(
                "invalid_calendar_view",
                "invalid calendar view_mode",
            ));
        }
        if !CALENDAR_SOURCE_MODES.contains(&self.source_mode.as_str()) {
            return Err(ProtocolError::new(
                "invalid_calendar_source",
                "invalid calendar source_mode",
            ));
        }
        if self.visible_item_count as usize > MAX_CALENDAR_ITEMS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "visible_item_count exceeds limit",
            ));
        }
        Ok(())
    }

    pub fn to_control_message(&self, request_id: String) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        Ok(ControlMessage {
            version: CONTROL_PROTOCOL_VERSION,
            message_type: "calendar.changed".to_string(),
            request_id,
            deadline_ms: None,
            payload,
        })
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        validate_envelope(msg, CONTROL_PROTOCOL_VERSION, "calendar.changed")?;
        let obj = validate_payload_keys(
            &msg.payload,
            &["revision", "view_mode", "source_mode", "visible_item_count"],
            &[],
        )?;
        let revision = require_u64(obj, "revision", 0, u64::MAX)?;
        let view_mode = validate_enum_val(
            obj,
            "view_mode",
            CALENDAR_VIEW_MODES,
            "invalid_calendar_view",
        )?
        .to_string();
        let source_mode = validate_enum_val(
            obj,
            "source_mode",
            CALENDAR_SOURCE_MODES,
            "invalid_calendar_source",
        )?
        .to_string();
        let visible_item_count =
            require_u64(obj, "visible_item_count", 0, MAX_CALENDAR_ITEMS as u64)? as u32;
        Ok(Self {
            revision,
            view_mode,
            source_mode,
            visible_item_count,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarFilterStatePayload {
    pub calendar_ids: Vec<i64>,
    pub show_local: bool,
    pub show_provider: bool,
    pub show_scheduled: bool,
    pub show_events: bool,
    pub show_todos: bool,
    pub query: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarCapabilityNoticePayload {
    pub operation_id: String,
    pub source: String,
    pub supported: bool,
    pub reason_code: String,
    pub user_message: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarCapabilitiesPayload {
    pub local_available: bool,
    pub server_available: bool,
    pub server_configured: bool,
    pub supports_occurrence_exceptions: bool,
    pub occurrence_exception_notice: String,
    pub can_switch_source: bool,
    pub auto_sync_on_open: bool,
    pub notices: Vec<CalendarCapabilityNoticePayload>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarSummaryRowPayload {
    pub calendar_id: i64,
    pub name: String,
    pub description: String,
    pub color: String,
    pub timezone: String,
    pub visibility: String,
    pub item_count: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarAnnotationRowPayload {
    pub annotation_id: i64,
    pub body: String,
    pub tags: Vec<String>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarLinkRowPayload {
    pub link_id: i64,
    pub target_type: String,
    pub target_id: String,
    pub label: String,
    pub safe_internal: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarItemRowPayload {
    pub item_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calendar_id: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calendar_item_id: Option<i64>,
    pub title: String,
    pub kind: String,
    pub source_owner: String,
    pub ownership_label: String,
    pub start_at: String,
    pub end_at: String,
    pub due_at: String,
    pub day_key: String,
    pub time_label: String,
    pub all_day: bool,
    pub status: String,
    pub location: String,
    pub local_tags: Vec<String>,
    pub is_editable: bool,
    pub is_recurring: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub occurrence_index: Option<u32>,
    pub read_only_reason: String,
    pub link_count: u32,
    pub has_internal_link: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarItemDetailPayload {
    pub item_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calendar_id: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calendar_item_id: Option<i64>,
    pub calendar_name: String,
    pub title: String,
    pub kind: String,
    pub source_owner: String,
    pub ownership_label: String,
    pub description: String,
    pub location: String,
    pub start_at: String,
    pub end_at: String,
    pub due_at: String,
    pub time_label: String,
    pub timezone: String,
    pub all_day: bool,
    pub status: String,
    pub local_tags: Vec<String>,
    pub is_editable: bool,
    pub is_recurring: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub occurrence_index: Option<u32>,
    pub read_only_reason: String,
    pub annotations: Vec<CalendarAnnotationRowPayload>,
    pub links: Vec<CalendarLinkRowPayload>,
    pub can_edit: bool,
    pub can_delete: bool,
    pub can_copy_local: bool,
    pub can_annotate: bool,
    pub can_edit_tags: bool,
    pub can_manage_links: bool,
    pub can_create_reminder: bool,
    pub can_open_link: bool,
    pub open_link_target_route: String,
    pub open_link_label: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarDayBucketPayload {
    pub day: String,
    pub in_month: bool,
    pub is_today: bool,
    pub is_anchor: bool,
    pub item_ids: Vec<String>,
    pub busy_minutes: u32,
    pub free_minutes: u32,
    pub all_day_count: u32,
    pub free_slots: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarExternalAccountRowPayload {
    pub account_id: i64,
    pub provider: String,
    pub display_name: String,
    pub status: String,
    pub server_url: String,
    pub username: String,
    pub revoked: bool,
    pub updated_at: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarExternalBindingRowPayload {
    pub binding_id: i64,
    pub account_id: i64,
    pub calendar_id: i64,
    pub remote_calendar_id: String,
    pub remote_display_name: String,
    pub sync_enabled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sync_interval_minutes: Option<u32>,
    pub last_sync_at: String,
    pub last_error: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarSyncEventRowPayload {
    pub event_id: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub binding_id: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub account_id: Option<i64>,
    pub event_type: String,
    pub status: String,
    pub items_seen: u32,
    pub items_upserted: u32,
    pub items_tombstoned: u32,
    pub error_message: String,
    pub timestamp: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarExternalDiscoveryRowPayload {
    pub account_id: i64,
    pub remote_calendar_id: String,
    pub remote_display_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarSyncOverviewPayload {
    pub accounts: Vec<CalendarExternalAccountRowPayload>,
    pub bindings: Vec<CalendarExternalBindingRowPayload>,
    pub sync_events: Vec<CalendarSyncEventRowPayload>,
    pub discovered_calendars: Vec<CalendarExternalDiscoveryRowPayload>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selected_account_id: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selected_binding_id: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarNavigationTargetPayload {
    pub target_route: String,
    pub screen_context: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarSnapshotResponse {
    pub schema_version: u32,
    pub revision: u64,
    pub source_mode: String,
    pub view_mode: String,
    pub anchor_date: String,
    pub window_start: String,
    pub window_end: String,
    pub timezone: String,
    pub header_line: String,
    pub status_line: String,
    pub route_disabled: bool,
    pub partial: bool,
    pub error_message: String,
    pub warnings: Vec<String>,
    pub filters: CalendarFilterStatePayload,
    pub capabilities: CalendarCapabilitiesPayload,
    pub calendars: Vec<CalendarSummaryRowPayload>,
    pub items: Vec<CalendarItemRowPayload>,
    pub selected_item_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selected_item: Option<CalendarItemDetailPayload>,
    pub day_buckets: Vec<CalendarDayBucketPayload>,
    pub sync: CalendarSyncOverviewPayload,
    pub total_items_in_window: u32,
    pub visible_item_count: u32,
    pub truncated: bool,
}

impl CalendarSnapshotResponse {
    pub fn from_payload_value(payload: &Value) -> Result<Self, ProtocolError> {
        let obj = validate_nested_keys(
            payload,
            &[
                "schema_version",
                "revision",
                "source_mode",
                "view_mode",
                "anchor_date",
                "window_start",
                "window_end",
                "timezone",
                "header_line",
                "status_line",
                "route_disabled",
                "partial",
                "error_message",
                "warnings",
                "filters",
                "capabilities",
                "calendars",
                "items",
                "selected_item_id",
                "day_buckets",
                "sync",
                "total_items_in_window",
                "visible_item_count",
                "truncated",
            ],
            &["selected_item"],
        )?;
        let schema_version = require_u64(obj, "schema_version", 1, u32::MAX as u64)? as u32;
        if schema_version != CALENDAR_PROTOCOL_SCHEMA_VERSION {
            return Err(ProtocolError::new(
                "unsupported_calendar_schema_version",
                format!("unsupported calendar schema_version: {schema_version}"),
            ));
        }
        let revision = require_u64(obj, "revision", 0, u64::MAX)?;
        let source_mode = validate_enum_val(
            obj,
            "source_mode",
            CALENDAR_SOURCE_MODES,
            "invalid_calendar_source",
        )?
        .to_string();
        let view_mode = validate_enum_val(
            obj,
            "view_mode",
            CALENDAR_VIEW_MODES,
            "invalid_calendar_view",
        )?
        .to_string();
        let anchor_date = require_str(obj, "anchor_date")?;
        validate_iso_date_str(anchor_date, "invalid_calendar_date")?;
        let window_start = require_str(obj, "window_start")?;
        validate_text_str(window_start, 64, false, true, "invalid_payload_field")?;
        let window_end = require_str(obj, "window_end")?;
        validate_text_str(window_end, 64, false, true, "invalid_payload_field")?;
        let timezone = require_str(obj, "timezone")?;
        validate_text_str(timezone, 128, false, false, "invalid_payload_field")?;
        let header_line = require_str(obj, "header_line")?;
        validate_text_str(header_line, 512, false, true, "invalid_payload_field")?;
        let status_line = require_str(obj, "status_line")?;
        validate_text_str(status_line, 512, false, true, "invalid_payload_field")?;
        let route_disabled = require_bool(obj, "route_disabled")?;
        let partial = require_bool(obj, "partial")?;
        let error_message = require_str(obj, "error_message")?;
        validate_text_str(error_message, 512, false, true, "invalid_payload_field")?;
        let warnings = validate_string_array(&obj["warnings"], MAX_CALENDAR_WARNINGS, 512, false)?;
        let filters = parse_filters(&obj["filters"])?;
        let capabilities = parse_capabilities(&obj["capabilities"])?;
        let calendars = parse_calendars(&obj["calendars"])?;
        let items = parse_items(&obj["items"])?;

        let item_ids: HashSet<&str> = items.iter().map(|r| r.item_id.as_str()).collect();
        let selected_item_id = require_str(obj, "selected_item_id")?;
        validate_id_str(selected_item_id, true, "invalid_payload_field")?;
        if !selected_item_id.is_empty() && !item_ids.contains(selected_item_id) {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "selected_item_id not found in items",
            ));
        }
        let selected_item = if let Some(raw_det) = obj.get("selected_item") {
            let det = parse_item_detail(raw_det)?;
            if selected_item_id.is_empty() || det.item_id != selected_item_id {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "selected_item does not match selected_item_id",
                ));
            }
            Some(det)
        } else {
            None
        };

        let day_buckets = parse_day_buckets(&obj["day_buckets"], &item_ids)?;
        let sync = parse_sync_overview(&obj["sync"])?;
        let total_items_in_window =
            require_u64(obj, "total_items_in_window", 0, MAX_CALENDAR_COUNT)? as u32;
        let visible_item_count =
            require_u64(obj, "visible_item_count", 0, MAX_CALENDAR_ITEMS as u64)? as u32;
        let truncated = require_bool(obj, "truncated")?;

        if visible_item_count as usize != items.len() {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "visible_item_count must equal items.len()",
            ));
        }
        if visible_item_count > total_items_in_window {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "visible_item_count cannot exceed total_items_in_window",
            ));
        }

        Ok(Self {
            schema_version,
            revision,
            source_mode,
            view_mode,
            anchor_date: anchor_date.to_string(),
            window_start: window_start.to_string(),
            window_end: window_end.to_string(),
            timezone: timezone.to_string(),
            header_line: header_line.to_string(),
            status_line: status_line.to_string(),
            route_disabled,
            partial,
            error_message: error_message.to_string(),
            warnings,
            filters,
            capabilities,
            calendars,
            items,
            selected_item_id: selected_item_id.to_string(),
            selected_item,
            day_buckets,
            sync,
            total_items_in_window,
            visible_item_count,
            truncated,
        })
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        validate_envelope(msg, CONTROL_PROTOCOL_VERSION, "calendar.snapshot.response")?;
        Self::from_payload_value(&msg.payload)
    }

    pub fn to_control_message(&self, request_id: String) -> Result<ControlMessage, ProtocolError> {
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        let _ = Self::from_payload_value(&payload)?;
        Ok(ControlMessage {
            version: CONTROL_PROTOCOL_VERSION,
            message_type: "calendar.snapshot.response".to_string(),
            request_id,
            deadline_ms: None,
            payload,
        })
    }
}

fn parse_filters(raw: &Value) -> Result<CalendarFilterStatePayload, ProtocolError> {
    let obj = validate_nested_keys(
        raw,
        &[
            "calendar_ids",
            "show_local",
            "show_provider",
            "show_scheduled",
            "show_events",
            "show_todos",
            "query",
        ],
        &[],
    )?;
    let query = require_str(obj, "query")?;
    validate_query_str(query)?;
    Ok(CalendarFilterStatePayload {
        calendar_ids: validate_pos_i64_array(&obj["calendar_ids"], MAX_CALENDAR_CALENDARS)?,
        show_local: require_bool(obj, "show_local")?,
        show_provider: require_bool(obj, "show_provider")?,
        show_scheduled: require_bool(obj, "show_scheduled")?,
        show_events: require_bool(obj, "show_events")?,
        show_todos: require_bool(obj, "show_todos")?,
        query: query.to_string(),
    })
}

fn parse_capabilities(raw: &Value) -> Result<CalendarCapabilitiesPayload, ProtocolError> {
    let obj = validate_nested_keys(
        raw,
        &[
            "local_available",
            "server_available",
            "server_configured",
            "supports_occurrence_exceptions",
            "occurrence_exception_notice",
            "can_switch_source",
            "auto_sync_on_open",
            "notices",
        ],
        &[],
    )?;
    let notice_text = require_str(obj, "occurrence_exception_notice")?;
    validate_text_str(notice_text, 512, false, true, "invalid_payload_field")?;
    let raw_notices = obj["notices"]
        .as_array()
        .ok_or_else(|| ProtocolError::new("invalid_payload_field", "notices must be array"))?;
    if raw_notices.len() > MAX_CALENDAR_CAPABILITY_NOTICES {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "notices exceeds limit",
        ));
    }
    let mut notices = Vec::with_capacity(raw_notices.len());
    for entry in raw_notices {
        let n = validate_nested_keys(
            entry,
            &[
                "operation_id",
                "source",
                "supported",
                "reason_code",
                "user_message",
            ],
            &[],
        )?;
        let op_id = require_str(n, "operation_id")?;
        validate_text_str(op_id, 128, false, false, "invalid_payload_field")?;
        let source = validate_enum_val(
            n,
            "source",
            CALENDAR_SOURCE_MODES,
            "invalid_calendar_source",
        )?;
        let reason_code = require_str(n, "reason_code")?;
        validate_text_str(reason_code, 64, false, true, "invalid_payload_field")?;
        let user_message = require_str(n, "user_message")?;
        validate_text_str(user_message, 512, false, true, "invalid_payload_field")?;
        notices.push(CalendarCapabilityNoticePayload {
            operation_id: op_id.to_string(),
            source: source.to_string(),
            supported: require_bool(n, "supported")?,
            reason_code: reason_code.to_string(),
            user_message: user_message.to_string(),
        });
    }
    Ok(CalendarCapabilitiesPayload {
        local_available: require_bool(obj, "local_available")?,
        server_available: require_bool(obj, "server_available")?,
        server_configured: require_bool(obj, "server_configured")?,
        supports_occurrence_exceptions: require_bool(obj, "supports_occurrence_exceptions")?,
        occurrence_exception_notice: notice_text.to_string(),
        can_switch_source: require_bool(obj, "can_switch_source")?,
        auto_sync_on_open: require_bool(obj, "auto_sync_on_open")?,
        notices,
    })
}

fn parse_calendars(raw: &Value) -> Result<Vec<CalendarSummaryRowPayload>, ProtocolError> {
    let arr = raw
        .as_array()
        .ok_or_else(|| ProtocolError::new("invalid_payload_field", "calendars must be array"))?;
    if arr.len() > MAX_CALENDAR_CALENDARS {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "calendars exceeds limit",
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    for entry in arr {
        let c = validate_nested_keys(
            entry,
            &[
                "calendar_id",
                "name",
                "description",
                "color",
                "timezone",
                "visibility",
                "item_count",
            ],
            &[],
        )?;
        let name = require_str(c, "name")?;
        validate_text_str(name, 256, false, false, "invalid_payload_field")?;
        let description = require_str(c, "description")?;
        validate_text_str(description, 512, false, true, "invalid_payload_field")?;
        let color = require_str(c, "color")?;
        validate_text_str(color, 64, false, true, "invalid_payload_field")?;
        let timezone = require_str(c, "timezone")?;
        validate_text_str(timezone, 128, false, false, "invalid_payload_field")?;
        let visibility = require_str(c, "visibility")?;
        validate_text_str(visibility, 64, false, false, "invalid_payload_field")?;
        out.push(CalendarSummaryRowPayload {
            calendar_id: require_pos_i64(c, "calendar_id")?,
            name: name.to_string(),
            description: description.to_string(),
            color: color.to_string(),
            timezone: timezone.to_string(),
            visibility: visibility.to_string(),
            item_count: require_u64(c, "item_count", 0, MAX_CALENDAR_COUNT)? as u32,
        });
    }
    Ok(out)
}

fn parse_items(raw: &Value) -> Result<Vec<CalendarItemRowPayload>, ProtocolError> {
    let arr = raw
        .as_array()
        .ok_or_else(|| ProtocolError::new("invalid_payload_field", "items must be array"))?;
    if arr.len() > MAX_CALENDAR_ITEMS {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "items exceeds limit",
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    let mut seen: HashSet<String> = HashSet::new();
    for entry in arr {
        let d = validate_nested_keys(
            entry,
            &[
                "item_id",
                "title",
                "kind",
                "source_owner",
                "ownership_label",
                "start_at",
                "end_at",
                "due_at",
                "day_key",
                "time_label",
                "all_day",
                "status",
                "location",
                "local_tags",
                "is_editable",
                "is_recurring",
                "read_only_reason",
                "link_count",
                "has_internal_link",
            ],
            &["calendar_id", "calendar_item_id", "occurrence_index"],
        )?;
        let item_id = require_str(d, "item_id")?;
        validate_id_str(item_id, false, "invalid_payload_field")?;
        if !seen.insert(item_id.to_string()) {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "duplicate item_id in items",
            ));
        }
        let calendar_id = if d.contains_key("calendar_id") {
            Some(require_pos_i64(d, "calendar_id")?)
        } else {
            None
        };
        let calendar_item_id = if d.contains_key("calendar_item_id") {
            Some(require_pos_i64(d, "calendar_item_id")?)
        } else {
            None
        };
        let occurrence_index = if d.contains_key("occurrence_index") {
            Some(require_u64(d, "occurrence_index", 0, u32::MAX as u64)? as u32)
        } else {
            None
        };
        let title = require_str(d, "title")?;
        validate_text_str(title, 512, false, false, "invalid_payload_field")?;
        let kind = validate_enum_val(d, "kind", CALENDAR_ITEM_KINDS, "invalid_payload_field")?;
        let source_owner = require_str(d, "source_owner")?;
        validate_text_str(source_owner, 64, false, false, "invalid_payload_field")?;
        let ownership_label = require_str(d, "ownership_label")?;
        validate_text_str(ownership_label, 64, false, false, "invalid_payload_field")?;
        let start_at = require_str(d, "start_at")?;
        validate_text_str(start_at, 128, false, true, "invalid_payload_field")?;
        let end_at = require_str(d, "end_at")?;
        validate_text_str(end_at, 128, false, true, "invalid_payload_field")?;
        let due_at = require_str(d, "due_at")?;
        validate_text_str(due_at, 128, false, true, "invalid_payload_field")?;
        let day_key = require_str(d, "day_key")?;
        validate_text_str(day_key, 32, false, true, "invalid_payload_field")?;
        let time_label = require_str(d, "time_label")?;
        validate_text_str(time_label, 64, false, true, "invalid_payload_field")?;
        let status = require_str(d, "status")?;
        validate_text_str(status, 64, false, false, "invalid_payload_field")?;
        let location = require_str(d, "location")?;
        validate_text_str(location, 256, false, true, "invalid_payload_field")?;
        let read_only_reason = require_str(d, "read_only_reason")?;
        validate_text_str(read_only_reason, 128, false, true, "invalid_payload_field")?;
        out.push(CalendarItemRowPayload {
            item_id: item_id.to_string(),
            calendar_id,
            calendar_item_id,
            title: title.to_string(),
            kind: kind.to_string(),
            source_owner: source_owner.to_string(),
            ownership_label: ownership_label.to_string(),
            start_at: start_at.to_string(),
            end_at: end_at.to_string(),
            due_at: due_at.to_string(),
            day_key: day_key.to_string(),
            time_label: time_label.to_string(),
            all_day: require_bool(d, "all_day")?,
            status: status.to_string(),
            location: location.to_string(),
            local_tags: validate_string_array(&d["local_tags"], MAX_CALENDAR_TAGS, 128, false)?,
            is_editable: require_bool(d, "is_editable")?,
            is_recurring: require_bool(d, "is_recurring")?,
            occurrence_index,
            read_only_reason: read_only_reason.to_string(),
            link_count: require_u64(d, "link_count", 0, MAX_CALENDAR_LINKS as u64)? as u32,
            has_internal_link: require_bool(d, "has_internal_link")?,
        });
    }
    Ok(out)
}

fn parse_item_detail(raw: &Value) -> Result<CalendarItemDetailPayload, ProtocolError> {
    let d = validate_nested_keys(
        raw,
        &[
            "item_id",
            "calendar_name",
            "title",
            "kind",
            "source_owner",
            "ownership_label",
            "description",
            "location",
            "start_at",
            "end_at",
            "due_at",
            "time_label",
            "timezone",
            "all_day",
            "status",
            "local_tags",
            "is_editable",
            "is_recurring",
            "read_only_reason",
            "annotations",
            "links",
            "can_edit",
            "can_delete",
            "can_copy_local",
            "can_annotate",
            "can_edit_tags",
            "can_manage_links",
            "can_create_reminder",
            "can_open_link",
            "open_link_target_route",
            "open_link_label",
        ],
        &["calendar_id", "calendar_item_id", "occurrence_index"],
    )?;
    let item_id = require_str(d, "item_id")?;
    validate_id_str(item_id, false, "invalid_payload_field")?;
    let calendar_id = if d.contains_key("calendar_id") {
        Some(require_pos_i64(d, "calendar_id")?)
    } else {
        None
    };
    let calendar_item_id = if d.contains_key("calendar_item_id") {
        Some(require_pos_i64(d, "calendar_item_id")?)
    } else {
        None
    };
    let occurrence_index = if d.contains_key("occurrence_index") {
        Some(require_u64(d, "occurrence_index", 0, u32::MAX as u64)? as u32)
    } else {
        None
    };
    let calendar_name = require_str(d, "calendar_name")?;
    validate_text_str(calendar_name, 256, false, true, "invalid_payload_field")?;
    let title = require_str(d, "title")?;
    validate_text_str(title, 512, false, false, "invalid_payload_field")?;
    let kind = validate_enum_val(d, "kind", CALENDAR_ITEM_KINDS, "invalid_payload_field")?;
    let source_owner = require_str(d, "source_owner")?;
    validate_text_str(source_owner, 64, false, false, "invalid_payload_field")?;
    let ownership_label = require_str(d, "ownership_label")?;
    validate_text_str(ownership_label, 64, false, false, "invalid_payload_field")?;
    let description = require_str(d, "description")?;
    validate_text_str(
        description,
        MAX_CALENDAR_BODY_BYTES,
        true,
        true,
        "invalid_payload_field",
    )?;
    let location = require_str(d, "location")?;
    validate_text_str(location, 256, false, true, "invalid_payload_field")?;
    let start_at = require_str(d, "start_at")?;
    validate_text_str(start_at, 128, false, true, "invalid_payload_field")?;
    let end_at = require_str(d, "end_at")?;
    validate_text_str(end_at, 128, false, true, "invalid_payload_field")?;
    let due_at = require_str(d, "due_at")?;
    validate_text_str(due_at, 128, false, true, "invalid_payload_field")?;
    let time_label = require_str(d, "time_label")?;
    validate_text_str(time_label, 64, false, true, "invalid_payload_field")?;
    let timezone = require_str(d, "timezone")?;
    validate_text_str(timezone, 128, false, false, "invalid_payload_field")?;
    let status = require_str(d, "status")?;
    validate_text_str(status, 64, false, false, "invalid_payload_field")?;
    let read_only_reason = require_str(d, "read_only_reason")?;
    validate_text_str(read_only_reason, 128, false, true, "invalid_payload_field")?;

    let raw_anns = d["annotations"]
        .as_array()
        .ok_or_else(|| ProtocolError::new("invalid_payload_field", "annotations must be array"))?;
    if raw_anns.len() > MAX_CALENDAR_ANNOTATIONS {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "annotations exceeds limit",
        ));
    }
    let mut annotations = Vec::with_capacity(raw_anns.len());
    for entry in raw_anns {
        let a = validate_nested_keys(
            entry,
            &["annotation_id", "body", "tags", "created_at", "updated_at"],
            &[],
        )?;
        let body = require_str(a, "body")?;
        validate_text_str(
            body,
            MAX_CALENDAR_BODY_BYTES,
            true,
            true,
            "invalid_payload_field",
        )?;
        let created_at = require_str(a, "created_at")?;
        validate_text_str(created_at, 128, false, true, "invalid_payload_field")?;
        let updated_at = require_str(a, "updated_at")?;
        validate_text_str(updated_at, 128, false, true, "invalid_payload_field")?;
        annotations.push(CalendarAnnotationRowPayload {
            annotation_id: require_pos_i64(a, "annotation_id")?,
            body: body.to_string(),
            tags: validate_string_array(&a["tags"], MAX_CALENDAR_TAGS, 128, false)?,
            created_at: created_at.to_string(),
            updated_at: updated_at.to_string(),
        });
    }

    let raw_links = d["links"]
        .as_array()
        .ok_or_else(|| ProtocolError::new("invalid_payload_field", "links must be array"))?;
    if raw_links.len() > MAX_CALENDAR_LINKS {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "links exceeds limit",
        ));
    }
    let mut links = Vec::with_capacity(raw_links.len());
    for entry in raw_links {
        let l = validate_nested_keys(
            entry,
            &[
                "link_id",
                "target_type",
                "target_id",
                "label",
                "safe_internal",
            ],
            &[],
        )?;
        let link_id = l
            .get("link_id")
            .and_then(Value::as_i64)
            .filter(|&v| v >= 0)
            .ok_or_else(|| {
                ProtocolError::new("invalid_payload_field", "link_id must be non-negative i64")
            })?;
        let target_type = require_str(l, "target_type")?;
        validate_text_str(target_type, 100, false, false, "invalid_payload_field")?;
        let target_id = require_str(l, "target_id")?;
        validate_text_str(target_id, 300, false, false, "invalid_payload_field")?;
        let label = require_str(l, "label")?;
        validate_text_str(label, 256, false, true, "invalid_payload_field")?;
        links.push(CalendarLinkRowPayload {
            link_id,
            target_type: target_type.to_string(),
            target_id: target_id.to_string(),
            label: label.to_string(),
            safe_internal: require_bool(l, "safe_internal")?,
        });
    }

    let can_open_link = require_bool(d, "can_open_link")?;
    let route = require_str(d, "open_link_target_route")?;
    validate_text_str(route, 64, false, true, "invalid_payload_field")?;
    if !route.is_empty() && !CALENDAR_NAV_TARGET_ROUTES.contains(&route) {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "invalid open_link_target_route",
        ));
    }
    if can_open_link != !route.is_empty() {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "can_open_link must match presence of open_link_target_route",
        ));
    }
    let open_link_label = require_str(d, "open_link_label")?;
    validate_text_str(open_link_label, 256, false, true, "invalid_payload_field")?;

    Ok(CalendarItemDetailPayload {
        item_id: item_id.to_string(),
        calendar_id,
        calendar_item_id,
        calendar_name: calendar_name.to_string(),
        title: title.to_string(),
        kind: kind.to_string(),
        source_owner: source_owner.to_string(),
        ownership_label: ownership_label.to_string(),
        description: description.to_string(),
        location: location.to_string(),
        start_at: start_at.to_string(),
        end_at: end_at.to_string(),
        due_at: due_at.to_string(),
        time_label: time_label.to_string(),
        timezone: timezone.to_string(),
        all_day: require_bool(d, "all_day")?,
        status: status.to_string(),
        local_tags: validate_string_array(&d["local_tags"], MAX_CALENDAR_TAGS, 128, false)?,
        is_editable: require_bool(d, "is_editable")?,
        is_recurring: require_bool(d, "is_recurring")?,
        occurrence_index,
        read_only_reason: read_only_reason.to_string(),
        annotations,
        links,
        can_edit: require_bool(d, "can_edit")?,
        can_delete: require_bool(d, "can_delete")?,
        can_copy_local: require_bool(d, "can_copy_local")?,
        can_annotate: require_bool(d, "can_annotate")?,
        can_edit_tags: require_bool(d, "can_edit_tags")?,
        can_manage_links: require_bool(d, "can_manage_links")?,
        can_create_reminder: require_bool(d, "can_create_reminder")?,
        can_open_link,
        open_link_target_route: route.to_string(),
        open_link_label: open_link_label.to_string(),
    })
}

fn parse_day_buckets(
    raw: &Value,
    valid_item_ids: &HashSet<&str>,
) -> Result<Vec<CalendarDayBucketPayload>, ProtocolError> {
    let arr = raw
        .as_array()
        .ok_or_else(|| ProtocolError::new("invalid_payload_field", "day_buckets must be array"))?;
    if arr.len() > MAX_CALENDAR_DAY_BUCKETS {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "day_buckets exceeds limit",
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    for entry in arr {
        let b = validate_nested_keys(
            entry,
            &[
                "day",
                "in_month",
                "is_today",
                "is_anchor",
                "item_ids",
                "busy_minutes",
                "free_minutes",
                "all_day_count",
                "free_slots",
            ],
            &[],
        )?;
        let day = require_str(b, "day")?;
        validate_iso_date_str(day, "invalid_calendar_date")?;
        let raw_ids = b["item_ids"]
            .as_array()
            .ok_or_else(|| ProtocolError::new("invalid_payload_field", "item_ids must be array"))?;
        if raw_ids.len() > MAX_CALENDAR_ITEMS {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "bucket item_ids exceeds limit",
            ));
        }
        let mut item_ids = Vec::with_capacity(raw_ids.len());
        for raw_id in raw_ids {
            let iid = raw_id.as_str().ok_or_else(|| {
                ProtocolError::new("invalid_payload_field", "bucket item_id must be string")
            })?;
            validate_id_str(iid, false, "invalid_payload_field")?;
            if !valid_item_ids.contains(iid) {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "bucket item_id not in snapshot items",
                ));
            }
            item_ids.push(iid.to_string());
        }
        out.push(CalendarDayBucketPayload {
            day: day.to_string(),
            in_month: require_bool(b, "in_month")?,
            is_today: require_bool(b, "is_today")?,
            is_anchor: require_bool(b, "is_anchor")?,
            item_ids,
            busy_minutes: require_u64(b, "busy_minutes", 0, MAX_CALENDAR_DAY_MINUTES)? as u32,
            free_minutes: require_u64(b, "free_minutes", 0, MAX_CALENDAR_DAY_MINUTES)? as u32,
            all_day_count: require_u64(b, "all_day_count", 0, MAX_CALENDAR_ITEMS as u64)? as u32,
            free_slots: validate_string_array(
                &b["free_slots"],
                MAX_CALENDAR_FREE_SLOTS,
                128,
                false,
            )?,
        });
    }
    Ok(out)
}

fn parse_sync_overview(raw: &Value) -> Result<CalendarSyncOverviewPayload, ProtocolError> {
    let d = validate_nested_keys(
        raw,
        &[
            "accounts",
            "bindings",
            "sync_events",
            "discovered_calendars",
        ],
        &["selected_account_id", "selected_binding_id"],
    )?;

    let raw_accts = d["accounts"]
        .as_array()
        .ok_or_else(|| ProtocolError::new("invalid_payload_field", "accounts must be array"))?;
    if raw_accts.len() > MAX_CALENDAR_SYNC_ACCOUNTS {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "accounts exceeds limit",
        ));
    }
    let mut accounts = Vec::with_capacity(raw_accts.len());
    let mut acct_ids = HashSet::new();
    for entry in raw_accts {
        let a = validate_nested_keys(
            entry,
            &[
                "account_id",
                "provider",
                "display_name",
                "status",
                "server_url",
                "username",
                "revoked",
                "updated_at",
            ],
            &[],
        )?;
        let account_id = require_pos_i64(a, "account_id")?;
        acct_ids.insert(account_id);
        let provider = require_str(a, "provider")?;
        validate_text_str(provider, 64, false, false, "invalid_payload_field")?;
        let display_name = require_str(a, "display_name")?;
        validate_text_str(display_name, 256, false, false, "invalid_payload_field")?;
        let status = require_str(a, "status")?;
        validate_text_str(status, 64, false, false, "invalid_payload_field")?;
        let server_url = require_str(a, "server_url")?;
        validate_text_str(server_url, 512, false, true, "invalid_payload_field")?;
        let username = require_str(a, "username")?;
        validate_text_str(username, 256, false, true, "invalid_payload_field")?;
        let updated_at = require_str(a, "updated_at")?;
        validate_text_str(updated_at, 128, false, true, "invalid_payload_field")?;
        accounts.push(CalendarExternalAccountRowPayload {
            account_id,
            provider: provider.to_string(),
            display_name: display_name.to_string(),
            status: status.to_string(),
            server_url: server_url.to_string(),
            username: username.to_string(),
            revoked: require_bool(a, "revoked")?,
            updated_at: updated_at.to_string(),
        });
    }

    let raw_binds = d["bindings"]
        .as_array()
        .ok_or_else(|| ProtocolError::new("invalid_payload_field", "bindings must be array"))?;
    if raw_binds.len() > MAX_CALENDAR_SYNC_BINDINGS {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "bindings exceeds limit",
        ));
    }
    let mut bindings = Vec::with_capacity(raw_binds.len());
    let mut bind_ids = HashSet::new();
    for entry in raw_binds {
        let b = validate_nested_keys(
            entry,
            &[
                "binding_id",
                "account_id",
                "calendar_id",
                "remote_calendar_id",
                "remote_display_name",
                "sync_enabled",
                "last_sync_at",
                "last_error",
            ],
            &["sync_interval_minutes"],
        )?;
        let binding_id = require_pos_i64(b, "binding_id")?;
        bind_ids.insert(binding_id);
        let remote_calendar_id = require_str(b, "remote_calendar_id")?;
        validate_text_str(
            remote_calendar_id,
            512,
            false,
            false,
            "invalid_payload_field",
        )?;
        let remote_display_name = require_str(b, "remote_display_name")?;
        validate_text_str(
            remote_display_name,
            256,
            false,
            true,
            "invalid_payload_field",
        )?;
        let sync_interval_minutes = if b.contains_key("sync_interval_minutes") {
            Some(require_u64(b, "sync_interval_minutes", 1, u32::MAX as u64)? as u32)
        } else {
            None
        };
        let last_sync_at = require_str(b, "last_sync_at")?;
        validate_text_str(last_sync_at, 128, false, true, "invalid_payload_field")?;
        let last_error = require_str(b, "last_error")?;
        validate_text_str(last_error, 512, false, true, "invalid_payload_field")?;
        bindings.push(CalendarExternalBindingRowPayload {
            binding_id,
            account_id: require_pos_i64(b, "account_id")?,
            calendar_id: require_pos_i64(b, "calendar_id")?,
            remote_calendar_id: remote_calendar_id.to_string(),
            remote_display_name: remote_display_name.to_string(),
            sync_enabled: require_bool(b, "sync_enabled")?,
            sync_interval_minutes,
            last_sync_at: last_sync_at.to_string(),
            last_error: last_error.to_string(),
        });
    }

    let raw_evs = d["sync_events"]
        .as_array()
        .ok_or_else(|| ProtocolError::new("invalid_payload_field", "sync_events must be array"))?;
    if raw_evs.len() > MAX_CALENDAR_SYNC_EVENTS {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "sync_events exceeds limit",
        ));
    }
    let mut sync_events = Vec::with_capacity(raw_evs.len());
    for entry in raw_evs {
        let ev = validate_nested_keys(
            entry,
            &[
                "event_id",
                "event_type",
                "status",
                "items_seen",
                "items_upserted",
                "items_tombstoned",
                "error_message",
                "timestamp",
            ],
            &["binding_id", "account_id"],
        )?;
        let binding_id = if ev.contains_key("binding_id") {
            Some(require_pos_i64(ev, "binding_id")?)
        } else {
            None
        };
        let account_id = if ev.contains_key("account_id") {
            Some(require_pos_i64(ev, "account_id")?)
        } else {
            None
        };
        let event_type = require_str(ev, "event_type")?;
        validate_text_str(event_type, 64, false, false, "invalid_payload_field")?;
        let status = require_str(ev, "status")?;
        validate_text_str(status, 64, false, false, "invalid_payload_field")?;
        let error_message = require_str(ev, "error_message")?;
        validate_text_str(error_message, 512, false, true, "invalid_payload_field")?;
        let timestamp = require_str(ev, "timestamp")?;
        validate_text_str(timestamp, 128, false, true, "invalid_payload_field")?;
        sync_events.push(CalendarSyncEventRowPayload {
            event_id: require_pos_i64(ev, "event_id")?,
            binding_id,
            account_id,
            event_type: event_type.to_string(),
            status: status.to_string(),
            items_seen: require_u64(ev, "items_seen", 0, MAX_CALENDAR_COUNT)? as u32,
            items_upserted: require_u64(ev, "items_upserted", 0, MAX_CALENDAR_COUNT)? as u32,
            items_tombstoned: require_u64(ev, "items_tombstoned", 0, MAX_CALENDAR_COUNT)? as u32,
            error_message: error_message.to_string(),
            timestamp: timestamp.to_string(),
        });
    }

    let raw_disc = d["discovered_calendars"].as_array().ok_or_else(|| {
        ProtocolError::new(
            "invalid_payload_field",
            "discovered_calendars must be array",
        )
    })?;
    if raw_disc.len() > MAX_CALENDAR_DISCOVERED {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "discovered_calendars exceeds limit",
        ));
    }
    let mut discovered_calendars = Vec::with_capacity(raw_disc.len());
    for entry in raw_disc {
        let disc = validate_nested_keys(
            entry,
            &["account_id", "remote_calendar_id", "remote_display_name"],
            &[],
        )?;
        let remote_calendar_id = require_str(disc, "remote_calendar_id")?;
        validate_text_str(
            remote_calendar_id,
            512,
            false,
            false,
            "invalid_payload_field",
        )?;
        let remote_display_name = require_str(disc, "remote_display_name")?;
        validate_text_str(
            remote_display_name,
            256,
            false,
            true,
            "invalid_payload_field",
        )?;
        discovered_calendars.push(CalendarExternalDiscoveryRowPayload {
            account_id: require_pos_i64(disc, "account_id")?,
            remote_calendar_id: remote_calendar_id.to_string(),
            remote_display_name: remote_display_name.to_string(),
        });
    }

    let selected_account_id = if d.contains_key("selected_account_id") {
        let aid = require_pos_i64(d, "selected_account_id")?;
        if !acct_ids.contains(&aid) {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "selected_account_id not in accounts",
            ));
        }
        Some(aid)
    } else {
        None
    };
    let selected_binding_id = if d.contains_key("selected_binding_id") {
        let bid = require_pos_i64(d, "selected_binding_id")?;
        if !bind_ids.contains(&bid) {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "selected_binding_id not in bindings",
            ));
        }
        Some(bid)
    } else {
        None
    };

    Ok(CalendarSyncOverviewPayload {
        accounts,
        bindings,
        sync_events,
        discovered_calendars,
        selected_account_id,
        selected_binding_id,
    })
}

fn parse_navigation(raw: &Value) -> Result<CalendarNavigationTargetPayload, ProtocolError> {
    let d = validate_nested_keys(raw, &["target_route", "screen_context"], &[])?;
    let route = validate_enum_val(
        d,
        "target_route",
        CALENDAR_NAV_TARGET_ROUTES,
        "invalid_payload_field",
    )?;
    let ctx_obj = d["screen_context"].as_object().ok_or_else(|| {
        ProtocolError::new("invalid_payload_field", "screen_context must be object")
    })?;
    if ctx_obj.len() > MAX_CALENDAR_NAV_CONTEXT_ENTRIES {
        return Err(ProtocolError::new(
            "invalid_payload_field",
            "screen_context exceeds limit",
        ));
    }
    let mut screen_context = BTreeMap::new();
    for (k, v) in ctx_obj {
        validate_text_str(k, 64, false, false, "invalid_payload_field")?;
        let val = v.as_str().ok_or_else(|| {
            ProtocolError::new(
                "invalid_payload_field",
                "screen_context values must be string",
            )
        })?;
        validate_text_str(val, 300, false, false, "invalid_payload_field")?;
        screen_context.insert(k.clone(), val.to_string());
    }
    Ok(CalendarNavigationTargetPayload {
        target_route: route.to_string(),
        screen_context,
    })
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CalendarCommandRequest {
    pub action: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub view_mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub day: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub item_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub direction: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub query: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calendar_ids: Option<Vec<i64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub show_local: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub show_provider: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub show_scheduled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub show_events: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub show_todos: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anchor_date: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calendar_item_id: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timezone: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calendar_id: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub location: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub due_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub all_day: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rrule: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub occurrence_start: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_calendar_id: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub body: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tags: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub link_id: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub schedule_kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cron: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sync_op: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub account_id: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub binding_id: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remote_calendar_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remote_display_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
}

impl CalendarCommandRequest {
    pub fn from_payload_value(payload: &Value) -> Result<Self, ProtocolError> {
        let obj = payload.as_object().ok_or_else(|| {
            ProtocolError::new("invalid_payload", "payload must be a JSON object")
        })?;
        if !obj.contains_key("action") {
            return Err(ProtocolError::new(
                "missing_payload_field",
                "missing action field",
            ));
        }
        let action = validate_enum_val(obj, "action", CALENDAR_ACTIONS, "invalid_calendar_action")?;
        let mut req = Self {
            action: action.to_string(),
            ..Self::default()
        };

        match action {
            "refresh" | "jump_today" | "clear_filters" => {
                validate_payload_keys(payload, &["action"], &[])?;
            }
            "set_view" => {
                validate_payload_keys(payload, &["action", "view_mode"], &[])?;
                req.view_mode = Some(
                    validate_enum_val(
                        obj,
                        "view_mode",
                        CALENDAR_VIEW_MODES,
                        "invalid_calendar_view",
                    )?
                    .to_string(),
                );
            }
            "step_window" | "step_day" => {
                validate_payload_keys(payload, &["action", "delta"], &[])?;
                req.delta = Some(
                    validate_enum_val(obj, "delta", CALENDAR_DELTAS, "invalid_payload_field")?
                        .to_string(),
                );
            }
            "drill_into_day" => {
                validate_payload_keys(payload, &["action"], &["day"])?;
                if obj.contains_key("day") {
                    let day = require_str(obj, "day")?;
                    validate_iso_date_str(day, "invalid_calendar_date")?;
                    req.day = Some(day.to_string());
                }
            }
            "select_item" => {
                validate_payload_keys(payload, &["action", "item_id"], &[])?;
                let item_id = require_str(obj, "item_id")?;
                validate_id_str(item_id, false, "invalid_payload_field")?;
                req.item_id = Some(item_id.to_string());
            }
            "move_selection" => {
                validate_payload_keys(payload, &["action", "direction"], &[])?;
                req.direction = Some(
                    validate_enum_val(
                        obj,
                        "direction",
                        CALENDAR_DIRECTIONS,
                        "invalid_payload_field",
                    )?
                    .to_string(),
                );
            }
            "set_filter" => {
                validate_payload_keys(
                    payload,
                    &["action"],
                    &[
                        "query",
                        "calendar_ids",
                        "show_local",
                        "show_provider",
                        "show_scheduled",
                        "show_events",
                        "show_todos",
                    ],
                )?;
                let mut any = false;
                if obj.contains_key("query") {
                    let q = require_str(obj, "query")?;
                    validate_query_str(q)?;
                    req.query = Some(q.to_string());
                    any = true;
                }
                if let Some(raw_ids) = obj.get("calendar_ids") {
                    req.calendar_ids =
                        Some(validate_pos_i64_array(raw_ids, MAX_CALENDAR_CALENDARS)?);
                    any = true;
                }
                if obj.contains_key("show_local") {
                    req.show_local = Some(require_bool(obj, "show_local")?);
                    any = true;
                }
                if obj.contains_key("show_provider") {
                    req.show_provider = Some(require_bool(obj, "show_provider")?);
                    any = true;
                }
                if obj.contains_key("show_scheduled") {
                    req.show_scheduled = Some(require_bool(obj, "show_scheduled")?);
                    any = true;
                }
                if obj.contains_key("show_events") {
                    req.show_events = Some(require_bool(obj, "show_events")?);
                    any = true;
                }
                if obj.contains_key("show_todos") {
                    req.show_todos = Some(require_bool(obj, "show_todos")?);
                    any = true;
                }
                if !any {
                    return Err(ProtocolError::new(
                        "missing_payload_field",
                        "set_filter requires at least one filter field",
                    ));
                }
            }
            "switch_source" => {
                validate_payload_keys(payload, &["action", "source_mode"], &[])?;
                req.source_mode = Some(
                    validate_enum_val(
                        obj,
                        "source_mode",
                        CALENDAR_SOURCE_MODES,
                        "invalid_calendar_source",
                    )?
                    .to_string(),
                );
            }
            "apply_nav_context" => {
                validate_payload_keys(
                    payload,
                    &["action"],
                    &[
                        "view_mode",
                        "anchor_date",
                        "source_mode",
                        "item_id",
                        "calendar_item_id",
                    ],
                )?;
                if obj.contains_key("view_mode") {
                    req.view_mode = Some(
                        validate_enum_val(
                            obj,
                            "view_mode",
                            CALENDAR_VIEW_MODES,
                            "invalid_calendar_view",
                        )?
                        .to_string(),
                    );
                }
                if obj.contains_key("anchor_date") {
                    let ad = require_str(obj, "anchor_date")?;
                    validate_iso_date_str(ad, "invalid_calendar_date")?;
                    req.anchor_date = Some(ad.to_string());
                }
                if obj.contains_key("source_mode") {
                    req.source_mode = Some(
                        validate_enum_val(
                            obj,
                            "source_mode",
                            CALENDAR_SOURCE_MODES,
                            "invalid_calendar_source",
                        )?
                        .to_string(),
                    );
                }
                if obj.contains_key("item_id") {
                    let iid = require_str(obj, "item_id")?;
                    validate_id_str(iid, false, "invalid_payload_field")?;
                    req.item_id = Some(iid.to_string());
                }
                if obj.contains_key("calendar_item_id") {
                    req.calendar_item_id = Some(require_pos_i64(obj, "calendar_item_id")?);
                }
            }
            "create_calendar" => {
                validate_payload_keys(
                    payload,
                    &["action", "name"],
                    &["timezone", "description", "color"],
                )?;
                let name = require_str(obj, "name")?;
                validate_text_str(name, 200, false, false, "invalid_payload_field")?;
                if name.trim().is_empty() {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "calendar name must not be blank",
                    ));
                }
                req.name = Some(name.to_string());
                if obj.contains_key("timezone") {
                    let tz = require_str(obj, "timezone")?;
                    validate_text_str(tz, 128, false, false, "invalid_payload_field")?;
                    req.timezone = Some(tz.to_string());
                }
                if obj.contains_key("description") {
                    let desc = require_str(obj, "description")?;
                    validate_text_str(
                        desc,
                        MAX_CALENDAR_TEXT_BYTES,
                        false,
                        true,
                        "invalid_payload_field",
                    )?;
                    req.description = Some(desc.to_string());
                }
                if obj.contains_key("color") {
                    let color = require_str(obj, "color")?;
                    validate_text_str(color, 64, false, true, "invalid_payload_field")?;
                    req.color = Some(color.to_string());
                }
            }
            "create_item" => {
                validate_payload_keys(
                    payload,
                    &["action", "kind", "title"],
                    &[
                        "calendar_id",
                        "description",
                        "location",
                        "start_at",
                        "end_at",
                        "due_at",
                        "timezone",
                        "all_day",
                        "status",
                        "rrule",
                    ],
                )?;
                req.kind = Some(
                    validate_enum_val(obj, "kind", CALENDAR_ITEM_KINDS, "invalid_payload_field")?
                        .to_string(),
                );
                let title = require_str(obj, "title")?;
                validate_text_str(title, 500, false, false, "invalid_payload_field")?;
                if title.trim().is_empty() {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "title must not be blank",
                    ));
                }
                req.title = Some(title.to_string());
                if obj.contains_key("calendar_id") {
                    req.calendar_id = Some(require_pos_i64(obj, "calendar_id")?);
                }
                if obj.contains_key("description") {
                    let desc = require_str(obj, "description")?;
                    validate_text_str(
                        desc,
                        MAX_CALENDAR_BODY_BYTES,
                        true,
                        true,
                        "invalid_payload_field",
                    )?;
                    req.description = Some(desc.to_string());
                }
                if obj.contains_key("location") {
                    let loc = require_str(obj, "location")?;
                    validate_text_str(loc, 256, false, true, "invalid_payload_field")?;
                    req.location = Some(loc.to_string());
                }
                if obj.contains_key("start_at") {
                    let s = require_str(obj, "start_at")?;
                    validate_text_str(s, 128, false, false, "invalid_payload_field")?;
                    req.start_at = Some(s.to_string());
                }
                if obj.contains_key("end_at") {
                    let s = require_str(obj, "end_at")?;
                    validate_text_str(s, 128, false, false, "invalid_payload_field")?;
                    req.end_at = Some(s.to_string());
                }
                if obj.contains_key("due_at") {
                    let s = require_str(obj, "due_at")?;
                    validate_text_str(s, 128, false, false, "invalid_payload_field")?;
                    req.due_at = Some(s.to_string());
                }
                if obj.contains_key("timezone") {
                    let tz = require_str(obj, "timezone")?;
                    validate_text_str(tz, 128, false, false, "invalid_payload_field")?;
                    req.timezone = Some(tz.to_string());
                }
                if obj.contains_key("all_day") {
                    req.all_day = Some(require_bool(obj, "all_day")?);
                }
                if obj.contains_key("status") {
                    let st = require_str(obj, "status")?;
                    validate_text_str(st, 64, false, false, "invalid_payload_field")?;
                    req.status = Some(st.to_string());
                }
                if obj.contains_key("rrule") {
                    let rr = require_str(obj, "rrule")?;
                    validate_text_str(rr, 512, false, false, "invalid_payload_field")?;
                    req.rrule = Some(rr.to_string());
                }
            }
            "update_item" => {
                validate_payload_keys(
                    payload,
                    &["action", "calendar_item_id"],
                    &[
                        "scope",
                        "occurrence_start",
                        "title",
                        "description",
                        "location",
                        "start_at",
                        "end_at",
                        "due_at",
                        "timezone",
                        "all_day",
                        "status",
                    ],
                )?;
                req.calendar_item_id = Some(require_pos_i64(obj, "calendar_item_id")?);
                let scope = if obj.contains_key("scope") {
                    let sc = validate_enum_val(
                        obj,
                        "scope",
                        CALENDAR_EDIT_SCOPES,
                        "invalid_payload_field",
                    )?;
                    req.scope = Some(sc.to_string());
                    sc
                } else {
                    "series"
                };
                if obj.contains_key("occurrence_start") {
                    let occ = require_str(obj, "occurrence_start")?;
                    validate_text_str(occ, 128, false, false, "invalid_payload_field")?;
                    req.occurrence_start = Some(occ.to_string());
                }
                if matches!(scope, "single" | "following") && req.occurrence_start.is_none() {
                    return Err(ProtocolError::new(
                        "missing_payload_field",
                        "occurrence_start required for single/following edit",
                    ));
                }
                let mut has_patch = false;
                if obj.contains_key("title") {
                    let title = require_str(obj, "title")?;
                    validate_text_str(title, 500, false, false, "invalid_payload_field")?;
                    if title.trim().is_empty() {
                        return Err(ProtocolError::new(
                            "invalid_payload_field",
                            "title must not be blank",
                        ));
                    }
                    req.title = Some(title.to_string());
                    has_patch = true;
                }
                if obj.contains_key("description") {
                    let desc = require_str(obj, "description")?;
                    validate_text_str(
                        desc,
                        MAX_CALENDAR_BODY_BYTES,
                        true,
                        true,
                        "invalid_payload_field",
                    )?;
                    req.description = Some(desc.to_string());
                    has_patch = true;
                }
                if obj.contains_key("location") {
                    let loc = require_str(obj, "location")?;
                    validate_text_str(loc, 256, false, true, "invalid_payload_field")?;
                    req.location = Some(loc.to_string());
                    has_patch = true;
                }
                if obj.contains_key("start_at") {
                    let s = require_str(obj, "start_at")?;
                    validate_text_str(s, 128, false, false, "invalid_payload_field")?;
                    req.start_at = Some(s.to_string());
                    has_patch = true;
                }
                if obj.contains_key("end_at") {
                    let s = require_str(obj, "end_at")?;
                    validate_text_str(s, 128, false, false, "invalid_payload_field")?;
                    req.end_at = Some(s.to_string());
                    has_patch = true;
                }
                if obj.contains_key("due_at") {
                    let s = require_str(obj, "due_at")?;
                    validate_text_str(s, 128, false, false, "invalid_payload_field")?;
                    req.due_at = Some(s.to_string());
                    has_patch = true;
                }
                if obj.contains_key("timezone") {
                    let tz = require_str(obj, "timezone")?;
                    validate_text_str(tz, 128, false, false, "invalid_payload_field")?;
                    req.timezone = Some(tz.to_string());
                    has_patch = true;
                }
                if obj.contains_key("all_day") {
                    req.all_day = Some(require_bool(obj, "all_day")?);
                    has_patch = true;
                }
                if obj.contains_key("status") {
                    let st = require_str(obj, "status")?;
                    validate_text_str(st, 64, false, false, "invalid_payload_field")?;
                    req.status = Some(st.to_string());
                    has_patch = true;
                }
                if !has_patch {
                    return Err(ProtocolError::new(
                        "missing_payload_field",
                        "update_item requires at least one patch field",
                    ));
                }
            }
            "delete_item" => {
                validate_payload_keys(
                    payload,
                    &["action", "calendar_item_id"],
                    &["scope", "occurrence_start"],
                )?;
                req.calendar_item_id = Some(require_pos_i64(obj, "calendar_item_id")?);
                let scope = if obj.contains_key("scope") {
                    let sc = validate_enum_val(
                        obj,
                        "scope",
                        CALENDAR_DELETE_SCOPES,
                        "invalid_payload_field",
                    )?;
                    req.scope = Some(sc.to_string());
                    sc
                } else {
                    "series"
                };
                if obj.contains_key("occurrence_start") {
                    let occ = require_str(obj, "occurrence_start")?;
                    validate_text_str(occ, 128, false, false, "invalid_payload_field")?;
                    req.occurrence_start = Some(occ.to_string());
                }
                if scope == "single" && req.occurrence_start.is_none() {
                    return Err(ProtocolError::new(
                        "missing_payload_field",
                        "occurrence_start required for single delete",
                    ));
                }
            }
            "copy_item" => {
                validate_payload_keys(
                    payload,
                    &["action", "calendar_item_id"],
                    &["target_calendar_id", "title"],
                )?;
                req.calendar_item_id = Some(require_pos_i64(obj, "calendar_item_id")?);
                if obj.contains_key("target_calendar_id") {
                    req.target_calendar_id = Some(require_pos_i64(obj, "target_calendar_id")?);
                }
                if obj.contains_key("title") {
                    let title = require_str(obj, "title")?;
                    validate_text_str(title, 500, false, false, "invalid_payload_field")?;
                    if title.trim().is_empty() {
                        return Err(ProtocolError::new(
                            "invalid_payload_field",
                            "title must not be blank",
                        ));
                    }
                    req.title = Some(title.to_string());
                }
            }
            "add_annotation" => {
                validate_payload_keys(payload, &["action", "calendar_item_id", "body"], &["tags"])?;
                req.calendar_item_id = Some(require_pos_i64(obj, "calendar_item_id")?);
                let body = require_str(obj, "body")?;
                validate_text_str(
                    body,
                    MAX_CALENDAR_BODY_BYTES,
                    true,
                    false,
                    "invalid_payload_field",
                )?;
                if body.trim().is_empty() {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "annotation body must not be blank",
                    ));
                }
                req.body = Some(body.to_string());
                if let Some(raw_tags) = obj.get("tags") {
                    req.tags = Some(validate_string_array(
                        raw_tags,
                        MAX_CALENDAR_TAGS,
                        128,
                        false,
                    )?);
                }
            }
            "update_tags" => {
                validate_payload_keys(payload, &["action", "calendar_item_id", "tags"], &[])?;
                req.calendar_item_id = Some(require_pos_i64(obj, "calendar_item_id")?);
                req.tags = Some(validate_string_array(
                    &obj["tags"],
                    MAX_CALENDAR_TAGS,
                    128,
                    false,
                )?);
            }
            "create_link" => {
                validate_payload_keys(
                    payload,
                    &["action", "calendar_item_id", "target_type", "target_id"],
                    &["label"],
                )?;
                req.calendar_item_id = Some(require_pos_i64(obj, "calendar_item_id")?);
                req.target_type = Some(
                    validate_enum_val(
                        obj,
                        "target_type",
                        CALENDAR_SAFE_LINK_TARGETS,
                        "invalid_payload_field",
                    )?
                    .to_string(),
                );
                let tid = require_str(obj, "target_id")?;
                validate_text_str(tid, 300, false, false, "invalid_payload_field")?;
                req.target_id = Some(tid.to_string());
                if obj.contains_key("label") {
                    let lbl = require_str(obj, "label")?;
                    validate_text_str(lbl, 256, false, true, "invalid_payload_field")?;
                    req.label = Some(lbl.to_string());
                }
            }
            "delete_link" => {
                validate_payload_keys(payload, &["action", "calendar_item_id", "link_id"], &[])?;
                req.calendar_item_id = Some(require_pos_i64(obj, "calendar_item_id")?);
                req.link_id = Some(require_pos_i64(obj, "link_id")?);
            }
            "create_reminder" => {
                validate_payload_keys(
                    payload,
                    &["action", "calendar_item_id", "title"],
                    &["schedule_kind", "run_at", "cron", "timezone", "body"],
                )?;
                req.calendar_item_id = Some(require_pos_i64(obj, "calendar_item_id")?);
                let title = require_str(obj, "title")?;
                validate_text_str(title, 200, false, false, "invalid_payload_field")?;
                if title.trim().is_empty() {
                    return Err(ProtocolError::new(
                        "invalid_payload_field",
                        "reminder title must not be blank",
                    ));
                }
                req.title = Some(title.to_string());
                let sk = if obj.contains_key("schedule_kind") {
                    validate_enum_val(
                        obj,
                        "schedule_kind",
                        CALENDAR_REMINDER_SCHEDULE_KINDS,
                        "invalid_payload_field",
                    )?
                } else {
                    "one_time"
                };
                req.schedule_kind = Some(sk.to_string());
                if obj.contains_key("run_at") {
                    let r = require_str(obj, "run_at")?;
                    validate_text_str(r, 128, false, false, "invalid_payload_field")?;
                    req.run_at = Some(r.to_string());
                }
                if obj.contains_key("cron") {
                    let c = require_str(obj, "cron")?;
                    validate_text_str(c, 128, false, false, "invalid_payload_field")?;
                    req.cron = Some(c.to_string());
                }
                if obj.contains_key("timezone") {
                    let tz = require_str(obj, "timezone")?;
                    validate_text_str(tz, 128, false, false, "invalid_payload_field")?;
                    req.timezone = Some(tz.to_string());
                }
                if obj.contains_key("body") {
                    let b = require_str(obj, "body")?;
                    validate_text_str(
                        b,
                        MAX_CALENDAR_BODY_BYTES,
                        true,
                        true,
                        "invalid_payload_field",
                    )?;
                    req.body = Some(b.to_string());
                }
                if sk == "one_time" && req.run_at.is_none() {
                    return Err(ProtocolError::new(
                        "missing_payload_field",
                        "one_time reminder requires run_at",
                    ));
                }
                if sk == "recurring" && (req.cron.is_none() || req.timezone.is_none()) {
                    return Err(ProtocolError::new(
                        "missing_payload_field",
                        "recurring reminder requires cron and timezone",
                    ));
                }
            }
            "open_linked" => {
                validate_payload_keys(payload, &["action"], &["item_id"])?;
                if obj.contains_key("item_id") {
                    let iid = require_str(obj, "item_id")?;
                    validate_id_str(iid, false, "invalid_payload_field")?;
                    req.item_id = Some(iid.to_string());
                }
            }
            "sync_action" => {
                if !obj.contains_key("sync_op") {
                    return Err(ProtocolError::new(
                        "missing_payload_field",
                        "sync_action requires sync_op",
                    ));
                }
                let sync_op =
                    validate_enum_val(obj, "sync_op", CALENDAR_SYNC_OPS, "invalid_payload_field")?;
                req.sync_op = Some(sync_op.to_string());
                match sync_op {
                    "toggle_auto_sync" => {
                        validate_payload_keys(payload, &["action", "sync_op", "enabled"], &[])?;
                        req.enabled = Some(require_bool(obj, "enabled")?);
                    }
                    "select_account" | "verify_account" | "discover_account" | "revoke_account"
                    | "delete_account" => {
                        validate_payload_keys(payload, &["action", "sync_op", "account_id"], &[])?;
                        req.account_id = Some(require_pos_i64(obj, "account_id")?);
                    }
                    "bind_remote" => {
                        validate_payload_keys(
                            payload,
                            &[
                                "action",
                                "sync_op",
                                "account_id",
                                "calendar_id",
                                "remote_calendar_id",
                            ],
                            &["remote_display_name"],
                        )?;
                        req.account_id = Some(require_pos_i64(obj, "account_id")?);
                        req.calendar_id = Some(require_pos_i64(obj, "calendar_id")?);
                        let rid = require_str(obj, "remote_calendar_id")?;
                        validate_text_str(rid, 512, false, false, "invalid_payload_field")?;
                        req.remote_calendar_id = Some(rid.to_string());
                        if obj.contains_key("remote_display_name") {
                            let rdn = require_str(obj, "remote_display_name")?;
                            validate_text_str(rdn, 256, false, true, "invalid_payload_field")?;
                            req.remote_display_name = Some(rdn.to_string());
                        }
                    }
                    _ => {
                        validate_payload_keys(payload, &["action", "sync_op", "binding_id"], &[])?;
                        req.binding_id = Some(require_pos_i64(obj, "binding_id")?);
                    }
                }
            }
            _ => {
                return Err(ProtocolError::new(
                    "invalid_calendar_action",
                    format!("unknown calendar action: {action}"),
                ));
            }
        }
        Ok(req)
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        validate_envelope(msg, CONTROL_PROTOCOL_VERSION, "calendar.command.request")?;
        Self::from_payload_value(&msg.payload)
    }

    pub fn validate(&self) -> Result<(), ProtocolError> {
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        let _ = Self::from_payload_value(&payload)?;
        Ok(())
    }

    pub fn to_control_message(
        &self,
        request_id: String,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        let _ = Self::from_payload_value(&payload)?;
        Ok(ControlMessage {
            version: CONTROL_PROTOCOL_VERSION,
            message_type: "calendar.command.request".to_string(),
            request_id,
            deadline_ms,
            payload,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarCommandResponse {
    pub action: String,
    pub accepted: bool,
    pub revision: u64,
    pub status: String,
    pub message: String,
    pub severity: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<CalendarSnapshotResponse>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub navigation: Option<CalendarNavigationTargetPayload>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl CalendarCommandResponse {
    pub fn from_payload_value(payload: &Value) -> Result<Self, ProtocolError> {
        let obj = validate_nested_keys(
            payload,
            &[
                "action", "accepted", "revision", "status", "message", "severity",
            ],
            &["snapshot", "navigation", "reason"],
        )?;
        let action = validate_enum_val(obj, "action", CALENDAR_ACTIONS, "invalid_calendar_action")?
            .to_string();
        let accepted = require_bool(obj, "accepted")?;
        let revision = require_u64(obj, "revision", 0, u64::MAX)?;
        let status = validate_enum_val(obj, "status", CALENDAR_STATUSES, "invalid_payload_field")?
            .to_string();
        let message = require_str(obj, "message")?;
        validate_text_str(message, 512, false, true, "invalid_payload_field")?;
        let severity = validate_enum_val(
            obj,
            "severity",
            CALENDAR_SEVERITIES,
            "invalid_payload_field",
        )?
        .to_string();
        if accepted != (status == "ok") {
            return Err(ProtocolError::new(
                "invalid_payload_field",
                "accepted must match status == ok",
            ));
        }
        let snapshot = if let Some(raw_snap) = obj.get("snapshot") {
            let snap = CalendarSnapshotResponse::from_payload_value(raw_snap)?;
            if snap.revision != revision {
                return Err(ProtocolError::new(
                    "invalid_payload_field",
                    "snapshot revision mismatch",
                ));
            }
            Some(snap)
        } else {
            None
        };
        let navigation = if let Some(raw_nav) = obj.get("navigation") {
            Some(parse_navigation(raw_nav)?)
        } else {
            None
        };
        let reason = if obj.contains_key("reason") {
            let r = require_str(obj, "reason")?;
            validate_text_str(r, 512, false, false, "invalid_payload_field")?;
            Some(r.to_string())
        } else {
            None
        };
        Ok(Self {
            action,
            accepted,
            revision,
            status,
            message: message.to_string(),
            severity,
            snapshot,
            navigation,
            reason,
        })
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        validate_envelope(msg, CONTROL_PROTOCOL_VERSION, "calendar.command.response")?;
        Self::from_payload_value(&msg.payload)
    }

    pub fn to_control_message(&self, request_id: String) -> Result<ControlMessage, ProtocolError> {
        let payload = serde_json::to_value(self)
            .map_err(|err| ProtocolError::new("invalid_payload", err.to_string()))?;
        let _ = Self::from_payload_value(&payload)?;
        Ok(ControlMessage {
            version: CONTROL_PROTOCOL_VERSION,
            message_type: "calendar.command.response".to_string(),
            request_id,
            deadline_ms: None,
            payload,
        })
    }
}
