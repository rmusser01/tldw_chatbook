//! Strict v3 `watchlists.*` control protocol models (ADR-385 Step 2).
//!
//! Mirrored 1:1 with `tldw_chatbook/Subscriptions/protocol.py` and pinned by
//! shared golden fixtures under `Tests/fixtures/protocol/watchlists/`.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::protocol::{ControlMessage, ProtocolError, CONTROL_PROTOCOL_VERSION};

pub const WATCHLISTS_PROTOCOL_SCHEMA_VERSION: u64 = 1;

pub const MAX_WATCHLISTS_BUNDLES: usize = 100;
pub const MAX_WATCHLISTS_ITEMS: usize = 150;
pub const MAX_WATCHLISTS_SOURCES: usize = 150;
pub const MAX_WATCHLISTS_RUNS: usize = 100;
pub const MAX_WATCHLISTS_RULES: usize = 100;
pub const MAX_WATCHLISTS_NOTIFICATIONS: usize = 100;
pub const MAX_WATCHLISTS_BRIEFINGS: usize = 50;
pub const MAX_WATCHLISTS_TAGS: usize = 32;
pub const MAX_WATCHLISTS_WARNINGS: usize = 32;
pub const MAX_WATCHLISTS_CAPABILITY_NOTICES: usize = 32;
pub const MAX_WATCHLISTS_NAMES_PER_RUN: usize = 16;
pub const MAX_WATCHLISTS_COUNT: u64 = 1_000_000;
pub const MAX_WATCHLISTS_ID_BYTES: usize = 160;
pub const MAX_WATCHLISTS_QUERY_BYTES: usize = 256;
pub const MAX_WATCHLISTS_TEXT_BYTES: usize = 1024;
pub const MAX_WATCHLISTS_BODY_BYTES: usize = 8192;

pub const WATCHLISTS_SECTIONS: &[&str] = &[
    "items",
    "sources",
    "runs",
    "rules",
    "notifications",
    "artifacts",
    "overview",
];
pub const WATCHLISTS_BACKENDS: &[&str] = &["local", "server"];
pub const WATCHLISTS_SCOPE_KINDS: &[&str] = &[
    "all",
    "today",
    "starred",
    "unassigned",
    "watchlist",
    "source",
];
pub const WATCHLISTS_ITEM_STATUS_FILTERS: &[&str] =
    &["all", "unread", "reviewed", "ingested", "ignored", "error"];
pub const WATCHLISTS_MUTABLE_ITEM_STATUSES: &[&str] = &["new", "reviewed", "ingested", "ignored"];
pub const WATCHLISTS_RULE_CONDITIONS: &[&str] = &[
    "no_items",
    "error_rate_above",
    "items_below",
    "items_above",
    "run_failed",
];
pub const WATCHLISTS_RULE_SEVERITIES: &[&str] = &["info", "warning", "error", "critical"];
pub const WATCHLISTS_SOURCE_TYPES: &[&str] = &[
    "rss",
    "atom",
    "json_feed",
    "podcast",
    "url",
    "url_list",
    "sitemap",
    "api",
    "site",
    "forum",
];
pub const WATCHLISTS_ACTIONS: &[&str] = &[
    "refresh",
    "set_section",
    "switch_backend",
    "select_scope",
    "set_filter",
    "clear_filters",
    "move_selection",
    "select_row",
    "apply_nav_context",
    "set_item_status",
    "toggle_item_star",
    "mark_all_read",
    "undo_mark_all_read",
    "create_source",
    "update_source",
    "delete_source",
    "check_source_now",
    "create_watchlist",
    "rename_watchlist",
    "delete_watchlist",
    "assign_source_watchlist",
    "cancel_run",
    "create_rule",
    "toggle_rule",
    "delete_rule",
    "mark_notification_read",
    "dismiss_notification",
];
pub const WATCHLISTS_STATUSES: &[&str] = &["ok", "declined", "error"];
pub const WATCHLISTS_SEVERITIES: &[&str] = &["information", "warning", "error"];
pub const WATCHLISTS_DIRECTIONS: &[&str] = &["up", "down"];

fn err_field(detail: impl Into<String>) -> ProtocolError {
    ProtocolError::new("invalid_payload_field", detail)
}

fn validate_envelope<'a>(
    msg: &'a ControlMessage,
    expected_type: &str,
) -> Result<&'a Map<String, Value>, ProtocolError> {
    if msg.version != CONTROL_PROTOCOL_VERSION {
        return Err(ProtocolError::new(
            "unsupported_version",
            format!("expected protocol v{CONTROL_PROTOCOL_VERSION}"),
        ));
    }
    if msg.message_type != expected_type {
        return Err(ProtocolError::new(
            "unexpected_message_type",
            format!("expected {expected_type}, got {}", msg.message_type),
        ));
    }
    msg.payload
        .as_object()
        .ok_or_else(|| ProtocolError::new("invalid_payload", "payload must be an object"))
}

fn require_exact_keys<'a>(
    val: &'a Value,
    required: &[&str],
    optional: &[&str],
    non_object_code: &'static str,
) -> Result<&'a Map<String, Value>, ProtocolError> {
    let obj = val
        .as_object()
        .ok_or_else(|| ProtocolError::new(non_object_code, "expected JSON object"))?;
    for key in obj.keys() {
        let ks = key.as_str();
        if !required.contains(&ks) && !optional.contains(&ks) {
            return Err(ProtocolError::new(
                "unknown_payload_field",
                format!("unexpected field '{ks}'"),
            ));
        }
    }
    for req in required {
        if !obj.contains_key(*req) {
            return Err(err_field(format!("missing required field '{req}'")));
        }
    }
    Ok(obj)
}

fn require_exact_keys_map(
    obj: &Map<String, Value>,
    required: &[&str],
    optional: &[&str],
) -> Result<(), ProtocolError> {
    for key in obj.keys() {
        let ks = key.as_str();
        if !required.contains(&ks) && !optional.contains(&ks) {
            return Err(ProtocolError::new(
                "unknown_payload_field",
                format!("unexpected field '{ks}'"),
            ));
        }
    }
    for req in required {
        if !obj.contains_key(*req) {
            return Err(err_field(format!("missing required field '{req}'")));
        }
    }
    Ok(())
}

fn has_forbidden_control_chars(s: &str, allow_newlines: bool) -> bool {
    s.chars().any(|ch| {
        let code = ch as u32;
        if allow_newlines && ch == '\n' {
            return false;
        }
        code < 0x20 || code == 0x7F || (0x80..=0x9F).contains(&code)
    })
}

fn validate_bool_val(v: &Value) -> Result<bool, ProtocolError> {
    v.as_bool()
        .ok_or_else(|| err_field("expected boolean field"))
}

fn validate_u64_val(v: &Value, min: u64, max: u64) -> Result<u64, ProtocolError> {
    let n = v
        .as_u64()
        .ok_or_else(|| err_field("expected non-negative integer"))?;
    if n < min || n > max {
        return Err(err_field(format!(
            "integer {n} out of range [{min}, {max}]"
        )));
    }
    Ok(n)
}

fn validate_pos_i64_val(v: &Value) -> Result<i64, ProtocolError> {
    let n = v
        .as_i64()
        .ok_or_else(|| err_field("expected positive i64"))?;
    if n < 1 {
        return Err(err_field(format!("integer {n} must be >= 1")));
    }
    Ok(n)
}

fn validate_text_str(
    s: &str,
    max_bytes: usize,
    allow_empty: bool,
    allow_newlines: bool,
    code: &'static str,
) -> Result<String, ProtocolError> {
    if has_forbidden_control_chars(s, allow_newlines) {
        return Err(ProtocolError::new(code, "forbidden control character"));
    }
    if !allow_empty && s.trim().is_empty() {
        return Err(ProtocolError::new(code, "text must be non-empty"));
    }
    if s.len() > max_bytes {
        return Err(ProtocolError::new(
            code,
            format!("text exceeds {max_bytes} UTF-8 bytes"),
        ));
    }
    Ok(s.to_string())
}

fn validate_text_val(
    v: &Value,
    max_bytes: usize,
    allow_empty: bool,
    allow_newlines: bool,
) -> Result<String, ProtocolError> {
    let s = v
        .as_str()
        .ok_or_else(|| err_field("expected string field"))?;
    validate_text_str(
        s,
        max_bytes,
        allow_empty,
        allow_newlines,
        "invalid_payload_field",
    )
}

fn validate_id_val(v: &Value, allow_empty: bool) -> Result<String, ProtocolError> {
    validate_text_val(v, MAX_WATCHLISTS_ID_BYTES, allow_empty, false)
}

fn validate_enum_val(
    v: &Value,
    allowed: &[&str],
    code: &'static str,
) -> Result<String, ProtocolError> {
    let s = v
        .as_str()
        .ok_or_else(|| ProtocolError::new(code, "expected enum string"))?;
    if !allowed.contains(&s) {
        return Err(ProtocolError::new(
            code,
            format!("invalid enum value '{s}'"),
        ));
    }
    Ok(s.to_string())
}

fn validate_string_array(
    v: &Value,
    max_items: usize,
    max_bytes: usize,
    allow_empty_items: bool,
) -> Result<Vec<String>, ProtocolError> {
    let arr = v.as_array().ok_or_else(|| err_field("expected array"))?;
    if arr.len() > max_items {
        return Err(err_field("array exceeds max_items"));
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(validate_text_val(
            item,
            max_bytes,
            allow_empty_items,
            false,
        )?);
    }
    Ok(out)
}

fn validate_pos_i64_array(v: &Value, max_items: usize) -> Result<Vec<i64>, ProtocolError> {
    let arr = v.as_array().ok_or_else(|| err_field("expected array"))?;
    if arr.len() > max_items {
        return Err(err_field("array exceeds max_items"));
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(validate_pos_i64_val(item)?);
    }
    Ok(out)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchlistsSnapshotRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refresh: Option<bool>,
}

impl WatchlistsSnapshotRequest {
    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        let obj = validate_envelope(msg, "watchlists.snapshot.request")?;
        require_exact_keys_map(obj, &[], &["refresh"])?;
        let refresh = match obj.get("refresh") {
            Some(v) => Some(validate_bool_val(v)?),
            None => None,
        };
        Ok(Self { refresh })
    }

    pub fn to_control_message(
        &self,
        request_id: String,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        let mut payload = Map::new();
        if let Some(r) = self.refresh {
            payload.insert("refresh".into(), Value::Bool(r));
        }
        Ok(ControlMessage {
            version: CONTROL_PROTOCOL_VERSION,
            message_type: "watchlists.snapshot.request".into(),
            request_id,
            deadline_ms,
            payload: Value::Object(payload),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchlistsChangedEvent {
    pub revision: u64,
    pub backend: String,
    pub section: String,
    pub unread_items: u64,
    pub unread_notifications: u64,
}

impl WatchlistsChangedEvent {
    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        let obj = validate_envelope(msg, "watchlists.changed")?;
        require_exact_keys_map(
            obj,
            &[
                "revision",
                "backend",
                "section",
                "unread_items",
                "unread_notifications",
            ],
            &[],
        )?;
        Ok(Self {
            revision: validate_u64_val(&obj["revision"], 0, u64::MAX)?,
            backend: validate_enum_val(
                &obj["backend"],
                WATCHLISTS_BACKENDS,
                "invalid_watchlists_backend",
            )?,
            section: validate_enum_val(
                &obj["section"],
                WATCHLISTS_SECTIONS,
                "invalid_watchlists_section",
            )?,
            unread_items: validate_u64_val(&obj["unread_items"], 0, MAX_WATCHLISTS_COUNT)?,
            unread_notifications: validate_u64_val(
                &obj["unread_notifications"],
                0,
                MAX_WATCHLISTS_COUNT,
            )?,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchlistsCapabilityNoticePayload {
    pub operation_id: String,
    pub source: String,
    pub supported: bool,
    pub reason_code: String,
    pub user_message: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchlistsCapabilitiesPayload {
    pub local_available: bool,
    pub server_available: bool,
    pub server_configured: bool,
    pub can_switch_backend: bool,
    pub supports_items: bool,
    pub supports_bundles: bool,
    pub supports_notifications: bool,
    pub supports_briefings: bool,
    pub create_source_types: Vec<String>,
    pub notices: Vec<WatchlistsCapabilityNoticePayload>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchlistsFilterStatePayload {
    pub scope_kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub watchlist_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_id: Option<i64>,
    pub item_status: String,
    pub query: String,
    pub unread_notifications_only: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchlistBundleRowPayload {
    pub watchlist_id: i64,
    pub name: String,
    pub description: String,
    pub source_count: u64,
    pub unread_count: u64,
    pub is_active: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchlistItemRowPayload {
    pub item_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numeric_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_id: Option<i64>,
    pub source_name: String,
    pub title: String,
    pub url: String,
    pub author: String,
    pub status: String,
    pub is_flagged: bool,
    pub published_at: String,
    pub summary: String,
    pub queued_for_briefing: bool,
    pub alert_count: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchlistItemDetailPayload {
    pub item_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numeric_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_id: Option<i64>,
    pub source_name: String,
    pub title: String,
    pub url: String,
    pub author: String,
    pub status: String,
    pub is_flagged: bool,
    pub published_at: String,
    pub content_kind: String,
    pub content_format: String,
    pub content: String,
    pub diff_summary: String,
    pub queued_for_briefing: bool,
    pub alert_count: u64,
    pub can_update_status: bool,
    pub can_toggle_star: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchlistSourceRowPayload {
    pub item_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_id: Option<i64>,
    pub name: String,
    pub url: String,
    pub source_type: String,
    pub active: bool,
    pub paused: bool,
    pub status_summary: String,
    pub tags: Vec<String>,
    pub watchlist_ids: Vec<i64>,
    pub unread_count: u64,
    pub last_checked_at: String,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchlistRunRowPayload {
    pub item_id: String,
    pub run_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_id: Option<i64>,
    pub source_name: String,
    pub watchlist_names: Vec<String>,
    pub status: String,
    pub started_at: String,
    pub finished_at: String,
    pub duration: String,
    pub found_count: u64,
    pub processed_count: u64,
    pub filtered_count: u64,
    pub error_count: u64,
    pub error_msg: String,
    pub next_action: String,
    pub can_cancel: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchlistRunDetailPayload {
    pub item_id: String,
    pub run_id: String,
    pub status: String,
    pub source_name: String,
    pub duration: String,
    pub error_msg: String,
    pub next_action: String,
    pub log_text: String,
    pub truncated: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchlistAlertRuleRowPayload {
    pub item_id: String,
    pub rule_id: String,
    pub name: String,
    pub condition_type: String,
    pub severity: String,
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<i64>,
    pub updated_at: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchlistNotificationRowPayload {
    pub notification_id: i64,
    pub title: String,
    pub message: String,
    pub category: String,
    pub severity: String,
    pub is_read: bool,
    pub source_backend: String,
    pub created_at: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchlistBriefingRowPayload {
    pub briefing_id: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub watchlist_id: Option<i64>,
    pub watchlist_name: String,
    pub title: String,
    pub status: String,
    pub created_at: String,
    pub summary: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchlistsOverviewPayload {
    pub total_watchlists: u64,
    pub total_sources: u64,
    pub active_sources: u64,
    pub paused_sources: u64,
    pub unread_items: u64,
    pub starred_items: u64,
    pub total_runs: u64,
    pub failed_runs: u64,
    pub active_rules: u64,
    pub unread_notifications: u64,
    pub total_briefings: u64,
    pub can_undo_mark_all_read: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchlistsSnapshotResponse {
    pub schema_version: u64,
    pub revision: u64,
    pub backend: String,
    pub section: String,
    pub header_line: String,
    pub status_line: String,
    pub partial: bool,
    pub error_message: String,
    pub warnings: Vec<String>,
    pub filters: WatchlistsFilterStatePayload,
    pub capabilities: WatchlistsCapabilitiesPayload,
    pub watchlists: Vec<WatchlistBundleRowPayload>,
    pub items: Vec<WatchlistItemRowPayload>,
    pub selected_item_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_item: Option<WatchlistItemDetailPayload>,
    pub sources: Vec<WatchlistSourceRowPayload>,
    pub selected_source_id: String,
    pub runs: Vec<WatchlistRunRowPayload>,
    pub selected_run_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_run_detail: Option<WatchlistRunDetailPayload>,
    pub rules: Vec<WatchlistAlertRuleRowPayload>,
    pub selected_rule_id: String,
    pub notifications: Vec<WatchlistNotificationRowPayload>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_notification_id: Option<i64>,
    pub briefings: Vec<WatchlistBriefingRowPayload>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_briefing_id: Option<i64>,
    pub selected_briefing_body: String,
    pub overview: WatchlistsOverviewPayload,
    pub truncated: bool,
}

impl WatchlistsSnapshotResponse {
    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        let obj = validate_envelope(msg, "watchlists.snapshot.response")?;
        Self::from_payload_map(obj)
    }

    pub fn from_payload_value(val: &Value) -> Result<Self, ProtocolError> {
        let obj = val
            .as_object()
            .ok_or_else(|| err_field("snapshot must be a JSON object"))?;
        Self::from_payload_map(obj)
    }

    pub fn from_payload_map(obj: &Map<String, Value>) -> Result<Self, ProtocolError> {
        require_exact_keys_map(
            obj,
            &[
                "schema_version",
                "revision",
                "backend",
                "section",
                "header_line",
                "status_line",
                "partial",
                "error_message",
                "warnings",
                "filters",
                "capabilities",
                "watchlists",
                "items",
                "selected_item_id",
                "sources",
                "selected_source_id",
                "runs",
                "selected_run_id",
                "rules",
                "selected_rule_id",
                "notifications",
                "briefings",
                "selected_briefing_body",
                "overview",
                "truncated",
            ],
            &[
                "selected_item",
                "selected_run_detail",
                "selected_notification_id",
                "selected_briefing_id",
            ],
        )?;

        let schema_version = validate_u64_val(&obj["schema_version"], 1, 1)?;
        let revision = validate_u64_val(&obj["revision"], 0, u64::MAX)?;
        let backend = validate_enum_val(
            &obj["backend"],
            WATCHLISTS_BACKENDS,
            "invalid_watchlists_backend",
        )?;
        let section = validate_enum_val(
            &obj["section"],
            WATCHLISTS_SECTIONS,
            "invalid_watchlists_section",
        )?;
        let header_line = validate_text_val(&obj["header_line"], 512, true, false)?;
        let status_line = validate_text_val(&obj["status_line"], 512, true, false)?;
        let partial = validate_bool_val(&obj["partial"])?;
        let error_message = validate_text_val(&obj["error_message"], 512, true, false)?;
        let warnings =
            validate_string_array(&obj["warnings"], MAX_WATCHLISTS_WARNINGS, 512, false)?;
        let filters = parse_filters(&obj["filters"])?;
        let capabilities = parse_capabilities(&obj["capabilities"])?;
        let watchlists = parse_watchlists(&obj["watchlists"])?;
        let items = parse_items(&obj["items"])?;
        let selected_item_id = validate_id_val(&obj["selected_item_id"], true)?;
        if !selected_item_id.is_empty() && !items.iter().any(|i| i.item_id == selected_item_id) {
            return Err(err_field("selected_item_id not in items"));
        }
        let selected_item = match obj.get("selected_item") {
            Some(v) => {
                let det = parse_item_detail(v)?;
                if det.item_id != selected_item_id {
                    return Err(err_field("selected_item.item_id mismatch"));
                }
                Some(det)
            }
            None => None,
        };

        let sources = parse_sources(&obj["sources"])?;
        let selected_source_id = validate_id_val(&obj["selected_source_id"], true)?;
        if !selected_source_id.is_empty()
            && !sources.iter().any(|s| s.item_id == selected_source_id)
        {
            return Err(err_field("selected_source_id not in sources"));
        }

        let runs = parse_runs(&obj["runs"])?;
        let selected_run_id = validate_id_val(&obj["selected_run_id"], true)?;
        if !selected_run_id.is_empty() && !runs.iter().any(|r| r.item_id == selected_run_id) {
            return Err(err_field("selected_run_id not in runs"));
        }
        let selected_run_detail = match obj.get("selected_run_detail") {
            Some(v) => {
                let rd = parse_run_detail(v)?;
                if rd.item_id != selected_run_id {
                    return Err(err_field("selected_run_detail.item_id mismatch"));
                }
                Some(rd)
            }
            None => None,
        };

        let rules = parse_rules(&obj["rules"])?;
        let selected_rule_id = validate_id_val(&obj["selected_rule_id"], true)?;
        if !selected_rule_id.is_empty() && !rules.iter().any(|r| r.item_id == selected_rule_id) {
            return Err(err_field("selected_rule_id not in rules"));
        }

        let notifications = parse_notifications(&obj["notifications"])?;
        let selected_notification_id = match obj.get("selected_notification_id") {
            Some(v) => {
                let nid = validate_pos_i64_val(v)?;
                if !notifications.iter().any(|n| n.notification_id == nid) {
                    return Err(err_field("selected_notification_id not in notifications"));
                }
                Some(nid)
            }
            None => None,
        };

        let briefings = parse_briefings(&obj["briefings"])?;
        let selected_briefing_id = match obj.get("selected_briefing_id") {
            Some(v) => {
                let bid = validate_pos_i64_val(v)?;
                if !briefings.iter().any(|b| b.briefing_id == bid) {
                    return Err(err_field("selected_briefing_id not in briefings"));
                }
                Some(bid)
            }
            None => None,
        };
        let selected_briefing_body = validate_text_val(
            &obj["selected_briefing_body"],
            MAX_WATCHLISTS_BODY_BYTES,
            true,
            true,
        )?;
        if selected_briefing_id.is_none() && !selected_briefing_body.is_empty() {
            return Err(err_field(
                "selected_briefing_body must be empty when selected_briefing_id is absent",
            ));
        }
        let overview = parse_overview(&obj["overview"])?;
        let truncated = validate_bool_val(&obj["truncated"])?;

        Ok(Self {
            schema_version,
            revision,
            backend,
            section,
            header_line,
            status_line,
            partial,
            error_message,
            warnings,
            filters,
            capabilities,
            watchlists,
            items,
            selected_item_id,
            selected_item,
            sources,
            selected_source_id,
            runs,
            selected_run_id,
            selected_run_detail,
            rules,
            selected_rule_id,
            notifications,
            selected_notification_id,
            briefings,
            selected_briefing_id,
            selected_briefing_body,
            overview,
            truncated,
        })
    }
}

fn parse_filters(val: &Value) -> Result<WatchlistsFilterStatePayload, ProtocolError> {
    let d = require_exact_keys(
        val,
        &[
            "scope_kind",
            "item_status",
            "query",
            "unread_notifications_only",
        ],
        &["watchlist_id", "source_id"],
        "invalid_payload_field",
    )?;
    Ok(WatchlistsFilterStatePayload {
        scope_kind: validate_enum_val(
            &d["scope_kind"],
            WATCHLISTS_SCOPE_KINDS,
            "invalid_payload_field",
        )?,
        watchlist_id: d
            .get("watchlist_id")
            .map(validate_pos_i64_val)
            .transpose()?,
        source_id: d.get("source_id").map(validate_pos_i64_val).transpose()?,
        item_status: validate_enum_val(
            &d["item_status"],
            WATCHLISTS_ITEM_STATUS_FILTERS,
            "invalid_payload_field",
        )?,
        query: validate_text_val(&d["query"], MAX_WATCHLISTS_QUERY_BYTES, true, false)?,
        unread_notifications_only: validate_bool_val(&d["unread_notifications_only"])?,
    })
}

fn parse_capabilities(val: &Value) -> Result<WatchlistsCapabilitiesPayload, ProtocolError> {
    let d = require_exact_keys(
        val,
        &[
            "local_available",
            "server_available",
            "server_configured",
            "can_switch_backend",
            "supports_items",
            "supports_bundles",
            "supports_notifications",
            "supports_briefings",
            "create_source_types",
            "notices",
        ],
        &[],
        "invalid_payload_field",
    )?;
    let types_arr = d["create_source_types"]
        .as_array()
        .ok_or_else(|| err_field("expected create_source_types array"))?;
    if types_arr.len() > 16 {
        return Err(err_field("create_source_types exceeds limit"));
    }
    let mut create_source_types = Vec::with_capacity(types_arr.len());
    for t in types_arr {
        create_source_types.push(validate_enum_val(
            t,
            WATCHLISTS_SOURCE_TYPES,
            "invalid_payload_field",
        )?);
    }
    let notices_arr = d["notices"]
        .as_array()
        .ok_or_else(|| err_field("expected notices array"))?;
    if notices_arr.len() > MAX_WATCHLISTS_CAPABILITY_NOTICES {
        return Err(err_field("notices exceeds limit"));
    }
    let mut notices = Vec::with_capacity(notices_arr.len());
    for n in notices_arr {
        let nd = require_exact_keys(
            n,
            &[
                "operation_id",
                "source",
                "supported",
                "reason_code",
                "user_message",
            ],
            &[],
            "invalid_payload_field",
        )?;
        notices.push(WatchlistsCapabilityNoticePayload {
            operation_id: validate_text_val(&nd["operation_id"], 128, false, false)?,
            source: validate_enum_val(
                &nd["source"],
                WATCHLISTS_BACKENDS,
                "invalid_watchlists_backend",
            )?,
            supported: validate_bool_val(&nd["supported"])?,
            reason_code: validate_text_val(&nd["reason_code"], 64, true, false)?,
            user_message: validate_text_val(&nd["user_message"], 512, true, false)?,
        });
    }
    Ok(WatchlistsCapabilitiesPayload {
        local_available: validate_bool_val(&d["local_available"])?,
        server_available: validate_bool_val(&d["server_available"])?,
        server_configured: validate_bool_val(&d["server_configured"])?,
        can_switch_backend: validate_bool_val(&d["can_switch_backend"])?,
        supports_items: validate_bool_val(&d["supports_items"])?,
        supports_bundles: validate_bool_val(&d["supports_bundles"])?,
        supports_notifications: validate_bool_val(&d["supports_notifications"])?,
        supports_briefings: validate_bool_val(&d["supports_briefings"])?,
        create_source_types,
        notices,
    })
}

fn parse_watchlists(val: &Value) -> Result<Vec<WatchlistBundleRowPayload>, ProtocolError> {
    let arr = val
        .as_array()
        .ok_or_else(|| err_field("expected watchlists array"))?;
    if arr.len() > MAX_WATCHLISTS_BUNDLES {
        return Err(err_field("watchlists exceeds limit"));
    }
    let mut out = Vec::with_capacity(arr.len());
    let mut seen = HashSet::new();
    for row in arr {
        let d = require_exact_keys(
            row,
            &[
                "watchlist_id",
                "name",
                "description",
                "source_count",
                "unread_count",
                "is_active",
            ],
            &[],
            "invalid_payload_field",
        )?;
        let wid = validate_pos_i64_val(&d["watchlist_id"])?;
        if !seen.insert(wid) {
            return Err(err_field("duplicate watchlist_id"));
        }
        out.push(WatchlistBundleRowPayload {
            watchlist_id: wid,
            name: validate_text_val(&d["name"], 200, false, false)?,
            description: validate_text_val(&d["description"], 512, true, false)?,
            source_count: validate_u64_val(&d["source_count"], 0, MAX_WATCHLISTS_COUNT)?,
            unread_count: validate_u64_val(&d["unread_count"], 0, MAX_WATCHLISTS_COUNT)?,
            is_active: validate_bool_val(&d["is_active"])?,
        });
    }
    Ok(out)
}

fn parse_items(val: &Value) -> Result<Vec<WatchlistItemRowPayload>, ProtocolError> {
    let arr = val
        .as_array()
        .ok_or_else(|| err_field("expected items array"))?;
    if arr.len() > MAX_WATCHLISTS_ITEMS {
        return Err(err_field("items exceeds limit"));
    }
    let mut out = Vec::with_capacity(arr.len());
    let mut seen = HashSet::new();
    for row in arr {
        let d = require_exact_keys(
            row,
            &[
                "item_id",
                "source_name",
                "title",
                "url",
                "author",
                "status",
                "is_flagged",
                "published_at",
                "summary",
                "queued_for_briefing",
                "alert_count",
            ],
            &["numeric_id", "source_id"],
            "invalid_payload_field",
        )?;
        let iid = validate_id_val(&d["item_id"], false)?;
        if !seen.insert(iid.clone()) {
            return Err(err_field("duplicate item_id"));
        }
        out.push(WatchlistItemRowPayload {
            item_id: iid,
            numeric_id: d.get("numeric_id").map(validate_pos_i64_val).transpose()?,
            source_id: d.get("source_id").map(validate_pos_i64_val).transpose()?,
            source_name: validate_text_val(&d["source_name"], 256, true, false)?,
            title: validate_text_val(&d["title"], 512, false, false)?,
            url: validate_text_val(&d["url"], 1024, true, false)?,
            author: validate_text_val(&d["author"], 160, true, false)?,
            status: validate_text_val(&d["status"], 32, false, false)?,
            is_flagged: validate_bool_val(&d["is_flagged"])?,
            published_at: validate_text_val(&d["published_at"], 64, true, false)?,
            summary: validate_text_val(&d["summary"], 512, true, false)?,
            queued_for_briefing: validate_bool_val(&d["queued_for_briefing"])?,
            alert_count: validate_u64_val(&d["alert_count"], 0, MAX_WATCHLISTS_COUNT)?,
        });
    }
    Ok(out)
}

fn parse_item_detail(val: &Value) -> Result<WatchlistItemDetailPayload, ProtocolError> {
    let d = require_exact_keys(
        val,
        &[
            "item_id",
            "source_name",
            "title",
            "url",
            "author",
            "status",
            "is_flagged",
            "published_at",
            "content_kind",
            "content_format",
            "content",
            "diff_summary",
            "queued_for_briefing",
            "alert_count",
            "can_update_status",
            "can_toggle_star",
        ],
        &["numeric_id", "source_id"],
        "invalid_payload_field",
    )?;
    Ok(WatchlistItemDetailPayload {
        item_id: validate_id_val(&d["item_id"], false)?,
        numeric_id: d.get("numeric_id").map(validate_pos_i64_val).transpose()?,
        source_id: d.get("source_id").map(validate_pos_i64_val).transpose()?,
        source_name: validate_text_val(&d["source_name"], 256, true, false)?,
        title: validate_text_val(&d["title"], 512, false, false)?,
        url: validate_text_val(&d["url"], 1024, true, false)?,
        author: validate_text_val(&d["author"], 160, true, false)?,
        status: validate_text_val(&d["status"], 32, false, false)?,
        is_flagged: validate_bool_val(&d["is_flagged"])?,
        published_at: validate_text_val(&d["published_at"], 64, true, false)?,
        content_kind: validate_text_val(&d["content_kind"], 32, false, false)?,
        content_format: validate_text_val(&d["content_format"], 32, false, false)?,
        content: validate_text_val(&d["content"], MAX_WATCHLISTS_BODY_BYTES, true, true)?,
        diff_summary: validate_text_val(&d["diff_summary"], 2048, true, true)?,
        queued_for_briefing: validate_bool_val(&d["queued_for_briefing"])?,
        alert_count: validate_u64_val(&d["alert_count"], 0, MAX_WATCHLISTS_COUNT)?,
        can_update_status: validate_bool_val(&d["can_update_status"])?,
        can_toggle_star: validate_bool_val(&d["can_toggle_star"])?,
    })
}

fn parse_sources(val: &Value) -> Result<Vec<WatchlistSourceRowPayload>, ProtocolError> {
    let arr = val
        .as_array()
        .ok_or_else(|| err_field("expected sources array"))?;
    if arr.len() > MAX_WATCHLISTS_SOURCES {
        return Err(err_field("sources exceeds limit"));
    }
    let mut out = Vec::with_capacity(arr.len());
    let mut seen = HashSet::new();
    for row in arr {
        let d = require_exact_keys(
            row,
            &[
                "item_id",
                "name",
                "url",
                "source_type",
                "active",
                "paused",
                "status_summary",
                "tags",
                "watchlist_ids",
                "unread_count",
                "last_checked_at",
                "description",
            ],
            &["source_id"],
            "invalid_payload_field",
        )?;
        let sid = validate_id_val(&d["item_id"], false)?;
        if !seen.insert(sid.clone()) {
            return Err(err_field("duplicate source item_id"));
        }
        out.push(WatchlistSourceRowPayload {
            item_id: sid,
            source_id: d.get("source_id").map(validate_pos_i64_val).transpose()?,
            name: validate_text_val(&d["name"], 256, false, false)?,
            url: validate_text_val(&d["url"], 1024, true, false)?,
            source_type: validate_text_val(&d["source_type"], 32, false, false)?,
            active: validate_bool_val(&d["active"])?,
            paused: validate_bool_val(&d["paused"])?,
            status_summary: validate_text_val(&d["status_summary"], 64, false, false)?,
            tags: validate_string_array(&d["tags"], MAX_WATCHLISTS_TAGS, 64, false)?,
            watchlist_ids: validate_pos_i64_array(&d["watchlist_ids"], MAX_WATCHLISTS_BUNDLES)?,
            unread_count: validate_u64_val(&d["unread_count"], 0, MAX_WATCHLISTS_COUNT)?,
            last_checked_at: validate_text_val(&d["last_checked_at"], 64, true, false)?,
            description: validate_text_val(&d["description"], 512, true, false)?,
        });
    }
    Ok(out)
}

fn parse_runs(val: &Value) -> Result<Vec<WatchlistRunRowPayload>, ProtocolError> {
    let arr = val
        .as_array()
        .ok_or_else(|| err_field("expected runs array"))?;
    if arr.len() > MAX_WATCHLISTS_RUNS {
        return Err(err_field("runs exceeds limit"));
    }
    let mut out = Vec::with_capacity(arr.len());
    let mut seen = HashSet::new();
    for row in arr {
        let d = require_exact_keys(
            row,
            &[
                "item_id",
                "run_id",
                "source_name",
                "watchlist_names",
                "status",
                "started_at",
                "finished_at",
                "duration",
                "found_count",
                "processed_count",
                "filtered_count",
                "error_count",
                "error_msg",
                "next_action",
                "can_cancel",
            ],
            &["source_id"],
            "invalid_payload_field",
        )?;
        let rid = validate_id_val(&d["item_id"], false)?;
        if !seen.insert(rid.clone()) {
            return Err(err_field("duplicate run item_id"));
        }
        out.push(WatchlistRunRowPayload {
            item_id: rid,
            run_id: validate_text_val(&d["run_id"], 64, false, false)?,
            source_id: d.get("source_id").map(validate_pos_i64_val).transpose()?,
            source_name: validate_text_val(&d["source_name"], 256, true, false)?,
            watchlist_names: validate_string_array(
                &d["watchlist_names"],
                MAX_WATCHLISTS_NAMES_PER_RUN,
                128,
                false,
            )?,
            status: validate_text_val(&d["status"], 32, false, false)?,
            started_at: validate_text_val(&d["started_at"], 64, true, false)?,
            finished_at: validate_text_val(&d["finished_at"], 64, true, false)?,
            duration: validate_text_val(&d["duration"], 32, true, false)?,
            found_count: validate_u64_val(&d["found_count"], 0, MAX_WATCHLISTS_COUNT)?,
            processed_count: validate_u64_val(&d["processed_count"], 0, MAX_WATCHLISTS_COUNT)?,
            filtered_count: validate_u64_val(&d["filtered_count"], 0, MAX_WATCHLISTS_COUNT)?,
            error_count: validate_u64_val(&d["error_count"], 0, MAX_WATCHLISTS_COUNT)?,
            error_msg: validate_text_val(&d["error_msg"], 512, true, false)?,
            next_action: validate_text_val(&d["next_action"], 256, true, false)?,
            can_cancel: validate_bool_val(&d["can_cancel"])?,
        });
    }
    Ok(out)
}

fn parse_run_detail(val: &Value) -> Result<WatchlistRunDetailPayload, ProtocolError> {
    let d = require_exact_keys(
        val,
        &[
            "item_id",
            "run_id",
            "status",
            "source_name",
            "duration",
            "error_msg",
            "next_action",
            "log_text",
            "truncated",
        ],
        &[],
        "invalid_payload_field",
    )?;
    Ok(WatchlistRunDetailPayload {
        item_id: validate_id_val(&d["item_id"], false)?,
        run_id: validate_text_val(&d["run_id"], 64, false, false)?,
        status: validate_text_val(&d["status"], 32, false, false)?,
        source_name: validate_text_val(&d["source_name"], 256, true, false)?,
        duration: validate_text_val(&d["duration"], 32, true, false)?,
        error_msg: validate_text_val(&d["error_msg"], 512, true, false)?,
        next_action: validate_text_val(&d["next_action"], 256, true, false)?,
        log_text: validate_text_val(&d["log_text"], 4096, true, true)?,
        truncated: validate_bool_val(&d["truncated"])?,
    })
}

fn parse_rules(val: &Value) -> Result<Vec<WatchlistAlertRuleRowPayload>, ProtocolError> {
    let arr = val
        .as_array()
        .ok_or_else(|| err_field("expected rules array"))?;
    if arr.len() > MAX_WATCHLISTS_RULES {
        return Err(err_field("rules exceeds limit"));
    }
    let mut out = Vec::with_capacity(arr.len());
    let mut seen = HashSet::new();
    for row in arr {
        let d = require_exact_keys(
            row,
            &[
                "item_id",
                "rule_id",
                "name",
                "condition_type",
                "severity",
                "enabled",
                "updated_at",
            ],
            &["job_id"],
            "invalid_payload_field",
        )?;
        let rid = validate_id_val(&d["item_id"], false)?;
        if !seen.insert(rid.clone()) {
            return Err(err_field("duplicate rule item_id"));
        }
        out.push(WatchlistAlertRuleRowPayload {
            item_id: rid,
            rule_id: validate_text_val(&d["rule_id"], 64, false, false)?,
            name: validate_text_val(&d["name"], 200, false, false)?,
            condition_type: validate_text_val(&d["condition_type"], 64, false, false)?,
            severity: validate_text_val(&d["severity"], 32, false, false)?,
            enabled: validate_bool_val(&d["enabled"])?,
            job_id: d.get("job_id").map(validate_pos_i64_val).transpose()?,
            updated_at: validate_text_val(&d["updated_at"], 64, true, false)?,
        });
    }
    Ok(out)
}

fn parse_notifications(val: &Value) -> Result<Vec<WatchlistNotificationRowPayload>, ProtocolError> {
    let arr = val
        .as_array()
        .ok_or_else(|| err_field("expected notifications array"))?;
    if arr.len() > MAX_WATCHLISTS_NOTIFICATIONS {
        return Err(err_field("notifications exceeds limit"));
    }
    let mut out = Vec::with_capacity(arr.len());
    let mut seen = HashSet::new();
    for row in arr {
        let d = require_exact_keys(
            row,
            &[
                "notification_id",
                "title",
                "message",
                "category",
                "severity",
                "is_read",
                "source_backend",
                "created_at",
            ],
            &[],
            "invalid_payload_field",
        )?;
        let nid = validate_pos_i64_val(&d["notification_id"])?;
        if !seen.insert(nid) {
            return Err(err_field("duplicate notification_id"));
        }
        out.push(WatchlistNotificationRowPayload {
            notification_id: nid,
            title: validate_text_val(&d["title"], 256, false, false)?,
            message: validate_text_val(&d["message"], 512, true, false)?,
            category: validate_text_val(&d["category"], 64, true, false)?,
            severity: validate_text_val(&d["severity"], 32, false, false)?,
            is_read: validate_bool_val(&d["is_read"])?,
            source_backend: validate_text_val(&d["source_backend"], 32, false, false)?,
            created_at: validate_text_val(&d["created_at"], 64, true, false)?,
        });
    }
    Ok(out)
}

fn parse_briefings(val: &Value) -> Result<Vec<WatchlistBriefingRowPayload>, ProtocolError> {
    let arr = val
        .as_array()
        .ok_or_else(|| err_field("expected briefings array"))?;
    if arr.len() > MAX_WATCHLISTS_BRIEFINGS {
        return Err(err_field("briefings exceeds limit"));
    }
    let mut out = Vec::with_capacity(arr.len());
    let mut seen = HashSet::new();
    for row in arr {
        let d = require_exact_keys(
            row,
            &[
                "briefing_id",
                "watchlist_name",
                "title",
                "status",
                "created_at",
                "summary",
            ],
            &["watchlist_id"],
            "invalid_payload_field",
        )?;
        let bid = validate_pos_i64_val(&d["briefing_id"])?;
        if !seen.insert(bid) {
            return Err(err_field("duplicate briefing_id"));
        }
        out.push(WatchlistBriefingRowPayload {
            briefing_id: bid,
            watchlist_id: d
                .get("watchlist_id")
                .map(validate_pos_i64_val)
                .transpose()?,
            watchlist_name: validate_text_val(&d["watchlist_name"], 200, true, false)?,
            title: validate_text_val(&d["title"], 256, false, false)?,
            status: validate_text_val(&d["status"], 32, false, false)?,
            created_at: validate_text_val(&d["created_at"], 64, true, false)?,
            summary: validate_text_val(&d["summary"], 300, true, false)?,
        });
    }
    Ok(out)
}

fn parse_overview(val: &Value) -> Result<WatchlistsOverviewPayload, ProtocolError> {
    let d = require_exact_keys(
        val,
        &[
            "total_watchlists",
            "total_sources",
            "active_sources",
            "paused_sources",
            "unread_items",
            "starred_items",
            "total_runs",
            "failed_runs",
            "active_rules",
            "unread_notifications",
            "total_briefings",
            "can_undo_mark_all_read",
        ],
        &[],
        "invalid_payload_field",
    )?;
    Ok(WatchlistsOverviewPayload {
        total_watchlists: validate_u64_val(&d["total_watchlists"], 0, MAX_WATCHLISTS_COUNT)?,
        total_sources: validate_u64_val(&d["total_sources"], 0, MAX_WATCHLISTS_COUNT)?,
        active_sources: validate_u64_val(&d["active_sources"], 0, MAX_WATCHLISTS_COUNT)?,
        paused_sources: validate_u64_val(&d["paused_sources"], 0, MAX_WATCHLISTS_COUNT)?,
        unread_items: validate_u64_val(&d["unread_items"], 0, MAX_WATCHLISTS_COUNT)?,
        starred_items: validate_u64_val(&d["starred_items"], 0, MAX_WATCHLISTS_COUNT)?,
        total_runs: validate_u64_val(&d["total_runs"], 0, MAX_WATCHLISTS_COUNT)?,
        failed_runs: validate_u64_val(&d["failed_runs"], 0, MAX_WATCHLISTS_COUNT)?,
        active_rules: validate_u64_val(&d["active_rules"], 0, MAX_WATCHLISTS_COUNT)?,
        unread_notifications: validate_u64_val(
            &d["unread_notifications"],
            0,
            MAX_WATCHLISTS_COUNT,
        )?,
        total_briefings: validate_u64_val(&d["total_briefings"], 0, MAX_WATCHLISTS_COUNT)?,
        can_undo_mark_all_read: validate_bool_val(&d["can_undo_mark_all_read"])?,
    })
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchlistsCommandRequest {
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub section: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub watchlist_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unread_notifications_only: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub row_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub briefing_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub item_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flagged: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tags: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assigned: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub severity: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rule_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notification_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_read: Option<bool>,
}

impl WatchlistsCommandRequest {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        let msg = self.to_control_message("validate".into(), None)?;
        Self::from_control_message(&msg).map(|_| ())
    }

    pub fn to_control_message(
        &self,
        request_id: String,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        let payload = serde_json::to_value(self)
            .map_err(|e| ProtocolError::new("invalid_payload", e.to_string()))?;
        let msg = ControlMessage {
            version: CONTROL_PROTOCOL_VERSION,
            message_type: "watchlists.command.request".into(),
            request_id,
            deadline_ms,
            payload,
        };
        Self::from_control_message(&msg)?;
        Ok(msg)
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        let obj = validate_envelope(msg, "watchlists.command.request")?;
        let action_val = obj
            .get("action")
            .ok_or_else(|| err_field("missing required field 'action'"))?;
        let action =
            validate_enum_val(action_val, WATCHLISTS_ACTIONS, "invalid_watchlists_action")?;
        let mut req = Self {
            action: action.clone(),
            ..Self::default()
        };

        match action.as_str() {
            "refresh" | "clear_filters" | "mark_all_read" | "undo_mark_all_read" => {
                require_exact_keys_map(obj, &["action"], &[])?;
            }
            "set_section" => {
                require_exact_keys_map(obj, &["action", "section"], &[])?;
                req.section = Some(validate_enum_val(
                    &obj["section"],
                    WATCHLISTS_SECTIONS,
                    "invalid_watchlists_section",
                )?);
            }
            "switch_backend" => {
                require_exact_keys_map(obj, &["action", "backend"], &[])?;
                req.backend = Some(validate_enum_val(
                    &obj["backend"],
                    WATCHLISTS_BACKENDS,
                    "invalid_watchlists_backend",
                )?);
            }
            "select_scope" => {
                require_exact_keys_map(
                    obj,
                    &["action", "scope_kind"],
                    &["watchlist_id", "source_id"],
                )?;
                let sk = validate_enum_val(
                    &obj["scope_kind"],
                    WATCHLISTS_SCOPE_KINDS,
                    "invalid_payload_field",
                )?;
                match sk.as_str() {
                    "watchlist" => {
                        if !obj.contains_key("watchlist_id") || obj.contains_key("source_id") {
                            return Err(err_field("watchlist scope requires watchlist_id only"));
                        }
                        req.watchlist_id = Some(validate_pos_i64_val(&obj["watchlist_id"])?);
                    }
                    "source" => {
                        if !obj.contains_key("source_id") || obj.contains_key("watchlist_id") {
                            return Err(err_field("source scope requires source_id only"));
                        }
                        req.source_id = Some(validate_id_val(&obj["source_id"], false)?);
                    }
                    _ => {
                        if obj.contains_key("watchlist_id") || obj.contains_key("source_id") {
                            return Err(err_field("unexpected scope target id"));
                        }
                    }
                }
                req.scope_kind = Some(sk);
            }
            "set_filter" => {
                require_exact_keys_map(
                    obj,
                    &["action"],
                    &["item_status", "query", "unread_notifications_only"],
                )?;
                let mut any = false;
                if let Some(v) = obj.get("item_status") {
                    req.item_status = Some(validate_enum_val(
                        v,
                        WATCHLISTS_ITEM_STATUS_FILTERS,
                        "invalid_payload_field",
                    )?);
                    any = true;
                }
                if let Some(v) = obj.get("query") {
                    req.query = Some(validate_text_val(
                        v,
                        MAX_WATCHLISTS_QUERY_BYTES,
                        true,
                        false,
                    )?);
                    any = true;
                }
                if let Some(v) = obj.get("unread_notifications_only") {
                    req.unread_notifications_only = Some(validate_bool_val(v)?);
                    any = true;
                }
                if !any {
                    return Err(err_field("set_filter requires at least one filter field"));
                }
            }
            "move_selection" => {
                require_exact_keys_map(obj, &["action", "direction"], &[])?;
                req.direction = Some(validate_enum_val(
                    &obj["direction"],
                    WATCHLISTS_DIRECTIONS,
                    "invalid_payload_field",
                )?);
            }
            "select_row" => {
                require_exact_keys_map(obj, &["action", "row_id"], &[])?;
                req.row_id = Some(validate_id_val(&obj["row_id"], false)?);
            }
            "apply_nav_context" => {
                require_exact_keys_map(
                    obj,
                    &["action"],
                    &[
                        "section",
                        "backend",
                        "watchlist_id",
                        "run_id",
                        "briefing_id",
                    ],
                )?;
                if let Some(v) = obj.get("section") {
                    req.section = Some(validate_enum_val(
                        v,
                        WATCHLISTS_SECTIONS,
                        "invalid_watchlists_section",
                    )?);
                }
                if let Some(v) = obj.get("backend") {
                    req.backend = Some(validate_enum_val(
                        v,
                        WATCHLISTS_BACKENDS,
                        "invalid_watchlists_backend",
                    )?);
                }
                if let Some(v) = obj.get("watchlist_id") {
                    req.watchlist_id = Some(validate_pos_i64_val(v)?);
                }
                if let Some(v) = obj.get("run_id") {
                    req.run_id = Some(validate_id_val(v, false)?);
                }
                if let Some(v) = obj.get("briefing_id") {
                    req.briefing_id = Some(validate_pos_i64_val(v)?);
                }
            }
            "set_item_status" => {
                require_exact_keys_map(obj, &["action", "status"], &["item_id"])?;
                req.status = Some(validate_enum_val(
                    &obj["status"],
                    WATCHLISTS_MUTABLE_ITEM_STATUSES,
                    "invalid_payload_field",
                )?);
                if let Some(v) = obj.get("item_id") {
                    req.item_id = Some(validate_id_val(v, false)?);
                }
            }
            "toggle_item_star" => {
                require_exact_keys_map(obj, &["action"], &["item_id", "flagged"])?;
                if let Some(v) = obj.get("item_id") {
                    req.item_id = Some(validate_id_val(v, false)?);
                }
                if let Some(v) = obj.get("flagged") {
                    req.flagged = Some(validate_bool_val(v)?);
                }
            }
            "create_source" => {
                require_exact_keys_map(
                    obj,
                    &["action", "name", "url"],
                    &["source_type", "tags", "watchlist_id"],
                )?;
                req.name = Some(validate_text_val(&obj["name"], 256, false, false)?);
                req.url = Some(validate_text_val(&obj["url"], 1024, false, false)?);
                if let Some(v) = obj.get("source_type") {
                    req.source_type = Some(validate_enum_val(
                        v,
                        WATCHLISTS_SOURCE_TYPES,
                        "invalid_payload_field",
                    )?);
                }
                if let Some(v) = obj.get("tags") {
                    req.tags = Some(validate_string_array(v, MAX_WATCHLISTS_TAGS, 64, false)?);
                }
                if let Some(v) = obj.get("watchlist_id") {
                    req.watchlist_id = Some(validate_pos_i64_val(v)?);
                }
            }
            "update_source" => {
                require_exact_keys_map(
                    obj,
                    &["action", "source_id"],
                    &["name", "url", "active", "tags"],
                )?;
                req.source_id = Some(validate_id_val(&obj["source_id"], false)?);
                let mut any = false;
                if let Some(v) = obj.get("name") {
                    req.name = Some(validate_text_val(v, 256, false, false)?);
                    any = true;
                }
                if let Some(v) = obj.get("url") {
                    req.url = Some(validate_text_val(v, 1024, false, false)?);
                    any = true;
                }
                if let Some(v) = obj.get("active") {
                    req.active = Some(validate_bool_val(v)?);
                    any = true;
                }
                if let Some(v) = obj.get("tags") {
                    req.tags = Some(validate_string_array(v, MAX_WATCHLISTS_TAGS, 64, false)?);
                    any = true;
                }
                if !any {
                    return Err(err_field("update_source requires at least one change"));
                }
            }
            "delete_source" | "check_source_now" => {
                require_exact_keys_map(obj, &["action"], &["source_id"])?;
                if let Some(v) = obj.get("source_id") {
                    req.source_id = Some(validate_id_val(v, false)?);
                }
            }
            "create_watchlist" => {
                require_exact_keys_map(obj, &["action", "name"], &["description"])?;
                req.name = Some(validate_text_val(&obj["name"], 200, false, false)?);
                if let Some(v) = obj.get("description") {
                    req.description = Some(validate_text_val(v, 512, true, false)?);
                }
            }
            "rename_watchlist" => {
                require_exact_keys_map(obj, &["action", "watchlist_id", "name"], &[])?;
                req.watchlist_id = Some(validate_pos_i64_val(&obj["watchlist_id"])?);
                req.name = Some(validate_text_val(&obj["name"], 200, false, false)?);
            }
            "delete_watchlist" => {
                require_exact_keys_map(obj, &["action", "watchlist_id"], &[])?;
                req.watchlist_id = Some(validate_pos_i64_val(&obj["watchlist_id"])?);
            }
            "assign_source_watchlist" => {
                require_exact_keys_map(
                    obj,
                    &["action", "watchlist_id", "source_id", "assigned"],
                    &[],
                )?;
                req.watchlist_id = Some(validate_pos_i64_val(&obj["watchlist_id"])?);
                req.source_id = Some(validate_id_val(&obj["source_id"], false)?);
                req.assigned = Some(validate_bool_val(&obj["assigned"])?);
            }
            "cancel_run" => {
                require_exact_keys_map(obj, &["action"], &["run_id"])?;
                if let Some(v) = obj.get("run_id") {
                    req.run_id = Some(validate_id_val(v, false)?);
                }
            }
            "create_rule" => {
                require_exact_keys_map(
                    obj,
                    &["action", "name", "condition_type"],
                    &["severity", "job_id"],
                )?;
                req.name = Some(validate_text_val(&obj["name"], 200, false, false)?);
                req.condition_type = Some(validate_enum_val(
                    &obj["condition_type"],
                    WATCHLISTS_RULE_CONDITIONS,
                    "invalid_payload_field",
                )?);
                if let Some(v) = obj.get("severity") {
                    req.severity = Some(validate_enum_val(
                        v,
                        WATCHLISTS_RULE_SEVERITIES,
                        "invalid_payload_field",
                    )?);
                }
                if let Some(v) = obj.get("job_id") {
                    req.job_id = Some(validate_pos_i64_val(v)?);
                }
            }
            "toggle_rule" => {
                require_exact_keys_map(obj, &["action"], &["rule_id", "enabled"])?;
                if let Some(v) = obj.get("rule_id") {
                    req.rule_id = Some(validate_id_val(v, false)?);
                }
                if let Some(v) = obj.get("enabled") {
                    req.enabled = Some(validate_bool_val(v)?);
                }
            }
            "delete_rule" => {
                require_exact_keys_map(obj, &["action"], &["rule_id"])?;
                if let Some(v) = obj.get("rule_id") {
                    req.rule_id = Some(validate_id_val(v, false)?);
                }
            }
            "mark_notification_read" => {
                require_exact_keys_map(obj, &["action", "is_read"], &["notification_id"])?;
                req.is_read = Some(validate_bool_val(&obj["is_read"])?);
                if let Some(v) = obj.get("notification_id") {
                    req.notification_id = Some(validate_pos_i64_val(v)?);
                }
            }
            "dismiss_notification" => {
                require_exact_keys_map(obj, &["action"], &["notification_id"])?;
                if let Some(v) = obj.get("notification_id") {
                    req.notification_id = Some(validate_pos_i64_val(v)?);
                }
            }
            _ => {
                return Err(ProtocolError::new(
                    "invalid_watchlists_action",
                    "unknown action",
                ))
            }
        }
        Ok(req)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchlistsCommandResponse {
    pub action: String,
    pub accepted: bool,
    pub revision: u64,
    pub status: String,
    pub message: String,
    pub severity: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<WatchlistsSnapshotResponse>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl WatchlistsCommandResponse {
    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        let obj = validate_envelope(msg, "watchlists.command.response")?;
        require_exact_keys_map(
            obj,
            &[
                "action", "accepted", "revision", "status", "message", "severity",
            ],
            &["snapshot", "reason"],
        )?;
        let action = validate_enum_val(
            &obj["action"],
            WATCHLISTS_ACTIONS,
            "invalid_watchlists_action",
        )?;
        let accepted = validate_bool_val(&obj["accepted"])?;
        let revision = validate_u64_val(&obj["revision"], 0, u64::MAX)?;
        let status =
            validate_enum_val(&obj["status"], WATCHLISTS_STATUSES, "invalid_payload_field")?;
        if accepted && status != "ok" {
            return Err(err_field("accepted response must have status 'ok'"));
        }
        if !accepted && status == "ok" {
            return Err(err_field("rejected response cannot have status 'ok'"));
        }
        let message = validate_text_val(&obj["message"], 512, true, false)?;
        let severity = validate_enum_val(
            &obj["severity"],
            WATCHLISTS_SEVERITIES,
            "invalid_payload_field",
        )?;
        let snapshot = match obj.get("snapshot") {
            Some(v) => {
                let snap = WatchlistsSnapshotResponse::from_payload_value(v)?;
                if snap.revision != revision {
                    return Err(err_field("snapshot.revision must match response revision"));
                }
                Some(snap)
            }
            None => None,
        };
        let reason = match obj.get("reason") {
            Some(v) => Some(validate_text_val(v, 512, false, false)?),
            None => None,
        };
        if accepted && reason.is_some() {
            return Err(err_field("accepted response must not include reason"));
        }
        Ok(Self {
            action,
            accepted,
            revision,
            status,
            message,
            severity,
            snapshot,
            reason,
        })
    }
}
