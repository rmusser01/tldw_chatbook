//! Strict v3 `writing.*` control protocol models & validators (ADR-385 Step 2).
//!
//! 1:1 mirror of `tldw_chatbook/Writing_Interop/protocol.py`, pinned by shared
//! golden fixtures under `Tests/fixtures/protocol/writing/`.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::protocol::{ControlMessage, ProtocolError, CONTROL_PROTOCOL_VERSION};

pub const WRITING_PROTOCOL_SCHEMA_VERSION: u32 = 1;

pub const MAX_WRITING_PROJECTS: usize = 100;
pub const MAX_WRITING_OUTLINE_ROWS: usize = 400;
pub const MAX_WRITING_VERSIONS: usize = 100;
pub const MAX_WRITING_TRASH: usize = 100;
pub const MAX_WRITING_BIBLE_ENTRIES: usize = 150;
pub const MAX_WRITING_WARNINGS: usize = 32;
pub const MAX_WRITING_CAPABILITY_NOTICES: usize = 32;
pub const MAX_WRITING_COUNT: u64 = 10_000_000;
pub const MAX_WRITING_ID_BYTES: usize = 200;
pub const MAX_WRITING_QUERY_BYTES: usize = 256;
pub const MAX_WRITING_TEXT_BYTES: usize = 1024;
pub const MAX_WRITING_BODY_BYTES: usize = 65_536;

pub const WRITING_BACKENDS: &[&str] = &["local", "server"];
pub const WRITING_MODES: &[&str] = &["workbench", "quiet"];
pub const WRITING_SECTIONS: &[&str] = &["outline", "story_bible", "versions", "trash"];
pub const WRITING_STATUS_FILTERS: &[&str] = &[
    "all",
    "draft",
    "outlining",
    "writing",
    "revising",
    "complete",
    "archived",
    "outline",
    "final",
];
pub const WRITING_MUTABLE_STATUSES: &[&str] = &[
    "draft",
    "outlining",
    "writing",
    "revising",
    "complete",
    "archived",
    "outline",
    "final",
];
pub const WRITING_OUTLINE_KINDS: &[&str] =
    &["manuscript", "chapter", "scene", "unassigned_chapters"];
pub const WRITING_ENTITY_KINDS: &[&str] = &["project", "manuscript", "chapter", "scene"];
pub const WRITING_BIBLE_KINDS: &[&str] = &["character", "world_info", "plot_line", "plot_hole"];

pub const WRITING_ACTIONS: &[&str] = &[
    "refresh",
    "set_section",
    "set_mode",
    "switch_backend",
    "set_filter",
    "clear_filters",
    "select_project",
    "select_outline_row",
    "move_selection",
    "select_version",
    "select_trash",
    "set_bible_kind",
    "select_bible_entry",
    "apply_nav_context",
    "create_project",
    "create_manuscript",
    "create_chapter",
    "create_scene",
    "rename_entity",
    "delete_entity",
    "save_scene",
    "set_scene_status",
    "create_version",
    "restore_version",
    "restore_trash",
    "create_bible_entry",
    "delete_bible_entry",
];

fn err(detail: impl Into<String>) -> ProtocolError {
    ProtocolError::new("invalid_writing_payload", detail.into())
}

fn check_enum(val: &str, allowed: &[&str], field: &str) -> Result<(), ProtocolError> {
    if allowed.contains(&val) {
        Ok(())
    } else {
        Err(err(format!("{field}: invalid value '{val}'")))
    }
}

fn check_str_opts(
    val: &str,
    field: &str,
    max_bytes: usize,
    allow_empty: bool,
    allow_multiline: bool,
) -> Result<(), ProtocolError> {
    if !allow_empty && val.trim().is_empty() {
        return Err(err(format!("{field}: must be non-empty")));
    }
    if val.len() > max_bytes {
        return Err(err(format!("{field}: exceeds {max_bytes} UTF-8 bytes")));
    }
    for ch in val.chars() {
        let code = ch as u32;
        if allow_multiline && (ch == '\n' || ch == '\t') {
            continue;
        }
        if code < 0x20 || code == 0x7F || (0x80..=0x9F).contains(&code) {
            return Err(err(format!(
                "{field}: contains forbidden control character U+{code:04X}"
            )));
        }
    }
    Ok(())
}

fn check_str(
    val: &str,
    field: &str,
    max_bytes: usize,
    allow_empty: bool,
) -> Result<(), ProtocolError> {
    check_str_opts(val, field, max_bytes, allow_empty, false)
}

fn reject_null_values(val: &Value, path: &str) -> Result<(), ProtocolError> {
    match val {
        Value::Null => Err(err(format!("{path}: explicit null is not allowed"))),
        Value::Object(map) => {
            for (k, v) in map {
                let child = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                reject_null_values(v, &child)?;
            }
            Ok(())
        }
        Value::Array(items) => {
            for (idx, item) in items.iter().enumerate() {
                reject_null_values(item, &format!("{path}[{idx}]"))?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn check_u64(val: u64, field: &str, min: u64, max: u64) -> Result<(), ProtocolError> {
    if val < min || val > max {
        return Err(err(format!("{field}: out of range [{min}, {max}]")));
    }
    Ok(())
}

fn check_envelope(msg: &ControlMessage, expected_type: &str) -> Result<(), ProtocolError> {
    if msg.version != CONTROL_PROTOCOL_VERSION {
        return Err(ProtocolError::new(
            "unsupported_version",
            format!("expected v{CONTROL_PROTOCOL_VERSION}, got {}", msg.version),
        ));
    }
    if msg.message_type != expected_type {
        return Err(err(format!(
            "expected message type '{expected_type}', got '{}'",
            msg.message_type
        )));
    }
    Ok(())
}

fn to_object_payload<T: Serialize>(value: &T) -> Result<Value, ProtocolError> {
    let val = serde_json::to_value(value).map_err(|e| err(e.to_string()))?;
    if !val.is_object() {
        return Err(err("serialized payload must be a JSON object"));
    }
    Ok(val)
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WritingSnapshotRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refresh: Option<bool>,
}

impl WritingSnapshotRequest {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        Ok(())
    }

    pub fn to_control_message(
        &self,
        request_id: String,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        Ok(ControlMessage {
            version: CONTROL_PROTOCOL_VERSION,
            message_type: "writing.snapshot.request".to_string(),
            request_id,
            deadline_ms,
            payload: to_object_payload(self)?,
        })
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        check_envelope(msg, "writing.snapshot.request")?;
        reject_null_values(&msg.payload, "writing.snapshot.request")?;
        let parsed: Self =
            serde_json::from_value(msg.payload.clone()).map_err(|e| err(e.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WritingProjectSummary {
    pub project_id: String,
    pub title: String,
    pub subtitle: String,
    pub author: String,
    pub genre: String,
    pub status: String,
    pub word_count: u64,
    pub target_word_count: u64,
    pub version: u64,
    pub source: String,
}

impl WritingProjectSummary {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        check_str(
            &self.project_id,
            "project.project_id",
            MAX_WRITING_ID_BYTES,
            false,
        )?;
        check_str(&self.title, "project.title", MAX_WRITING_TEXT_BYTES, false)?;
        check_str(
            &self.subtitle,
            "project.subtitle",
            MAX_WRITING_TEXT_BYTES,
            true,
        )?;
        check_str(&self.author, "project.author", MAX_WRITING_ID_BYTES, true)?;
        check_str(&self.genre, "project.genre", MAX_WRITING_ID_BYTES, true)?;
        check_enum(&self.status, WRITING_MUTABLE_STATUSES, "project.status")?;
        check_u64(self.word_count, "project.word_count", 0, MAX_WRITING_COUNT)?;
        check_u64(
            self.target_word_count,
            "project.target_word_count",
            0,
            MAX_WRITING_COUNT,
        )?;
        check_u64(self.version, "project.version", 1, MAX_WRITING_COUNT)?;
        check_enum(&self.source, WRITING_BACKENDS, "project.source")?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WritingOutlineRow {
    pub row_id: String,
    pub kind: String,
    pub entity_id: String,
    pub parent_id: String,
    pub title: String,
    pub status: String,
    pub word_count: u64,
    pub depth: u64,
    pub version: u64,
    pub is_active: bool,
}

impl WritingOutlineRow {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        check_str(&self.row_id, "outline.row_id", MAX_WRITING_ID_BYTES, false)?;
        check_enum(&self.kind, WRITING_OUTLINE_KINDS, "outline.kind")?;
        check_str(
            &self.entity_id,
            "outline.entity_id",
            MAX_WRITING_ID_BYTES,
            false,
        )?;
        check_str(
            &self.parent_id,
            "outline.parent_id",
            MAX_WRITING_ID_BYTES,
            true,
        )?;
        check_str(&self.title, "outline.title", MAX_WRITING_TEXT_BYTES, false)?;
        check_enum(&self.status, WRITING_MUTABLE_STATUSES, "outline.status")?;
        check_u64(self.word_count, "outline.word_count", 0, MAX_WRITING_COUNT)?;
        check_u64(self.depth, "outline.depth", 0, 4)?;
        check_u64(self.version, "outline.version", 1, MAX_WRITING_COUNT)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WritingSceneDetail {
    pub scene_id: String,
    pub project_id: String,
    pub chapter_id: String,
    pub manuscript_id: String,
    pub title: String,
    pub synopsis: String,
    pub status: String,
    pub body_markdown: String,
    pub word_count: u64,
    pub version: u64,
    pub content_markdown_fidelity: String,
    pub updated_at: String,
}

impl WritingSceneDetail {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        check_str(
            &self.scene_id,
            "active_scene.scene_id",
            MAX_WRITING_ID_BYTES,
            false,
        )?;
        check_str(
            &self.project_id,
            "active_scene.project_id",
            MAX_WRITING_ID_BYTES,
            false,
        )?;
        check_str(
            &self.chapter_id,
            "active_scene.chapter_id",
            MAX_WRITING_ID_BYTES,
            true,
        )?;
        check_str(
            &self.manuscript_id,
            "active_scene.manuscript_id",
            MAX_WRITING_ID_BYTES,
            true,
        )?;
        check_str(
            &self.title,
            "active_scene.title",
            MAX_WRITING_TEXT_BYTES,
            false,
        )?;
        check_str(
            &self.synopsis,
            "active_scene.synopsis",
            MAX_WRITING_TEXT_BYTES,
            true,
        )?;
        check_enum(
            &self.status,
            WRITING_MUTABLE_STATUSES,
            "active_scene.status",
        )?;
        check_str_opts(
            &self.body_markdown,
            "active_scene.body_markdown",
            MAX_WRITING_BODY_BYTES,
            true,
            true,
        )?;
        check_u64(
            self.word_count,
            "active_scene.word_count",
            0,
            MAX_WRITING_COUNT,
        )?;
        check_u64(self.version, "active_scene.version", 1, MAX_WRITING_COUNT)?;
        check_str(
            &self.content_markdown_fidelity,
            "active_scene.content_markdown_fidelity",
            64,
            false,
        )?;
        check_str(&self.updated_at, "active_scene.updated_at", 64, true)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WritingVersionRow {
    pub version_id: String,
    pub entity_kind: String,
    pub entity_id: String,
    pub version_number: u64,
    pub label: String,
    pub word_count: u64,
    pub created_at: String,
}

impl WritingVersionRow {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        check_str(
            &self.version_id,
            "version.version_id",
            MAX_WRITING_ID_BYTES,
            false,
        )?;
        check_enum(
            &self.entity_kind,
            WRITING_ENTITY_KINDS,
            "version.entity_kind",
        )?;
        check_str(
            &self.entity_id,
            "version.entity_id",
            MAX_WRITING_ID_BYTES,
            false,
        )?;
        check_u64(
            self.version_number,
            "version.version_number",
            1,
            MAX_WRITING_COUNT,
        )?;
        check_str(&self.label, "version.label", MAX_WRITING_TEXT_BYTES, true)?;
        check_u64(self.word_count, "version.word_count", 0, MAX_WRITING_COUNT)?;
        check_str(&self.created_at, "version.created_at", 64, true)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WritingTrashRow {
    pub trash_id: String,
    pub entity_kind: String,
    pub entity_id: String,
    pub project_id: String,
    pub title: String,
    pub deleted_at: String,
}

impl WritingTrashRow {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        check_str(
            &self.trash_id,
            "trash.trash_id",
            MAX_WRITING_ID_BYTES,
            false,
        )?;
        check_enum(&self.entity_kind, WRITING_ENTITY_KINDS, "trash.entity_kind")?;
        check_str(
            &self.entity_id,
            "trash.entity_id",
            MAX_WRITING_ID_BYTES,
            false,
        )?;
        check_str(
            &self.project_id,
            "trash.project_id",
            MAX_WRITING_ID_BYTES,
            true,
        )?;
        check_str(&self.title, "trash.title", MAX_WRITING_TEXT_BYTES, false)?;
        check_str(&self.deleted_at, "trash.deleted_at", 64, true)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WritingBibleRow {
    pub entry_id: String,
    pub kind: String,
    pub name: String,
    pub summary: String,
    pub status: String,
    pub version: u64,
}

impl WritingBibleRow {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        check_str(
            &self.entry_id,
            "bible.entry_id",
            MAX_WRITING_ID_BYTES,
            false,
        )?;
        check_enum(&self.kind, WRITING_BIBLE_KINDS, "bible.kind")?;
        check_str(&self.name, "bible.name", MAX_WRITING_TEXT_BYTES, false)?;
        check_str(&self.summary, "bible.summary", MAX_WRITING_TEXT_BYTES, true)?;
        check_str(&self.status, "bible.status", 64, true)?;
        check_u64(self.version, "bible.version", 1, MAX_WRITING_COUNT)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WritingCapabilityNotice {
    pub operation_id: String,
    pub reason_code: String,
    pub user_message: String,
}

impl WritingCapabilityNotice {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        check_str(
            &self.operation_id,
            "notice.operation_id",
            MAX_WRITING_ID_BYTES,
            false,
        )?;
        check_str(&self.reason_code, "notice.reason_code", 64, false)?;
        check_str(
            &self.user_message,
            "notice.user_message",
            MAX_WRITING_TEXT_BYTES,
            false,
        )?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WritingCapabilities {
    pub backend: String,
    pub can_switch_backend: bool,
    pub server_configured: bool,
    pub supports_direct_manuscript_scenes: bool,
    pub supports_versions: bool,
    pub supports_trash_restore: bool,
    pub supports_story_bible: bool,
    pub notices: Vec<WritingCapabilityNotice>,
}

impl WritingCapabilities {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        check_enum(&self.backend, WRITING_BACKENDS, "capabilities.backend")?;
        if self.notices.len() > MAX_WRITING_CAPABILITY_NOTICES {
            return Err(err(format!(
                "capabilities.notices exceeds {MAX_WRITING_CAPABILITY_NOTICES}"
            )));
        }
        for n in &self.notices {
            n.validate()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WritingOverview {
    pub project_count: u64,
    pub manuscript_count: u64,
    pub chapter_count: u64,
    pub scene_count: u64,
    pub total_words: u64,
    pub target_words: u64,
    pub version_count: u64,
    pub trash_count: u64,
    pub bible_count: u64,
}

impl WritingOverview {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        check_u64(
            self.project_count,
            "overview.project_count",
            0,
            MAX_WRITING_COUNT,
        )?;
        check_u64(
            self.manuscript_count,
            "overview.manuscript_count",
            0,
            MAX_WRITING_COUNT,
        )?;
        check_u64(
            self.chapter_count,
            "overview.chapter_count",
            0,
            MAX_WRITING_COUNT,
        )?;
        check_u64(
            self.scene_count,
            "overview.scene_count",
            0,
            MAX_WRITING_COUNT,
        )?;
        check_u64(
            self.total_words,
            "overview.total_words",
            0,
            MAX_WRITING_COUNT,
        )?;
        check_u64(
            self.target_words,
            "overview.target_words",
            0,
            MAX_WRITING_COUNT,
        )?;
        check_u64(
            self.version_count,
            "overview.version_count",
            0,
            MAX_WRITING_COUNT,
        )?;
        check_u64(
            self.trash_count,
            "overview.trash_count",
            0,
            MAX_WRITING_COUNT,
        )?;
        check_u64(
            self.bible_count,
            "overview.bible_count",
            0,
            MAX_WRITING_COUNT,
        )?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WritingSnapshotResponse {
    pub schema_version: u32,
    pub revision: u64,
    pub backend: String,
    pub mode: String,
    pub section: String,
    pub filter_query: String,
    pub status_filter: String,
    pub selected_project_id: String,
    pub selected_scene_id: String,
    pub selected_outline_row_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_version_number: Option<u64>,
    pub selected_trash_id: String,
    pub selected_bible_kind: String,
    pub selected_bible_id: String,
    pub projects: Vec<WritingProjectSummary>,
    pub outline: Vec<WritingOutlineRow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_scene: Option<WritingSceneDetail>,
    pub versions: Vec<WritingVersionRow>,
    pub trash: Vec<WritingTrashRow>,
    pub bible_entries: Vec<WritingBibleRow>,
    pub overview: WritingOverview,
    pub capabilities: WritingCapabilities,
    pub header_line: String,
    pub status_line: String,
    pub warnings: Vec<String>,
    pub error_message: String,
}

impl WritingSnapshotResponse {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.schema_version != WRITING_PROTOCOL_SCHEMA_VERSION {
            return Err(err(format!(
                "unsupported writing schema_version: {}",
                self.schema_version
            )));
        }
        check_enum(&self.backend, WRITING_BACKENDS, "backend")?;
        check_enum(&self.mode, WRITING_MODES, "mode")?;
        check_enum(&self.section, WRITING_SECTIONS, "section")?;
        check_str(
            &self.filter_query,
            "filter_query",
            MAX_WRITING_QUERY_BYTES,
            true,
        )?;
        check_enum(&self.status_filter, WRITING_STATUS_FILTERS, "status_filter")?;
        check_str(
            &self.selected_project_id,
            "selected_project_id",
            MAX_WRITING_ID_BYTES,
            true,
        )?;
        check_str(
            &self.selected_scene_id,
            "selected_scene_id",
            MAX_WRITING_ID_BYTES,
            true,
        )?;
        check_str(
            &self.selected_outline_row_id,
            "selected_outline_row_id",
            MAX_WRITING_ID_BYTES,
            true,
        )?;
        if let Some(vnum) = self.selected_version_number {
            check_u64(vnum, "selected_version_number", 1, MAX_WRITING_COUNT)?;
        }
        check_str(
            &self.selected_trash_id,
            "selected_trash_id",
            MAX_WRITING_ID_BYTES,
            true,
        )?;
        check_enum(
            &self.selected_bible_kind,
            WRITING_BIBLE_KINDS,
            "selected_bible_kind",
        )?;
        check_str(
            &self.selected_bible_id,
            "selected_bible_id",
            MAX_WRITING_ID_BYTES,
            true,
        )?;
        if self.projects.len() > MAX_WRITING_PROJECTS {
            return Err(err(format!("projects exceeds {MAX_WRITING_PROJECTS}")));
        }
        for p in &self.projects {
            p.validate()?;
        }
        if self.outline.len() > MAX_WRITING_OUTLINE_ROWS {
            return Err(err(format!("outline exceeds {MAX_WRITING_OUTLINE_ROWS}")));
        }
        for r in &self.outline {
            r.validate()?;
        }
        if let Some(ref sc) = self.active_scene {
            sc.validate()?;
        }
        if self.versions.len() > MAX_WRITING_VERSIONS {
            return Err(err(format!("versions exceeds {MAX_WRITING_VERSIONS}")));
        }
        for v in &self.versions {
            v.validate()?;
        }
        if self.trash.len() > MAX_WRITING_TRASH {
            return Err(err(format!("trash exceeds {MAX_WRITING_TRASH}")));
        }
        for t in &self.trash {
            t.validate()?;
        }
        if self.bible_entries.len() > MAX_WRITING_BIBLE_ENTRIES {
            return Err(err(format!(
                "bible_entries exceeds {MAX_WRITING_BIBLE_ENTRIES}"
            )));
        }
        for b in &self.bible_entries {
            b.validate()?;
        }
        self.overview.validate()?;
        self.capabilities.validate()?;
        if self.capabilities.backend != self.backend {
            return Err(err("capabilities.backend must match snapshot backend"));
        }
        check_str(
            &self.header_line,
            "header_line",
            MAX_WRITING_TEXT_BYTES,
            true,
        )?;
        check_str(
            &self.status_line,
            "status_line",
            MAX_WRITING_TEXT_BYTES,
            true,
        )?;
        if self.warnings.len() > MAX_WRITING_WARNINGS {
            return Err(err(format!("warnings exceeds {MAX_WRITING_WARNINGS}")));
        }
        for w in &self.warnings {
            check_str(w, "warnings[]", MAX_WRITING_TEXT_BYTES, true)?;
        }
        check_str(
            &self.error_message,
            "error_message",
            MAX_WRITING_TEXT_BYTES,
            true,
        )?;
        Ok(())
    }

    pub fn to_control_message(&self, request_id: String) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        Ok(ControlMessage {
            version: CONTROL_PROTOCOL_VERSION,
            message_type: "writing.snapshot.response".to_string(),
            request_id,
            deadline_ms: None,
            payload: to_object_payload(self)?,
        })
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        check_envelope(msg, "writing.snapshot.response")?;
        reject_null_values(&msg.payload, "writing.snapshot.response")?;
        let parsed: Self =
            serde_json::from_value(msg.payload.clone()).map_err(|e| err(e.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WritingCommandRequest {
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub section: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status_filter: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub row_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version_number: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trash_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bible_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manuscript_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chapter_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtitle: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub genre: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_word_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_markdown: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synopsis: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_version: Option<u64>,
}

impl WritingCommandRequest {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        check_enum(&self.action, WRITING_ACTIONS, "action")?;
        if let Some(ref s) = self.section {
            check_enum(s, WRITING_SECTIONS, "section")?;
        }
        if let Some(ref m) = self.mode {
            check_enum(m, WRITING_MODES, "mode")?;
        }
        if let Some(ref b) = self.backend {
            check_enum(b, WRITING_BACKENDS, "backend")?;
        }
        if let Some(ref q) = self.query {
            check_str(q, "query", MAX_WRITING_QUERY_BYTES, true)?;
        }
        if let Some(ref sf) = self.status_filter {
            check_enum(sf, WRITING_STATUS_FILTERS, "status_filter")?;
        }
        for (opt, name) in [
            (&self.project_id, "project_id"),
            (&self.row_id, "row_id"),
            (&self.trash_id, "trash_id"),
            (&self.entry_id, "entry_id"),
            (&self.scene_id, "scene_id"),
            (&self.manuscript_id, "manuscript_id"),
            (&self.chapter_id, "chapter_id"),
            (&self.entity_id, "entity_id"),
        ] {
            if let Some(ref v) = opt {
                check_str(v, name, MAX_WRITING_ID_BYTES, true)?;
            }
        }
        if let Some(d) = self.delta {
            if d == 0 || !(-1000..=1000).contains(&d) {
                return Err(err("delta: must be non-zero within [-1000, 1000]"));
            }
        }
        if let Some(vn) = self.version_number {
            check_u64(vn, "version_number", 1, MAX_WRITING_COUNT)?;
        }
        if let Some(ref bk) = self.bible_kind {
            check_enum(bk, WRITING_BIBLE_KINDS, "bible_kind")?;
        }
        if let Some(ref ek) = self.entity_kind {
            check_enum(ek, WRITING_ENTITY_KINDS, "entity_kind")?;
        }
        for (opt, name) in [
            (&self.title, "title"),
            (&self.subtitle, "subtitle"),
            (&self.author, "author"),
            (&self.genre, "genre"),
            (&self.synopsis, "synopsis"),
            (&self.label, "label"),
            (&self.name, "name"),
            (&self.summary, "summary"),
            (&self.world_kind, "world_kind"),
        ] {
            if let Some(ref v) = opt {
                check_str(v, name, MAX_WRITING_TEXT_BYTES, true)?;
            }
        }
        if let Some(twc) = self.target_word_count {
            check_u64(twc, "target_word_count", 0, MAX_WRITING_COUNT)?;
        }
        if let Some(ref body) = self.body_markdown {
            check_str_opts(body, "body_markdown", MAX_WRITING_BODY_BYTES, true, true)?;
        }
        if let Some(ref st) = self.status {
            check_enum(st, WRITING_MUTABLE_STATUSES, "status")?;
        }
        if let Some(ev) = self.expected_version {
            check_u64(ev, "expected_version", 1, MAX_WRITING_COUNT)?;
        }

        match self.action.as_str() {
            "set_section" if self.section.is_none() => {
                return Err(err("set_section requires section"))
            }
            "set_mode" if self.mode.is_none() => return Err(err("set_mode requires mode")),
            "switch_backend" if self.backend.is_none() => {
                return Err(err("switch_backend requires backend"))
            }
            "move_selection" if self.delta.is_none() => {
                return Err(err("move_selection requires non-zero delta"))
            }
            "select_project" if self.project_id.as_deref().unwrap_or("").trim().is_empty() => {
                return Err(err("select_project requires project_id"))
            }
            "select_outline_row" if self.row_id.as_deref().unwrap_or("").trim().is_empty() => {
                return Err(err("select_outline_row requires row_id"))
            }
            "select_version" if self.version_number.is_none() => {
                return Err(err("select_version requires version_number"))
            }
            "select_trash" if self.trash_id.as_deref().unwrap_or("").trim().is_empty() => {
                return Err(err("select_trash requires trash_id"))
            }
            "set_bible_kind" if self.bible_kind.is_none() => {
                return Err(err("set_bible_kind requires bible_kind"))
            }
            "select_bible_entry" if self.entry_id.as_deref().unwrap_or("").trim().is_empty() => {
                return Err(err("select_bible_entry requires entry_id"))
            }
            "create_project" | "create_manuscript" | "create_chapter" | "create_scene"
                if self.title.as_deref().unwrap_or("").trim().is_empty() =>
            {
                return Err(err(format!("{} requires non-empty title", self.action)))
            }
            "create_scene" if self.chapter_id.is_some() && self.manuscript_id.is_some() => {
                return Err(err(
                    "create_scene cannot specify both chapter_id and manuscript_id",
                ))
            }
            "rename_entity"
                if self.entity_kind.is_none()
                    || self.entity_id.as_deref().unwrap_or("").trim().is_empty()
                    || self.title.as_deref().unwrap_or("").trim().is_empty() =>
            {
                return Err(err(
                    "rename_entity requires entity_kind, entity_id, and title",
                ))
            }
            "delete_entity"
                if self.entity_kind.is_none()
                    || self.entity_id.as_deref().unwrap_or("").trim().is_empty() =>
            {
                return Err(err("delete_entity requires entity_kind and entity_id"))
            }
            "save_scene"
                if self.body_markdown.is_none()
                    && self.title.is_none()
                    && self.synopsis.is_none()
                    && self.status.is_none() =>
            {
                return Err(err("save_scene requires at least one mutable field"))
            }
            "set_scene_status" if self.status.is_none() => {
                return Err(err("set_scene_status requires status"))
            }
            "create_bible_entry" if self.name.as_deref().unwrap_or("").trim().is_empty() => {
                return Err(err("create_bible_entry requires non-empty name"))
            }
            _ => {}
        }
        Ok(())
    }

    pub fn to_control_message(
        &self,
        request_id: String,
        deadline_ms: Option<i64>,
    ) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        Ok(ControlMessage {
            version: CONTROL_PROTOCOL_VERSION,
            message_type: "writing.command.request".to_string(),
            request_id,
            deadline_ms,
            payload: to_object_payload(self)?,
        })
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        check_envelope(msg, "writing.command.request")?;
        reject_null_values(&msg.payload, "writing.command.request")?;
        let parsed: Self =
            serde_json::from_value(msg.payload.clone()).map_err(|e| err(e.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WritingCommandResponse {
    pub action: String,
    pub accepted: bool,
    pub revision: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<WritingSnapshotResponse>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl WritingCommandResponse {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        check_enum(&self.action, WRITING_ACTIONS, "action")?;
        if let Some(ref snap) = self.snapshot {
            snap.validate()?;
        }
        if let Some(ref reason) = self.reason {
            check_str(reason, "reason", MAX_WRITING_TEXT_BYTES, true)?;
        }
        Ok(())
    }

    pub fn to_control_message(&self, request_id: String) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        Ok(ControlMessage {
            version: CONTROL_PROTOCOL_VERSION,
            message_type: "writing.command.response".to_string(),
            request_id,
            deadline_ms: None,
            payload: to_object_payload(self)?,
        })
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        check_envelope(msg, "writing.command.response")?;
        reject_null_values(&msg.payload, "writing.command.response")?;
        let parsed: Self =
            serde_json::from_value(msg.payload.clone()).map_err(|e| err(e.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WritingChangedEvent {
    pub revision: u64,
    pub backend: String,
    pub mode: String,
    pub section: String,
    pub selected_project_id: String,
    pub selected_scene_id: String,
    pub scene_count: u64,
    pub total_words: u64,
}

impl WritingChangedEvent {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        check_enum(&self.backend, WRITING_BACKENDS, "backend")?;
        check_enum(&self.mode, WRITING_MODES, "mode")?;
        check_enum(&self.section, WRITING_SECTIONS, "section")?;
        check_str(
            &self.selected_project_id,
            "selected_project_id",
            MAX_WRITING_ID_BYTES,
            true,
        )?;
        check_str(
            &self.selected_scene_id,
            "selected_scene_id",
            MAX_WRITING_ID_BYTES,
            true,
        )?;
        check_u64(self.scene_count, "scene_count", 0, MAX_WRITING_COUNT)?;
        check_u64(self.total_words, "total_words", 0, MAX_WRITING_COUNT)?;
        Ok(())
    }

    pub fn to_control_message(&self, request_id: String) -> Result<ControlMessage, ProtocolError> {
        self.validate()?;
        Ok(ControlMessage {
            version: CONTROL_PROTOCOL_VERSION,
            message_type: "writing.changed".to_string(),
            request_id,
            deadline_ms: None,
            payload: to_object_payload(self)?,
        })
    }

    pub fn from_control_message(msg: &ControlMessage) -> Result<Self, ProtocolError> {
        check_envelope(msg, "writing.changed")?;
        reject_null_values(&msg.payload, "writing.changed")?;
        let parsed: Self =
            serde_json::from_value(msg.payload.clone()).map_err(|e| err(e.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }
}
