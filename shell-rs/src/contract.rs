//! Generated ADR-385 Rule 7 shell contract loader (routes, keybindings, theme tokens).
//!
//! Embedded at compile time from `Tests/fixtures/protocol/shell_contract.json`
//! so route ids, shortcuts, Logs bindings, and `$ds-*` theme colors are never
//! copied by hand into Rust.

use std::collections::BTreeMap;

use ratatui::style::Color;
use serde::Deserialize;

/// Raw generated JSON from `scripts/check_shell_contract.py --write`.
pub const EMBEDDED_SHELL_CONTRACT_JSON: &str =
    include_str!("../../Tests/fixtures/protocol/shell_contract.json");

#[derive(Debug, Clone, Deserialize)]
pub struct ShellContract {
    pub schema_version: u32,
    pub sources: Vec<String>,
    pub protocol: ProtocolVersions,
    pub routes: RoutesContract,
    pub keybindings: KeybindingsContract,
    pub theme: ThemeContract,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProtocolVersions {
    pub control_protocol_version: u32,
    pub logs_protocol_schema_version: u32,
    pub max_logs_filter_text_chars: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RoutesContract {
    pub destinations: Vec<ShellDestinationMeta>,
    pub compatibility_shortcuts: BTreeMap<String, String>,
    pub route_aliases: BTreeMap<String, ResolvedRouteAlias>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ShellDestinationMeta {
    pub destination_id: String,
    pub label: String,
    pub accessible_label: String,
    pub primary_route: String,
    pub shortcut: String,
    pub purpose: String,
    pub tooltip: String,
    pub legacy_routes: Vec<String>,
    pub related_routes: Vec<String>,
    pub navigation_priority: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResolvedRouteAlias {
    pub destination_id: String,
    pub canonical_route: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct KeybindingsContract {
    pub global: Vec<KeyBindingMeta>,
    pub logs: LogsKeybindingsContract,
}

#[derive(Debug, Clone, Deserialize)]
pub struct KeyBindingMeta {
    pub key: String,
    pub action: String,
    pub description: String,
    pub show: bool,
    pub priority: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LogsKeybindingsContract {
    pub bindings: Vec<KeyBindingMeta>,
    pub footer_hints: Vec<FooterHintMeta>,
    pub level_filters: Vec<LevelFilterMeta>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FooterHintMeta {
    pub key: String,
    pub label: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LevelFilterMeta {
    pub chip_id: String,
    pub label: String,
    /// Empty `levels` means "all levels" (no level filter applied).
    pub levels: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ThemeContract {
    pub default_theme: String,
    pub dark: bool,
    pub palette: BTreeMap<String, String>,
    pub semantic_colors: SemanticColors,
    pub tokens: BTreeMap<String, TokenEntry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TokenEntry {
    pub raw: String,
    pub resolved: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SemanticColors {
    pub background: String,
    pub surface: String,
    pub panel: String,
    pub surface_raised: String,
    pub surface_sunken: String,
    pub border: String,
    pub control_edge: String,
    pub text_primary: String,
    pub text_muted: String,
    pub text_disabled: String,
    pub focus_bg: String,
    pub focus_fg: String,
    pub focus_accent: String,
    pub active_fg: String,
    pub value_fg: String,
    pub status_ready: String,
    pub status_ready_readable: String,
    pub status_running: String,
    pub status_info: String,
    pub status_warning: String,
    pub status_warning_readable: String,
    pub status_error: String,
    pub status_error_readable: String,
    pub status_paused: String,
    pub footer_key: String,
}

/// Parse an uppercase or lowercase `#RRGGBB` string into `ratatui::style::Color::Rgb`.
pub fn parse_hex_color(hex: &str) -> Result<Color, String> {
    let trimmed = hex.trim();
    let digits = trimmed
        .strip_prefix('#')
        .ok_or_else(|| format!("color {hex:?} must start with '#'"))?;
    if digits.len() != 6 {
        return Err(format!("color {hex:?} must be 6 hex digits"));
    }
    let r = u8::from_str_radix(&digits[0..2], 16)
        .map_err(|_| format!("invalid red channel in {hex:?}"))?;
    let g = u8::from_str_radix(&digits[2..4], 16)
        .map_err(|_| format!("invalid green channel in {hex:?}"))?;
    let b = u8::from_str_radix(&digits[4..6], 16)
        .map_err(|_| format!("invalid blue channel in {hex:?}"))?;
    Ok(Color::Rgb(r, g, b))
}

/// Pre-parsed `ratatui::style::Color` palette derived strictly from `ShellContract`.
#[derive(Debug, Clone, Copy)]
pub struct ResolvedPalette {
    pub background: Color,
    pub surface: Color,
    pub panel: Color,
    pub surface_raised: Color,
    pub surface_sunken: Color,
    pub border: Color,
    pub text_primary: Color,
    pub text_muted: Color,
    pub text_disabled: Color,
    pub focus_bg: Color,
    pub focus_fg: Color,
    pub focus_accent: Color,
    pub active_fg: Color,
    pub value_fg: Color,
    pub status_ready_readable: Color,
    pub status_warning_readable: Color,
    pub status_error_readable: Color,
    pub status_paused: Color,
    pub footer_key: Color,
}

impl ShellContract {
    /// Load and validate the compile-time embedded shell contract.
    pub fn load_embedded() -> Result<Self, String> {
        Self::from_json_str(EMBEDDED_SHELL_CONTRACT_JSON)
    }

    /// Parse a shell contract JSON string.
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        serde_json::from_str(raw).map_err(|err| format!("invalid shell_contract.json: {err}"))
    }

    /// Look up a destination's metadata by `destination_id` (e.g. `"logs"`).
    pub fn destination(&self, destination_id: &str) -> Option<&ShellDestinationMeta> {
        self.routes
            .destinations
            .iter()
            .find(|dest| dest.destination_id == destination_id)
    }

    /// Resolve all semantic colors into `ratatui::style::Color::Rgb` values.
    pub fn resolved_palette(&self) -> Result<ResolvedPalette, String> {
        let sc = &self.theme.semantic_colors;
        Ok(ResolvedPalette {
            background: parse_hex_color(&sc.background)?,
            surface: parse_hex_color(&sc.surface)?,
            panel: parse_hex_color(&sc.panel)?,
            surface_raised: parse_hex_color(&sc.surface_raised)?,
            surface_sunken: parse_hex_color(&sc.surface_sunken)?,
            border: parse_hex_color(&sc.border)?,
            text_primary: parse_hex_color(&sc.text_primary)?,
            text_muted: parse_hex_color(&sc.text_muted)?,
            text_disabled: parse_hex_color(&sc.text_disabled)?,
            focus_bg: parse_hex_color(&sc.focus_bg)?,
            focus_fg: parse_hex_color(&sc.focus_fg)?,
            focus_accent: parse_hex_color(&sc.focus_accent)?,
            active_fg: parse_hex_color(&sc.active_fg)?,
            value_fg: parse_hex_color(&sc.value_fg)?,
            status_ready_readable: parse_hex_color(&sc.status_ready_readable)?,
            status_warning_readable: parse_hex_color(&sc.status_warning_readable)?,
            status_error_readable: parse_hex_color(&sc.status_error_readable)?,
            status_paused: parse_hex_color(&sc.status_paused)?,
            footer_key: parse_hex_color(&sc.footer_key)?,
        })
    }

    /// Return the valid level chip IDs in declaration order from `keybindings.logs.level_filters`.
    pub fn valid_level_chips(&self) -> Vec<&str> {
        self.keybindings
            .logs
            .level_filters
            .iter()
            .map(|f| f.chip_id.as_str())
            .collect()
    }
}
