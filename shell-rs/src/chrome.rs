//! Shared ratatui shell chrome (ADR-385 counterpart to ADR-011).
//!
//! Renders the navigation header bar, active destination highlight, global
//! attention badge, and global footer shortcuts strictly from the generated
//! `ShellContract` (`shell_contract.json`) so every ratatui destination shares
//! one consistent visual language with zero hand-copied routes or colors.

use ratatui::crossterm::event::{KeyEvent, KeyEventKind};
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::Frame;

use crate::contract::{ResolvedPalette, ShellContract, ShellDestinationMeta};
use crate::logs_view::matches_binding_key;

/// Return primary shell destinations ordered by `navigation_priority` (ascending).
pub fn ordered_destinations(contract: &ShellContract) -> Vec<&ShellDestinationMeta> {
    let mut items: Vec<&ShellDestinationMeta> = contract.routes.destinations.iter().collect();
    items.sort_by_key(|d| (d.navigation_priority, d.destination_id.as_str()));
    items
}

/// Resolve a global destination shortcut key event to a canonical `destination_id`
/// using `contract.routes.destinations` and `compatibility_shortcuts`.
pub fn resolve_destination_shortcut(event: KeyEvent, contract: &ShellContract) -> Option<&str> {
    if event.kind == KeyEventKind::Release {
        return None;
    }
    for dest in &contract.routes.destinations {
        if !dest.shortcut.is_empty() && matches_binding_key(&event, &dest.shortcut) {
            return Some(dest.destination_id.as_str());
        }
    }
    // `compatibility_shortcuts` in shell_contract.json maps `route_alias -> shortcut`
    // (e.g. `"artifacts": "ctrl+6"`, `"mcp": "ctrl+9"`).
    for (route_or_dest, shortcut) in &contract.routes.compatibility_shortcuts {
        if !shortcut.is_empty() && matches_binding_key(&event, shortcut) {
            if let Some(alias) = contract.routes.route_aliases.get(route_or_dest) {
                return Some(alias.destination_id.as_str());
            }
            if let Some(dest) = contract.destination(route_or_dest) {
                return Some(dest.destination_id.as_str());
            }
        }
    }
    None
}

fn format_dest_label(dest: &ShellDestinationMeta) -> String {
    if dest.shortcut.is_empty() {
        format!(" {} ", dest.label)
    } else {
        format!(" {}:{} ", dest.shortcut.to_uppercase(), dest.label)
    }
}

/// Render the shared single-row top navigation bar across ratatui destinations.
///
/// Reserves terminal display width (`Span::width()`) for both the active
/// destination tab and any non-empty attention badge before packing inactive
/// tabs so the active destination and badge never clip off-screen at 80 columns
/// or narrower widths.
pub fn render_shell_nav_bar(
    active_destination_id: &str,
    attention_badge: Option<&str>,
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    if area.height == 0 || area.width == 0 {
        return;
    }

    let total_width = area.width as usize;
    let badge_clean = attention_badge.filter(|b| !b.is_empty());
    let badge_span = badge_clean.map(|b| {
        Span::styled(
            format!(" {b} "),
            Style::default()
                .fg(palette.status_warning_readable)
                .bg(palette.surface_sunken)
                .add_modifier(Modifier::BOLD),
        )
    });
    let badge_reserved = badge_span.as_ref().map_or(0, |s| s.width() + 2);

    let ordered = ordered_destinations(contract);
    let active_dest = ordered
        .iter()
        .copied()
        .find(|d| d.destination_id == active_destination_id);
    let active_reserved = active_dest.map_or(0, |d| Span::raw(format_dest_label(d)).width() + 1);

    let brand_span = Span::styled(
        " Chatbook ",
        Style::default()
            .fg(palette.focus_accent)
            .bg(palette.surface_sunken)
            .add_modifier(Modifier::BOLD),
    );
    let include_brand = brand_span.width() + active_reserved + badge_reserved <= total_width;

    let mut spans: Vec<Span<'_>> = Vec::new();
    let mut used_width = 0usize;
    if include_brand {
        used_width += brand_span.width();
        spans.push(brand_span);
    }

    let mut active_emitted = active_dest.is_none();
    for dest in ordered {
        let is_active = dest.destination_id == active_destination_id;
        let label = format_dest_label(dest);
        let style = if is_active {
            Style::default()
                .fg(palette.active_fg)
                .bg(palette.focus_bg)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default()
                .fg(palette.text_muted)
                .bg(palette.surface_sunken)
        };
        let tab_span = Span::styled(label, style);
        let sep_width = usize::from(!spans.is_empty());
        let tab_cost = sep_width + tab_span.width();

        if is_active {
            if sep_width > 0 {
                spans.push(Span::raw(" "));
            }
            spans.push(tab_span);
            used_width += tab_cost;
            active_emitted = true;
            continue;
        }

        let future_reserved = badge_reserved + if active_emitted { 0 } else { active_reserved };
        if used_width + tab_cost + future_reserved > total_width {
            continue;
        }
        if sep_width > 0 {
            spans.push(Span::raw(" "));
        }
        spans.push(tab_span);
        used_width += tab_cost;
    }

    if let Some(badge) = badge_span {
        if used_width + 2 + badge.width() <= total_width {
            spans.push(Span::raw("  "));
            spans.push(badge);
        } else if used_width + 1 + badge.width() <= total_width {
            spans.push(Span::raw(" "));
            spans.push(badge);
        }
    }

    let widget = Paragraph::new(Line::from(spans)).style(
        Style::default()
            .bg(palette.surface_sunken)
            .fg(palette.text_muted),
    );
    frame.render_widget(widget, area);
}

/// Render the shared single-row footer bar combining destination hints + global quit.
pub fn render_shell_footer(
    hints: &[(&str, &str)],
    contract: &ShellContract,
    palette: &ResolvedPalette,
    frame: &mut Frame<'_>,
    area: Rect,
) {
    if area.height == 0 || area.width == 0 {
        return;
    }
    let quit_key = contract
        .keybindings
        .global
        .iter()
        .find(|b| b.action == "quit")
        .map_or("ctrl+q", |b| b.key.as_str());

    let mut spans: Vec<Span<'_>> = Vec::with_capacity(hints.len() * 3 + 5);
    spans.push(Span::raw(" "));
    for (idx, (key, label)) in hints.iter().enumerate() {
        if idx > 0 {
            spans.push(Span::raw("   "));
        }
        spans.push(Span::styled(
            (*key).to_string(),
            Style::default()
                .fg(palette.footer_key)
                .add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::styled(
            format!(" {label}"),
            Style::default().fg(palette.text_muted),
        ));
    }
    if !hints.is_empty() {
        spans.push(Span::raw("   "));
    }
    spans.push(Span::styled(
        quit_key.to_string(),
        Style::default()
            .fg(palette.footer_key)
            .add_modifier(Modifier::BOLD),
    ));
    spans.push(Span::styled(
        " quit",
        Style::default().fg(palette.text_muted),
    ));

    let widget = Paragraph::new(Line::from(spans)).style(
        Style::default()
            .bg(palette.surface_sunken)
            .fg(palette.text_muted),
    );
    frame.render_widget(widget, area);
}
