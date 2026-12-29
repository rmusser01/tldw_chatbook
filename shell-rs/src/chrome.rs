//! Shared ratatui shell chrome (ADR-385 counterpart to ADR-011).
//!
//! Renders the navigation header bar, active destination highlight, global
//! attention badge, and global footer shortcuts strictly from the generated
//! `ShellContract` (`shell_contract.json`) so every ratatui destination shares
//! one consistent visual language with zero hand-copied routes or colors.

use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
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
    for (shortcut, route_or_dest) in &contract.routes.compatibility_shortcuts {
        if matches_binding_key(&event, shortcut) {
            if let Some(alias) = contract.routes.route_aliases.get(route_or_dest) {
                return Some(alias.destination_id.as_str());
            }
            if let Some(dest) = contract.destination(route_or_dest) {
                return Some(dest.destination_id.as_str());
            }
        }
    }
    // Convenience: Ctrl+Q / global quit is not a destination route.
    if event.code == KeyCode::Char('q') && event.modifiers.contains(KeyModifiers::CONTROL) {
        return None;
    }
    None
}

/// Render the shared single-row top navigation bar across ratatui destinations.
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

    let mut spans: Vec<Span<'_>> = vec![Span::styled(
        " Chatbook ",
        Style::default()
            .fg(palette.focus_accent)
            .bg(palette.surface_sunken)
            .add_modifier(Modifier::BOLD),
    )];

    let mut used_width = 10usize;
    let badge_width = attention_badge.map_or(0, |b| b.chars().count() + 4);
    let max_nav_width = (area.width as usize).saturating_sub(badge_width);

    for dest in ordered_destinations(contract) {
        let is_active = dest.destination_id == active_destination_id;
        let label = if dest.shortcut.is_empty() {
            format!(" {} ", dest.label)
        } else {
            format!(" {}:{} ", dest.shortcut.to_uppercase(), dest.label)
        };
        let label_len = label.chars().count();
        if used_width + label_len + 1 > max_nav_width && !is_active {
            continue;
        }
        spans.push(Span::raw(" "));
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
        spans.push(Span::styled(label, style));
        used_width += label_len + 1;
    }

    if let Some(badge) = attention_badge {
        if !badge.is_empty() && used_width + badge_width <= area.width as usize {
            spans.push(Span::raw("  "));
            spans.push(Span::styled(
                format!(" {badge} "),
                Style::default()
                    .fg(palette.status_warning_readable)
                    .bg(palette.surface_sunken)
                    .add_modifier(Modifier::BOLD),
            ));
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

    let mut spans: Vec<Span<'_>> = Vec::with_capacity(hints.len() * 3 + 4);
    for (idx, (key, label)) in hints.iter().enumerate() {
        if idx > 0 {
            spans.push(Span::raw("  "));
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
        spans.push(Span::raw("  "));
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
