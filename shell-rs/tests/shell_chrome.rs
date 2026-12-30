//! Contract and rendering tests for shared ratatui shell chrome (ADR-385).

use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::Terminal;

use tldw_shell::chrome::{
    nav_bar_tab_hitboxes, ordered_destinations, render_shell_footer, render_shell_nav_bar,
    resolve_destination_shortcut, resolve_nav_bar_click,
};
use tldw_shell::contract::ShellContract;

fn render_nav_row(
    width: u16,
    active_dest: &str,
    badge: Option<&str>,
    contract: &ShellContract,
) -> String {
    let palette = contract.resolved_palette().expect("palette");
    let backend = TestBackend::new(width, 2);
    let mut terminal = Terminal::new(backend).expect("test terminal");
    terminal
        .draw(|frame| {
            let nav_area = ratatui::layout::Rect::new(0, 0, width, 1);
            render_shell_nav_bar(active_dest, badge, contract, &palette, frame, nav_area);
        })
        .expect("draw nav");
    let buf = terminal.backend().buffer();
    (0..width).map(|x| buf[(x, 0)].symbol()).collect()
}

#[test]
fn shared_chrome_renders_destinations_active_highlight_and_attention_badge() {
    let contract = ShellContract::load_embedded().expect("embedded contract");
    let palette = contract.resolved_palette().expect("palette");
    let ordered = ordered_destinations(&contract);
    assert!(!ordered.is_empty());

    let backend = TestBackend::new(120, 4);
    let mut terminal = Terminal::new(backend).expect("test terminal");
    terminal
        .draw(|frame| {
            let area = frame.area();
            let nav_area = ratatui::layout::Rect::new(0, 0, area.width, 1);
            let footer_area = ratatui::layout::Rect::new(0, 3, area.width, 1);
            render_shell_nav_bar("logs", Some("2 err"), &contract, &palette, frame, nav_area);
            render_shell_footer(
                &[("/", "filter"), ("p", "pause")],
                &contract,
                &palette,
                frame,
                footer_area,
            );
        })
        .expect("draw chrome");

    let buf = terminal.backend().buffer();
    let row0: String = (0..120).map(|x| buf[(x, 0)].symbol()).collect();
    let row3: String = (0..120).map(|x| buf[(x, 3)].symbol()).collect();
    assert!(row0.contains("Chatbook"));
    assert!(row0.contains("Logs"));
    assert!(row0.contains("2 err"));
    assert!(row3.contains("filter"));
    assert!(row3.contains("quit"));
}

#[test]
fn nav_bar_preserves_active_destination_and_attention_badge_at_80_and_60_columns() {
    let contract = ShellContract::load_embedded().expect("embedded contract");

    // Carbon #3: at 80 columns, BOTH active "Logs" and "2 err" attention badge must fit.
    let row80 = render_nav_row(80, "logs", Some("2 err"), &contract);
    assert!(
        row80.contains("Logs"),
        "80-col nav dropped active Logs: {row80:?}"
    );
    assert!(
        row80.contains("2 err"),
        "80-col nav dropped attention badge: {row80:?}"
    );

    // At 60 columns, active "Logs" and badge must still fit without clipping off-screen.
    let row60 = render_nav_row(60, "logs", Some("2 err"), &contract);
    assert!(
        row60.contains("Logs"),
        "60-col nav dropped active Logs: {row60:?}"
    );
    assert!(
        row60.contains("2 err"),
        "60-col nav dropped attention badge: {row60:?}"
    );

    // Empty badge Some("") must reserve 0 columns (identical to None).
    let row_empty = render_nav_row(80, "logs", Some(""), &contract);
    let row_none = render_nav_row(80, "logs", None, &contract);
    assert_eq!(row_empty, row_none);
}

#[test]
fn resolve_destination_shortcut_maps_primary_and_compatibility_hotkeys() {
    let contract = ShellContract::load_embedded().expect("embedded contract");
    let fn_dest = contract
        .routes
        .destinations
        .iter()
        .find(|d| d.shortcut.to_ascii_lowercase().starts_with('f'))
        .expect("at least one F-key destination in shell_contract.json");
    let f_num: u8 = fn_dest.shortcut[1..]
        .parse()
        .expect("numeric F-key shortcut");
    let ev = KeyEvent::new(KeyCode::F(f_num), KeyModifiers::NONE);
    assert_eq!(
        resolve_destination_shortcut(ev, &contract),
        Some(fn_dest.destination_id.as_str())
    );

    // Carbon #1: compatibility_shortcuts maps route_alias -> shortcut (ctrl+6 -> library, ctrl+9 -> settings).
    assert_eq!(
        resolve_destination_shortcut(
            KeyEvent::new(KeyCode::Char('6'), KeyModifiers::CONTROL),
            &contract
        ),
        Some("library")
    );
    assert_eq!(
        resolve_destination_shortcut(
            KeyEvent::new(KeyCode::Char('9'), KeyModifiers::CONTROL),
            &contract
        ),
        Some("settings")
    );

    // Global quit (ctrl+q) must not map to a destination.
    let quit_ev = KeyEvent::new(KeyCode::Char('q'), KeyModifiers::CONTROL);
    assert_eq!(resolve_destination_shortcut(quit_ev, &contract), None);
}

#[test]
fn resolve_nav_bar_click_matches_rendered_tabs_at_140_80_and_60_columns() {
    let contract = ShellContract::load_embedded().expect("embedded contract");
    for width in [140u16, 80u16, 60u16] {
        let nav_area = ratatui::layout::Rect::new(0, 0, width, 1);
        let row = render_nav_row(width, "home", Some("2 err"), &contract);
        let hitboxes = nav_bar_tab_hitboxes("home", Some("2 err"), &contract, nav_area);
        assert!(
            !hitboxes.is_empty(),
            "width={width} must render at least active tab"
        );
        for tab in &hitboxes {
            assert!(tab.start_col < tab.end_col);
            assert!(tab.end_col <= width);
            let slice: String = row
                .chars()
                .skip(usize::from(tab.start_col))
                .take(usize::from(tab.end_col - tab.start_col))
                .collect();
            let meta = contract.destination(&tab.destination_id).expect("meta");
            assert!(
                slice.contains(&meta.label),
                "width={width} hitbox {:?} slice {slice:?} did not contain label {:?}",
                tab,
                meta.label
            );
            assert_eq!(
                resolve_nav_bar_click(tab.start_col, 0, "home", Some("2 err"), &contract, nav_area)
                    .as_deref(),
                Some(tab.destination_id.as_str())
            );
            assert_eq!(
                resolve_nav_bar_click(
                    tab.end_col - 1,
                    0,
                    "home",
                    Some("2 err"),
                    &contract,
                    nav_area
                )
                .as_deref(),
                Some(tab.destination_id.as_str())
            );
        }
        assert_eq!(
            resolve_nav_bar_click(1, 0, "home", Some("2 err"), &contract, nav_area),
            None
        );
        assert_eq!(
            resolve_nav_bar_click(
                hitboxes[0].start_col,
                1,
                "home",
                Some("2 err"),
                &contract,
                nav_area
            ),
            None
        );
    }
}
