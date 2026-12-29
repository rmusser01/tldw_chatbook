//! Contract and rendering tests for shared ratatui shell chrome (ADR-385).

use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::Terminal;

use tldw_shell::chrome::{
    ordered_destinations, render_shell_footer, render_shell_nav_bar, resolve_destination_shortcut,
};
use tldw_shell::contract::ShellContract;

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
fn resolve_destination_shortcut_maps_shell_contract_hotkeys() {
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

    // Global quit (ctrl+q) must not map to a destination.
    let quit_ev = KeyEvent::new(KeyCode::Char('q'), KeyModifiers::CONTROL);
    assert_eq!(resolve_destination_shortcut(quit_ev, &contract), None);
}
