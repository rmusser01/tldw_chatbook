//! Unit and rendering tests for the Ratatui Console view (ADR-385 Rule 5 Step 3).

use std::fs;
use std::path::PathBuf;

use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::Terminal;

use tldw_shell::console_protocol::{
    ConsoleChangedEvent, ConsoleReceipt, ConsoleReplyTail, ConsoleSnapshot,
};
use tldw_shell::console_view::{
    render_console_view, ConsoleFocusPane, ConsoleUiIntent, ConsoleViewState,
    MAX_COMPOSER_DRAFT_CHARS,
};
use tldw_shell::contract::ShellContract;
use tldw_shell::protocol::ControlMessage;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("Tests")
        .join("fixtures")
        .join("protocol")
        .join("console")
}

fn load_fixture_msg(filename: &str) -> ControlMessage {
    let raw = fs::read_to_string(fixture_dir().join(filename)).expect("read fixture");
    serde_json::from_str(&raw).expect("parse ControlMessage")
}

fn buffer_text(terminal: &Terminal<TestBackend>) -> String {
    let buf = terminal.backend().buffer();
    let mut out = String::new();
    for y in 0..buf.area.height {
        for x in 0..buf.area.width {
            out.push_str(buf[(x, y)].symbol());
        }
        out.push('\n');
    }
    out
}

#[test]
fn console_view_renders_fixture_snapshot_and_strips_escape_sequences() {
    let contract = ShellContract::load_embedded().expect("embedded contract");
    let palette = contract.resolved_palette().expect("resolved palette");
    let snap_msg = load_fixture_msg("console_snapshot_response.json");
    let mut snap = ConsoleSnapshot::from_control_message(&snap_msg).expect("snapshot");
    snap.messages[0].content = "safe \x1b[31minjected\x1b[0m text".to_string();

    let mut state = ConsoleViewState::new();
    state.apply_snapshot(snap);

    let backend = TestBackend::new(100, 26);
    let mut terminal = Terminal::new(backend).expect("test terminal");
    terminal
        .draw(|frame| render_console_view(&mut state, &contract, &palette, frame))
        .expect("render console view");

    let rendered = buffer_text(&terminal);
    assert!(rendered.contains("Chatbook"));
    assert!(rendered.contains("Fixture Chat"));
    // Ratatui TestBackend reserves a trailing empty cell for double-width emoji ("🌍 ").
    assert!(rendered.contains("Hello — "));
    assert!(rendered.contains("🌍"));
    assert!(rendered.contains(", world!"));
    assert!(rendered.contains("safe injected text"));
    assert!(!rendered.contains('\x1b'));
}

#[test]
fn console_view_stitches_unicode_q6_reply_tail_recovers_on_reset_and_surfaces_midstream_events() {
    let snap_msg = load_fixture_msg("console_snapshot_response.json");
    let mut snap = ConsoleSnapshot::from_control_message(&snap_msg).expect("snapshot");
    if let Some(latest) = snap.latest_message.as_mut() {
        latest.content = "Hello — ".to_string();
        latest.total_chars = 8;
    }
    if let Some(last_msg) = snap.messages.last_mut() {
        last_msg.content = "Hello — ".to_string();
    }

    let mut state = ConsoleViewState::new();
    state.apply_snapshot(snap);
    assert!(state.pending_reply_tail);

    let tail_req = state
        .next_reply_tail_request()
        .expect("streaming snapshot should schedule initial reply_tail request");
    assert_eq!(tail_req.after_offset, Some(8));

    // Apply incremental Q6 delta from golden fixture ("🌍, world!" at char offset 8).
    let tail_msg = load_fixture_msg("console_reply_tail_response.json");
    let tail = ConsoleReplyTail::from_control_message(&tail_msg).expect("tail fixture");
    state.apply_reply_tail(tail.clone());

    let active = state.active_reply_tail.as_ref().expect("active tail");
    assert_eq!(active.content, "Hello — 🌍, world!");
    assert_eq!(active.char_len, 17);
    assert_eq!(
        active.prefix_sha256.as_deref(),
        Some(tail.prefix_sha256.as_str())
    );
    assert_eq!(
        state
            .snapshot
            .as_ref()
            .unwrap()
            .messages
            .last()
            .unwrap()
            .content,
        "Hello — 🌍, world!"
    );

    // Mid-stream non-text event (e.g. approval raised while reply still streaming):
    // empty-delta tail with bumped sequence MUST schedule full snapshot refresh (Carbon C2).
    let mut non_text_tail = tail.clone();
    non_text_tail.offset = 17;
    non_text_tail.delta = String::new();
    non_text_tail.has_more = false;
    non_text_tail.sequence = 5;
    state.apply_reply_tail(non_text_tail);
    assert!(
        state.pending_snapshot_refresh,
        "non-text sequence bump while streaming must schedule snapshot reconciliation"
    );

    // Stale tail sequence without reset_required is ignored.
    let mut stale_tail = tail.clone();
    stale_tail.sequence = 2;
    stale_tail.offset = 0;
    stale_tail.delta = "stale".to_string();
    stale_tail.total_chars = 5;
    stale_tail.has_more = false;
    state.apply_reply_tail(stale_tail);
    assert_eq!(
        state.active_reply_tail.as_ref().unwrap().content,
        "Hello — 🌍, world!"
    );

    // Cross-session tail is ignored and never corrupts current chat's messages.
    let mut foreign_tail = tail.clone();
    foreign_tail.session_id = "sess-other".to_string();
    foreign_tail.message_id = "msg-other".to_string();
    foreign_tail.sequence = 99;
    let msg_count_before = state.snapshot.as_ref().unwrap().messages.len();
    state.apply_reply_tail(foreign_tail);
    assert_eq!(
        state.snapshot.as_ref().unwrap().messages.len(),
        msg_count_before
    );

    // clear_reply_tail_for_snapshot_recovery breaks any has_more livelock (Carbon C1).
    state.active_reply_tail.as_mut().unwrap().has_more = true;
    state.clear_reply_tail_for_snapshot_recovery();
    assert!(state.next_reply_tail_request().is_none());
    assert!(state.pending_snapshot_refresh);

    // Re-seed and verify `reset_required=true` reply tail cleanly replaces from offset 0.
    let reset_msg = load_fixture_msg("console_reply_tail_reset_response.json");
    let reset_tail = ConsoleReplyTail::from_control_message(&reset_msg).expect("reset tail");
    state.apply_reply_tail(reset_tail);
    assert_eq!(
        state.active_reply_tail.as_ref().unwrap().content,
        "Hello — 🌍, world!"
    );
    assert_eq!(state.active_reply_tail.as_ref().unwrap().char_len, 17);

    // `console.changed` with `reset_required: Some(true)` forces full snapshot reconciliation.
    let reset_evt = ConsoleChangedEvent {
        sequence: 9,
        reset_required: Some(true),
    };
    assert!(state.note_changed_event(&reset_evt));
    assert!(state.pending_snapshot_refresh);
    assert!(!state.pending_reply_tail);
}

#[test]
fn console_view_composer_preserves_draft_until_receipt_accepted_and_enforces_64k_budget() {
    let contract = ShellContract::load_embedded().expect("embedded contract");
    let snap_msg = load_fixture_msg("console_snapshot_response.json");
    let snap = ConsoleSnapshot::from_control_message(&snap_msg).expect("snapshot");

    let mut state = ConsoleViewState::new();
    state.apply_snapshot(snap);
    assert_eq!(state.focus, ConsoleFocusPane::Composer);

    for ch in "Hello Q6".chars() {
        let intent = state.handle_key_event(
            KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            &contract,
        );
        assert_eq!(intent, ConsoleUiIntent::None);
    }
    assert_eq!(state.composer_draft, "Hello Q6");

    let send_intent =
        state.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &contract);
    match send_intent {
        ConsoleUiIntent::SubmitCommand {
            action,
            target,
            payload,
        } => {
            assert_eq!(action, "send");
            assert_eq!(target["session_id"], "sess-fixture-1");
            assert_eq!(payload["text"], "Hello Q6");
            assert!(payload["expected_revisions"]["settings_revision"].is_u64());
        }
        other => panic!("expected SubmitCommand, got {other:?}"),
    }
    // Draft is preserved until the host confirms receipt (never wiped on pre-acceptance refusal).
    assert_eq!(state.composer_draft, "Hello Q6");

    let rcpt_msg = load_fixture_msg("console_command_response.json");
    let mut refused_rcpt = ConsoleReceipt::from_control_message(&rcpt_msg)
        .expect("parse receipt")
        .expect("non-null receipt");
    refused_rcpt.state = "refused".to_string();
    state.apply_receipt(refused_rcpt);
    assert_eq!(
        state.composer_draft, "Hello Q6",
        "refused send must preserve composer draft"
    );

    let accepted_rcpt = ConsoleReceipt::from_control_message(&rcpt_msg)
        .expect("parse receipt")
        .expect("non-null receipt");
    state.apply_receipt(accepted_rcpt);
    assert!(
        state.composer_draft.is_empty(),
        "accepted send clears composer draft"
    );
    assert!(state.pending_snapshot_refresh);
    assert!(state
        .notice
        .as_ref()
        .is_some_and(|n| !n.is_error && n.text.contains("send accepted")));

    // Non-ASCII draft at MAX_COMPOSER_DRAFT_CHARS stays within the 64 KiB JSON budget,
    // while an oversized raw string fails build_send_command cleanly.
    let at_cap: String = "🌍".repeat(MAX_COMPOSER_DRAFT_CHARS);
    assert!(state.build_send_command(&at_cap).is_ok());
    let over_budget: String = "🌍".repeat(12_000);
    assert!(state.build_send_command(&over_budget).is_err());
}

#[test]
fn console_view_retains_discovery_chats_across_targeted_snapshots_and_opens_saved_only_on_enter() {
    let contract = ShellContract::load_embedded().expect("embedded contract");
    let palette = contract.resolved_palette().expect("resolved palette");
    let disc_msg = load_fixture_msg("console_snapshot_discovery_response.json");
    let disc = ConsoleSnapshot::from_control_message(&disc_msg).expect("discovery snapshot");

    let mut state = ConsoleViewState::new();
    state.apply_snapshot(disc);
    assert_eq!(state.discovered_chats.len(), 2);
    assert_eq!(state.selected_chat_index, 0);

    // Applying a targeted 1-chat snapshot must NOT wipe the saved chat from discovered_chats.
    let targeted_msg = load_fixture_msg("console_snapshot_response.json");
    let targeted = ConsoleSnapshot::from_control_message(&targeted_msg).expect("targeted snapshot");
    assert_eq!(targeted.chats.len(), 1);
    state.apply_snapshot(targeted);
    assert_eq!(
        state.discovered_chats.len(),
        2,
        "targeted snapshot must preserve full discovered chat catalog"
    );

    // Tab moves focus Composer -> Chats; 'j' selects saved non-live chat WITHOUT mutating `open`.
    state.handle_key_event(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &contract);
    assert_eq!(state.focus, ConsoleFocusPane::Chats);
    let move_intent = state.handle_key_event(
        KeyEvent::new(KeyCode::Char('j'), KeyModifiers::NONE),
        &contract,
    );
    assert_eq!(
        move_intent,
        ConsoleUiIntent::None,
        "j/k scrolling over saved chats must not fire mutating open"
    );
    assert!(
        state.selected_live_target().is_none(),
        "saved chat selection must clear selected_live_target"
    );

    // Explicit Enter emits `open` targeting host identity.
    let open_intent =
        state.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &contract);
    match open_intent {
        ConsoleUiIntent::SubmitCommand {
            action,
            target,
            payload,
        } => {
            assert_eq!(action, "open");
            assert_eq!(target["server_epoch"], "epoch-fixture-1");
            assert_eq!(payload["conversation_id"], "conv-saved-1");
        }
        other => panic!("expected open SubmitCommand on Enter, got {other:?}"),
    }

    // Narrow 60-col render hides chat rail cleanly without panicking.
    let backend = TestBackend::new(60, 20);
    let mut terminal = Terminal::new(backend).expect("narrow terminal");
    terminal
        .draw(|frame| render_console_view(&mut state, &contract, &palette, frame))
        .expect("render narrow console");
    assert!(buffer_text(&terminal).contains("Console"));
}
