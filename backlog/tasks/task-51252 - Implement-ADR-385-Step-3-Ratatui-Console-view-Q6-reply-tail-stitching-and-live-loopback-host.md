---
id: TASK-51252
title: Implement ADR-385 Step 3 Ratatui Console view, Q6 reply tail stitching, and live loopback host
status: Done
assignee:
  - '@antigravity'
created_date: '2026-12-29 13:06'
updated_date: '2026-12-29 13:06'
labels:
  - architecture
  - ratatui
  - console
  - shell-rs
dependencies:
  - TASK-51251
priority: high
references:
  - backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
  - shell-rs/src/transport.rs
  - shell-rs/src/console_view.rs
  - shell-rs/src/main.rs
  - shell-rs/tests/console_view.rs
  - shell-rs/tests/python_rust_console_loopback.rs
  - tldw_chatbook/Chat/console_shell_host.py
  - Tests/Chat/test_console_shell_host_loopback.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implements Step 3 of the ADR-385 Console vertical slice: adds typed Console RPC methods and coalesced `console.changed` push handling to `shell-rs/src/transport.rs`, builds the pure-UI Ratatui Console view (`shell-rs/src/console_view.rs`) with snapshot hydration, Unicode-scalar Q6 `console.reply_tail` delta stitching + SHA-256 prefix drift recovery, chat-rail selection, bounded transcript scrolling, composer drafting, and host-validated ticket → command → receipt submission, wires `--demo-console` and `--live-console` modes in `shell-rs/src/main.rs`, and adds an opt-in Textual-free Python↔Rust live Console loopback host + cross-language integration test.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `ShellControlSession` in `shell-rs/src/transport.rs` exposes typed Console RPCs (`request_console_snapshot`, `request_console_reply_tail`, `request_console_events`, `request_console_ticket`, `send_console_command`, `request_console_receipt`) and coalesces `console.changed` push events while preserving `reset_required=true`
- [x] #2 `shell-rs/src/console_view.rs` renders the shared ADR-385 shell chrome, chat list rail, sanitized transcript viewport, composer, and receipt/status banner strictly from `ShellContract` tokens, supports Q6 incremental `console.reply_tail` stitching (Unicode scalar offsets + prefix SHA-256 reset recovery), and keeps all durable/permission authority in the host
- [x] #3 `tldw_chatbook/Chat/console_shell_host.py` runs an opt-in standalone Console host bridge over `LogsShellHostBridge` + `ServedRelayPublisher` serving `console.snapshot`, `console.reply_tail`, `console.events`, `console.ticket`, `console.command`, `console.receipt`, and coalesced `console.changed` on live reply stream appends
- [x] #4 Rust unit/render/loopback tests (`cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked`) and Python targeted tests + `ruff` + `./scripts/preflight.sh` pass
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
```text
ADR required: no
ADR path: backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md (existing ADR)
Reason: Direct implementation of ADR-385 Rule 5 Step 3 (Ratatui Console view, transport RPCs, Q6 tail stitching, and live Python↔Rust loopback verification).
```

1. Extend `shell-rs/src/transport.rs` with coalesced `console.changed` (preserving `reset_required=true` across bursts and waking `notify_rx`) plus typed Console RPC helpers.
2. Create `shell-rs/src/console_view.rs` implementing `ConsoleViewState`, Q6 reply-tail stitching (`apply_reply_tail`, `pending_reply_tail_request`, `expected_prefix_sha256` continuity and `reset_required` recovery), chat-rail selection, bounded transcript scrolling, composer drafting (`send` via ticket → command → receipt), and shared `chrome.rs` rendering.
3. Wire `--demo-console` and `--live-console -- <host-cmd>` into `shell-rs/src/main.rs` (including multi-destination switching between Console and Logs on the live channel).
4. Add Textual-free opt-in demo/loopback host `tldw_chatbook/Chat/console_shell_host.py` using `LogsShellHostBridge`, `ConsoleRemoteProjection`, `ConsoleRemoteCommands`, and `ConsoleRemoteReceipts`, plus cross-language `shell-rs/tests/python_rust_console_loopback.rs` and `Tests/Chat/test_console_shell_host_loopback.py`.
5. Run Rust/Python/preflight verification, obtain Carbon review sign-off, and open a stacked PR on top of PR #4601.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Extended `shell-rs/src/transport.rs` with broker-minted `host_identity()`, latest-wins coalesced `console.changed` push handling (preserving `reset_required: Some(true)` across bursts), and typed Console RPC methods (`request_console_snapshot`, `request_console_reply_tail`, `request_console_events`, `request_console_ticket`, `send_console_command`, `request_console_receipt`).
- Implemented pure-UI Ratatui Console view in `shell-rs/src/console_view.rs` using shared `chrome.rs` + `ShellContract` tokens: responsive chat rail + sanitized transcript viewport + composer + receipt/status bar, Unicode-scalar Q6 `console.reply_tail` delta stitching with prefix SHA-256 drift recovery, and ticketed `send` (`expected_revisions`) / `open` / `stop` intents.
- Wired `--demo-console` and `--live-console -- <host-cmd>` into `shell-rs/src/main.rs`.
- Added opt-in standalone loopback host `tldw_chatbook/Chat/console_shell_host.py` backed by real `ConsoleRemoteProjection`, `ConsoleRemoteCommands`, `ConsoleRemoteReceipts`, `ConsoleCommandReceiptRepository` (in-memory SQLite), `LogsShellHostBridge`, and `ServedRelayPublisher` (Q6 immediate append pushes).
- Verified `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked` (26/26 passed), `pytest` (`test_console_shell_host_loopback.py` + `test_console_q6_protocol.py` + `test_module_size_ratchet.py`), `ruff`, and `./scripts/preflight.sh`.
<!-- SECTION:NOTES:END -->
