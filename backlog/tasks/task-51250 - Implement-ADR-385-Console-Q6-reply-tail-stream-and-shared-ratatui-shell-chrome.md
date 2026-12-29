---
id: TASK-51250
title: Implement ADR-385 Console Q6 reply-tail stream and shared ratatui shell chrome
status: Done
assignee:
  - '@antigravity'
created_date: '2026-12-28 16:35'
updated_date: '2026-12-28 16:35'
labels:
  - architecture
  - ratatui
  - console
  - protocol
dependencies:
  - TASK-51249
priority: high
references:
  - backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
  - tldw_chatbook/Chat/console_chat_store.py
  - tldw_chatbook/Chat/console_setup_probe_observer.py
  - tldw_chatbook/Chat/console_remote_projection.py
  - Tests/Chat/test_console_remote_q6_reply_tail.py
  - shell-rs/src/chrome.rs
  - shell-rs/src/logs_view.rs
  - shell-rs/tests/shell_chrome.rs
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Starts the ADR-385 Console vertical slice (Rules 4, 5, and 8): implements the host-side Q6 primitives — coalesced event-on-append content-free `console.changed` invalidations + target-checked bounded `read_reply_tail()` in `ConsoleRemoteProjection` (wire/relay cutover in `served_relay_publisher.py` and `control_protocol.py` lands in the next Console protocol task) — and adds shared ratatui shell chrome (`shell-rs/src/chrome.rs`: top navigation bar, active destination highlight, attention badge, global shortcut routing, and footer driven strictly by `shell_contract.json`).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `ConsoleChatStore.append_stream_chunk` notifies wildcard subscribers via `subscribe_all_stream_chunks` with zero net line-count growth and zero interference with per-session probe observers
- [x] #2 `ConsoleRemoteProjection.attach_reply_append_stream()` / `notify_reply_appended()` immediately publishes content-free `console.changed` invalidations (marshaled onto the serving event loop from worker threads) and `read_reply_tail()` serves target-checked, byte-budgeted incremental reply tails
- [x] #3 `shell-rs/src/chrome.rs` renders the shared navigation header bar, attention badge, global shortcut resolver, and footer from `ShellContract`, integrated into `logs_view.rs` and ready for the Console ratatui view
- [x] #4 Python unit tests, Rust `cargo fmt`/`clippy`/`test --locked`, `ruff`, and `./scripts/preflight.sh` pass
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
```text
ADR required: no
ADR path: backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md (existing ADR)
Reason: Direct implementation of accepted ADR-385 Rule 4/8 Q6 (event-on-append + target-checked reply tail) and shared ratatui chrome prerequisite before building the Console view.
```

1. Add multi-subscriber `subscribe_all_stream_chunks` in `tldw_chatbook/Chat/console_setup_probe_observer.py` and dispatch `"*"` in `tldw_chatbook/Chat/console_chat_store.py::append_stream_chunk` (0 net lines).
2. Add `attach_reply_append_stream()`, `detach_reply_append_stream()`, `notify_reply_appended()`, and `read_reply_tail()` to `tldw_chatbook/Chat/console_remote_projection.py`.
3. Add `shell-rs/src/chrome.rs` and wire top nav chrome into `shell-rs/src/logs_view.rs`.
4. Add unit/rendering tests in `Tests/Chat/test_console_remote_q6_reply_tail.py` and `shell-rs/tests/shell_chrome.rs`, and verify Rust + Python + preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Implemented ADR-385 Q6 event-on-append + target-checked `read_reply_tail()` in `ConsoleRemoteProjection` (`tldw_chatbook/Chat/console_remote_projection.py`), wired to `ConsoleChatStore.append_stream_chunk` via `subscribe_all_stream_chunks` (`console_setup_probe_observer.py`, 0 net lines added to `console_chat_store.py` at 22401/22401).
- Added shared ratatui chrome in `shell-rs/src/chrome.rs` (`render_shell_nav_bar`, `resolve_destination_shortcut`, `render_shell_footer`) driven from `shell_contract.json`, wired into `shell-rs/src/logs_view.rs`.
<!-- SECTION:NOTES:END -->
