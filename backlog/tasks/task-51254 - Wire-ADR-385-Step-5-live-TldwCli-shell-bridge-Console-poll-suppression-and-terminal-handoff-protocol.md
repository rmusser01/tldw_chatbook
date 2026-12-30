---
id: TASK-51254
title: Wire ADR-385 Step 5 live TldwCli shell bridge, Console poll suppression, and terminal handoff protocol
status: Done
assignee:
  - '@antigravity'
created_date: '2026-12-29 14:20'
updated_date: '2026-12-29 14:35'
labels:
  - architecture
  - ratatui
  - console
  - logs
  - shell-rs
  - handoff
dependencies:
  - TASK-51253
priority: high
references:
  - backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
  - tldw_chatbook/Canvas/control_protocol.py
  - tldw_chatbook/Logs/shell_host_bridge.py
  - tldw_chatbook/Chat/console_shell_host.py
  - tldw_chatbook/app.py
  - tldw_chatbook/app_served.py
  - tldw_chatbook/Web_Server/served_console_app.py
  - tldw_chatbook/UI/Screens/chat_screen.py
  - shell-rs/src/protocol.rs
  - shell-rs/src/transport.rs
  - shell-rs/src/main.rs
  - Tests/fixtures/protocol/shell/shell_handoff_request.json
  - Tests/fixtures/protocol/shell/shell_handoff_response_accepted.json
  - Tests/fixtures/protocol/shell/shell_handoff_response_refused.json
  - Tests/fixtures/protocol/shell/shell_handoff_returned.json
  - Tests/Chat/test_shell_handoff_and_app_wiring.py
  - shell-rs/tests/python_rust_shell_router_loopback.rs
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implements Step 5 of the ADR-385 Console + Logs vertical slice: wires opt-in external Ratatui shell startup into `TldwCli` (`app.py` / `app_served.py` / `Web_Server/served_console_app.py` / `Chat/console_shell_host.py`) with immediate control-secret environment scrubbing (ADR-385 Rule 4) and strict isolation from `textual-serve`, pauses `ChatScreen`'s hidden 0.2 s Console run-poll timer whenever `ConsoleShellRouteGuard` owns the `"chat"` route (ADR-385 Rule 5, restoring immediately on rollback), and implements the two-phase terminal handoff wire protocol (`shell.handoff.request`, `shell.handoff.response`, `shell.handoff.returned`, and `health.response.handoff_supported`) over the single `Canvas/control_protocol.py` v3 channel with shared Python/Rust fixtures and live `--live-shell` terminal release/re-acquire + late-key forwarding (ADR-385 Rules 3 and 4).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `Canvas/control_protocol.py`, `shell-rs/src/protocol.rs`, `shell-rs/src/transport.rs`, and `Tests/fixtures/protocol/shell/*.json` implement the strictly validated v3 terminal handoff contract (`health.response.handoff_supported`, `shell.handoff.request`, `shell.handoff.response`, `shell.handoff.returned`) with shared Python and Rust fixture parity tests
- [x] #2 `TldwCli` detects opt-in external `tldw-shell` launches without interfering with `CHATBOOK_SERVED_CHILD` (`textual-serve`), immediately scrubs all `CHATBOOK_CANVAS_CONTROL_*` + `CHATBOOK_SHELL_FLIPPED_ROUTES` keys from `os.environ`, attaches `AppConsoleShellBridge` (wiring `services.platform.logs_service`, `_persistent_log_handler`, `console_runtime`, and handoff handler), retires cleanly on shell loss, and stays within `app.py` / `app_served.py` module-size ratchets
- [x] #3 `ChatScreen` suppresses its hidden 0.2 s `_console_transcript_sync_timer` (both at start and mid-tick) whenever `app._shell_route_guard.should_suppress_textual_screen_poll("chat")` is true and resumes polling cleanly once the route is rolled back
- [x] #4 `tldw-shell --live-shell` executes real two-phase terminal handoff for unmigrated destinations (`F4` Settings, `F5` Library, etc.) when `health.response.handoff_supported` is true — releasing the terminal before handing off, parking without reading stdin until `shell.handoff.returned` or channel close/signal, re-acquiring ratatui, routing to `return_destination`, and replaying `late_keys` — while falling back cleanly with zero terminal flicker on headless hosts
- [x] #5 Rust (`cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked`), Python targeted tests + `ruff` + `test_module_size_ratchet.py`, `./scripts/preflight.sh`, and Carbon review pass
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
```text
ADR required: no
ADR path: backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md (existing ADR)
Reason: Direct implementation of ADR-385 Rules 3 (terminal handoff + late keys), 4 (single control protocol framing + env secret scrubbing), 5 (live app wiring + hidden Console poll suppression), and 6 (opt-in only).
```

1. Extend `Canvas/control_protocol.py`, `shell-rs/src/protocol.rs`, and `shell-rs/src/transport.rs` with `health.response.handoff_supported`, `shell.handoff.request`, `shell.handoff.response`, and `shell.handoff.returned` + shared JSON fixtures under `Tests/fixtures/protocol/shell/`.
2. Extend `LogsShellHostBridge` and `AppConsoleShellBridge` with `on_handoff` / `send_handoff_returned` and app lifecycle helpers (`is_external_shell_launch`, `capture_external_shell_launch`, `start_external_shell_host`, `stop_external_shell_host`), wired minimally into `app.py`, `app_served.py`, and `Web_Server/served_console_app.py` (within size ratchets).
3. Add `_shell_suppresses_console_poll()` guard in `UI/Screens/chat_screen.py` around `_start_console_transcript_sync_timer()` and `_poll_transcript()`.
4. Wire two-phase terminal handoff + late-key replay into `shell-rs/src/main.rs` (`run_live_shell`) and add `--test-handoff-return-ms` test hook to `console_shell_host.py`.
5. Add comprehensive Python + Rust unit/fixture/loopback tests, run full verification + `./scripts/preflight.sh`, complete Carbon review, and open stacked PR on `#4611`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Added strictly validated additive v3 terminal handoff messages (`health.response.handoff_supported`, `shell.handoff.request`, `shell.handoff.response`, `shell.handoff.returned`) in `Canvas/control_protocol.py`, `shell-rs/src/protocol.rs`, and `shell-rs/src/transport.rs`, with shared JSON fixtures in `Tests/fixtures/protocol/shell/`.
- Added `is_external_shell_launch`, `capture_external_shell_launch`, `start_external_shell_host`, and `stop_external_shell_host` in `Chat/console_shell_host.py`, wired cleanly into `app.py`, `app_served.py`, and `Web_Server/served_console_app.py` (net -1 line in `app.py` -> 5752/5757, net -10 lines in `app_served.py` -> 140/150) with immediate control-secret + `CHATBOOK_SHELL_FLIPPED_ROUTES` env scrubbing and strict isolation from `CHATBOOK_SERVED_CHILD`.
- Added `_shell_suppresses_console_poll()` in `UI/Screens/chat_screen.py` pausing the hidden 0.2 s `_console_transcript_sync_timer` (both at start and mid-tick) whenever `ConsoleShellRouteGuard` owns `"chat"`, with instant resumption on rollback.
- Wired two-phase terminal handoff + ADR-385 Rule 3 Q3 late-key replay/re-handoff forwarding (`parse_late_key`, `ShellAppState::apply_handoff_return`) into `shell-rs/src/shell_router.rs` and `shell-rs/src/main.rs` (`run_live_shell`), plus `--test-handoff-return-ms` in `console_shell_host.py` for real Rust↔Python handoff loopback testing.
- Verified `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked` (35/35 passed), `ruff`, `pytest` (334 passed across `test_shell_handoff_and_app_wiring.py`, `test_console_shell_host_loopback.py`, `test_console_q6_protocol.py`, `test_control_protocol.py`, `test_logs_shell_host_bridge.py`, `test_module_size_ratchet.py`, `test_app_extracted_patch_targets.py`), and `./scripts/preflight.sh`.
- Addressed all 19 Carbon Round-1 findings: wired real `AppTerminalHandoffController` backed by `suspend_textual_host_for_shell` and `app_navigation.py::handle_screen_navigation`, restricted `health.response.handoff_supported` to genuinely handoff-capable hosts, added opaque `handoff_id` correlation + strict `accepted`/`destination`/`reason`/`handoff_supported: null` parity validation, fail-closed timeout handling + POSIX `SIGINT` handling + stale-return drain + zero-flash re-handoff in `main.rs`, dedicated bounded `lifecycle_events` queue in `CanvasControlBroker`, bounded single-slot `shell.handoff.returned` in `ShellControlSession`, `_await_served_control_start` external-shell support, `ChatScreen` route-guard listener auto-resume + secondary timer gating, and expanded Python/Rust regression coverage.
- Addressed all Carbon Round-2 findings: moved `maybe_return_for_navigation` into `NavigationMixin._run_admitted_screen_navigation` (so `TldwCli._dispatch_screen_navigation` hits it), failed closed on `self._hold_error` during re-suspend in `AppTerminalHandoffController` (closing the control adapter instead of emitting a false `shell.handoff.returned` or clean refusal), switched `run_live_shell`'s handoff error handler to allowlist only `host_control_error`, and executed preceding command intents before chaining immediate late-key re-handoffs.
- Follow-up gates tracked before promoting `--live-shell` past opt-in: compose with PR #4569 (`app_host_presentation.py`) + PR #4587 (`shell_quiet_start.py`) once merged for pre-`on_mount` quiet-start, and complete ADR-385 Rule 5 off-screen ownership for non-drawing Console poll side effects.
<!-- SECTION:NOTES:END -->
