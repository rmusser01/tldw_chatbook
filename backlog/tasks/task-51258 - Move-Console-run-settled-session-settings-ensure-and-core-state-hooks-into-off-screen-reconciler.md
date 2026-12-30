---
id: task-51258
title: Move Console run-settled, session-settings ensure, and core-state hooks into off-screen reconciler (Slice 2)
status: In Progress
assignee:
  - '@agent'
created_date: '2026-12-29 21:15'
labels:
  - architecture
  - ratatui
  - console
  - adr-385
dependencies:
  - task-51256
priority: high
---

## Description

Slice 2 of ADR-385 Rule 5 Console off-screen side-effect ownership stacked on `TASK-51256` (`#4641`): keep non-drawing Console lifecycle transitions alive while `ConsoleShellRouteGuard` suppresses Textual's 0.2 s `_poll_transcript` / `_sync_native_console_chat_ui` loop:

1. **Run-settled transition detection off-screen**: app-free `console_runtime_has_active_run` predicate matching `ChatScreen._console_transcript_poll_needed` (minus Textual workers), seeded on route-flip so runs already active at flip time trigger `run_settled` listeners (such as persisted-rows cache invalidation) and stage `run_settled_while_hidden` for `request_console_heap_refreeze(..., "run_settled")` upon rollback, with clean reset on rollback to prevent false positives.
2. **Active session & settings ensure off-screen**: `reconcile_active_session_settings` ensures a blank session or missing `session.settings` is populated using an injected `build_default_settings` factory while respecting `ordered_resume_pending` (never creating orphan bootstrap sessions during ordered saved-conversation resume).
3. **Core-state refresh hook off-screen**: `register_core_state_reconciler` / `reconcile_core_state` runs registered non-DOM core provider/workspace state refresh callbacks safely with lock separation and exception isolation.

ADR required: no
ADR path: N/A
Reason: Direct implementation of ADR-385 Rule 5 extending the `ConsoleOffscreenReconciler` / `ConsoleOffscreenPollDriver` seam introduced in `TASK-51256`.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] `tldw_chatbook/Chat/console_offscreen_reconciler.py` remains strictly Textual-free and `UI.*`-free while adding `console_runtime_has_active_run`, `seed_run_activity`, `reset_run_activity_tracking`, `reconcile_run_settled`, `register_run_settled_listener`/`unregister_run_settled_listener`, `consume_run_settled_while_hidden`, `reconcile_active_session_settings`, and `register_core_state_reconciler`/`unregister_core_state_reconciler`/`reconcile_core_state`.
- [ ] `ConsoleOffscreenPollDriver` accepts optional `read_runtime`, `build_default_settings`, and `ordered_resume_pending`, seeds run activity on flip-to-hidden, resets run-activity tracking on rollback/close, and drives all Slice 2 hooks in `tick_once()`.
- [ ] `AppConsoleShellBridge` wires `read_runtime` into `ConsoleOffscreenPollDriver`; `UI/Console_Modules/transcript.py` and `ChatScreen` attach/detach speech + run-settled cache invalidation callbacks and trigger `request_console_heap_refreeze(screen, "run_settled")` on rollback when a run settled off-screen, staying within `test_screen_size_ratchet.py`.
- [ ] `Docs/security/production-diagnostic-inventory.json` is reviewed via `--statements` and regenerated if diagnostic statements change.
- [ ] Unit, integration, architecture, and preflight checks pass with Carbon review sign-off.
<!-- AC:END -->
