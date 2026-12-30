---
id: TASK-51256
title: Move Console off-screen poll side effects out of ChatScreen for ADR-385 Rule 5
status: Done
assignee:
  - '@antigravity'
created_date: '2026-12-29 19:40'
updated_date: '2026-12-29 19:40'
labels:
  - architecture
  - ratatui
  - console
  - adr-385
dependencies:
  - TASK-51254
priority: high
references:
  - backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
  - tldw_chatbook/Chat/console_offscreen_reconciler.py
  - tldw_chatbook/Chat/console_shell_host.py
  - tldw_chatbook/UI/Console_Modules/image.py
  - tldw_chatbook/UI/Screens/chat_screen.py
  - Tests/Chat/test_console_offscreen_reconciler.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
First slice of ADR-385 Rule 5 off-screen side-effect ownership for the Console (`chat`) destination: when `ConsoleShellRouteGuard.should_suppress_textual_screen_poll("chat")` pauses `ChatScreen`'s 0.2 s Textual poll while Ratatui owns `chat`, moves H3 image-edit and speech-context non-drawing side effects previously gated inside `ChatScreen._sync_native_console_chat_ui` (H3 image-edit dropped-session pruning, H3 durable completion hydration / pending-attachment consumption / draft cleanup / remount-stash filtering, H3 durable failure-notice hydration, and stale speech-context reconciliation) into an app-free off-screen owner (`ConsoleOffscreenReconciler` + `ConsoleOffscreenPollDriver`), suppresses hidden-mode Textual composer/UI sync races, and runs rollback catch-up on `chat` `True -> False` transitions only.

Remaining `_sync_native_console_chat_ui` / `_poll_transcript` effects are explicitly bounded and deferred to follow-up slices under ADR-385 Rule 5:
- **Intentionally view-only (ADR-385 Rule 3: hidden is not on screen):** Textual session tab/surface publication (`_sync_console_native_session_tabs`), control-bar/settings-recovery/mode-bar/rail DOM projection, transcript widget painting, fleet unseen-mark clearing (gated on `_console_screen_displayed()`), visible composer draft mirror, manual read acknowledgement, and survivor-tick Textual repaint.
- **Follow-up off-screen slices:** live config core-state push (`sync_console_core_state`), blank session/settings ensure, attach reconciliation, archive-recovery view sync, effective-scope/dictionary/world-book/avatar cache refresh, and run-settled heap refreeze (`request_console_heap_refreeze`).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `tldw_chatbook/Chat/console_offscreen_reconciler.py` provides a strictly Textual-free, app-free, thread-safe `ConsoleOffscreenReconciler` and `ConsoleOffscreenPollDriver` owning H3 image-edit dropped-session pruning, durable completion hydration/cleanup, durable failure-notice hydration, app remount-stash filtering, and registered speech-context reconciliation while `ConsoleShellRouteGuard.should_suppress_textual_screen_poll("chat")` is `True`
- [x] #2 `UI/Console_Modules/image.py` and `UI/Screens/chat_screen.py` delegate H3 pruning/reconciliation to the shared `ConsoleOffscreenReconciler` (single source of truth, zero duplicate logic), and `ChatScreen._on_shell_route_guard_changed` applies deferred visible-composer draft clears, persisted-rows cache invalidation, speech reconciliation, survivor-tick handoff, and catch-up sync on rollback
- [x] #3 `AppConsoleShellBridge` (`Chat/console_shell_host.py`) starts and cleanly stops `ConsoleOffscreenPollDriver` across flip, rollback, and bridge shutdown without introducing any new upward imports
- [x] #4 Targeted Python tests (`Tests/Chat/test_console_offscreen_reconciler.py`, Console H3 image-edit tests, shell handoff & app wiring tests), `ruff`, `./scripts/preflight.sh`, and Carbon review pass
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
```text
ADR required: no
ADR path: backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md (existing ADR)
Reason: Direct implementation of ADR-385 Rule 5 off-screen side-effect ownership for Console when Textual's 0.2 s poll is suppressed.
```

1. Create `tldw_chatbook/Chat/console_offscreen_reconciler.py` (zero Textual imports, zero `UI.*` imports) containing `H3_FAILURE_GUIDANCE_COPY`, `ConsoleOffscreenReconcileResult`, `ConsoleOffscreenReconciler`, `console_offscreen_reconciler_for_app`, `filter_h3_attachment_from_app_stash`, and `ConsoleOffscreenPollDriver`.
2. Update `UI/Console_Modules/image.py` to import `H3_FAILURE_GUIDANCE_COPY` and delegate H3 store cleanup/hydration and dropped-session pruning to the shared `ConsoleOffscreenReconciler`.
3. Update `UI/Screens/chat_screen.py` to delegate `_sync_native_console_chat_ui`'s H3 reconciliation, register/unregister its speech-context reconciler callback with the shared `ConsoleOffscreenReconciler`, and execute rollback catch-up (deferred composer draft clears, persisted-rows cache invalidation, speech reconciliation, survivor tick, and sync re-arm) in `_on_shell_route_guard_changed`.
4. Wire `ConsoleOffscreenPollDriver` lifecycle into `AppConsoleShellBridge.start()` and `close()` in `Chat/console_shell_host.py`.
5. Add unit & integration tests in `Tests/Chat/test_console_offscreen_reconciler.py` (including fresh-subprocess zero-Textual check, off-screen H3 completion/failure/session-drop reconciliation while Textual poll is paused, deferred composer draft clear + cache invalidation on rollback, and clean shutdown).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Extracted `ConsoleOffscreenReconciler`, `ConsoleOffscreenPollDriver`, `H3_FAILURE_GUIDANCE_COPY`, `console_offscreen_reconciler_for_app`, and `filter_h3_attachment_from_app_stash` into `tldw_chatbook/Chat/console_offscreen_reconciler.py` (zero Textual imports, zero upward imports, verified in a fresh subprocess).
- Delegated `UI/Console_Modules/image.py` (`_cleanup_h3_completion_in_store`, `_merge_h3_failure_notice_in_store`, `_reconcile_h3_image_edit_completions`, `_filter_h3_attachment_from_app_stash`) and `UI/Screens/chat_screen.py` (`_sync_native_console_chat_ui`, `on_mount`/`on_unmount` speech reconciler registration, `_on_shell_route_guard_changed` rollback catch-up) to the shared `ConsoleOffscreenReconciler`.
- Wired `ConsoleOffscreenPollDriver` into `AppConsoleShellBridge.start()` and `close()` in `tldw_chatbook/Chat/console_shell_host.py`.
- Diagnostic inventory review (`Docs/security/production-diagnostic-inventory.json`): inspected via `scripts/check_persistent_diagnostic_inventory.py --statements`; 1 statement moved verbatim from `UI/Console_Modules/image.py` (`Console image edit cleanup failed`, binding `component`, `phase`, `error_type=type(exc).__name__`) and 2 added in `Chat/console_offscreen_reconciler.py` (`Off-screen Console speech reconciliation failed` debug, `Off-screen Console reconciliation tick failed` warning — static strings + `error_type=type(exc).__name__` only, zero user content/secrets/paths). Regenerated and verified clean.
- Verification: `ruff check --select F,E9` clean; 267 targeted Python tests passed (`Tests/Chat/test_console_offscreen_reconciler.py`, `Tests/Chat/test_shell_handoff_and_app_wiring.py`, `Tests/Chat/test_console_shell_host_loopback.py`, `Tests/Chat/test_console_h3_image_edit.py`, `Tests/Backup_Recovery/test_image_edit_maintenance.py`, `Tests/Architecture/test_module_size_ratchet.py`).
- Carbon Round 1 findings (1 Critical, 6 Important, 8 Minor) resolved in `d71097f6c6`; Carbon Round 2 approved (`Ready to merge? Yes`, 0 Critical, 0 Important). Post-fix `ruff --select F,E9,I`, 292 targeted Python tests (including `Tests/Performance/test_console_tab_sync_source_ownership.py`), and `./scripts/preflight.sh` all green.
<!-- SECTION:NOTES:END -->
