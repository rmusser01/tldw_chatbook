---
id: TASK-47108
title: llama.cpp snapshot manager's mount-time refresh never runs
status: Done
assignee:
  - '@claude'
created_date: '2026-12-14 03:16'
updated_date: '2026-12-17 10:48'
labels:
  - llm-management
  - bug
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Widgets/llamacpp_snapshot_manager.py` calls `request_refresh()` at the end of `on_mount` (:147). In Textual 8.2.8 `is_mounted` is still False during `on_mount`, and `request_refresh` returns early when the widget is not mounted, so the call does nothing. TASK-45983's review confirmed this with a probe. The manager therefore shows whatever the service last told it until something else refreshes it: a service notification, `_screen_reentered` (on ScreenResume, which bumps `stack_updates`), or `LLM_Management_Window._show_view` (:2340-2343). A test for AC #1 must tell the mount-time refresh apart from those two paths. This may bear on TASK-45972's refresh-counter assertions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The dead mount-time refresh request is removed, and a test that fails before the change pins that opening the Models screen refreshes the snapshot manager exactly once, from the window's view activation
- [x] #2 The intended mount-time behaviour is stated, and no test counts a refresh that never happened
<!-- AC:END -->

## Implementation Plan

1. Probe the real Models open (run_test, push `LLMScreen`) to see which refresh requests are made, whether each runs, and what a `call_after_refresh` fix would do.
2. Decide the mount-time behaviour from that and the snapshot plan's "refresh on entry/re-entry"; make the code say it and keep TASK-45983's `_paintable()` guards untouched.
3. Add a test in `Tests/UI/test_llamacpp_snapshot_manager.py` that labels each refresh request by its path (manager mount, window view activation, screen re-entry), counts the refreshes that actually run, and is red before the fix.
4. Audit the tests for refresh counters on the manager (TASK-45972's included) for any that count the dead mount-time call.

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Finding.** A Pilot probe on dev 799a8432db (run_test, push `LLMScreen`) logged every `request_refresh` call with its caller and `is_mounted`. Opening Models made two requests:
- the manager's `on_mount` request, with `is_mounted=False`, which `request_refresh` dropped;
- `LLMManagementWindow._finish_view_activation` (the task's `_show_view` path), which ran once: 3 GETs (`/health`, `/props`, `/slots`). It runs from the window's `_finish_deferred_mount` → `_initialize_view`, whose first `active_view = "llama-cpp"` comes after the eagerly composed llama.cpp pane, and the manager inside it, have mounted.

So opening Models already refreshed the manager once, and the mount-time call was dead and redundant. **Runtime behaviour is unchanged by this task**: before and after, opening Models makes one refresh (3 GETs). AC #1 was reworded at review (2026-12-17) to say so; its original wording read as if opening did not refresh. Making it run with `call_after_refresh`, the brief's first suggestion, gave two concurrent refreshes and 6 GETs on every open, which contradicts AC #1's "once".

**Intended behaviour (AC #2).** The manager does not refresh itself at mount. Opening Models refreshes it once, from the window's first llama.cpp view activation. Switching back to the llama.cpp view refreshes it through the same activation, and screen re-entry refreshes it through `_screen_reentered`. This is the snapshot plan's "refresh on entry/re-entry" (`Docs/superpowers/plans/2026-09-04-llamacpp-slot-snapshots.md`). The fix removes the dead call and states this in a comment in `on_mount`. TASK-45983's `_paintable()` guards are untouched; their comment about `on_mount` still holds.

**Test.** `Tests/UI/test_llamacpp_snapshot_manager.py::test_opening_models_refreshes_the_manager_once_from_its_view_activation` labels each refresh request by its path: manager `on_mount` ("mount"), window `_finish_view_activation` ("view"), or `_screen_reentered` ("reentry"). It counts only refreshes that ran, each carrying the label of the request that built its coroutine. Opening Models gives requests `["view"]` and refreshes `["view"]`. A pushed and popped screen then adds `"reentry"` to both lists.
- Red at base: `assert ['mount', 'view'] == ['view']`. Green after the fix.
- Negative control: `self.call_after_refresh(self.request_refresh)` in `on_mount` fails with `assert ['other', 'view'] == ['view']` (reverted), so the test also rejects the double refresh.

**Refresh-counter audit (AC #2).** I searched Tests/ for `request_refresh`, `refresh_count` and `refreshes`, and read every count in `Tests/UI/test_llamacpp_snapshot_manager.py`, plus the manager references in `test_llamacpp_snapshot_settings.py`, `test_llm_deferred_views.py` and `test_llm_screen_lab_adoption.py`:
- Only `test_launcher_refresh_does_not_advance_dirty_preference_baseline` calls `request_refresh`. The manager is mounted at that point, so the refresh runs.
- The counters TASK-45972 names count HTTP calls (`len(h.calls) == before`), catalog records and `Static.update` writes. All of those happen for real.
- None counts the mount-time call, which never reached `run_worker`. No existing test changed.

TASK-45972 lead: the real open-time refresh starts from a `call_after_refresh` after the window mounts. It may still be in flight when a test captures `before` after a fixed `pause`.

**Lane.** The new node is in the UI census. The module is `bootstrap_profile`, which the census accepts since TASK-36478 restores the shared bootstrap config after each test (over 500 bootstrap_profile entries are listed); the older note that kept such nodes out (TASK-32873, ledger R11) no longer applies.

**Review r1 (2026-12-17, fresh reviewer; no Critical or Important findings).** Fixed: AC #1 reworded (above); an autouse fixture in the UI file fails any test whose run logs "Snapshot listener failed", restoring the tripwire TASK-47107's guard took from `_paint` regressions (it wraps the module's logger, because the app's start-up replaces every loguru handler and a test sink was gone by teardown; negative control: the manager subscribing a listener that raises errors the test at teardown with "Snapshot listener failed: RuntimeError"); the test's settle budget is 15 s and a timeout fails with the request and refresh lists; a pause sits between the pushed screen's push and pop; the `on_mount` comment states the intended behaviour without describing the removed call; the lesson says only the brief proposed `call_after_refresh`, and that the second worker's readiness probes take turns on the refresh lock. Not changed: naming the failed listener in the log (one production listener today, and the inventory accepts only `type(...).__name__`, which would print "method").

**Docs.** There is no visible behaviour change, so there is no User Guide edit. The incident is added to the existing `is_mounted`-in-`on_mount` entry in `backlog/docs/lessons-textual.md`.

**Files.** `tldw_chatbook/Widgets/llamacpp_snapshot_manager.py`, `Tests/UI/test_llamacpp_snapshot_manager.py`, `backlog/docs/lessons-textual.md`.
**Checks** (branch arch/bl-snapshot-listeners on dev 799a8432db, 2026-12-17). Covering files at `-n 4`: 701 passed, 7 failed. All 7 fail identically at base with the same command: `test_snapshot_live.py::test_live_profile_setup_uses_real_isolated_bulk_save_api` and the six `test_llm_deferred_views.py` tests, all with `RecoveryRequired`. `Tests/Architecture` serial: 1614 passed, 5 skipped. `ruff check --select F` on the changed files is clean, `Tests/lint/ruff_gate.py` reports RATCHET OK, and preflight passes.
<!-- SECTION:NOTES:END -->
