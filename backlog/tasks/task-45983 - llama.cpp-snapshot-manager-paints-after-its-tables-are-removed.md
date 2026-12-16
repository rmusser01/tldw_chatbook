---
id: TASK-45983
title: llama.cpp snapshot manager paints after its tables are removed
status: Done
assignee: []
created_date: '2026-12-12 07:13'
labels:
  - bug
  - ui
  - llm-management
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`LlamaCppSnapshotManager._paint` (`tldw_chatbook/Widgets/llamacpp_snapshot_manager.py`) runs from a service subscription and a 1-second timer. It checks `is_mounted` and then calls `query_one("#snapshot-slots", DataTable)`, which can raise `NoMatches` while the widget is being removed and its children are already gone. Found under TASK-45973: two size-matrix nodes failed once at -n 4 with that `NoMatches` as the matrix left the model-management destination. Attributed by reading; seen in one run only. It may also explain some of TASK-45972's intermittent llama.cpp snapshot manager UI failures.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A paint that fires while the manager is being removed does nothing and raises nothing
- [x] #2 A test drives a paint during removal and fails without the fix
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** In Textual 8.2.8 a removal marks the node and every descendant `_pruning` at once (`App._prune`). The manager drops its children only after it handles its own `Prune`, which first closes its message queue (`_closing`) and stops its timers (textual/widget.py:4514-4524). `on_unmount`, which clears `_attachment`, runs only after the children are gone, and `is_mounted` stays True forever. Only callers outside the manager's own loop can reach the window between the tables going and unmount:
- the service listener (`LLM_Management/snapshot_service.py:537-540`), called from the service's `_initialize`, `refresh` and operation-phase tasks;
- the app-owned `_refresh` and `_save_preferences` workers.

Before the fix, a call in that window passed the `is_mounted` guard and `query_one` raised `NoMatches`. The 1-second elapsed timer, `on_resize` and the manager's other handlers cannot reach the window, because they stop with its queue.

**Fix.** One predicate, `_paintable()`, now guards `_paint`, `_paint_elapsed`, `_refresh`'s publish step and the three post-await branches of `_save_preferences`. It passes only when the manager is attached to the service (`_attachment`) and neither `_pruning` nor `_closing` is set. `_closing` also covers `App._close_all`'s close of leftover nodes, which never prunes them. `Widgets/prune_safe_select.py` and `Widgets/Console/console_transcript.py` use the same `_closing or _pruning` pair. `_save_preferences` keeps its attachment-identity check, which refuses a result started under an earlier mount.

**Tests.** In `Tests/UI/test_llamacpp_snapshot_manager.py`:
- `test_service_paints_during_removal_do_nothing[remove|pop_screen|close_messages]` starts a real removal: `remove()`, popping LLMScreen, or `_close_messages()` called the way `App._close_all` calls it. It then calls the service's real `_notify()` twice:
  - on the first turn the manager is `_pruning` or `_closing`, when it must not paint;
  - on the first turn `#snapshot-slots` is gone while `_attachment` is still set, when it must not raise.
- `test_preferences_apply_resuming_during_removal_does_nothing[saved|conflict|failed]`:
  - presses Apply with the save held in its thread;
  - removes the manager and holds one sibling's exit, so the window stays open;
  - releases the save and requires the app-owned worker to finish in `SUCCESS`.

This may account for some of TASK-45972's intermittent failures in this file; that task stays open on its own evidence.

## Review round 1 (2026-12-14)

Round 1 reviewed def204a2d7 (the fix rebuilt on dev b11544bd2a); the fixes below landed on arch/bl-snapshot-paint-2 after 719b02dd3c. Controls are temporary source edits, restored and `cmp`-checked after each run.

**Minor 1, `_save_preferences` still raised during removal.** Its three guards used `is_mounted`. Apply or Reload, followed by leaving Models while the preferences thread ran, resumed the worker into the window and raised `NoMatches`; `exit_on_error=False` only logged it. Fix: the three guards use `_paintable()`. Control: with all three reverted, the three apply nodes fail. `saved` reports `NoMatches('#snapshot-enabled')`; `conflict` and `failed` report `NoMatches('#snapshot-preferences-result')`. With each guard reverted alone, only its own node fails (1 failed, 2 passed, three times).

**Minor 2, the first test simulated the failure.** It patched `query_one` to raise and called `_paint()` directly; its `assert manager.is_mounted` was vacuous. It is replaced by the tests above, which follow the reviewer's probe: real removal, poll `asyncio.sleep(0)` until the tables are gone, then a real `_notify()`. Control: with dev's guards (`is_mounted and _attachment`, `is_mounted` in `_save_preferences`), all six nodes fail, three with `NoMatches('#snapshot-slots')` and three with workers in `ERROR`.

**Nit 1, the trigger was described too broadly.** The Cause above is corrected. def204a2d7's commit message still says "a service, timer, resize or refresh paint", and its notes said the manager was "still `is_mounted` until unmount". Timer and resize paints cannot enter the window, and `is_mounted` never resets.

**Nit 2, `is_mounted` in `_paintable()`.** Dropped. It could only matter while `_attachment` is set and `is_mounted` is False, which means inside `on_mount`. Textual sets `_is_mounted` in `_pre_process`'s `finally`, right after the Mount dispatch, and nothing between `on_mount` and that point suspends (`_invoke` awaits only the sync handlers' results). So no outside caller can run in that interval. As a check, a temporary probe in `_paintable()` (not committed) ran the snapshot-manager, setup-view and snapshot-settings test files: 502 calls, none in that state.

**Nit 3, `_closing`.** Added. In Textual 8.2.8 `_closing` is set only by:
- `_close_messages` (`Prune` handling, `CloseMessages`, `App._close_all`);
- `_start_messages` when the app is not running.

It is cleared only by `App._register` on a new mount, so it is set only on a widget whose queue is closed, which has nothing legitimate to paint. Controls:
- `_closing` dropped: only `close_messages` fails, with `NoMatches('#snapshot-slots')`.
- `_pruning` dropped: `remove` and `pop_screen` fail with "a paint ran after removal began". Textual sets `_closing` before it drops children, so `_closing` alone covers the window. `_pruning` now keeps only the earlier interval free of paints, which is AC #1's "does nothing".

Residual: in `_close_all`'s leftover-node loop, a child closed before the manager leaves neither flag set. The manager cannot reach that loop today: LLMScreen is not an installed screen, and the service clears its listeners first. If it ever can, `prune_safe_select.py`'s `App._exit` fence is the precedent.

**Runs** (on the committed code; after these, only the `_paintable()` comment changed):
- `Tests/UI/test_llamacpp_snapshot_manager.py`: 25 of 25 passed in each of 3 serial runs (91 s, 94 s, 102 s), and 25 of 25 once at -n 4 (41 s).
- The new tests alone, with the fix: 6 of 6 passed.
- After the last edit, which changed only the `_paintable()` comment, two more full-file runs passed 24 of 25 each. The node that failed both times was `test_paint_elapsed_repaints_only_when_the_status_copy_moves`: a `TimeoutError` at :753-755, waiting for `awaiting_ack`. It does not remove the manager, so `_paintable()` is True throughout.
  - An alternating A/B on that node passed 1 of 4 with HEAD's widget and 1 of 4 with this one (load average 5-8).
  - Probable cause: the test polls every 10 ms for the transient `awaiting_ack` without clearing `h.hold`, so the save can pass that phase between two polls. Its sibling at :686 clears the hold first. This belongs to TASK-45972 and is not fixed here.
- `test_llamacpp_setup_view.py`, `test_llamacpp_snapshot_settings.py`, `test_timer_path_static_update_inventory.py` and `test_module_size_ratchet.py`: 256 passed and 1 failed, in one serial run. The failure is `test_credentials_are_exact_endpoint_scoped_and_malformed_config_is_ignored` (`raw_source_selection_changed`), which already fails on dev.

**Gates:**
- `scripts/check_textual_worker_contract.py`: none new. Census row 172 (`_save_preferences`, 5) is unchanged, because the fix changes guards, not lookups.
- `ruff --select F` on both files: clean.
- `Tests/lint/ruff_gate.py`: exit 0.
- `scripts/preflight.sh`: all derived-artifact checks passed.

Out of scope, already filed:
- TASK-47106: four sibling widgets have the same removal-window bug.
- TASK-47107: the service's `_notify` does not isolate a raising listener.
- TASK-47108: the mount-time `request_refresh()` never runs, because `is_mounted` is False inside `on_mount`.

## Review round 2 (2026-12-14)

Clean: no Important or Minor findings. The reviewer reproduced every control in the table above, and confirmed that dropping `is_mounted` is safe (nothing suspends between `on_mount` and `_is_mounted=True`) and that `_closing` is set only on a closing pump. Four nits, all fixed:
- The preferences test's `try` now starts right after Apply is pressed, so a failure before the removal releases the parked save thread at once instead of after its 10 s bound.
- The `_paintable()` comment states that `_closing` covers `App._close_all`'s no-prune loop only when the manager closes before its children.
- TASK-47108's text names the two other refresh paths.
- This section's round-1 heading names the commit that round reviewed.

Runs: full file serially 3 of 3 (25 passed each, load 7 to 50). At -n 4, one run at load 52 had 8 pre-existing reds and none in the six new nodes. An alternating A/B on the 19 pre-existing nodes at load 44-58 failed 2 then 0 with this widget and 6 then 8 with dev's, all of kinds TASK-45972 already lists.
<!-- SECTION:NOTES:END -->
