---
id: TASK-42950
title: 'Console: saving an edited queued prompt in the queue manager fails and loses the edit'
status: Done
assignee:
  - '@claude'
created_date: '2026-11-29 05:05'
updated_date: '2026-12-06 00:27'
labels:
  - console
  - bug
  - prompt-queue
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-42680 while triaging the red tests in `Tests/UI/test_console_prompt_queue.py`. Code is cited as of dev c1eb4691ab; paths are under `tldw_chatbook/` unless they start with `Tests/`.

**Why.** In the app, editing a waiting prompt in the queue manager and pressing Save fails. The user sees the error toast "Something went wrong in capture_authority — that view was closed so the app keeps responding; details are in the log file." The manager closes, the typed text is lost, and the queued entry keeps its old text. TASK-31701 exists to prevent exactly this loss. Editing queued prompts has been unusable since #3480.

**Cause.** The Save handler (`Widgets/Console/console_prompt_queue_modal.py` `_save_edit`) calls `ConsolePromptQueueUIController.edit_waiting` (`UI/Console_Modules/prompt_queue.py`). That method captures the turn configuration synchronously: `_capture_user_configuration` → the wired `_capture_configuration` → `ConsoleSessionController._build_console_turn_execution_context` → `turn_admission.authority_for` → `capture_authority`. `capture_authority` raises `RuntimeError("Console preparation source unavailable; Send again.")` whenever the app has a managed Console runtime, and `TldwCli` always has one: `__init__` assigns `self.console_runtime = ConsoleRuntime(self)`. The error escapes the button handler. The app's keep-alive handler then retires the modal as a dead pump. A queued Send is not affected, because `dispatch` captures asynchronously (`_capture_console_configuration_async`). `edit_waiting` is the only remaining caller of the synchronous capture.

**When.** The managed-runtime refusal was added in 11d71e5db5 ("Integrate ordinary Console physical ownership") and reached dev in #3480 (e10ce63fe8, 2026-11-11). The dirty-edit test passes at the merge's first parent 7775edb567. At e10ce63fe8 it first fails on an earlier readiness race, which masked this failure until TASK-42680 fixed the race.

**Evidence.**

With TASK-42680's readiness waits applied, both tests reach the edit save and fail 3 of 3 with this error:
- `Tests/UI/test_console_prompt_queue.py::test_dirty_queue_edit_vetoes_navigation_and_preserves_text` fails at the Save click.
- `Tests/UI/test_console_prompt_queue.py::test_wired_queue_admission_freezes_view_source_filter[edit]` fails at `edit_waiting`.
- TASK-42680 marks both strict xfails that expect only this exact error, and only from the edit save on.

Without the waits (dev c1eb4691ab), both tests also race the Console's startup work and can fail before the save:
- `freezes[edit]` failed 3 of 3 alone with `RecoveryRequired: console_capture_source_not_ready` at `queue_prompt`, and so did CI attempt 3 of run 46042456647. In the whole-file run it reached `edit_waiting` and failed with this error.
- The dirty test reached Save and failed with this error 3 of 3 alone, and in CI attempt 3. In review it failed earlier, at Manage, with the Chat screen still on top.

A probe ran the full production `TldwCli` with the non-headless keep-alive behaviour turned on. It reproduced the toast, the closed manager, and the unchanged entry text.

**Related.** TASK-41958 tracks Send tests in other files that are refused with the same message since #3480. That is a different path.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Saving an edited waiting prompt in the queue manager, on a Console with its managed runtime, stores the new text, keeps the manager responsive and shows no error toast
- [x] #2 When the capture behind a queue edit is refused (source changed or unavailable), the user sees a recoverable warning, and the manager stays open with the typed text
- [x] #3 The edited entry runs with a configuration that passes the same owner and user-origin checks as a queued Send
- [x] #4 The two TASK-42680 strict xfails in Tests/UI/test_console_prompt_queue.py pass with their markers removed
<!-- AC:END -->

## Implementation Plan

1. Route the edit's capture through `_capture_configuration_for_dispatch` (the queued-Send path).
2. Make `edit_waiting` and the modal's `_save_edit` async; a refused capture returns an INVALID result.
3. Remove the TASK-42680 xfails and sentinel.

## Implementation Notes

- `ConsolePromptQueueUIController.edit_waiting` is now async and captures via `_capture_configuration_for_dispatch`, the same async capture plus user-origin stamp that `dispatch` uses for a queued Send. No second capture path; the managed-runtime refusal is untouched. A `RuntimeError`/`ValueError` refusal returns `INVALID` with `_preparation_refusal_detail` copy, so the modal shows a warning, stays open and keeps the typed text (the modal only clears the edit on APPLIED/UNCHANGED). `_save_edit` is awaited from `handle_button`.
- Tests: removed `_QUEUE_EDIT_SAVE_XFAIL`, the sentinel and its unit test; the dirty-edit test now asserts the saved text is stored with the modal still open; added `test_edit_waiting_refused_capture_is_a_recoverable_result`. Edit-callers in `test_console_archive_recovery_dispatch.py` await `edit_waiting` (and set `_capture_configuration_async = None` on the bare controller).
- Red at base: the two strict xfails were the red evidence (they fail with the refusal at base); with the fix and markers removed they pass.
- Decision 16 (after #4007, coordinator, rebased onto #4007's head 928a8ba5a0): the edit capture does not go through `queue_prompt`/`submit_draft` or `dispatch`, so it did not inherit `hold_send_until_checked`. `edit_waiting` now awaits `runtime.hold_for_tools_check(copy=EDIT_CHECK_PENDING_COPY)` before capturing; a check that outlasts the hold returns INVALID with "Agent tools are still being set up. Your edit was kept; save again in a moment." The save runs in the modal's worker, so the up-to-20 s hold never freezes the manager. Tests: `test_edit_waiting_the_tools_check_outlasts_is_refused_by_name` and `test_edit_waiting_captures_only_after_the_tools_check_lands` (Tests/UI/test_console_prompt_queue.py), both red with the hold disabled. User Guide: `console/agent-runs-and-tools.md`, the tools-check paragraph.
- No User Guide page mentions the queue manager edit, so no doc change.
- Fix round 1: the Save now runs in a modal worker (`group="console-prompt-queue-save"`) so Close/Escape stay live while a capture waits; a `_saving` flag ignores a second Save; a result arriving after the manager closed is dropped (worker cancelled on unmount; `if not self.is_attached: return`), and the registry `expected_revision` fence still guards a stale save. Tests in `test_console_prompt_queue_modal.py`: the async facade, a refused-capture test (modal stays open, text kept, warning shown) and a parked-capture test (second Save ignored, Close works, release raises nothing; at a998ff82d3 it hangs to the timeout).
- AC#3 evidence: in the wired `freezes_view_source_filter[edit]` flow the edited entry's configuration carries a user-origin proof that the session's recovery runtime accepts for that turn and rejects for another session. Limit: proof acceptance is exercised directly, not by running the queued turn to provider resolution.
- `Tests/Chat/test_console_archive_recovery_dispatch.py` `edit_waiting` call: updated for the async signature; unproven locally because 23 of 39 nodes fail at line 501 at the base too, before reaching it.

- Fix round 2: pinned the `_saving` guards, its reset and the unexpected-error path with modal tests; text typed during a save is kept (editing continues against the stored text); an exception from `edit_waiting` is logged and shown as a warning notify (`markup=False`) with the modal and text kept; the unreachable `is_attached` guard was dropped (unmount cancels the worker first). Note: `pilot.click` on a Button is ignored while its press animation runs, so the earlier second-click never reached the handler; tests now post `Button.Pressed` or wait 0.4 s.
