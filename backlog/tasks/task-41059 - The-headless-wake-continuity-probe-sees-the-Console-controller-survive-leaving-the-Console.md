---
id: TASK-41059
title: "The headless-wake continuity probe sees the Console controller survive leaving the Console"
status: Done
assignee:
- '@claude'
created_date: 2026-11-15 02:03
updated_date: '2026-11-29 09:22'
labels:
- follow-up
- architecture-review-2026-10-25
- tests
- console
priority: low
references:
- Tests/UI/test_probe_headless_wake_p1_continuity.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_probe_headless_wake_p1_continuity.py::test_probe_p1_db_rows_written_while_console_is_unmounted` fails on dev ecad404bd4 (2026-11-15) under the bootstrap profile: "leaving Console must shut the controller down". The test's shutdown event is never set after the Console screen is left. A plain local run stops earlier at RecoveryRequired: raw_source_selection_changed (TASK-32908); these results come from adding the bootstrap_profile marker that Tests/conftest.py honours (for example via a -p plugin) and running each node alone. The probe can also create a red of its own (`Tests/Chat/test_console_skill_script_confirm.py::test_request_skill_script_confirm_parks_for_a_non_active_session` passes plain and fails under it), so check a node that fails only under the probe before treating it as real.

TASK-36947.4's review (2026-11-08) recorded it red at its base, alone and in bulk. If the product is wrong, a Console controller keeps running after its screen is gone. If the test is wrong, the probe no longer measures what its name says. The file runs on no PR lane.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The task notes say whether the product or the test is wrong, and name the commit
- [x] #2 The test passes on dev; a fixed product defect is shown red first
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the red node under the bootstrap profile, and name the commit that made the product stop shutting the controller down.
2. Decide product or test. If the test is wrong, retarget its lifecycle assertion to the current invariant and check that the rest of the probe runs.
3. Show the retargeted assertion red under a temporary product edit.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**The test is wrong.** The file is task-15860's Task 0 probe (25bc081b2a, 2026-08-14), written before the app-owned Console runtime existed. Navigation then shut the controller down.

- **Commit:** b7dd8e53f2 (2026-09-08, merged with PR #2504 as 1f3184655b) emptied `ConsoleChatController.leave_console`, which until then still set `_shutdown_requested` on unmount. Leaving Console now only detaches its view; `begin_shutdown` at app exit is the one place left that sets the event.
- The triage named f09bb991d4. That commit kept the old lifetime on purpose (its message says so), so it did not cause this.
- fed0b7257a (TASK-31520, reusable Console route) does not explain it either: the probe pushes its own uninstalled `ChatScreen`, which still unmounts.

**Change:** the assertion now pins the current invariant, as `test_console_headless_approval.py` does: the app-owned controller outlives the screen, and its shutdown event is unset. The rest of the node runs and passes. The module docstring and the "screens are never cached" message say why they still hold. Its printed findings are unchanged (a raw out-of-band DB append is invisible to the store); the regression tests for a wake that ran while away are in `test_console_store_continuity.py`.

**Deleting the file** was the alternative. It was kept because criterion 2 asks for the test to pass.

**Evidence** (bootstrap-profile plugin, macOS, base c1eb4691ab):
- Before: 1 failed, 2 passed, "leaving Console must shut the controller down".
- After: 3 passed.
- Negative control: with a temporary `_shutdown_requested.set()` in `ConsoleRuntime.detach_view`, the node fails on "leaving Console must not shut the controller down". Reverted.

**Marker (review N4).** Run plainly, the file stopped at `RecoveryRequired: raw_source_selection_changed` before reaching the probe: the app factory reads the config that collection bound, and the per-test sandbox redirects it. It now has `pytestmark = pytest.mark.bootstrap_profile`, like the other tests that mount the app. Plain run: 3 failed before, 3 passed after. Criterion 2 no longer needs a plugin.

The file runs on no PR lane.

Files: `Tests/UI/test_probe_headless_wake_p1_continuity.py`.
<!-- SECTION:NOTES:END -->
