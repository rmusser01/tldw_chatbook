---
id: TASK-54461
title: 'Console: keep Clear in place when the Access label changes'
status: Done
assignee: []
created_date: '2026-12-28 16:36'
updated_date: '2026-12-28 18:42'
labels:
  - console
  - tests
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Console's pinned Access button (TASK-659) sits in front of the status line and is as wide as its label. While an emergency stop is on, the line starts with "Emergency stop: runs and schedules held · Clear". When the Access summary changes, "Clear" jumps sideways: the first read after opening the Console moves it 37 columns. A click already on its way lands on plain text, does nothing and says nothing.

The same button makes two Console tests fail at random on unrelated pull requests:

- `test_the_console_wires_the_stop_into_raw_commands` aims at "Clear" just before the first read moves it.
- `test_a_bound_workspace_lands_through_the_real_consent_service` counts the Access row's own registry read, still open on a shared pool thread, as a leaked connection. The Environment panel's 10-second poll can also add two root reads to the three it expects.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 While an emergency stop is on, a change of the Access label does not move "Clear", and a click aimed at it before the change still clears the stop
- [x] #2 While an emergency stop is on, the Access button stays visible on the status row
- [x] #3 Without an emergency stop the status row looks as it did before
- [x] #4 The emergency stop test passes when the Access row's first read lands while the click is on its way
- [x] #5 The bound workspace test passes when Access reads are slow, and still fails when a panel worker leaves its registry connection open
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: none
Reason: It docks an existing button while the emergency stop is on and makes two tests wait for the right thing; no storage, security or interface decision.

1. Pin the jump with a failing test on the real status row: aim at "Clear", let the Access label change, then click.
2. Dock the Access button at the right end of the row while the emergency stop is on, where the strip already tells it about the hold.
3. Emergency stop tests: click "Clear" only once the hold's layout has landed.
4. Bound workspace test: wait for the workers' connections to close instead of looking once, and pause the Environment panel's 10-second poll, which adds root reads.
5. Force each old failure to show the tests now hold, and break the panel's connection cleanup to show the leak check still catches it.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`ConsoleStatusChips._refresh_text` docks the Access button at the right end of the row while the emergency stop is on, and undocks it when the stop is cleared. Every change of the stop already passes through there. "Clear" then starts at a fixed column, whatever the Access label says. The room `fit_label` leaves for "Clear" is unchanged.

Added after review: `compose` docks the button too, so a row opened while the stop is already on does not move "Clear" after its first layout (new test in `test_console_access.py`), and the bound workspace test waits only for the connections its three reads had open when they returned, not for every connection on those pool threads. With both cleanups removed it still fails. The checks below are from before this.

Tests:

- `test_console_access.py`: a new test on the real status row aims at "Clear", lets the Access label change, then clicks. It failed before the fix (0 clears).
- `test_console_emergency_stop_hold.py`: every click on "Clear" goes through one helper that waits for the hold's layout. `pilot.click` takes its aim before it settles.
- `test_console_environment_bound_registry.py`: waits for the workers' connections to close instead of looking once, and pauses the panel's 10-second poll (the same three lines as PR 4367).

Checked on 2026-12-28 on `dev` 7384c676e6 plus this change:

- Real app on a scratch profile with the stop on: "Clear" at the left edge, Access at the right end; one click turned the stop off and put Access back in front.
- Access label changed between aim and press: the old emergency stop test failed, the new one passes and the line stays at column 1.
- Access read held open on a thread the panel had used: the old registry test failed with the message seen on GitHub, the new one passes.
- Panel poll at 0.3 s instead of 10 s: the old registry test failed with extra reads, the new one passes.
- Both connection cleanups removed: the new registry test fails, so it still catches a leak. Removing only the worker's changes nothing, because the consent service closes its own connection too.

After the rebase onto `dev` fa318394fb the three changed test files, the size limits, the smoke test, preflight and the lint gate passed again.

`test_timer_path_static_update_inventory.py` fails on plain `dev` as well (an update in `chat_approval_card.py`); it is not part of this change.
<!-- SECTION:NOTES:END -->
